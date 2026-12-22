"""Time-bounded model fitting, probability calibration, and return quantiles."""

from dataclasses import asdict, dataclass, field
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import feature_columns, matured_labels
from .project import content_digest


@dataclass(frozen=True)
class ModelConfig:
    group: str = "basic"
    estimator: str = "logistic"
    window: str = "rolling"
    training_sessions: int = 1260
    calibration_sessions: int = 252
    retrain_sessions: int = 21
    seed: int = 73142

    def validate(self):
        feature_columns(self.group)
        if self.estimator not in {"logistic", "boosting", "frequency", "momentum", "always_up"}:
            raise ValueError("Unsupported estimator")
        if self.window not in {"rolling", "expanding"}:
            raise ValueError("Unsupported training window")
        if self.training_sessions < 50 or self.calibration_sessions < 20 or self.retrain_sessions < 1:
            raise ValueError("Insufficient training/calibration size or invalid retraining cadence")

    @property
    def key(self):
        return f"{self.group}-{self.estimator}-{self.window}-{content_digest(asdict(self))[:12]}"


@dataclass
class Bundle:
    config: ModelConfig
    horizon: int
    columns: list
    classifier: object
    calibrator: object
    quantiles: list
    probability: float
    fit_date: str
    training_start: str
    training_end: str
    calibration_start: str
    calibration_end: str
    latest_label_date: str
    identity: str
    diagnostics: dict = field(default_factory=dict)


def fit_bundle(market, features, horizon, config, intervals=True):
    """Only the available prefix may enter this API. Trailing labels stay NaN."""
    config.validate()
    if horizon not in (1, 5):
        raise ValueError("Supported horizons are 1 and 5 trading sessions")
    market = market.reset_index(drop=True)
    features = features.reset_index(drop=True)
    if len(market) != len(features):
        raise ValueError("Market and feature prefixes must align")
    labels = matured_labels(market, horizon)
    eligible = features.eligible.fillna(False).astype(bool) & labels.notna()
    indices = np.flatnonzero(eligible)
    calibration_size = config.calibration_sessions
    if len(indices) < config.training_sessions + calibration_size + horizon:
        raise ValueError("Insufficient mature training samples")
    calibration = indices[-calibration_size:]
    training = indices[indices + horizon < calibration[0]]
    if config.window == "rolling":
        training = training[-config.training_sessions:]
    if len(training) < config.training_sessions:
        raise ValueError("Insufficient samples after purging overlapping labels")
    if training[-1] + horizon >= calibration[0] or calibration[-1] + horizon >= len(market):
        raise AssertionError("Label boundary violation")
    available = pd.to_datetime(market.available_at, utc=True)
    if (available.iloc[np.r_[training, calibration] + horizon] > available.iloc[-1]).any():
        raise AssertionError("An immature label entered training")
    columns = feature_columns(config.group)
    x = features[columns].to_numpy(dtype=float)
    y = labels.to_numpy(dtype=float)
    training_direction = training[y[training] != 0]
    calibration_direction = calibration[y[calibration] != 0]
    if len(training_direction) < 30 or len(calibration_direction) < 20:
        raise ValueError("Too few non-flat direction labels")
    probability = float((np.sum(y[training_direction] > 0) + 1) / (len(training_direction) + 2))
    prior_up = float((np.sum(y[calibration_direction] > 0) + 1) / (len(calibration_direction) + 2))
    diagnostics = {"training_up_frequency": probability, "recent_up_frequency": prior_up,
                   "calibration_samples": len(calibration_direction), "calibration_slope": None,
                   "calibration_intercept": None, "calibration_raw_std": None}
    classifier, calibrator = None, None
    with threadpool_limits(limits=1):
        if config.estimator in {"logistic", "boosting"} and len(np.unique(y[training_direction] > 0)) == 2:
            if config.estimator == "logistic":
                classifier = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                           StandardScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=config.seed))
            else:
                classifier = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=7, min_samples_leaf=40,
                    learning_rate=0.05, l2_regularization=2, early_stopping=False, random_state=config.seed)
            classifier.fit(x[training_direction], y[training_direction] > 0)
            calibration_probabilities = classifier.predict_proba(x[calibration_direction])[:, 1]
            diagnostics["calibration_raw_std"] = float(calibration_probabilities.std())
            calibration_truth = y[calibration_direction] > 0
            if len(np.unique(calibration_truth)) == 2:
                scores = np.log(np.clip(calibration_probabilities, 1e-6, 1 - 1e-6) / np.clip(1 - calibration_probabilities, 1e-6, 1))
                calibrator = LogisticRegression(C=1.0, random_state=config.seed)
                calibrator.fit(scores.reshape(-1, 1), calibration_truth)
                diagnostics["calibration_slope"] = float(calibrator.coef_[0, 0])
                diagnostics["calibration_intercept"] = float(calibrator.intercept_[0])
        if config.estimator == "frequency":
            # Most recent mature frequencies form the probability baseline.
            probability = float((np.sum(y[calibration_direction] > 0) + 1) / (len(calibration_direction) + 2))
        regressors = []
        if intervals:
            scale = np.maximum(features.atr_fraction.to_numpy(dtype=float), 0.001) * np.sqrt(horizon)
            target = y[training] / scale[training]
            for quantile in (0.1, 0.5, 0.9):
                regressor = HistGradientBoostingRegressor(loss="quantile", quantile=quantile,
                    max_iter=60, max_leaf_nodes=7, min_samples_leaf=40, learning_rate=0.05,
                    l2_regularization=2, early_stopping=False, random_state=config.seed)
                regressor.fit(x[training], target)
                regressors.append(regressor)
    fit_date = market.date.iloc[-1]
    training_hash = hashlib.sha256(pd.util.hash_pandas_object(
        features.iloc[np.r_[training, calibration]][columns], index=True).values.tobytes()
        + y[np.r_[training, calibration]].tobytes()).hexdigest()
    identity = hashlib.sha256(json.dumps({"config": asdict(config), "horizon": horizon, "fit_date": fit_date,
        "training_hash": training_hash,
        "training_end": market.date.iloc[training[-1]], "calibration_end": market.date.iloc[calibration[-1]]}, sort_keys=True).encode()).hexdigest()
    return Bundle(config, horizon, columns, classifier, calibrator, regressors, probability, fit_date,
        market.date.iloc[training[0]], market.date.iloc[training[-1]], market.date.iloc[calibration[0]],
        market.date.iloc[calibration[-1]], market.date.iloc[calibration[-1] + horizon], identity, diagnostics)


def forecast(bundle, bar, features):
    if bar["date"] < bundle.fit_date:
        raise ValueError("A future-trained model cannot predict this date")
    x = np.array([[features[name] for name in bundle.columns]], dtype=float)
    probability = bundle.probability
    with threadpool_limits(limits=1):
        if bundle.classifier is not None:
            probability = float(bundle.classifier.predict_proba(x)[0, 1])
        raw_probability = probability
        if bundle.calibrator is not None:
            clipped = np.clip(probability, 1e-6, 1 - 1e-6)
            score = np.log(clipped / (1 - clipped))
            probability = float(bundle.calibrator.predict_proba([[score]])[0, 1])
        if bundle.config.estimator == "always_up":
            probability = 1.0
            raw_probability = probability
        if bundle.config.estimator == "momentum":
            probability = 0.6 if features["return_5"] >= 0 else 0.4
            raw_probability = probability
        predicted_returns = []
        if bundle.quantiles:
            scale = max(features["atr_fraction"], 0.001) * np.sqrt(bundle.horizon)
            predicted_returns = sorted(float(model.predict(x)[0]) * scale for model in bundle.quantiles)
    record = {"date": bar["date"], "available_at": bar["available_at"], "horizon": bundle.horizon,
              "p_up": probability, "p_down": 1 - probability,
              "direction": "up" if probability >= 0.5 else "down", "anchor_price": float(bar["close"]),
              "contract": bar.get("contract"), "model_id": bundle.identity,
              "fit_date": bundle.fit_date, "training_end": bundle.training_end,
              "calibration_end": bundle.calibration_end, "latest_label_date": bundle.latest_label_date,
              "feature_group": bundle.config.group, "probability_scope": "conditional_on_nonzero_return",
              "price_basis": "same_contract_return_chain_rebased_to_forecast_close"}
    record.update({"raw_p_up": raw_probability, **bundle.diagnostics})
    for name, value in features.items():
        if name.startswith("diag_"):
            record[name] = value
    for name, value in zip(("q10", "q50", "q90"), predicted_returns):
        record[name + "_return"] = value
        record[name + "_price"] = float(bar["close"]) * (1 + value)
    return record
