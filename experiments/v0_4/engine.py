"""One chronological engine for research replay and persisted daily steps.

Only observation prefixes enter fitting. Historical raw probabilities are never
recomputed with a newer model. The production v0.3 package remains frozen.
"""

import copy
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from violet_nas_preview_gen.features import BASIC, matured_labels
from violet_nas_preview_gen.models import Bundle, ModelConfig, fit_bundle, forecast
from violet_nas_preview_gen.project import content_digest, frame_digest


@dataclass(frozen=True)
class RawPrediction:
    index: int
    date: str
    available_at: str
    horizon: int
    probability: float
    model_id: str
    fit_date: str
    training_end: str
    latest_training_outcome: str
    previous_hash: str
    row_hash: str


class RawLedger:
    """Append-only values; mature outcomes are joined in a separate view."""

    def __init__(self):
        self._rows = []

    @property
    def rows(self):
        return tuple(self._rows)

    def append(self, index, bar, bundle, probability, market):
        if self._rows and index <= self._rows[-1].index:
            raise ValueError("Cannot rewrite or reorder a raw forecast")
        if not 0 <= probability <= 1:
            raise ValueError("Invalid probability")
        end = int(market.index[market.date == bundle.training_end][0])
        outcome = market.iloc[end + bundle.horizon]
        if pd.Timestamp(outcome.available_at) > pd.Timestamp(bar["available_at"]):
            raise ValueError("Training outcome was unavailable")
        if bundle.training_end >= bar["date"] or bundle.fit_date > bar["date"]:
            raise ValueError("Forecast is not out of sample")
        value = {
            "index": index,
            "date": bar["date"],
            "available_at": bar["available_at"],
            "horizon": bundle.horizon,
            "probability": float(probability),
            "model_id": bundle.identity,
            "fit_date": bundle.fit_date,
            "training_end": bundle.training_end,
            "latest_training_outcome": outcome.date,
            "previous_hash": self._rows[-1].row_hash if self._rows else "genesis",
        }
        self._rows.append(RawPrediction(**value, row_hash=content_digest(value)))

    def mature(self, market, horizon, size):
        """Use only already-issued forecasts whose nonzero outcome is now known."""
        labels = matured_labels(market, horizon)
        available = pd.to_datetime(market.available_at, utc=True)
        rows = []
        for row in reversed(self._rows):
            if row.horizon != horizon:
                raise ValueError("Mixed horizons in ledger")
            end = row.index + horizon
            if end >= len(market) or available.iloc[end] > available.iloc[-1]:
                continue
            if market.date.iloc[row.index] != row.date:
                raise ValueError("Ledger market prefix changed")
            y = labels.iloc[row.index]
            if not np.isfinite(y) or y == 0:
                continue
            rows.append(
                {
                    **asdict(row),
                    "actual_up": bool(y > 0),
                    "outcome_date": market.date.iloc[end],
                    "outcome_available_at": market.available_at.iloc[end],
                }
            )
            if len(rows) == size:
                break
        return list(reversed(rows))


def fit_fresh(market, features, horizon, config):
    """Same learner and sample capacity, using the latest matured labels."""
    labels = matured_labels(market, horizon)
    indices = np.flatnonzero(
        features.eligible.fillna(False).astype(bool) & labels.notna()
    )
    training = indices[-config.training_sessions :]
    if len(training) < config.training_sessions:
        raise ValueError("Insufficient mature training samples")
    available = pd.to_datetime(market.available_at, utc=True)
    if (available.iloc[training + horizon] > available.iloc[-1]).any():
        raise ValueError("Immature training outcome")
    direction = training[labels.iloc[training].to_numpy() != 0]
    if len(direction) < 30:
        raise ValueError("Too few nonzero labels")
    x = features[BASIC].to_numpy(float)
    y = labels.to_numpy(float)
    prior = float(((y[direction] > 0).sum() + 1) / (len(direction) + 2))
    classifier = None
    if len(np.unique(y[direction] > 0)) == 2:
        classifier = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=500, random_state=config.seed),
        )
        with threadpool_limits(limits=1):
            classifier.fit(x[direction], y[direction] > 0)
    identity = content_digest(
        {
            "mode": "fresh",
            "config": asdict(config),
            "horizon": horizon,
            "fit_date": market.date.iloc[-1],
            "features": frame_digest(features.iloc[training][BASIC]),
            "labels": y[training].tolist(),
            "training_dates": market.date.iloc[training].tolist(),
        }
    )
    return Bundle(
        config,
        horizon,
        list(BASIC),
        classifier,
        None,
        [],
        prior,
        market.date.iloc[-1],
        market.date.iloc[training[0]],
        market.date.iloc[training[-1]],
        "",
        "",
        market.date.iloc[training[-1] + horizon],
        identity,
        {
            "training_up_frequency": prior,
            "calibration_slope": None,
            "calibration_intercept": None,
        },
    )


def fit_ledger_calibrator(examples, size, seed):
    """Identity fallback is explicit; never fit on an incomplete burn-in ledger."""
    if len(examples) < size:
        return None, "insufficient_mature_ledger"
    y = np.array([r["actual_up"] for r in examples])
    if len(np.unique(y)) < 2:
        return None, "single_class_ledger"
    p = np.clip([r["probability"] for r in examples], 1e-6, 1 - 1e-6)
    model = LogisticRegression(C=1.0, random_state=seed)
    with threadpool_limits(limits=1):
        model.fit(np.log(p / (1 - p)).reshape(-1, 1), y)
    return model, None


class MechanismEngine:
    """Emit A–E together so paired arms share identical underlying predictions.

    The anchor defines the same first-origin/21-session schedule as v0.3.
    Burn-in uses that grid extended backwards, without shrinking training size.
    This class is also the persisted daily engine (joblib round-trip tested).
    """

    def __init__(self, horizon, anchor, config=None):
        self.config = config or ModelConfig()
        self.config.validate()
        if (
            self.config.group != "basic"
            or self.config.estimator != "logistic"
            or self.config.window != "rolling"
        ):
            raise ValueError("Mechanism experiment fixes BASIC/rolling/logistic")
        if horizon not in (1, 5):
            raise ValueError("Unsupported horizon")
        self.horizon, self.anchor = horizon, anchor
        self.market_rows, self.feature_rows = [], []
        self.stale, self.fresh = None, None
        self.ledgers = {name: RawLedger() for name in ("stale", "fresh")}
        self.calibrators = {}
        self.calibration_log = []
        self.last_outputs = None

    def step(self, bar, feature):
        if self.market_rows and (
            bar["date"] <= self.market_rows[-1]["date"]
            or pd.Timestamp(bar["available_at"])
            <= pd.Timestamp(self.market_rows[-1]["available_at"])
        ):
            raise ValueError("Observations must increase in date and availability")
        if feature.get("date", bar["date"]) != bar["date"]:
            raise ValueError("Feature date does not match observation")
        if not bool(bar.get("complete", True)):
            raise ValueError("Incomplete daily bar")
        self.market_rows.append(dict(bar))
        self.feature_rows.append(dict(feature))
        index = len(self.market_rows) - 1
        if not feature.get("eligible", False):
            return {}
        refit = (index - self.anchor) % self.config.retrain_sessions == 0
        # Materialize a prefix only when fitting or issuing an auditable row.
        minimum = self.config.training_sessions
        if index < minimum:
            return {}
        market = pd.DataFrame(self.market_rows)
        features = None
        if refit:
            features = pd.DataFrame(self.feature_rows)
            for name, fit in (("stale", fit_bundle), ("fresh", fit_fresh)):
                try:
                    args = (market, features, self.horizon, self.config)
                    bundle = (
                        fit(*args, intervals=False) if name == "stale" else fit(*args)
                    )
                except ValueError as error:
                    if "Insufficient" not in str(error) and "Too few" not in str(error):
                        raise
                    continue
                setattr(self, name, bundle)
                examples = self.ledgers[name].mature(
                    market, self.horizon, self.config.calibration_sessions
                )
                model, reason = fit_ledger_calibrator(
                    examples, self.config.calibration_sessions, self.config.seed
                )
                self.calibrators[name] = (model, reason, examples)
                self.calibration_log.append(
                    {
                        "fit_date": bar["date"],
                        "base": name,
                        "base_model_id": bundle.identity,
                        "fallback": reason,
                        "examples": examples,
                        "slope": float(model.coef_[0, 0]) if model else None,
                    }
                )
        outputs = {}
        for name, raw_arm, cal_arm in (("stale", "B", "C"), ("fresh", "D", "E")):
            bundle = getattr(self, name)
            if bundle is None:
                continue
            raw_bundle = copy.copy(bundle)
            raw_bundle.calibrator = None
            raw_bundle.diagnostics = {
                **bundle.diagnostics,
                "calibration_slope": None,
                "calibration_intercept": None,
            }
            raw = forecast(raw_bundle, bar, feature)
            raw.update(arm=raw_arm, calibration_fallback=None)
            outputs[raw_arm] = raw
            model, reason, examples = self.calibrators[name]
            calibrated_bundle = copy.copy(raw_bundle)
            calibrated_bundle.calibrator = model
            calibrated_bundle.calibration_start = (
                examples[0]["date"] if examples else ""
            )
            calibrated_bundle.calibration_end = examples[-1]["date"] if examples else ""
            calibrated_bundle.diagnostics = {
                **raw_bundle.diagnostics,
                "calibration_slope": float(model.coef_[0, 0]) if model else None,
                "calibration_intercept": float(model.intercept_[0]) if model else None,
                "calibration_samples": len(examples),
            }
            calibrated_bundle.identity = content_digest(
                {
                    "base": bundle.identity,
                    "ledger": [r["row_hash"] for r in examples],
                    "arm": cal_arm,
                }
            )
            cal = forecast(calibrated_bundle, bar, feature)
            cal.update(
                arm=cal_arm, base_model_id=bundle.identity, calibration_fallback=reason
            )
            outputs[cal_arm] = cal
            if name == "stale":
                outputs["A"] = {
                    **forecast(bundle, bar, feature),
                    "arm": "A",
                    "calibration_fallback": None,
                }
                frequency = float(bundle.diagnostics["recent_up_frequency"])
                outputs["frequency"] = {
                    **raw,
                    "p_up": frequency,
                    "p_down": 1 - frequency,
                    "raw_p_up": frequency,
                    "direction": "up" if frequency >= 0.5 else "down",
                    "arm": "frequency",
                }
                for baseline, p in (
                    ("always_up", 1.0),
                    ("momentum", 0.6 if feature["return_5"] >= 0 else 0.4),
                ):
                    outputs[baseline] = {
                        **raw,
                        "p_up": p,
                        "p_down": 1 - p,
                        "raw_p_up": p,
                        "direction": "up" if p >= 0.5 else "down",
                        "arm": baseline,
                    }
            self.ledgers[name].append(index, bar, bundle, raw["p_up"], market)
        self.last_outputs = outputs
        return outputs
