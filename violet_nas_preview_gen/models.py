"""Time-bounded model fitting, probability calibration, and return quantiles."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .calibration import (
    AdaptiveConformalInterval,
    NAT_NS,
    MonotonicShrinkageCalibrator,
    compute_afml_sample_weights,
    confidence_tier,
    conformal_quantile,
    dmspe_combine_probabilities,
    matured_label_mask,
    parse_avail_ns,
    prior_adjusted_probabilities,
    regularized_horizon_prior,
    systematic_resample_indices,
    validate_market_timeline,
    weighted_quantiles,
)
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
        if self.estimator not in {"logistic", "boosting", "frequency", "momentum", "always_up", "nq_calibrated"}:
            raise ValueError("Unsupported estimator")
        if self.window not in {"rolling", "expanding"}:
            raise ValueError("Unsupported training window")
        if self.training_sessions < 50 or self.calibration_sessions < 20 or self.retrain_sessions < 1:
            raise ValueError("Insufficient training/calibration size or invalid retraining cadence")

    @property
    def key(self):
        return f"{self.group}-{self.estimator}-{self.window}-{content_digest(asdict(self))[:12]}"


class _NqCalibratedClassifier:
    """Picklable 2-expert NaN-safe directional ensemble with prior-shift & purged DMSPE weights."""

    def __init__(self, seed: int = 73142, horizon: int = 1):
        self.seed = int(seed)
        self.horizon = max(int(horizon), 1)
        self.all_nan_cols_ = None
        self.constant_prob_ = None
        self.imputer_ = None
        self.scaler_ = None
        self.expert_a_ = None
        self.expert_b_ = None
        self.expert_weights_ = (0.5, 0.5)
        self.weighted_base_rate_ = 0.5
        self.unweighted_prior_ = 0.5

    def _fit_two_experts(self, x_sub: np.ndarray, y_sub: np.ndarray, w_sub: np.ndarray):
        x_sub_clean = x_sub
        sub_nan = np.all(np.isnan(x_sub_clean), axis=0)
        if np.any(sub_nan):
            x_sub_clean = x_sub_clean.copy()
            x_sub_clean[:, sub_nan] = 0.0

        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        scl = StandardScaler()
        x_a = scl.fit_transform(imp.fit_transform(x_sub_clean))
        if not np.all(np.isfinite(x_a)):
            x_a = np.nan_to_num(x_a, nan=0.0, posinf=1e6, neginf=-1e6)
        exp_a = LogisticRegression(C=0.02, max_iter=300, random_state=self.seed)
        exp_a.fit(x_a, y_sub, sample_weight=w_sub)

        min_leaf = max(20, min(50, len(y_sub) // 6))
        exp_b = HistGradientBoostingClassifier(
            max_iter=40,
            max_leaf_nodes=5,
            min_samples_leaf=min_leaf,
            max_bins=63,
            learning_rate=0.04,
            l2_regularization=10.0,
            early_stopping=False,
            random_state=self.seed,
        )
        res_idx = systematic_resample_indices(w_sub)
        y_res = y_sub[res_idx]
        if np.unique(y_res).size == 2:
            x_res = x_sub_clean[res_idx]
            res_nan = np.all(np.isnan(x_res), axis=0)
            if np.any(res_nan):
                x_res = x_res.copy()
                x_res[:, res_nan] = 0.0
            exp_b.fit(x_res, y_res)
        else:
            exp_b.fit(x_sub_clean, y_sub, sample_weight=w_sub)
        return imp, scl, exp_a, exp_b

    def fit(
        self,
        x,
        y_binary,
        sample_weight,
        fallback_prob: float = 0.5,
        positions: np.ndarray | None = None,
        avail_ns: np.ndarray | None = None,
    ):
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 1)
        y_arr = np.asarray(y_binary, dtype=bool).reshape(-1)
        w_arr = np.asarray(sample_weight, dtype=np.float64).reshape(-1)

        x_clean = np.where(np.isinf(x_arr), np.nan, x_arr)
        self.all_nan_cols_ = np.all(np.isnan(x_clean), axis=0)
        self.unweighted_prior_ = float(np.clip(fallback_prob, 1e-5, 1.0 - 1e-5))
        w_sum = float(np.sum(w_arr))
        self.weighted_base_rate_ = (
            float(np.clip(np.sum(w_arr * y_arr.astype(np.float64)) / w_sum, 1e-5, 1.0 - 1e-5))
            if w_sum > 0.0
            else self.unweighted_prior_
        )
        self.expert_weights_ = (0.5, 0.5)

        if np.unique(y_arr).size < 2:
            self.constant_prob_ = self.unweighted_prior_
            return self

        self.constant_prob_ = None
        x_work = x_clean.copy()
        if np.any(self.all_nan_cols_):
            x_work[:, self.all_nan_cols_] = 0.0

        n_tot = len(y_arr)
        if n_tot >= 110:
            n_val = min(max(36, n_tot // 5), 160)
            val_idx = np.arange(n_tot - n_val, n_tot)
            pos = np.arange(n_tot) if positions is None else np.asarray(positions, dtype=np.int64).reshape(-1)
            val_start_pos = int(pos[val_idx[0]])
            tr_mask = pos[: n_tot - n_val] + self.horizon < val_start_pos
            if avail_ns is not None:
                av_arr = np.asarray(avail_ns, dtype=np.int64).reshape(-1)
                val_pos = pos[val_idx]
                tr_pos = pos[: n_tot - n_val]
                if len(av_arr) > int(np.max(val_pos) + self.horizon):
                    val_valid = (av_arr[val_pos] != NAT_NS) & (av_arr[val_pos + self.horizon] != NAT_NS)
                    if bool(np.any(val_valid)):
                        val_min_ts = int(
                            np.min(
                                np.minimum(
                                    av_arr[val_pos[val_valid]],
                                    av_arr[val_pos[val_valid] + self.horizon],
                                )
                            )
                        )
                        tr_mask &= (
                            (av_arr[tr_pos] != NAT_NS)
                            & (av_arr[tr_pos + self.horizon] != NAT_NS)
                            & (av_arr[tr_pos] < val_min_ts)
                            & (av_arr[tr_pos + self.horizon] < val_min_ts)
                        )
                    else:
                        tr_mask[:] = False
            tr_idx = np.flatnonzero(tr_mask)
            if len(tr_idx) >= 45 and np.unique(y_arr[tr_idx]).size == 2:
                w_in = w_arr[tr_idx]
                w_in_sum = float(np.sum(w_in))
                wb_in = (
                    float(np.clip(np.sum(w_in * y_arr[tr_idx].astype(np.float64)) / w_in_sum, 1e-5, 1.0 - 1e-5))
                    if w_in_sum > 0.0
                    else self.unweighted_prior_
                )
                ub_in = float((np.sum(y_arr[tr_idx]) + 1.0) / (len(tr_idx) + 2.0))
                imp_i, scl_i, ea_i, eb_i = self._fit_two_experts(x_work[tr_idx], y_arr[tr_idx], w_in)
                xa_v = scl_i.transform(imp_i.transform(x_work[val_idx]))
                if not np.all(np.isfinite(xa_v)):
                    xa_v = np.nan_to_num(xa_v, nan=0.0, posinf=1e6, neginf=-1e6)
                pa_v = prior_adjusted_probabilities(ea_i.predict_proba(xa_v)[:, 1], wb_in, ub_in)
                pb_v = prior_adjusted_probabilities(eb_i.predict_proba(x_work[val_idx])[:, 1], wb_in, ub_in)
                _, w_map = dmspe_combine_probabilities(
                    {"logistic": pa_v, "boosting": pb_v},
                    {"logistic": pa_v, "boosting": pb_v},
                    y_arr[val_idx].astype(np.float64),
                    effective_n=float(len(val_idx)) / float(self.horizon),
                    prior_prob=ub_in,
                    temperature=0.85,
                    equal_weight_shrinkage=0.20,
                )
                self.expert_weights_ = (float(w_map["logistic"]), float(w_map["boosting"]))

        self.imputer_, self.scaler_, self.expert_a_, self.expert_b_ = self._fit_two_experts(x_work, y_arr, w_arr)
        return self

    def predict_proba_with_disagreement(self, x) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if x_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if self.constant_prob_ is not None:
            p1 = np.full(x_arr.shape[0], self.constant_prob_, dtype=np.float64)
            return p1, np.zeros(x_arr.shape[0], dtype=np.float64)

        x_work = np.where(np.isinf(x_arr), np.nan, x_arr)
        if self.all_nan_cols_ is not None and np.any(self.all_nan_cols_):
            x_work = x_work.copy()
            x_work[:, self.all_nan_cols_] = 0.0

        x_a = self.scaler_.transform(self.imputer_.transform(x_work))
        if not np.all(np.isfinite(x_a)):
            x_a = np.nan_to_num(x_a, nan=0.0, posinf=1e6, neginf=-1e6)
        p_a = prior_adjusted_probabilities(
            self.expert_a_.predict_proba(x_a)[:, 1], self.weighted_base_rate_, self.unweighted_prior_
        )
        p_b = prior_adjusted_probabilities(
            self.expert_b_.predict_proba(x_work)[:, 1], self.weighted_base_rate_, self.unweighted_prior_
        )
        wa, wb = self.expert_weights_
        p1 = np.clip(wa * p_a + wb * p_b, 0.0, 1.0)
        return p1, np.abs(p_a - p_b)

    def predict_proba(self, x) -> np.ndarray:
        p1, _ = self.predict_proba_with_disagreement(x)
        if p1.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        return np.column_stack((1.0 - p1, p1))


@dataclass(frozen=True)
class _NqConformalQuantilePredictor:
    """Picklable standardized quantile predictor with purged Split-CQR adjustment."""

    standardized_quantile: float
    cqr_adjustment: float = 0.0

    def predict(self, x) -> np.ndarray:
        n = len(x) if hasattr(x, "__len__") else 1
        return np.full(n, self.standardized_quantile, dtype=np.float64)


def _hybrid_daily_vol_array(features: pd.DataFrame) -> np.ndarray:
    if "atr_fraction" in features.columns:
        atr_raw = pd.to_numeric(features["atr_fraction"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        atr_raw = np.full(len(features), 0.001, dtype=np.float64)
    atr = np.where(np.isfinite(atr_raw), np.maximum(atr_raw, 0.001), 0.001)
    if "nq_lag1_iv_daily" in features.columns:
        iv_raw = pd.to_numeric(features["nq_lag1_iv_daily"], errors="coerce").to_numpy(dtype=np.float64)
        valid_iv = np.isfinite(iv_raw) & (iv_raw > 0.0)
        return np.where(valid_iv, np.maximum(0.45 * atr + 0.55 * iv_raw, 0.001), atr)
    return atr


def _hybrid_daily_vol_value(features) -> float:
    has_get = hasattr(features, "get")
    atr_val = features.get("atr_fraction", 0.001) if has_get else features["atr_fraction"]
    try:
        atr_f = float(atr_val)
    except (TypeError, ValueError):
        atr_f = float("nan")
    atr = max(atr_f, 0.001) if math.isfinite(atr_f) else 0.001

    if has_get:
        iv_present = "nq_lag1_iv_daily" in features
        iv_val = features.get("nq_lag1_iv_daily") if iv_present else None
    else:
        iv_present = "nq_lag1_iv_daily" in features
        iv_val = features["nq_lag1_iv_daily"] if iv_present else None

    if iv_present and iv_val is not None:
        try:
            iv_f = float(iv_val)
        except (TypeError, ValueError):
            iv_f = float("nan")
        if math.isfinite(iv_f) and iv_f > 0.0:
            return max(0.45 * atr + 0.55 * iv_f, 0.001)
    return atr


def _python_scalar(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _sanitize_json_primitive(key: str, value):
    if value is None:
        return ""
    value = _python_scalar(value)
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        f = value
        if not math.isfinite(f):
            if key == "contract":
                return ""
            raise ValueError(f"Non-finite value in forecast record for '{key}'")
        return f
    if isinstance(value, str):
        return value
    return str(value)


def _sanitize_forecast_record(record: dict) -> dict:
    return {str(key): _sanitize_json_primitive(str(key), val) for key, val in record.items()}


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
    cqr_scores_sym: np.ndarray | None = None
    raw_quantiles_norm: tuple[float, float, float] | None = None


def fit_bundle(market, features, horizon, config, intervals=True):
    """Only the available prefix may enter this API. Trailing labels stay NaN."""
    config.validate()
    if horizon not in (1, 5):
        raise ValueError("Supported horizons are 1 and 5 trading sessions")
    market = market.reset_index(drop=True)
    features = features.reset_index(drop=True)
    if len(market) != len(features):
        raise ValueError("Market and feature prefixes must align")
    avail_ns = parse_avail_ns(market["available_at"])
    if len(avail_ns) == 0 or avail_ns[-1] == NAT_NS:
        raise ValueError("Missing or invalid available_at at fit origin")
    validate_market_timeline(
        market,
        require_monotonic_avail=False,
        allow_nat_avail=True,
        avail_ns=avail_ns,
    )
    labels = matured_labels(market, horizon)
    labels = labels.where(matured_label_mask(len(labels), horizon, len(market) - 1, avail_ns))
    eligible = features.eligible.fillna(False).astype(bool) & labels.notna() & (avail_ns != NAT_NS)
    indices = np.flatnonzero(eligible)
    calibration_size = config.calibration_sessions
    if len(indices) < config.training_sessions + calibration_size + horizon:
        raise ValueError("Insufficient mature training samples")
    calibration = indices[-calibration_size:]
    cal_start = int(calibration[0])
    cal_min_ts = int(np.min(np.minimum(avail_ns[calibration], avail_ns[calibration + horizon])))
    training = indices[
        (indices + horizon < cal_start)
        & (avail_ns[indices] < cal_min_ts)
        & (avail_ns[indices + horizon] < cal_min_ts)
    ]
    if config.window == "rolling":
        training = training[-config.training_sessions:]
    if len(training) < config.training_sessions:
        raise ValueError("Insufficient samples after purging overlapping labels")
    if training[-1] + horizon >= cal_start or calibration[-1] + horizon >= len(market):
        raise AssertionError("Label boundary violation")
    if (avail_ns[training] >= cal_min_ts).any() or (avail_ns[training + horizon] >= cal_min_ts).any():
        raise AssertionError("Training label overlaps calibration timestamp")
    all_used = np.r_[training, calibration]
    if ((avail_ns[all_used + horizon] == NAT_NS) | (avail_ns[all_used + horizon] > avail_ns[-1])).any():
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
        nq_daily_vol = None
        cqr_scores_sym = None
        raw_quantiles_norm = None
        if config.estimator == "nq_calibrated":
            nq_daily_vol = _hybrid_daily_vol_array(features)
            dir_weights = compute_afml_sample_weights(
                y[training_direction],
                nq_daily_vol[training_direction],
                horizon=horizon,
                positions=training_direction,
            )
            classifier = _NqCalibratedClassifier(seed=config.seed, horizon=horizon).fit(
                x[training_direction],
                y[training_direction] > 0,
                sample_weight=dir_weights,
                fallback_prob=probability,
                positions=training_direction,
                avail_ns=avail_ns,
            )
            calibration_probabilities = classifier.predict_proba(x[calibration_direction])[:, 1]
            diagnostics["calibration_raw_std"] = float(calibration_probabilities.std())
            diagnostics["expert_weight_logistic"] = float(classifier.expert_weights_[0])
            diagnostics["expert_weight_boosting"] = float(classifier.expert_weights_[1])
            prior_prob = regularized_horizon_prior(probability, prior_up, horizon)
            effective_n = float(len(calibration_direction)) / float(horizon)
            calibrator = MonotonicShrinkageCalibrator(
                l2_slope=2.5,
                l2_intercept=16.0,
                max_slope=1.0,
                standardize_logits=True,
                intercept_max_delta=0.35,
            ).fit(
                calibration_probabilities,
                (y[calibration_direction] > 0).astype(np.float64),
                prior_prob=prior_prob,
                effective_n=effective_n,
            )
            diagnostics["calibration_samples"] = int(len(calibration_direction))
            diagnostics["calibration_slope"] = float(calibrator.slope)
            diagnostics["calibration_intercept"] = float(calibrator.intercept)
        regressors = []
        if intervals:
            if config.estimator == "nq_calibrated":
                if nq_daily_vol is None:
                    nq_daily_vol = _hybrid_daily_vol_array(features)
                scale = nq_daily_vol * math.sqrt(float(horizon))
                z_tr = y[training] / scale[training]
                z_cal = y[calibration] / scale[calibration]
                tr_weights = compute_afml_sample_weights(
                    y[training],
                    nq_daily_vol[training],
                    horizon=horizon,
                    positions=training,
                )
                q10_tr, q50_tr, q90_tr = weighted_quantiles(z_tr, tr_weights, (0.1, 0.5, 0.9))
                cqr_scores_sym = np.maximum(q10_tr - z_cal, z_cal - q90_tr)
                raw_quantiles_norm = (float(q10_tr), float(q50_tr), float(q90_tr))
                cqr_adj = conformal_quantile(cqr_scores_sym, 0.20)
                q10_std = q10_tr - cqr_adj
                q50_std = q50_tr
                q90_std = q90_tr + cqr_adj
                if q10_std > q90_std:
                    mid = 0.5 * (q10_std + q90_std)
                    q10_std = mid
                    q90_std = mid
                q50_std = min(max(q50_std, q10_std), q90_std)
                regressors = [
                    _NqConformalQuantilePredictor(float(q10_std), float(cqr_adj)),
                    _NqConformalQuantilePredictor(float(q50_std), float(cqr_adj)),
                    _NqConformalQuantilePredictor(float(q90_std), float(cqr_adj)),
                ]
            else:
                scale = np.maximum(features.atr_fraction.to_numpy(dtype=float), 0.001) * np.sqrt(horizon)
                target = y[training] / scale[training]
                for quantile in (0.1, 0.5, 0.9):
                    regressor = HistGradientBoostingRegressor(loss="quantile", quantile=quantile,
                        max_iter=60, max_leaf_nodes=7, min_samples_leaf=40, learning_rate=0.05,
                        l2_regularization=2, early_stopping=False, random_state=config.seed)
                    regressor.fit(x[training], target)
                    regressors.append(regressor)
    fit_date = market.date.iloc[-1]
    hash_columns = list(
        dict.fromkeys([*columns, *(c for c in ("atr_fraction", "nq_lag1_iv_daily") if c in features.columns)])
    )
    training_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            features.iloc[np.r_[training, calibration]][hash_columns], index=True
        ).values.tobytes()
        + y[np.r_[training, calibration]].tobytes()
    ).hexdigest()
    identity = hashlib.sha256(json.dumps({"config": asdict(config), "horizon": horizon, "fit_date": fit_date,
        "training_hash": training_hash,
        "training_end": market.date.iloc[training[-1]], "calibration_end": market.date.iloc[calibration[-1]]}, sort_keys=True).encode()).hexdigest()
    return Bundle(config, horizon, columns, classifier, calibrator, regressors, probability, fit_date,
        market.date.iloc[training[0]], market.date.iloc[training[-1]], market.date.iloc[calibration[0]],
        market.date.iloc[calibration[-1]], market.date.iloc[calibration[-1] + horizon], identity, diagnostics,
        cqr_scores_sym=cqr_scores_sym, raw_quantiles_norm=raw_quantiles_norm)


def forecast(bundle, bar, features, *, aci: AdaptiveConformalInterval | None = None):
    if bar["date"] < bundle.fit_date:
        raise ValueError("A future-trained model cannot predict this date")
    x = np.array([[features[name] for name in bundle.columns]], dtype=float)
    probability = bundle.probability
    disagreement = 0.0
    with threadpool_limits(limits=1):
        if bundle.classifier is not None:
            if isinstance(bundle.classifier, _NqCalibratedClassifier):
                p_arr, dis_arr = bundle.classifier.predict_proba_with_disagreement(x)
                probability = float(p_arr[0])
                disagreement = float(dis_arr[0])
            else:
                probability = float(bundle.classifier.predict_proba(x)[0, 1])
        raw_probability = probability
        if bundle.calibrator is not None:
            if isinstance(bundle.calibrator, MonotonicShrinkageCalibrator):
                probability = float(bundle.calibrator.predict_proba([raw_probability])[0])
            else:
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
            if bundle.config.estimator == "nq_calibrated":
                scale = _hybrid_daily_vol_value(features) * math.sqrt(float(bundle.horizon))
                if aci is not None and bundle.cqr_scores_sym is not None and bundle.raw_quantiles_norm is not None:
                    q10_r, q50_r, q90_r = aci.adjust(
                        *bundle.raw_quantiles_norm,
                        scale,
                        bundle.cqr_scores_sym,
                        bundle.cqr_scores_sym,
                        cal_scores_sym=bundle.cqr_scores_sym,
                    )
                    predicted_returns = [q10_r, q50_r, q90_r]
                else:
                    predicted_returns = sorted(float(model.predict(x)[0]) * scale for model in bundle.quantiles)
            else:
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
    if bundle.config.estimator == "nq_calibrated":
        jm_raw = features.get("jm_stress_prob", 0.15) if hasattr(features, "get") else 0.15
        try:
            jm_val = float(jm_raw)
        except (TypeError, ValueError):
            jm_val = 0.15
        if not math.isfinite(jm_val):
            jm_val = 0.15
        edge = abs(probability - 0.5)
        meta_conf = float(np.clip(0.50 + 1.8 * edge - 0.25 * disagreement - 0.08 * max(jm_val - 0.5, 0.0), 0.01, 0.99))
        record["meta_confidence"] = meta_conf
        record["confidence_tier"] = confidence_tier(probability)
        if aci is not None:
            record["aci_alpha"] = float(aci.alpha_sym)
    for name, value in features.items():
        if name.startswith("diag_"):
            record[name] = value
    for name, value in zip(("q10", "q50", "q90"), predicted_returns):
        record[name + "_return"] = value
        record[name + "_price"] = float(bar["close"]) * (1 + value)
    if bundle.config.estimator == "nq_calibrated":
        return _sanitize_forecast_record(record)
    return {key: _python_scalar(value) for key, value in record.items()}
