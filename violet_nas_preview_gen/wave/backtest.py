"""Strictly causal walk-forward historical accuracy & event verification for 1d, 1w (5d), and 1m (21d)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from violet_nas_preview_gen.evaluation import block_interval, direction_diagnostics, reality_check
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json

from .features import ALL_WAVE_FEATURES, BASIC_WAVE, build_wave_features

WAVE_HORIZONS: tuple[int, ...] = (1, 5, 21)
TRAINING_SESSIONS: int = 1260
CALIBRATION_SESSIONS: int = 252
RETRAIN_CADENCE: int = 21
HOLDOUT_SESSIONS: int = 504
SEED: int = 73142

ARMS: tuple[str, ...] = (
    "always_up",
    "frequency",
    "price_basic",
    "wave_faithful_logit",
    "wave_faithful_boost",
    "wave_ordinary_control",
)

ARM_LABELS_ZH: dict[str, str] = {
    "always_up": "闭眼一直猜涨（基准线）",
    "frequency": "按过去涨跌老规律猜",
    "price_basic": "只看涨跌和波动（不数浪）",
    "wave_faithful_logit": "波浪打分（简单版）",
    "wave_faithful_boost": "波浪打分（进阶版）",
    "wave_ordinary_control": "随便凑数对照（防自欺欺人）",
}

HORIZON_LABELS_ZH: dict[int, str] = {
    1: "未来 1 天（下一个交易日）",
    5: "未来 1 周（5 个交易日）",
    21: "未来 1 个月（21 个交易日）",
}


_MODEL_FILES: tuple[str, ...] = ("swings.py", "rules.py", "parser.py", "features.py", "backtest.py")


def wave_code_digest() -> str:
    """Fingerprint all model/backtest source files inside violet_nas_preview_gen/wave/."""
    directory = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    for name in _MODEL_FILES:
        path = directory / name
        hasher.update(name.encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


@dataclass
class FittedArm:
    arm: str
    horizon: int
    columns: tuple[str, ...]
    classifier: Any
    calibrator: Any
    prior_up: float
    fit_date: str
    training_start: str
    training_end: str
    calibration_start: str
    calibration_end: str
    latest_label_date: str
    calibration_samples: int
    quantiles: list[Any]


def _select_matured_indices(
    market_prefix: pd.DataFrame,
    eligible_prefix: np.ndarray,
    horizon: int,
    training_sessions: int,
    calibration_sessions: int,
    *,
    avail_ns: np.ndarray | None = None,
    labels_prefix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select strictly purged training and calibration indices with zero future-label leakage."""
    fit_idx = len(market_prefix) - 1
    if labels_prefix is None:
        labels = matured_labels(market_prefix, horizon).to_numpy(dtype=float)
    else:
        labels = labels_prefix.copy()
        labels[max(0, fit_idx + 1 - horizon) :] = np.nan
    eligible_idx = np.flatnonzero(eligible_prefix & np.isfinite(labels))
    if len(eligible_idx) < training_sessions + calibration_sessions + horizon:
        raise ValueError(f"Insufficient mature samples for h={horizon}")
    calibration = eligible_idx[-calibration_sessions:]
    training = eligible_idx[eligible_idx + horizon < calibration[0]]
    training = training[-training_sessions:]
    if len(training) < training_sessions:
        raise ValueError(f"Insufficient training samples after {horizon}-day purge")

    # Hard leakage invariants asserted on every fit
    assert int(training[-1]) + horizon < int(calibration[0]), "Training label overlaps calibration origin"
    assert int(calibration[-1]) + horizon <= fit_idx, "Calibration label not matured at fit_idx"
    if avail_ns is None:
        avail_ns = pd.to_datetime(market_prefix["available_at"], utc=True, format="ISO8601").astype("int64").to_numpy()
    all_used = np.r_[training, calibration]
    assert (avail_ns[all_used + horizon] <= avail_ns[fit_idx]).all(), "Immature label entered fit"
    return training, calibration, labels


def fit_wave_arm(
    market_prefix: pd.DataFrame,
    features_prefix: pd.DataFrame,
    horizon: int,
    arm: str,
    *,
    training_sessions: int = TRAINING_SESSIONS,
    calibration_sessions: int = CALIBRATION_SESSIONS,
    fit_intervals: bool = False,
    _avail_ns: np.ndarray | None = None,
    _labels_prefix: np.ndarray | None = None,
    _x_arm: np.ndarray | None = None,
    _x_all: np.ndarray | None = None,
    _atr_frac: np.ndarray | None = None,
    _dates: np.ndarray | None = None,
    _eligible: np.ndarray | None = None,
) -> FittedArm:
    """Fit one causal arm strictly on matured observations available at market_prefix.iloc[-1]."""
    if horizon not in WAVE_HORIZONS:
        raise ValueError(f"Unsupported wave horizon {horizon}")
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    eligible = _eligible if _eligible is not None else features_prefix["eligible"].fillna(False).to_numpy(dtype=bool)
    training, calibration, y = _select_matured_indices(
        market_prefix,
        eligible,
        horizon,
        training_sessions,
        calibration_sessions,
        avail_ns=_avail_ns,
        labels_prefix=_labels_prefix,
    )
    train_dir = training[y[training] != 0.0]
    cal_dir = calibration[y[calibration] != 0.0]
    if len(train_dir) < 30 or len(cal_dir) < 20:
        raise ValueError(f"Too few non-flat direction labels for h={horizon}")

    prior_up = float((np.sum(y[cal_dir] > 0.0) + 1) / (len(cal_dir) + 2))
    columns: tuple[str, ...] = BASIC_WAVE if arm == "price_basic" else ALL_WAVE_FEATURES
    classifier = None
    calibrator = None
    quantiles: list[Any] = []

    with threadpool_limits(limits=1):
        if arm in ("price_basic", "wave_faithful_logit", "wave_faithful_boost", "wave_ordinary_control"):
            x = _x_arm if _x_arm is not None else features_prefix[list(columns)].to_numpy(dtype=float)
            y_train_bin = y[train_dir] > 0.0
            if np.unique(y_train_bin).size == 2:
                if arm == "wave_faithful_boost":
                    classifier = make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True),
                        HistGradientBoostingClassifier(
                            max_iter=60,
                            max_leaf_nodes=7,
                            min_samples_leaf=40,
                            learning_rate=0.05,
                            l2_regularization=2.0,
                            early_stopping=False,
                            random_state=SEED,
                        ),
                    )
                else:
                    classifier = make_pipeline(
                        SimpleImputer(strategy="median", keep_empty_features=True),
                        StandardScaler(),
                        LogisticRegression(C=1.0, max_iter=500, random_state=SEED),
                    )
                classifier.fit(x[train_dir], y_train_bin)
                cal_probs = classifier.predict_proba(x[cal_dir])[:, 1]
                cal_truth = y[cal_dir] > 0.0
                if np.unique(cal_truth).size == 2 and float(np.std(cal_probs)) > 1e-9:
                    clipped = np.clip(cal_probs, 1e-6, 1.0 - 1e-6)
                    logits = np.log(clipped / (1.0 - clipped))
                    calibrator = LogisticRegression(C=1.0, random_state=SEED)
                    calibrator.fit(logits.reshape(-1, 1), cal_truth)

        if fit_intervals:
            x_all = _x_all if _x_all is not None else features_prefix[list(ALL_WAVE_FEATURES)].to_numpy(dtype=float)
            atr_frac = _atr_frac if _atr_frac is not None else features_prefix["atr_frac"].to_numpy(dtype=float)
            scale = np.maximum(np.where(np.isfinite(atr_frac), atr_frac, 0.01), 0.001) * np.sqrt(horizon)
            target = y[training] / scale[training]
            for q in (0.1, 0.5, 0.9):
                reg = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=q,
                        max_iter=60,
                        max_leaf_nodes=7,
                        min_samples_leaf=40,
                        learning_rate=0.05,
                        l2_regularization=2.0,
                        early_stopping=False,
                        random_state=SEED,
                    ),
                )
                reg.fit(x_all[training], target)
                quantiles.append(reg)

    if _dates is not None:
        fit_date = str(_dates[-1])
        tr_s, tr_e = str(_dates[training[0]]), str(_dates[training[-1]])
        ca_s, ca_e = str(_dates[calibration[0]]), str(_dates[calibration[-1]])
        lat_d = str(_dates[calibration[-1] + horizon])
    else:
        dates = market_prefix["date"]
        fit_date = str(dates.iloc[-1])
        tr_s, tr_e = str(dates.iloc[training[0]]), str(dates.iloc[training[-1]])
        ca_s, ca_e = str(dates.iloc[calibration[0]]), str(dates.iloc[calibration[-1]])
        lat_d = str(dates.iloc[calibration[-1] + horizon])
    return FittedArm(
        arm=arm,
        horizon=horizon,
        columns=columns,
        classifier=classifier,
        calibrator=calibrator,
        prior_up=prior_up,
        fit_date=fit_date,
        training_start=tr_s,
        training_end=tr_e,
        calibration_start=ca_s,
        calibration_end=ca_e,
        latest_label_date=lat_d,
        calibration_samples=int(len(cal_dir)),
        quantiles=quantiles,
    )


def predict_wave_arm(
    fitted: FittedArm,
    feature_row: pd.Series,
    anchor_close: float,
) -> dict[str, Any]:
    """Produce calibrated directional probability and optional 80% price interval for one row."""
    with threadpool_limits(limits=1):
        if fitted.arm == "always_up":
            p_up = 1.0
            raw_p_up = 1.0
        elif fitted.arm == "frequency" or fitted.classifier is None:
            p_up = fitted.prior_up
            raw_p_up = fitted.prior_up
        else:
            x = np.array([[float(feature_row[c]) for c in fitted.columns]], dtype=float)
            raw_p_up = float(fitted.classifier.predict_proba(x)[0, 1])
            if fitted.calibrator is not None:
                clipped = float(np.clip(raw_p_up, 1e-6, 1.0 - 1e-6))
                logit_v = np.log(clipped / (1.0 - clipped))
                p_up = float(fitted.calibrator.predict_proba([[logit_v]])[0, 1])
            else:
                p_up = raw_p_up

        result: dict[str, Any] = {
            "p_up": p_up,
            "p_down": 1.0 - p_up,
            "raw_p_up": raw_p_up,
            "prior_up": fitted.prior_up,
            "direction": "up" if p_up >= 0.5 else "down",
            "fit_date": fitted.fit_date,
            "latest_label_date": fitted.latest_label_date,
        }

        if fitted.quantiles:
            x_all = np.array([[float(feature_row[c]) for c in ALL_WAVE_FEATURES]], dtype=float)
            atr_val = float(feature_row["atr_frac"])
            scale = max(atr_val if np.isfinite(atr_val) else 0.01, 0.001) * np.sqrt(fitted.horizon)
            preds = sorted(float(reg.predict(x_all)[0]) * scale for reg in fitted.quantiles)
            for name, ret in zip(("q10", "q50", "q90"), preds):
                result[f"{name}_return"] = ret
                result[f"{name}_price"] = float(anchor_close) * (1.0 + ret)
    return result


def _predict_batch(
    fitted: FittedArm,
    x_arm_batch: np.ndarray,
    x_all_batch: np.ndarray,
    atr_batch: np.ndarray,
    closes_batch: np.ndarray,
    dates_batch: np.ndarray,
    avail_batch: np.ndarray,
) -> list[dict[str, Any]]:
    n = len(dates_batch)
    if fitted.arm == "always_up":
        raw_p = np.ones(n, dtype=float)
        p_up = raw_p
    elif fitted.arm == "frequency" or fitted.classifier is None:
        raw_p = np.full(n, fitted.prior_up, dtype=float)
        p_up = raw_p
    else:
        raw_p = fitted.classifier.predict_proba(x_arm_batch)[:, 1].astype(float)
        if fitted.calibrator is not None:
            clipped = np.clip(raw_p, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped))
            p_up = fitted.calibrator.predict_proba(logits.reshape(-1, 1))[:, 1].astype(float)
        else:
            p_up = raw_p

    q_mat: np.ndarray | None = None
    if fitted.quantiles:
        scale = np.maximum(np.where(np.isfinite(atr_batch), atr_batch, 0.01), 0.001) * np.sqrt(fitted.horizon)
        raw_q = np.column_stack([reg.predict(x_all_batch) * scale for reg in fitted.quantiles])
        q_mat = np.sort(raw_q, axis=1)

    out: list[dict[str, Any]] = []
    for k in range(n):
        pv = float(p_up[k])
        row: dict[str, Any] = {
            "p_up": pv,
            "p_down": 1.0 - pv,
            "raw_p_up": float(raw_p[k]),
            "prior_up": fitted.prior_up,
            "direction": "up" if pv >= 0.5 else "down",
            "fit_date": fitted.fit_date,
            "latest_label_date": fitted.latest_label_date,
            "date": str(dates_batch[k]),
            "available_at": str(avail_batch[k]),
            "arm": fitted.arm,
        }
        if q_mat is not None:
            c_val = float(closes_batch[k])
            for qi, qname in enumerate(("q10", "q50", "q90")):
                rv = float(q_mat[k, qi])
                row[f"{qname}_return"] = rv
                row[f"{qname}_price"] = c_val * (1.0 + rv)
        out.append(row)
    return out


def _walk_forward_arm(
    market: pd.DataFrame,
    features: pd.DataFrame,
    horizon: int,
    arm: str,
    first_origin: int,
    last_origin: int,
    *,
    training_sessions: int,
    calibration_sessions: int,
    retrain_cadence: int,
    fit_intervals: bool,
    avail_ns: np.ndarray,
    full_labels: np.ndarray,
) -> pd.DataFrame:
    dates = market["date"].to_numpy()
    avail = market["available_at"].to_numpy()
    closes = market["close"].to_numpy(dtype=float)
    eligible = features["eligible"].fillna(False).to_numpy(dtype=bool)
    columns = BASIC_WAVE if arm == "price_basic" else ALL_WAVE_FEATURES
    x_arm = features[list(columns)].to_numpy(dtype=float)
    x_all = features[list(ALL_WAVE_FEATURES)].to_numpy(dtype=float)
    atr_frac = features["atr_frac"].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    pos = first_origin
    with threadpool_limits(limits=1):
        while pos <= last_origin:
            if not eligible[pos]:
                pos += 1
                continue
            fitted = fit_wave_arm(
                market.iloc[: pos + 1],
                features.iloc[: pos + 1],
                horizon,
                arm,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                fit_intervals=fit_intervals,
                _avail_ns=avail_ns[: pos + 1],
                _labels_prefix=full_labels[: pos + 1],
                _x_arm=x_arm[: pos + 1],
                _x_all=x_all[: pos + 1],
                _atr_frac=atr_frac[: pos + 1],
                _dates=dates[: pos + 1],
                _eligible=eligible[: pos + 1],
            )
            stop = min(last_origin + 1, pos + retrain_cadence)
            batch_idx = np.arange(pos, stop)
            batch_idx = batch_idx[eligible[batch_idx]]
            if len(batch_idx):
                rows.extend(
                    _predict_batch(
                        fitted,
                        x_arm[batch_idx],
                        x_all[batch_idx],
                        atr_frac[batch_idx],
                        closes[batch_idx],
                        dates[batch_idx],
                        avail[batch_idx],
                    )
                )
            pos = stop
    return pd.DataFrame(rows)


def _score_arm(
    predictions: pd.DataFrame,
    market: pd.DataFrame,
    horizon: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    block = max(20, 2 * horizon)
    truth = pd.DataFrame(
        {
            "date": market["date"],
            "realized_return": matured_labels(market, horizon),
            "matured_date": market["date"].shift(-horizon),
        }
    )
    past_ret = market["index_close"].pct_change(20, fill_method=None)
    past_vol = market["index_close"].pct_change(fill_method=None).rolling(20).std()
    vol_med = past_vol.rolling(252, min_periods=60).median()
    truth["trend_state"] = np.where(past_ret >= 0.0, "rising", "falling")
    truth["volatility_state"] = np.where(past_vol >= vol_med, "high", "low")

    merged = predictions.merge(truth, on="date", validate="one_to_one")
    mature = merged[merged["realized_return"].notna()].copy()
    directional = mature[mature["realized_return"] != 0.0].copy()
    if directional.empty:
        return {"status": "empty", "n": 0}, merged

    actual = (directional["realized_return"] > 0.0).to_numpy()
    prob = directional["p_up"].to_numpy(dtype=float)
    correct = (prob >= 0.5) == actual
    always_up = actual.astype(float)
    brier = (prob - actual) ** 2
    diag = direction_diagnostics(actual, prob)

    yearly: dict[str, Any] = {}
    for year, grp in directional.groupby(directional["date"].str[:4]):
        y_act = (grp["realized_return"] > 0.0).to_numpy()
        y_pr = grp["p_up"].to_numpy(dtype=float)
        yearly[str(year)] = {
            "n": int(len(grp)),
            "accuracy": float(((y_pr >= 0.5) == y_act).mean()),
            "always_up_accuracy": float(y_act.mean()),
            "brier": float(((y_pr - y_act) ** 2).mean()),
        }

    regimes: dict[str, Any] = {}
    for col in ("trend_state", "volatility_state"):
        for state, grp in directional.groupby(col):
            r_act = (grp["realized_return"] > 0.0).to_numpy()
            r_pr = grp["p_up"].to_numpy(dtype=float)
            regimes[f"{col}:{state}"] = {
                "n": int(len(grp)),
                "accuracy": float(((r_pr >= 0.5) == r_act).mean()),
                "always_up_accuracy": float(r_act.mean()),
                "brier": float(((r_pr - r_act) ** 2).mean()),
            }

    summary: dict[str, Any] = {
        "status": "scored",
        "n": int(len(directional)),
        "flat_cases": int((mature["realized_return"] == 0.0).sum()),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": block_interval(correct, seed=SEED, block=block),
        "always_up_accuracy": float(actual.mean()),
        "accuracy_gain_vs_always_up": float((correct - always_up).mean()),
        "accuracy_gain_vs_always_up_ci95": block_interval(correct - always_up, seed=SEED, block=block),
        "balanced_accuracy": diag["balanced_accuracy"],
        "down_recall": diag["down_recall"],
        "down_precision": diag["down_precision"],
        "actual_down": diag["actual_down"],
        "correct_down": diag["correct_down"],
        "predicted_down": diag["predicted_down"],
        "roc_auc": diag["roc_auc"],
        "brier": float(brier.mean()),
        "yearly": yearly,
        "regimes": regimes,
    }

    if "q10_return" in mature.columns and mature["q10_return"].notna().any():
        iv = mature[mature["q10_return"].notna()]
        y_v = iv["realized_return"].to_numpy(dtype=float)
        lo = iv["q10_return"].to_numpy(dtype=float)
        hi = iv["q90_return"].to_numpy(dtype=float)
        iv_score = hi - lo + 10.0 * np.maximum(lo - y_v, 0.0) + 10.0 * np.maximum(y_v - hi, 0.0)
        summary["interval"] = {
            "nominal_coverage": 0.80,
            "coverage": float(((y_v >= lo) & (y_v <= hi)).mean()),
            "mean_width_return": float((hi - lo).mean()),
            "interval_score": float(iv_score.mean()),
        }
    return summary, merged


def _summarize_bucket(df: pd.DataFrame, horizon: int) -> dict[str, Any]:
    block = max(20, 2 * horizon)
    sub = df[df["realized_return"].notna() & (df["realized_return"] != 0.0)]
    if sub.empty:
        return {
            "n_days": 0,
            "distinct_episodes": 0,
            "observed_up_rate": None,
            "model_hit_rate": None,
            "hit_rate_ci95": [None, None],
            "mean_return": None,
            "median_return": None,
            "low_sample": True,
        }
    actual = (sub["realized_return"] > 0.0).to_numpy()
    pred_up = (sub["p_up"] >= 0.5).to_numpy()
    hits = (pred_up == actual).astype(float)
    episodes = int(sub.loc[sub["meta_di_episode_id"] != "unresolved", "meta_di_episode_id"].nunique())
    if episodes == 0:
        episodes = int(sub["meta_di_episode_id"].nunique())
    rets = sub["realized_return"].to_numpy(dtype=float)
    return {
        "n_days": int(len(sub)),
        "distinct_episodes": episodes,
        "observed_up_rate": float(actual.mean()),
        "model_hit_rate": float(hits.mean()),
        "hit_rate_ci95": block_interval(hits, seed=SEED, block=block) if len(hits) >= 4 else [None, None],
        "mean_return": float(np.mean(rets)),
        "median_return": float(np.median(rets)),
        "low_sample": episodes < 15,
    }


def compute_event_stats(
    scored_arm: pd.DataFrame,
    features_with_date: pd.DataFrame,
    horizon: int,
) -> dict[str, Any]:
    """Evaluate accuracy stratified by model confidence tier and Elliott Wave structural events."""
    joined = scored_arm.merge(features_with_date, on="date", validate="one_to_one")
    edge = (joined["p_up"] - 0.5).abs()
    tiers = {
        "high": _summarize_bucket(joined[edge >= 0.08], horizon),
        "moderate": _summarize_bucket(joined[(edge >= 0.03) & (edge < 0.08)], horizon),
        "neutral": _summarize_bucket(joined[edge < 0.03], horizon),
    }

    events = {
        "multi_degree_aligned": _summarize_bucket(joined[joined["degree_alignment"].abs() >= 0.60], horizon),
        "anchored_retracement_zone": _summarize_bucket(joined[joined["anchored_ret_hit"].abs() >= 0.50], horizon),
        "channel_extreme_or_break": _summarize_bucket(
            joined[(joined["ch_throw_over_di"].abs() > 0.0) | (joined["ch_breakdown_di"].abs() > 0.0)],
            horizon,
        ),
        "ext5_active_stage2plus": _summarize_bucket(joined[joined["meta_ext5_stage"].abs() >= 2], horizon),
        "ext5_irregular_b_live": _summarize_bucket(joined[joined["meta_ext5_stage"].abs() == 3], horizon),
        "anchored_time_window_hit": _summarize_bucket(
            joined[(joined["anchored_fib_time_hit"].abs() >= 0.50) | (joined["anchored_lucas_time_hit"].abs() >= 0.50)],
            horizon,
        ),
    }

    by_phase: dict[str, Any] = {}
    for phase, grp in joined.groupby("meta_di_phase", sort=True):
        by_phase[str(phase)] = _summarize_bucket(grp, horizon)

    return {"confidence_tiers": tiers, "structural_events": events, "by_phase": by_phase}


def _run_horizon_backtest(
    market: pd.DataFrame,
    std_features: pd.DataFrame,
    ctrl_features: pd.DataFrame,
    horizon: int,
    dev_first: int,
    dev_last: int,
    holdout_first: int,
    holdout_last: int,
    *,
    training_sessions: int,
    calibration_sessions: int,
    retrain_cadence: int,
) -> tuple[int, dict[str, Any], dict[str, Any], pd.DataFrame]:
    feat_cols = [
        "date",
        "degree_alignment",
        "anchored_ret_hit",
        "ch_throw_over_di",
        "ch_breakdown_di",
        "anchored_fib_time_hit",
        "anchored_lucas_time_hit",
        "meta_di_phase",
        "meta_di_episode_id",
        "meta_ext5_stage",
        "meta_ext5_dir",
    ]
    feat_lookup = std_features.assign(date=market["date"])[feat_cols]

    avail_ns = pd.to_datetime(market["available_at"], utc=True, format="ISO8601").astype("int64").to_numpy()
    full_labels = matured_labels(market, horizon).to_numpy(dtype=float)

    dev_metrics: dict[str, Any] = {}
    dev_frames: dict[str, pd.DataFrame] = {}
    for arm in ARMS:
        feats = ctrl_features if arm == "wave_ordinary_control" else std_features
        preds = _walk_forward_arm(
            market,
            feats,
            horizon,
            arm,
            dev_first,
            dev_last,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            retrain_cadence=retrain_cadence,
            fit_intervals=False,
            avail_ns=avail_ns,
            full_labels=full_labels,
        )
        metrics, scored = _score_arm(preds, market, horizon)
        dev_metrics[arm] = metrics
        dev_frames[arm] = scored

    # Select best wave arm strictly on development period (never peeking at holdout)
    wave_arms = ("wave_faithful_logit", "wave_faithful_boost")
    best_wave_arm = min(
        wave_arms,
        key=lambda a: (dev_metrics[a].get("brier", float("inf")), -dev_metrics[a].get("accuracy", 0.0)),
    )
    freq_dev_brier = dev_metrics["frequency"].get("brier", float("inf"))
    best_dev_brier = dev_metrics[best_wave_arm].get("brier", float("inf"))
    best_dev_acc = dev_metrics[best_wave_arm].get("accuracy", 0.0)
    always_up_dev_acc = dev_metrics["always_up"].get("accuracy", 0.0)
    dev_qualified = bool(best_dev_brier < freq_dev_brier and best_dev_acc > always_up_dev_acc)

    # Multiple-comparison reality check vs frequency baseline on dev
    base_dev = dev_frames["frequency"]
    base_dev = base_dev[base_dev["realized_return"].notna() & (base_dev["realized_return"] != 0.0)].set_index("date")
    base_loss = (base_dev["p_up"] - (base_dev["realized_return"] > 0.0)) ** 2
    diffs = []
    for arm in ("price_basic", "wave_faithful_logit", "wave_faithful_boost", "wave_ordinary_control"):
        f_arm = dev_frames[arm].set_index("date").reindex(base_dev.index)
        diffs.append(base_loss - (f_arm["p_up"] - (f_arm["realized_return"] > 0.0)) ** 2)
    aligned_diffs = pd.concat(diffs, axis=1).dropna()
    rc = (
        reality_check(aligned_diffs.to_numpy(), block=max(20, 2 * horizon), seed=SEED)
        if len(aligned_diffs) >= 4
        else {"bootstrap_p": None}
    )

    # Evaluate ALL 6 arms cleanly on the purged holdout period
    holdout_metrics: dict[str, Any] = {}
    holdout_frames: dict[str, pd.DataFrame] = {}
    for arm in ARMS:
        feats = ctrl_features if arm == "wave_ordinary_control" else std_features
        preds = _walk_forward_arm(
            market,
            feats,
            horizon,
            arm,
            holdout_first,
            holdout_last,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            retrain_cadence=retrain_cadence,
            fit_intervals=(arm == best_wave_arm),
            avail_ns=avail_ns,
            full_labels=full_labels,
        )
        metrics, scored = _score_arm(preds, market, horizon)
        holdout_metrics[arm] = metrics
        holdout_frames[arm] = scored

    # Attach brier gain vs frequency and honest holdout status
    for split_dict in (dev_metrics, holdout_metrics):
        f_brier = split_dict["frequency"].get("brier")
        for arm_m in split_dict.values():
            if f_brier is not None and arm_m.get("brier") is not None:
                arm_m["brier_gain_vs_frequency"] = float(f_brier - arm_m["brier"])
            else:
                arm_m["brier_gain_vs_frequency"] = None

    ho_wave = holdout_metrics[best_wave_arm]
    ho_freq = holdout_metrics["frequency"]
    ho_up = holdout_metrics["always_up"]
    holdout_verified = bool(
        ho_wave.get("brier") is not None
        and ho_freq.get("brier") is not None
        and ho_wave["brier"] < ho_freq["brier"]
        and ho_wave.get("accuracy", 0.0) > ho_up.get("accuracy", 0.0)
    )

    event_stats = {
        "best_wave_arm": best_wave_arm,
        "development": compute_event_stats(dev_frames[best_wave_arm], feat_lookup, horizon),
        "holdout": compute_event_stats(holdout_frames[best_wave_arm], feat_lookup, horizon),
    }

    combined_scored = pd.concat(
        [
            dev_frames[best_wave_arm].assign(split="development"),
            holdout_frames[best_wave_arm].assign(split="holdout"),
        ],
        ignore_index=True,
    )

    h_summary = {
        "horizon": horizon,
        "label": HORIZON_LABELS_ZH[horizon],
        "selected_wave_arm": best_wave_arm,
        "dev_qualified": dev_qualified,
        "holdout_verified": holdout_verified,
        "reality_check": rc,
        "development": dev_metrics,
        "holdout": holdout_metrics,
    }
    return horizon, h_summary, event_stats, combined_scored


def render_backtest_markdown(summary: dict[str, Any], event_stats: dict[str, Any]) -> str:
    lines = [
        "# 纳指 100 期货（NQ1!）波浪预测 27 年历史考试成绩单（大白话版）",
        "",
        "这份成绩单回答一个最实在的问题：**这套波浪预测方法，放在过去 27 年真实行情里到底准不准？**",
        "",
        f"- **用了多少年真实数据**：`{summary['data_start']}` 到 `{summary['data_end']}`（共 {summary['rows']:,} 个交易日，已去掉期货换合约造成的假跳空）",
        f"- **前 18 年模拟考**（用来挑哪套打分方法更好）：`{summary['development_start']}` 到 `{summary['development_end']}`",
        f"- **近 2 年闭卷真题考**（真正算数的实战成绩）：`{summary['holdout_start']}` 到 `{summary['holdout_end']}`（{summary['holdout_sessions']} 天，和前面故意隔开 1 个月，绝不偷看未来答案）",
        "- **怎么看懂下面的数字**：",
        "  1. **猜对率**：猜涨跌猜对了多少，重点看有没有超过「闭眼一直猜涨」（因为纳指长期牛市，光闭眼猜涨就有五成多正确率）。",
        "  2. **大跌预警率**：市场真的跌了的时候，它提前猜到下跌的比例。",
        "  3. **概率准不准**：打分越低越靠谱（意思是它说 60% 涨，事后真的差不多六成涨，不吹牛）。",
        "",
    ]
    for h_str in ("1", "5", "21"):
        item = summary["horizons"][h_str]
        best = item["selected_wave_arm"]
        ho = item["holdout"]
        dev = item["development"]
        verdict = (
            "近 2 年闭卷考通过：比「闭眼一直猜涨」更准、概率也更靠谱"
            if item["holdout_verified"]
            else "近 2 年每天硬猜整体没稳赢「闭眼一直猜涨」；建议别天天猜，重点看价格波动范围、止损红线和把握大的少数日子"
        )
        lines += [
            f"## {item['label']}",
            "",
            f"- **大白话结论**：当前选用的打分方式是「{ARM_LABELS_ZH[best]}」—— {verdict}。",
            "",
            "### 1. 所有交易日混在一起考的成绩",
            "",
            "| 对比方法 | 前18年猜对率 | 前18年大跌预警率 | 近2年真题猜对率 | 近2年大跌预警率 | 近2年概率准不准(越低越好) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            dm = dev[arm]
            hm = ho[arm]
            d_acc = f"{dm['accuracy']:.2%}" if dm.get("accuracy") is not None else "—"
            d_dr = f"{dm['down_recall']:.1%}" if dm.get("down_recall") is not None else "—"
            h_acc = f"{hm['accuracy']:.2%}" if hm.get("accuracy") is not None else "—"
            h_dr = f"{hm['down_recall']:.1%}" if hm.get("down_recall") is not None else "—"
            h_br = f"{hm['brier']:.4f}" if hm.get("brier") is not None else "—"
            mark = " ★主力" if arm == best else ""
            lines.append(f"| {ARM_LABELS_ZH[arm]}{mark} | {d_acc} | {d_dr} | {h_acc} | {h_dr} | {h_br} |")

        iv = ho[best].get("interval")
        if iv:
            lines += [
                "",
                f"- **八成价格范围准不准**：系统画出来的「八成可能落入的价格范围」，近 2 年实际有 **{iv['coverage']:.1%}** 的时间真的落在了范围里（范围平均宽约 {iv['mean_width_return']:.2%}）。",
            ]

        ev = event_stats[h_str]["development"]
        ev_ho = event_stats[h_str]["holdout"]
        lines += [
            "",
            "### 2. 拆开来看：哪些情况下更准、哪些情况别信？",
            "",
            "| 什么情况 / 出现什么波浪信号 | 前18年遇到几次 | 前18年猜对率 | 近2年遇到几次 | 近2年猜对率 | 够不够有说服力 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        bucket_labels = [
            ("confidence_tiers", "high", "模型最有把握的日子（看涨/看跌 ≥ 58%）"),
            ("confidence_tiers", "moderate", "模型有点把握的日子（53%～58%）"),
            ("confidence_tiers", "neutral", "模棱两可的日子（五五开，建议观望）"),
            ("structural_events", "multi_degree_aligned", "短期（日线）和大趋势（周线）方向一致"),
            ("structural_events", "anchored_retracement_zone", "回调刚好跌/涨到黄金分割关键位"),
            ("structural_events", "channel_extreme_or_break", "价格冲出轨道上沿，或跌破轨道下沿"),
            ("structural_events", "ext5_active_stage2plus", "拉过头（第5浪延长）后开始回头防雷"),
            ("structural_events", "ext5_irregular_b_live", "拉过头回落后又「假突破」创新高/新低"),
            ("structural_events", "anchored_time_window_hit", "正好走到经典变盘时间点附近"),
        ]
        for group, key, label in bucket_labels:
            db = ev[group][key]
            hb = ev_ho[group][key]
            d_hit = f"{db['model_hit_rate']:.1%}" if db["model_hit_rate"] is not None else "—"
            h_hit = f"{hb['model_hit_rate']:.1%}" if hb["model_hit_rate"] is not None else "—"
            note = "遇到次数较少（<15轮），仅供参考" if db["low_sample"] else "历史次数充足"
            lines.append(
                f"| {label} | {db['n_days']}天（{db['distinct_episodes']}轮） | {d_hit} | {hb['n_days']}天（{hb['distinct_episodes']}轮） | {h_hit} | {note} |"
            )
        lines.append("")
    return "\n".join(lines)


def _verify_cached_study(directory: Path, expected_request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    seal_path = directory / "seal.json"
    if not seal_path.exists():
        return None
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("request") != expected_request:
        return None
    for name, expected_sha in seal.get("files", {}).items():
        path = directory / name
        if not path.exists() or digest(path) != expected_sha:
            raise ValueError(f"Sealed wave backtest artifact tampered or missing: {name}")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    events = json.loads((directory / "event-stats.json").read_text(encoding="utf-8"))
    return summary, events


def backtest_wave(
    project: Project,
    market: pd.DataFrame,
    *,
    market_sha256: str | None = None,
    as_of: str | None = None,
    force: bool = False,
    training_sessions: int = TRAINING_SESSIONS,
    calibration_sessions: int = CALIBRATION_SESSIONS,
    retrain_cadence: int = RETRAIN_CADENCE,
    holdout_sessions: int = HOLDOUT_SESSIONS,
    horizons: tuple[int, ...] = WAVE_HORIZONS,
) -> dict[str, Any]:
    """Run (or verify-and-reuse cached) strictly causal walk-forward backtest for h ∈ (1, 5, 21)."""
    df = market.reset_index(drop=True)
    if as_of is not None:
        df = df[df["date"] <= as_of].reset_index(drop=True)
    if df.empty:
        raise ValueError("Empty market dataframe for wave backtest")

    max_h = max(horizons)
    last_origin = len(df) - max_h - 1
    holdout_first = last_origin - holdout_sessions + 1
    dev_last = holdout_first - max_h - 1
    # Need 252 warmup + training + h purge + calibration + h maturity before dev_first
    dev_first = 252 + training_sessions + calibration_sessions + 2 * max_h + 2
    if dev_first > dev_last:
        raise ValueError(
            f"Insufficient market length ({len(df)}) for training={training_sessions}, "
            f"calibration={calibration_sessions}, holdout={holdout_sessions}, max_h={max_h}"
        )

    m_hash = market_sha256 or content_digest(
        {
            "rows": len(df),
            "first": str(df["date"].iloc[0]),
            "last": str(df["date"].iloc[-1]),
            "close_sum": round(float(df["index_close"].sum()), 6),
        }
    )
    code_hash = wave_code_digest()
    request = {
        "market_sha256": m_hash,
        "wave_code_sha256": code_hash,
        "data_end": str(df["date"].iloc[-1]),
        "horizons": list(horizons),
        "training_sessions": training_sessions,
        "calibration_sessions": calibration_sessions,
        "retrain_cadence": retrain_cadence,
        "holdout_sessions": holdout_sessions,
        "seed": SEED,
    }
    study_id = content_digest(request)[:16]
    directory = project.artifacts / "wave-studies" / study_id

    if not force:
        cached = _verify_cached_study(directory, request)
        if cached is not None:
            summary, events = cached
            return {
                "study_id": study_id,
                "directory": str(directory),
                "report_path": str(directory / "report.md"),
                "cached": True,
                "summary": summary,
                "event_stats": events,
            }

    std_features = build_wave_features(df, ordinary_control=False)
    ctrl_features = build_wave_features(df, ordinary_control=True)

    horizon_summaries: dict[str, Any] = {}
    event_stats: dict[str, Any] = {}
    scored_tables: dict[int, pd.DataFrame] = {}

    with ThreadPoolExecutor(max_workers=min(3, len(horizons))) as pool:
        futures = {
            pool.submit(
                _run_horizon_backtest,
                df,
                std_features,
                ctrl_features,
                h,
                dev_first,
                dev_last,
                holdout_first,
                last_origin,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                retrain_cadence=retrain_cadence,
            ): h
            for h in horizons
        }
        for future in as_completed(futures):
            h, h_summary, h_events, scored_df = future.result()
            horizon_summaries[str(h)] = h_summary
            event_stats[str(h)] = h_events
            scored_tables[h] = scored_df

    summary = {
        "study_id": study_id,
        "created_at": now(),
        "market_sha256": m_hash,
        "wave_code_sha256": code_hash,
        "rows": int(len(df)),
        "data_start": str(df["date"].iloc[0]),
        "data_end": str(df["date"].iloc[-1]),
        "development_start": str(df["date"].iloc[dev_first]),
        "development_end": str(df["date"].iloc[dev_last]),
        "holdout_start": str(df["date"].iloc[holdout_first]),
        "holdout_end": str(df["date"].iloc[last_origin]),
        "holdout_sessions": int(holdout_sessions),
        "purge_gap_sessions": int(max_h),
        "horizons": {str(h): horizon_summaries[str(h)] for h in horizons},
    }

    directory.mkdir(parents=True, exist_ok=True)
    sealed_files: list[str] = ["summary.json", "event-stats.json", "report.md"]
    write_json(directory / "summary.json", summary)
    write_json(directory / "event-stats.json", {str(h): event_stats[str(h)] for h in horizons})
    for h in horizons:
        fname = f"h{h}-scored.parquet"
        scored_tables[h].to_parquet(directory / fname, index=False)
        sealed_files.append(fname)
    report_text = render_backtest_markdown(summary, event_stats)
    (directory / "report.md").write_text(report_text, encoding="utf-8")

    write_json(
        directory / "seal.json",
        {
            "sealed_at": now(),
            "request": request,
            "files": {name: digest(directory / name) for name in sealed_files},
        },
    )
    return {
        "study_id": study_id,
        "directory": str(directory),
        "report_path": str(directory / "report.md"),
        "cached": False,
        "summary": summary,
        "event_stats": event_stats,
    }
