"""Strictly causal walk-forward historical accuracy & event verification for 1d, 1w (5d), and 1m (21d)."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any
import uuid

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from violet_nas_preview_gen.evaluation import (
    block_interval,
    direction_diagnostics,
    reality_check,
    selective_classification_diagnostics,
)
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import Project, content_digest, digest, frame_digest, now, write_json

from ..barrier_risk import compute_support_breach_labels
from ..calibration import (
    AdaptiveConformalInterval,
    MonotonicShrinkageCalibrator,
    NAT_NS,
    compute_holding_period_low_returns,
    compute_triple_barrier_labels,
    conformal_quantile,
    matured_label_mask,
    parse_avail_ns,
    validate_market_timeline,
)
from ..nq_context import (
    DEALER_FLOW_FILENAMES,
    INTRADAY_SUMMARY_FILENAMES,
    PANEL_FEATURES,
    TV_SYMBOLS,
    _CSV_SERIES_SPECS,
    _TV_SERIES_SPECS,
    _resolve_file,
)
from .features import (
    ALL_WAVE_FEATURES,
    BASIC_WAVE,
    WAVE_MACRO_FEATURES,
    WAVE_PURE_FEATURES,
    build_enriched_wave_features,
    build_wave_features,
    lock_wave_context_snapshot,
    resolve_wave_context_dir,
)
from .nq_arms import (
    NQ_WAVE_ARMS,
    NqIntervalModel,
    NqWaveEnsembleClassifier,
    PeerPanelCache,
    build_peer_panel_cache,
    compute_nq_vol_scale,
    fit_nq_wave_components,
)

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
    "nq_pure_wave",
    "nq_macro_wave",
)

WAVE_CANDIDATE_ARMS: tuple[str, ...] = (
    "wave_faithful_logit",
    "wave_faithful_boost",
    "nq_pure_wave",
    "nq_macro_wave",
)

REALITY_CHECK_ARMS: tuple[str, ...] = (
    "price_basic",
    "wave_faithful_logit",
    "wave_faithful_boost",
    "wave_ordinary_control",
    "nq_pure_wave",
    "nq_macro_wave",
)

ARM_LABELS_ZH: dict[str, str] = {
    "always_up": "闭眼一直猜涨（基准线）",
    "frequency": "按过去涨跌老规律猜",
    "price_basic": "只看涨跌和波动（不数浪）",
    "wave_faithful_logit": "波浪打分（简单版）",
    "wave_faithful_boost": "波浪打分（进阶版）",
    "wave_ordinary_control": "随便凑数对照（防自欺欺人）",
    "nq_pure_wave": "纳指纯量价+波浪校准版",
    "nq_macro_wave": "纳指期权宏观+波浪融合版",
}

HORIZON_LABELS_ZH: dict[int, str] = {
    1: "未来 1 天（下一个交易日）",
    5: "未来 1 周（5 个交易日）",
    21: "未来 1 个月（21 个交易日）",
}


_MODEL_FILES: tuple[str, ...] = (
    "swings.py",
    "rules.py",
    "parser.py",
    "features.py",
    "nq_arms.py",
    "backtest.py",
    "forecast.py",
)
_PARENT_MODEL_FILES: tuple[str, ...] = (
    "calibration.py",
    "nq_context.py",
    "features.py",
    "evaluation.py",
    "regime.py",
    "intraday_proxy.py",
    "barrier_risk.py",
    "providers/converters.py",
    "providers/ports.py",
    "providers/calendar.py",
)


def wave_code_digest() -> str:
    """Fingerprint all wave and NQ context/arm model source files."""
    directory = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    for name in _MODEL_FILES:
        path = directory / name
        hasher.update(name.encode("utf-8"))
        hasher.update(path.read_bytes())
    for name in _PARENT_MODEL_FILES:
        path = directory.parent / name
        if path.exists():
            hasher.update(f"../{name}".encode("utf-8"))
            hasher.update(path.read_bytes())
    return hasher.hexdigest()


def arm_feature_columns(arm: str) -> tuple[str, ...]:
    if arm == "price_basic":
        return BASIC_WAVE
    if arm == "nq_pure_wave":
        return WAVE_PURE_FEATURES
    if arm == "nq_macro_wave":
        return WAVE_MACRO_FEATURES
    return ALL_WAVE_FEATURES


def _context_fingerprint(context_dir: Path | str | None) -> str:
    from ..nq_context import _AUX_CSV_SERIES_SPECS

    seen: set[str] = set()
    filenames: list[str] = []
    for _, fname, *_ in (*_CSV_SERIES_SPECS, *_AUX_CSV_SERIES_SPECS, *_TV_SERIES_SPECS):
        if fname not in seen:
            seen.add(fname)
            filenames.append(fname)
    for fname in (*TV_SYMBOLS.keys(), *INTRADAY_SUMMARY_FILENAMES, *DEALER_FLOW_FILENAMES):
        if fname not in seen:
            seen.add(fname)
            filenames.append(fname)

    entries: list[str] = []
    for fname in filenames:
        path = _resolve_file(fname, context_dir=context_dir)
        if path is not None:
            entries.append(f"{fname}:{hashlib.sha256(path.read_bytes()).hexdigest()}")
    if not entries:
        return "offline"
    return hashlib.sha256("|".join(entries).encode("utf-8")).hexdigest()[:16]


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
    nq_interval: NqIntervalModel | None = None


def _validate_avail_ns(
    avail_ns: np.ndarray,
    last_origin: int,
    market: pd.DataFrame | None = None,
) -> None:
    if last_origin < 0 or last_origin >= len(avail_ns):
        raise ValueError("available_at must be valid and non-decreasing")
    prefix = avail_ns[: last_origin + 1]
    if np.any(prefix == NAT_NS) or (len(prefix) > 1 and np.any(np.diff(prefix) < 0)):
        raise ValueError("available_at must be valid and non-decreasing")
    if market is not None and "date" in market.columns:
        validate_market_timeline(
            market.iloc[: last_origin + 1],
            require_monotonic_avail=True,
            allow_nat_avail=False,
            avail_ns=prefix,
        )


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
    if avail_ns is None:
        avail_ns = parse_avail_ns(market_prefix["available_at"])
    if not 0 <= fit_idx < len(avail_ns) or avail_ns[fit_idx] == NAT_NS:
        raise ValueError("Missing or invalid available_at for fit origin")
    labels = matured_labels(market_prefix, horizon).to_numpy(dtype=float) if labels_prefix is None else labels_prefix
    labels = np.where(matured_label_mask(len(labels), horizon, fit_idx, avail_ns), labels, np.nan)
    avail_prefix = avail_ns[: len(labels)]
    eligible_idx = np.flatnonzero(eligible_prefix & np.isfinite(labels) & (avail_prefix != NAT_NS))
    if len(eligible_idx) < training_sessions + calibration_sessions + horizon:
        raise ValueError(f"Insufficient mature samples for h={horizon}")
    calibration = eligible_idx[-calibration_sessions:]
    cal_start = int(calibration[0])
    cal_min_ts = int(np.min(np.minimum(avail_prefix[calibration], avail_prefix[calibration + horizon])))
    training = eligible_idx[
        (eligible_idx + horizon < cal_start)
        & (avail_prefix[eligible_idx] < cal_min_ts)
        & (avail_prefix[eligible_idx + horizon] < cal_min_ts)
    ]
    training = training[-training_sessions:]
    if len(training) < training_sessions:
        raise ValueError(f"Insufficient training samples after {horizon}-day purge")

    # Hard leakage invariants asserted on every fit
    assert int(training[-1]) + horizon < cal_start, "Training label overlaps calibration origin"
    assert (avail_prefix[training] < cal_min_ts).all() and (
        avail_prefix[training + horizon] < cal_min_ts
    ).all(), "Training label overlaps calibration timestamp"
    assert int(calibration[-1]) + horizon <= fit_idx, "Calibration label not matured at fit_idx"
    all_used = np.r_[training, calibration]
    assert (avail_prefix[all_used + horizon] <= avail_prefix[fit_idx]).all(), "Immature label entered fit"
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
    _gk_vol_20: np.ndarray | None = None,
    _vol_ratio_5_20: np.ndarray | None = None,
    _vxn_daily_vol_l1: np.ndarray | None = None,
    _peer_cache: PeerPanelCache | None = None,
    _market_close: np.ndarray | None = None,
    _market_high: np.ndarray | None = None,
    _market_low: np.ndarray | None = None,
    _market_segments: np.ndarray | None = None,
    context_dir: Path | str | None = None,
) -> FittedArm:
    """Fit one causal arm strictly on matured observations available at market_prefix.iloc[-1]."""
    if horizon not in WAVE_HORIZONS:
        raise ValueError(f"Unsupported wave horizon {horizon}")
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    eligible = _eligible if _eligible is not None else features_prefix["eligible"].fillna(False).to_numpy(dtype=bool)
    avail_ns = parse_avail_ns(market_prefix["available_at"]) if _avail_ns is None else _avail_ns[:len(market_prefix)]
    if _avail_ns is None and len(market_prefix) > 0:
        _validate_avail_ns(avail_ns, len(market_prefix) - 1, market_prefix)
    training, calibration, y = _select_matured_indices(
        market_prefix,
        eligible,
        horizon,
        training_sessions,
        calibration_sessions,
        avail_ns=avail_ns,
        labels_prefix=_labels_prefix,
    )
    train_dir = training[y[training] != 0.0]
    cal_dir = calibration[y[calibration] != 0.0]
    if len(train_dir) < 30 or len(cal_dir) < 20:
        raise ValueError(f"Too few non-flat direction labels for h={horizon}")

    prior_up = float((np.sum(y[cal_dir] > 0.0) + 1) / (len(cal_dir) + 2))
    columns: tuple[str, ...] = arm_feature_columns(arm)
    classifier: Any = None
    calibrator: Any = None
    quantiles: list[Any] = []
    nq_interval: NqIntervalModel | None = None

    with threadpool_limits(limits=1):
        if arm in NQ_WAVE_ARMS:
            feats_eff = features_prefix
            if _x_arm is None and any(c not in feats_eff.columns for c in columns):
                feats_eff = build_enriched_wave_features(
                    market_prefix, context_dir=context_dir, base_wave=features_prefix
                )
            x_nq = _x_arm if _x_arm is not None else feats_eff[list(columns)].to_numpy(dtype=float)
            atr_arr = _atr_frac if _atr_frac is not None else feats_eff["atr_frac"].to_numpy(dtype=float)
            gk_arr = _gk_vol_20 if _gk_vol_20 is not None else feats_eff["gk_vol_20"].to_numpy(dtype=float)
            vr_arr = _vol_ratio_5_20 if _vol_ratio_5_20 is not None else feats_eff["vol_ratio_5_20"].to_numpy(dtype=float)
            iv_arr = (
                _vxn_daily_vol_l1
                if _vxn_daily_vol_l1 is not None
                else (
                    feats_eff["vxn_daily_vol_l1"].to_numpy(dtype=float)
                    if "vxn_daily_vol_l1" in feats_eff.columns
                    else None
                )
            )
            pcache = _peer_cache
            if pcache is None and arm == "nq_macro_wave":
                pcache = build_peer_panel_cache(market_prefix, horizons=(horizon,), context_dir=context_dir)
            if _market_close is not None and _market_high is not None and _market_low is not None:
                m_close, m_high, m_low = _market_close, _market_high, _market_low
            elif {"index_close", "index_high", "index_low"}.issubset(market_prefix.columns):
                m_close = market_prefix["index_close"].to_numpy(dtype=float)
                m_high = market_prefix["index_high"].to_numpy(dtype=float)
                m_low = market_prefix["index_low"].to_numpy(dtype=float)
            elif {"close", "high", "low"}.issubset(market_prefix.columns):
                m_close = market_prefix["close"].to_numpy(dtype=float)
                m_high = market_prefix["high"].to_numpy(dtype=float)
                m_low = market_prefix["low"].to_numpy(dtype=float)
            else:
                m_close = m_high = m_low = None
            m_seg = (
                _market_segments
                if _market_segments is not None
                else (market_prefix["segment"].to_numpy() if "segment" in market_prefix.columns else None)
            )
            classifier, calibrator, prior_up, nq_interval = fit_nq_wave_components(
                arm=arm,
                horizon=horizon,
                columns=columns,
                x_arm=x_nq,
                atr_frac=atr_arr,
                gk_vol_20=gk_arr,
                vol_ratio_5_20=vr_arr,
                vxn_daily_vol_l1=iv_arr,
                y=y,
                eligible=eligible,
                training_roll=training,
                calibration=calibration,
                fit_intervals=fit_intervals,
                seed=SEED,
                peer_cache=pcache,
                avail_ns=avail_ns,
                market_close=m_close,
                market_high=m_high,
                market_low=m_low,
                market_segments=m_seg,
            )
        elif arm in ("price_basic", "wave_faithful_logit", "wave_faithful_boost", "wave_ordinary_control"):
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

        if fit_intervals and arm not in NQ_WAVE_ARMS:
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
        nq_interval=nq_interval,
    )


def predict_wave_arm(
    fitted: FittedArm,
    feature_row: pd.Series,
    anchor_close: float,
    *,
    aci: AdaptiveConformalInterval | None = None,
) -> dict[str, Any]:
    """Produce calibrated directional probability, meta/barrier diagnostics, and optional 80% interval."""
    with threadpool_limits(limits=1):
        nq_x: np.ndarray | None = None
        nq_dis: np.ndarray | None = None
        if fitted.arm == "always_up":
            p_up = 1.0
            raw_p_up = 1.0
        elif fitted.arm == "frequency" or fitted.classifier is None:
            p_up = fitted.prior_up
            raw_p_up = fitted.prior_up
        elif isinstance(fitted.classifier, NqWaveEnsembleClassifier):
            nq_x = np.array([[float(feature_row.get(c, np.nan)) for c in fitted.columns]], dtype=float)
            x_panel = (
                np.array([[float(feature_row.get(c, np.nan)) for c in PANEL_FEATURES]], dtype=float)
                if fitted.classifier.panel_expert is not None
                else None
            )
            raw_probs, nq_dis = fitted.classifier.predict_proba_and_disagreement(nq_x, x_panel=x_panel)
            raw_p_up = float(raw_probs[0, 1])
            if isinstance(fitted.calibrator, MonotonicShrinkageCalibrator):
                p_base = fitted.calibrator.predict_proba(np.array([raw_p_up], dtype=float))
            else:
                p_base = np.array([raw_p_up], dtype=float)
            p_up = float(fitted.classifier.apply_regime_prior(p_base, nq_x)[0])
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

        nq_sc: float | None = None
        need_nq_scale = fitted.nq_interval is not None or (
            isinstance(fitted.classifier, NqWaveEnsembleClassifier)
            and fitted.classifier.barrier_model is not None
        )
        if need_nq_scale:
            use_iv = (
                fitted.nq_interval.use_implied_vol
                if fitted.nq_interval is not None
                else (fitted.arm == "nq_macro_wave")
            )
            atr_v = np.array([float(feature_row.get("atr_frac", np.nan))], dtype=float)
            gk_v = np.array([float(feature_row.get("gk_vol_20", np.nan))], dtype=float)
            vr_v = np.array([float(feature_row.get("vol_ratio_5_20", np.nan))], dtype=float)
            iv_v = np.array([float(feature_row.get("vxn_daily_vol_l1", np.nan))], dtype=float)
            nq_sc = float(
                compute_nq_vol_scale(
                    atr_v, gk_v, vr_v, iv_v, fitted.horizon, use_implied_vol=use_iv
                )[0]
            )

        if isinstance(fitted.classifier, NqWaveEnsembleClassifier) and nq_x is not None:
            p_breach_arr: np.ndarray | None = None
            if fitted.classifier.barrier_model is not None:
                bm = fitted.classifier.barrier_model
                p_breach_arr = bm.predict_proba(nq_x)
                bm_mode = getattr(bm, "target_mode", "triple_barrier")
                result["p_downside_breach"] = float(p_breach_arr[0])
                result["barrier_target_mode"] = bm_mode
                result["barrier_moderate_threshold"] = float(bm.moderate_threshold)
                result["barrier_elevated_threshold"] = float(bm.elevated_threshold)
                raw_cal_prec = getattr(bm, "cal_elevated_precision", None)
                result["barrier_cal_precision"] = (
                    float(raw_cal_prec)
                    if raw_cal_prec is not None and math.isfinite(float(raw_cal_prec))
                    else None
                )
                if bm_mode == "support_breach":
                    stop_ret_raw = float(feature_row.get(f"support_stop_ret_h{fitted.horizon}", np.nan))
                    if np.isfinite(stop_ret_raw) and stop_ret_raw < 0.0:
                        result["barrier_stop_return"] = float(stop_ret_raw)
                        result["barrier_stop_price"] = float(anchor_close) * (1.0 + stop_ret_raw)
                    else:
                        result["barrier_stop_return"] = None
                        result["barrier_stop_price"] = None
                else:
                    sc_eff = max(
                        nq_sc if (nq_sc is not None and np.isfinite(nq_sc)) else 0.01 * np.sqrt(fitted.horizon),
                        0.002,
                    )
                    stop_ret = -float(bm.sl_mult) * sc_eff
                    result["barrier_stop_return"] = float(stop_ret)
                    result["barrier_stop_price"] = float(anchor_close) * (1.0 + stop_ret)
            if fitted.classifier.meta_model is not None and nq_dis is not None:
                mm = fitted.classifier.meta_model
                meta_conf, sel_actions, conf_tiers, rank_tiers = mm.predict_meta_with_tiers(
                    np.array([p_up], dtype=float),
                    nq_dis,
                    nq_x,
                    barrier_probs=p_breach_arr,
                )
                result["meta_confidence"] = float(meta_conf[0])
                result["meta_q50"] = float(mm.q50_conf)
                result["meta_q70"] = float(mm.q70_conf)
                result["meta_rank_tier"] = rank_tiers[0]
                result["confidence_tier"] = conf_tiers[0]
                result["selective_action"] = sel_actions[0]

        if fitted.nq_interval is not None and nq_sc is not None:
            iv_m = fitted.nq_interval
            aci_eff = (
                aci
                if aci is not None
                else AdaptiveConformalInterval.for_horizon(fitted.horizon, alpha=0.20, mode="symmetric")
            )
            pad = conformal_quantile(iv_m.cal_scores_sym, aci_eff.alpha_sym)
            lo_arr, md_arr, hi_arr = iv_m.predict_interval_returns(float(nq_sc), p_up=float(p_up), pad_norm=pad)
            lo_r, md_r, hi_r = float(lo_arr), float(md_arr), float(hi_arr)
            for name, ret in zip(("q10", "q50", "q90"), (lo_r, md_r, hi_r)):
                result[f"{name}_return"] = ret
                result[f"{name}_price"] = float(anchor_close) * (1.0 + ret)
            plow_r = float(
                iv_m.predict_path_low_return(
                    float(nq_sc),
                    q10_terminal_return=lo_r,
                    alpha=aci_eff.alpha_path_low,
                )
            )
            result["path_low_q20_return"] = plow_r
            result["path_low_q20_price"] = float(anchor_close) * (1.0 + plow_r)
        elif fitted.quantiles:
            x_all = np.array([[float(feature_row[c]) for c in ALL_WAVE_FEATURES]], dtype=float)
            atr_val = float(feature_row["atr_frac"])
            scale = max(atr_val if np.isfinite(atr_val) else 0.01, 0.001) * np.sqrt(fitted.horizon)
            preds = sorted(float(reg.predict(x_all)[0]) * scale for reg in fitted.quantiles)
            for name, ret in zip(("q10", "q50", "q90"), preds):
                result[f"{name}_return"] = ret
                result[f"{name}_price"] = float(anchor_close) * (1.0 + ret)
            result["path_low_q20_return"] = None
            result["path_low_q20_price"] = None

        if "q50_return" in result and result["q50_return"] is not None and math.isfinite(float(result["q50_return"])):
            conflict = bool(abs(p_up - 0.5) > 1e-9 and (p_up - 0.5) * float(result["q50_return"]) < -1e-9)
            result["direction_median_conflict"] = conflict
            if conflict:
                result["selective_action"] = "abstain"
    return result


def _predict_batch(
    fitted: FittedArm,
    x_arm_batch: np.ndarray,
    x_all_batch: np.ndarray,
    atr_batch: np.ndarray,
    closes_batch: np.ndarray,
    dates_batch: np.ndarray,
    avail_batch: np.ndarray,
    *,
    batch_indices: np.ndarray | None = None,
    x_panel_batch: np.ndarray | None = None,
    nq_scale_batch: np.ndarray | None = None,
    support_stop_ret_batch: np.ndarray | None = None,
    aci: AdaptiveConformalInterval | None = None,
    full_labels: np.ndarray | None = None,
    full_low_labels: np.ndarray | None = None,
    avail_ns: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    n = len(dates_batch)
    nq_dis: np.ndarray | None = None
    if fitted.arm == "always_up":
        raw_p = np.ones(n, dtype=float)
        p_up = raw_p
    elif fitted.arm == "frequency" or fitted.classifier is None:
        raw_p = np.full(n, fitted.prior_up, dtype=float)
        p_up = raw_p
    elif isinstance(fitted.classifier, NqWaveEnsembleClassifier):
        raw_probs, nq_dis = fitted.classifier.predict_proba_and_disagreement(
            x_arm_batch, x_panel=x_panel_batch
        )
        raw_p = raw_probs[:, 1].astype(float)
        if isinstance(fitted.calibrator, MonotonicShrinkageCalibrator):
            p_base = fitted.calibrator.predict_proba(raw_p).astype(float)
        else:
            p_base = raw_p
        p_up = fitted.classifier.apply_regime_prior(p_base, x_arm_batch).astype(float)
    else:
        raw_p = fitted.classifier.predict_proba(x_arm_batch)[:, 1].astype(float)
        if fitted.calibrator is not None:
            clipped = np.clip(raw_p, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped))
            p_up = fitted.calibrator.predict_proba(logits.reshape(-1, 1))[:, 1].astype(float)
        else:
            p_up = raw_p

    p_breach_batch: np.ndarray | None = None
    stop_ret_batch: np.ndarray | None = None
    barrier_mode_batch: list[str] | None = None
    barrier_mod_thr: float | None = None
    barrier_elev_thr: float | None = None
    barrier_cal_prec: float | None = None
    meta_conf_batch: np.ndarray | None = None
    sel_actions_batch: list[str] | None = None
    conf_tiers_batch: list[str] | None = None
    rank_tiers_batch: list[str] | None = None
    meta_q50_val: float | None = None
    meta_q70_val: float | None = None
    if isinstance(fitted.classifier, NqWaveEnsembleClassifier):
        if fitted.classifier.barrier_model is not None:
            bm = fitted.classifier.barrier_model
            p_breach_batch = bm.predict_proba(x_arm_batch).astype(float)
            barrier_mod_thr = float(bm.moderate_threshold)
            barrier_elev_thr = float(bm.elevated_threshold)
            raw_cal_prec = getattr(bm, "cal_elevated_precision", None)
            barrier_cal_prec = (
                float(raw_cal_prec)
                if raw_cal_prec is not None and math.isfinite(float(raw_cal_prec))
                else None
            )
            if nq_scale_batch is not None:
                sc_arr = np.maximum(
                    np.where(np.isfinite(nq_scale_batch), nq_scale_batch, 0.01 * np.sqrt(fitted.horizon)),
                    0.002,
                )
            else:
                sc_arr = np.maximum(
                    np.where(np.isfinite(atr_batch), atr_batch, 0.01) * np.sqrt(fitted.horizon),
                    0.002,
                )
            fallback_stop_ret = -float(bm.sl_mult) * sc_arr
            bm_mode = getattr(bm, "target_mode", "triple_barrier")
            if bm_mode == "support_breach":
                if support_stop_ret_batch is not None:
                    valid_sup = np.isfinite(support_stop_ret_batch) & (support_stop_ret_batch < 0.0)
                    stop_ret_batch = np.where(valid_sup, support_stop_ret_batch, np.nan)
                else:
                    stop_ret_batch = np.full(n, np.nan, dtype=float)
                barrier_mode_batch = ["support_breach"] * n
            else:
                stop_ret_batch = fallback_stop_ret
                barrier_mode_batch = ["triple_barrier"] * n
        if fitted.classifier.meta_model is not None and nq_dis is not None:
            mm = fitted.classifier.meta_model
            meta_conf_batch, sel_actions_batch, conf_tiers_batch, rank_tiers_batch = mm.predict_meta_with_tiers(
                p_up,
                nq_dis,
                x_arm_batch,
                barrier_probs=p_breach_batch,
            )
            meta_q50_val = float(mm.q50_conf)
            meta_q70_val = float(mm.q70_conf)

    q_mat: np.ndarray | None = None
    path_low_batch: np.ndarray | None = None
    has_non_nq_quantiles = False
    if fitted.nq_interval is not None and nq_scale_batch is not None:
        iv_m = fitted.nq_interval
        q_mat = np.empty((n, 3), dtype=float)
        path_low_batch = np.empty(n, dtype=float)
        aci_eff = (
            aci
            if aci is not None
            else AdaptiveConformalInterval.for_horizon(fitted.horizon, alpha=0.20, mode="symmetric")
        )
        for k in range(n):
            if aci is not None and batch_indices is not None and full_labels is not None:
                aci.update_matured(int(batch_indices[k]), full_labels, fitted.horizon, avail_ns=avail_ns)
            if aci is not None and batch_indices is not None and full_low_labels is not None:
                aci.update_matured_path_low(
                    int(batch_indices[k]), full_low_labels, fitted.horizon, avail_ns=avail_ns
                )
            pad_k = conformal_quantile(iv_m.cal_scores_sym, aci_eff.alpha_sym)
            scale_k = float(nq_scale_batch[k])
            pv_k = float(p_up[k])
            lo_arr, md_arr, hi_arr = iv_m.predict_interval_returns(scale_k, p_up=pv_k, pad_norm=pad_k)
            lo_r, md_r, hi_r = float(lo_arr), float(md_arr), float(hi_arr)
            q_mat[k, 0], q_mat[k, 1], q_mat[k, 2] = lo_r, md_r, hi_r
            plow_k = float(
                iv_m.predict_path_low_return(
                    scale_k,
                    q10_terminal_return=lo_r,
                    alpha=aci_eff.alpha_path_low,
                )
            )
            path_low_batch[k] = plow_k
            if aci is not None and batch_indices is not None:
                aci.record_prediction(int(batch_indices[k]), lo_r, hi_r)
                aci.record_path_low_prediction(int(batch_indices[k]), plow_k)
    elif fitted.quantiles:
        has_non_nq_quantiles = True
        scale = np.maximum(np.where(np.isfinite(atr_batch), atr_batch, 0.01), 0.001) * np.sqrt(fitted.horizon)
        raw_q = np.column_stack([reg.predict(x_all_batch) * scale for reg in fitted.quantiles])
        q_mat = np.sort(raw_q, axis=1)

    out: list[dict[str, Any]] = []
    for k in range(n):
        pv = float(p_up[k])
        c_val = float(closes_batch[k])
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
        if (
            meta_conf_batch is not None
            and sel_actions_batch is not None
            and conf_tiers_batch is not None
            and rank_tiers_batch is not None
            and meta_q50_val is not None
            and meta_q70_val is not None
        ):
            row["meta_confidence"] = float(meta_conf_batch[k])
            row["meta_q50"] = meta_q50_val
            row["meta_q70"] = meta_q70_val
            row["meta_rank_tier"] = rank_tiers_batch[k]
            row["confidence_tier"] = conf_tiers_batch[k]
            row["selective_action"] = sel_actions_batch[k]
        if p_breach_batch is not None and stop_ret_batch is not None:
            sr = float(stop_ret_batch[k])
            row["p_downside_breach"] = float(p_breach_batch[k])
            if barrier_mod_thr is not None:
                row["barrier_moderate_threshold"] = barrier_mod_thr
            if barrier_elev_thr is not None:
                row["barrier_elevated_threshold"] = barrier_elev_thr
            row["barrier_cal_precision"] = barrier_cal_prec
            if np.isfinite(sr):
                row["barrier_stop_return"] = sr
                row["barrier_stop_price"] = c_val * (1.0 + sr)
            else:
                row["barrier_stop_return"] = None
                row["barrier_stop_price"] = None
            if barrier_mode_batch is not None:
                row["barrier_target_mode"] = barrier_mode_batch[k]
        if q_mat is not None:
            for qi, qname in enumerate(("q10", "q50", "q90")):
                rv = float(q_mat[k, qi])
                row[f"{qname}_return"] = rv
                row[f"{qname}_price"] = c_val * (1.0 + rv)
            if path_low_batch is not None:
                plow_r = float(path_low_batch[k])
                row["path_low_q20_return"] = plow_r
                row["path_low_q20_price"] = c_val * (1.0 + plow_r)
            elif has_non_nq_quantiles:
                row["path_low_q20_return"] = None
                row["path_low_q20_price"] = None
        if "q50_return" in row and row["q50_return"] is not None and math.isfinite(float(row["q50_return"])):
            conflict = bool(abs(pv - 0.5) > 1e-9 and (pv - 0.5) * float(row["q50_return"]) < -1e-9)
            row["direction_median_conflict"] = conflict
            if conflict:
                row["selective_action"] = "abstain"
        out.append(row)
    return out


def _earliest_fit_origin(
    eligible: np.ndarray,
    full_labels: np.ndarray,
    horizon: int,
    training_sessions: int,
    calibration_sessions: int,
    upper_bound: int,
    avail_ns: np.ndarray | None = None,
) -> int:
    """Locate earliest causal origin `p <= upper_bound` with sufficient purged training/calibration data."""
    min_needed = 252 + training_sessions + calibration_sessions + 2 * horizon
    for p in range(max(0, min_needed - 10), upper_bound + 1):
        if not eligible[p] or (avail_ns is not None and avail_ns[p] == NAT_NS):
            continue
        mask = matured_label_mask(p + 1, horizon, p, avail_ns)
        y_av = np.where(mask, full_labels[: p + 1], np.nan)
        usable = eligible[: p + 1] & np.isfinite(y_av)
        if avail_ns is not None:
            usable &= avail_ns[: p + 1] != NAT_NS
        elig_idx = np.flatnonzero(usable)
        if len(elig_idx) < training_sessions + calibration_sessions + horizon:
            continue
        cal = elig_idx[-calibration_sessions:]
        cal_start = int(cal[0])
        tr_mask = elig_idx + horizon < cal_start
        if avail_ns is not None:
            cal_min_ts = int(np.min(np.minimum(avail_ns[cal], avail_ns[cal + horizon])))
            tr_mask &= (avail_ns[elig_idx] < cal_min_ts) & (avail_ns[elig_idx + horizon] < cal_min_ts)
        tr = elig_idx[tr_mask][-training_sessions:]
        if len(tr) < training_sessions:
            continue
        if int(np.sum(y_av[tr] != 0.0)) >= 30 and int(np.sum(y_av[cal] != 0.0)) >= 20:
            return p
    return upper_bound


def default_schedule_anchor(
    training_sessions: int = TRAINING_SESSIONS,
    calibration_sessions: int = CALIBRATION_SESSIONS,
    max_horizon: int = 21,
) -> int:
    """Global origin-index anchor for the retrain schedule grid, independent of len(market)."""
    return 252 + int(training_sessions) + int(calibration_sessions) + 2 * int(max_horizon) + 2


def _serialize_aci_state(
    aci: AdaptiveConformalInterval,
    fit_date: str,
    index_close: float,
) -> dict[str, Any]:
    return {
        "date": str(fit_date),
        "index_close": float(index_close),
        "alpha": float(aci.alpha),
        "gamma": float(aci.gamma),
        "mode": str(aci.mode),
        "alpha_min": float(aci.alpha_min),
        "alpha_max": float(aci.alpha_max),
        "damping": float(aci.damping),
        "alpha_lo": float(aci.alpha_lo),
        "alpha_hi": float(aci.alpha_hi),
        "alpha_sym": float(aci.alpha_sym),
        "path_low_alpha_target": float(aci.path_low_alpha_target),
        "alpha_path_low": float(aci.alpha_path_low),
        "n_updates": int(aci.n_updates),
        "n_path_low_updates": int(aci.n_path_low_updates),
        "last_cutoff_ns": int(aci._last_cutoff_ns),
        "pending": [[int(o), float(lo), float(hi)] for o, lo, hi in aci._pending],
        "pending_path_low": [[int(o), float(pl)] for o, pl in aci._pending_path_low],
    }


def _restore_aci_state(horizon: int, data: dict[str, Any]) -> AdaptiveConformalInterval:
    base = AdaptiveConformalInterval.for_horizon(horizon, alpha=0.20, mode="symmetric")
    aci = AdaptiveConformalInterval(
        alpha=float(data.get("alpha", base.alpha)),
        gamma=float(data.get("gamma", base.gamma)),
        mode=str(data.get("mode", base.mode)),
        alpha_min=float(data.get("alpha_min", base.alpha_min)),
        alpha_max=float(data.get("alpha_max", base.alpha_max)),
        damping=float(data.get("damping", base.damping)),
    )
    aci.alpha_lo = float(data["alpha_lo"])
    aci.alpha_hi = float(data["alpha_hi"])
    aci.alpha_sym = float(data["alpha_sym"])
    aci.path_low_alpha_target = float(data.get("path_low_alpha_target", base.path_low_alpha_target))
    aci.alpha_path_low = float(data.get("alpha_path_low", aci.path_low_alpha_target))
    aci.n_updates = int(data["n_updates"])
    aci.n_path_low_updates = int(data.get("n_path_low_updates", 0))
    aci._last_cutoff_ns = int(data["last_cutoff_ns"])
    aci._pending = deque((int(o), float(lo), float(hi)) for o, lo, hi in data.get("pending", ()))
    aci._pending_path_low = deque((int(o), float(pl)) for o, pl in data.get("pending_path_low", ()))
    return aci


def _clone_aci_state(aci: AdaptiveConformalInterval) -> AdaptiveConformalInterval:
    cloned = AdaptiveConformalInterval(
        alpha=aci.alpha,
        gamma=aci.gamma,
        mode=aci.mode,
        alpha_min=aci.alpha_min,
        alpha_max=aci.alpha_max,
        damping=aci.damping,
    )
    cloned.alpha_lo = float(aci.alpha_lo)
    cloned.alpha_hi = float(aci.alpha_hi)
    cloned.alpha_sym = float(aci.alpha_sym)
    cloned.path_low_alpha_target = float(aci.path_low_alpha_target)
    cloned.alpha_path_low = float(aci.alpha_path_low)
    cloned.n_updates = int(aci.n_updates)
    cloned.n_path_low_updates = int(aci.n_path_low_updates)
    cloned._last_cutoff_ns = int(aci._last_cutoff_ns)
    cloned._pending = deque(aci._pending)
    cloned._pending_path_low = deque(aci._pending_path_low)
    return cloned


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
    peer_cache: PeerPanelCache | None = None,
    context_dir: Path | str | None = None,
    aci_warmup_sessions: int = 0,
    return_aci: bool = False,
    schedule_anchor: int | None = None,
    walk_from: int | None = None,
    initial_aci: AdaptiveConformalInterval | None = None,
    epoch_aci_out: dict[int, dict[str, Any]] | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, AdaptiveConformalInterval | None]:
    _validate_avail_ns(avail_ns, len(market) - 1, market)
    dates = market["date"].to_numpy()
    avail = market["available_at"].to_numpy()
    closes = market["close"].to_numpy(dtype=float)
    eligible = features["eligible"].fillna(False).to_numpy(dtype=bool) & (avail_ns != NAT_NS)
    columns = arm_feature_columns(arm)
    x_arm = features[list(columns)].to_numpy(dtype=float)
    x_all = features[list(ALL_WAVE_FEATURES)].to_numpy(dtype=float)
    atr_frac = features["atr_frac"].to_numpy(dtype=float)

    is_nq_arm = arm in NQ_WAVE_ARMS
    gk_arr = features["gk_vol_20"].to_numpy(dtype=float) if is_nq_arm else None
    vr_arr = features["vol_ratio_5_20"].to_numpy(dtype=float) if is_nq_arm else None
    iv_arr = (
        features["vxn_daily_vol_l1"].to_numpy(dtype=float)
        if (is_nq_arm and "vxn_daily_vol_l1" in features.columns)
        else None
    )
    nq_scale_full = (
        compute_nq_vol_scale(
            atr_frac,
            gk_arr,
            vr_arr,
            iv_arr,
            horizon,
            use_implied_vol=(arm == "nq_macro_wave"),
        )
        if (is_nq_arm and gk_arr is not None and vr_arr is not None)
        else None
    )
    if is_nq_arm and {"index_close", "index_high", "index_low"}.issubset(market.columns):
        mkt_close_full: np.ndarray | None = market["index_close"].to_numpy(dtype=float)
        mkt_high_full: np.ndarray | None = market["index_high"].to_numpy(dtype=float)
        mkt_low_full: np.ndarray | None = market["index_low"].to_numpy(dtype=float)
    elif is_nq_arm and {"close", "high", "low"}.issubset(market.columns):
        mkt_close_full = market["close"].to_numpy(dtype=float)
        mkt_high_full = market["high"].to_numpy(dtype=float)
        mkt_low_full = market["low"].to_numpy(dtype=float)
    else:
        mkt_close_full = mkt_high_full = mkt_low_full = None
    mkt_seg_full = market["segment"].to_numpy() if (is_nq_arm and "segment" in market.columns) else None
    full_low_labels = (
        compute_holding_period_low_returns(
            mkt_close_full,
            mkt_low_full,
            horizon,
            segments=mkt_seg_full,
        )
        if (is_nq_arm and fit_intervals and mkt_close_full is not None and mkt_low_full is not None)
        else None
    )
    sup_col = f"support_stop_ret_h{horizon}"
    support_stop_ret_full = (
        features[sup_col].to_numpy(dtype=float) if (is_nq_arm and sup_col in features.columns) else None
    )

    x_panel_full = (
        peer_cache.nq_panel
        if (peer_cache is not None and arm == "nq_macro_wave")
        else (
            features[list(PANEL_FEATURES)].to_numpy(dtype=float)
            if (arm == "nq_macro_wave" and all(c in features.columns for c in PANEL_FEATURES))
            else None
        )
    )

    aci_state: AdaptiveConformalInterval | None = (
        _clone_aci_state(initial_aci)
        if (initial_aci is not None and is_nq_arm and fit_intervals)
        else (
            AdaptiveConformalInterval.for_horizon(horizon, alpha=0.20, mode="symmetric")
            if (is_nq_arm and fit_intervals)
            else None
        )
    )

    rows: list[dict[str, Any]] = []
    if schedule_anchor is not None:
        anchor_int = int(schedule_anchor)
        earliest = _earliest_fit_origin(
            eligible,
            full_labels,
            horizon,
            training_sessions,
            calibration_sessions,
            last_origin,
            avail_ns=avail_ns,
        )
        raw_start = (
            int(walk_from)
            if walk_from is not None
            else (anchor_int if earliest <= anchor_int <= first_origin else earliest)
        )
        epoch_start = anchor_int + ((raw_start - anchor_int) // retrain_cadence) * retrain_cadence
        pos = max(earliest, epoch_start)
        with threadpool_limits(limits=1):
            while pos <= last_origin:
                next_epoch = anchor_int + (((pos - anchor_int) // retrain_cadence) + 1) * retrain_cadence
                epoch_limit = min(last_origin + 1, next_epoch)
                fit_pos = pos
                while fit_pos < epoch_limit and not eligible[fit_pos]:
                    fit_pos += 1
                if fit_pos >= epoch_limit:
                    pos = next_epoch
                    continue
                if epoch_aci_out is not None and aci_state is not None:
                    epoch_aci_out[int(fit_pos)] = _serialize_aci_state(
                        aci_state,
                        str(dates[fit_pos]),
                        float(mkt_close_full[fit_pos]) if mkt_close_full is not None else float(closes[fit_pos]),
                    )
                fitted = fit_wave_arm(
                    market.iloc[: fit_pos + 1],
                    features.iloc[: fit_pos + 1],
                    horizon,
                    arm,
                    training_sessions=training_sessions,
                    calibration_sessions=calibration_sessions,
                    fit_intervals=fit_intervals,
                    _avail_ns=avail_ns[: fit_pos + 1],
                    _labels_prefix=full_labels[: fit_pos + 1],
                    _x_arm=x_arm[: fit_pos + 1],
                    _x_all=x_all[: fit_pos + 1],
                    _atr_frac=atr_frac[: fit_pos + 1],
                    _dates=dates[: fit_pos + 1],
                    _eligible=eligible[: fit_pos + 1],
                    _gk_vol_20=gk_arr[: fit_pos + 1] if gk_arr is not None else None,
                    _vol_ratio_5_20=vr_arr[: fit_pos + 1] if vr_arr is not None else None,
                    _vxn_daily_vol_l1=iv_arr[: fit_pos + 1] if iv_arr is not None else None,
                    _peer_cache=peer_cache,
                    _market_close=mkt_close_full[: fit_pos + 1] if mkt_close_full is not None else None,
                    _market_high=mkt_high_full[: fit_pos + 1] if mkt_high_full is not None else None,
                    _market_low=mkt_low_full[: fit_pos + 1] if mkt_low_full is not None else None,
                    _market_segments=mkt_seg_full[: fit_pos + 1] if mkt_seg_full is not None else None,
                    context_dir=context_dir,
                )
                batch_idx = np.arange(fit_pos, epoch_limit)
                batch_idx = batch_idx[eligible[batch_idx]]
                if len(batch_idx):
                    batch_rows = _predict_batch(
                        fitted,
                        x_arm[batch_idx],
                        x_all[batch_idx],
                        atr_frac[batch_idx],
                        closes[batch_idx],
                        dates[batch_idx],
                        avail[batch_idx],
                        batch_indices=batch_idx,
                        x_panel_batch=x_panel_full[batch_idx] if x_panel_full is not None else None,
                        nq_scale_batch=nq_scale_full[batch_idx] if nq_scale_full is not None else None,
                        support_stop_ret_batch=(
                            support_stop_ret_full[batch_idx] if support_stop_ret_full is not None else None
                        ),
                        aci=aci_state,
                        full_labels=full_labels,
                        full_low_labels=full_low_labels,
                        avail_ns=avail_ns,
                    )
                    rows.extend(r for idx, r in zip(batch_idx, batch_rows) if int(idx) >= first_origin)
                pos = epoch_limit
    else:
        walk_start = first_origin
        if aci_state is not None and aci_warmup_sessions > 0 and first_origin > 0:
            earliest = _earliest_fit_origin(
                eligible, full_labels, horizon, training_sessions, calibration_sessions, first_origin, avail_ns=avail_ns
            )
            walk_start = max(earliest, first_origin - aci_warmup_sessions)

        pos = walk_start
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
                    _gk_vol_20=gk_arr[: pos + 1] if gk_arr is not None else None,
                    _vol_ratio_5_20=vr_arr[: pos + 1] if vr_arr is not None else None,
                    _vxn_daily_vol_l1=iv_arr[: pos + 1] if iv_arr is not None else None,
                    _peer_cache=peer_cache,
                    _market_close=mkt_close_full[: pos + 1] if mkt_close_full is not None else None,
                    _market_high=mkt_high_full[: pos + 1] if mkt_high_full is not None else None,
                    _market_low=mkt_low_full[: pos + 1] if mkt_low_full is not None else None,
                    _market_segments=mkt_seg_full[: pos + 1] if mkt_seg_full is not None else None,
                    context_dir=context_dir,
                )
                if pos < first_origin:
                    stop = min(first_origin, pos + retrain_cadence)
                else:
                    stop = min(last_origin + 1, pos + retrain_cadence)
                batch_idx = np.arange(pos, stop)
                batch_idx = batch_idx[eligible[batch_idx]]
                if len(batch_idx):
                    batch_rows = _predict_batch(
                        fitted,
                        x_arm[batch_idx],
                        x_all[batch_idx],
                        atr_frac[batch_idx],
                        closes[batch_idx],
                        dates[batch_idx],
                        avail[batch_idx],
                        batch_indices=batch_idx,
                        x_panel_batch=x_panel_full[batch_idx] if x_panel_full is not None else None,
                        nq_scale_batch=nq_scale_full[batch_idx] if nq_scale_full is not None else None,
                        support_stop_ret_batch=(
                            support_stop_ret_full[batch_idx] if support_stop_ret_full is not None else None
                        ),
                        aci=aci_state,
                        full_labels=full_labels,
                        full_low_labels=full_low_labels,
                        avail_ns=avail_ns,
                    )
                    if pos >= first_origin:
                        rows.extend(batch_rows)
                pos = stop
    df_out = pd.DataFrame(rows)
    if return_aci:
        return df_out, aci_state
    return df_out


def predict_scheduled_wave_horizon(
    market: pd.DataFrame,
    features: pd.DataFrame,
    horizon: int,
    arm: str,
    *,
    training_sessions: int = TRAINING_SESSIONS,
    calibration_sessions: int = CALIBRATION_SESSIONS,
    retrain_cadence: int = RETRAIN_CADENCE,
    fit_intervals: bool = True,
    peer_cache: PeerPanelCache | None = None,
    context_dir: Path | str | None = None,
    aci_checkpoints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce live/as-of prediction on the exact global backtest retrain schedule and ACI trajectory."""
    if horizon not in WAVE_HORIZONS:
        raise ValueError(f"Unsupported wave horizon {horizon}")
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    df = market.reset_index(drop=True)
    feats = features.reset_index(drop=True)
    if df.empty or len(feats) != len(df):
        raise ValueError("market and features must be non-empty with identical length")

    target_idx = len(df) - 1
    avail_ns = parse_avail_ns(df["available_at"])
    _validate_avail_ns(avail_ns, target_idx, df)
    eligible = feats["eligible"].fillna(False).to_numpy(dtype=bool) & (avail_ns != NAT_NS)
    if not eligible[target_idx]:
        raise ValueError(f"Target origin {target_idx} ({df['date'].iloc[target_idx]}) is not eligible")

    if arm in NQ_WAVE_ARMS:
        req_cols = arm_feature_columns(arm)
        if any(c not in feats.columns for c in req_cols):
            feats = build_enriched_wave_features(df, context_dir=context_dir, base_wave=feats)

    eff_peer_cache = peer_cache
    if eff_peer_cache is None and arm == "nq_macro_wave":
        eff_peer_cache = build_peer_panel_cache(df, horizons=(horizon,), context_dir=context_dir)

    anchor = default_schedule_anchor(
        training_sessions, calibration_sessions, max_horizon=max(WAVE_HORIZONS)
    )
    full_labels = matured_labels(df, horizon).to_numpy(dtype=float)

    if arm not in NQ_WAVE_ARMS or not fit_intervals:
        df_out = _walk_forward_arm(
            df,
            feats,
            horizon,
            arm,
            target_idx,
            target_idx,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            retrain_cadence=retrain_cadence,
            fit_intervals=fit_intervals,
            avail_ns=avail_ns,
            full_labels=full_labels,
            peer_cache=eff_peer_cache,
            context_dir=context_dir,
            schedule_anchor=anchor,
            walk_from=target_idx,
        )
    else:
        target_epoch = (
            anchor + ((target_idx - anchor) // retrain_cadence) * retrain_cadence
            if target_idx >= anchor
            else target_idx
        )
        ckpt_meta = (aci_checkpoints or {}).get("_meta") if isinstance(aci_checkpoints, dict) else None
        meta_matches = True
        if isinstance(ckpt_meta, dict):
            meta_matches = (
                int(ckpt_meta.get("schedule_anchor", -1)) == int(anchor)
                and int(ckpt_meta.get("retrain_cadence", -1)) == int(retrain_cadence)
                and int(ckpt_meta.get("training_sessions", -1)) == int(training_sessions)
                and int(ckpt_meta.get("calibration_sessions", -1)) == int(calibration_sessions)
            )
        arm_ckpts = (
            (((aci_checkpoints or {}).get(str(horizon)) or {}).get(arm) or {})
            if meta_matches
            else {}
        )
        expected_aci = AdaptiveConformalInterval.for_horizon(horizon, alpha=0.20, mode="symmetric")
        close_col = (
            "index_close"
            if {"index_close", "index_high", "index_low"}.issubset(df.columns)
            else "close"
        )
        best_ckpt_pos: int | None = None
        best_ckpt_epoch: int | None = None
        best_ckpt_data: dict[str, Any] | None = None
        for raw_k, ckpt in arm_ckpts.items():
            if not isinstance(ckpt, dict):
                continue
            try:
                ckpt_pos = int(raw_k)
                ckpt_close = float(ckpt["index_close"])
                ckpt_date = str(ckpt["date"])
                ckpt_cutoff_ns = int(ckpt["last_cutoff_ns"])
            except (TypeError, ValueError, KeyError):
                continue
            if ckpt_pos > target_epoch or not (0 <= ckpt_pos < len(df)):
                continue
            # Validate schedule-grid alignment: ckpt_pos must equal the first eligible bar of its snapped epoch
            ckpt_epoch = (
                anchor + ((ckpt_pos - anchor) // retrain_cadence) * retrain_cadence
                if ckpt_pos >= anchor
                else ckpt_pos
            )
            ckpt_epoch_limit = min(target_idx + 1, ckpt_epoch + retrain_cadence)
            first_elig = ckpt_epoch
            while first_elig < ckpt_epoch_limit and not eligible[first_elig]:
                first_elig += 1
            if first_elig != ckpt_pos:
                continue
            if ckpt_cutoff_ns > int(avail_ns[ckpt_pos]):
                continue
            if "gamma" in ckpt and (
                abs(float(ckpt.get("alpha", expected_aci.alpha)) - expected_aci.alpha) > 1e-12
                or abs(float(ckpt.get("gamma", expected_aci.gamma)) - expected_aci.gamma) > 1e-12
                or str(ckpt.get("mode", expected_aci.mode)) != expected_aci.mode
            ):
                continue
            if ckpt_date != str(df["date"].iloc[ckpt_pos]):
                continue
            mkt_close_at_ckpt = float(df[close_col].iloc[ckpt_pos])
            if not (math.isfinite(ckpt_close) and math.isfinite(mkt_close_at_ckpt)):
                continue
            if abs(ckpt_close - mkt_close_at_ckpt) > 1e-9:
                continue
            if best_ckpt_pos is None or ckpt_pos > best_ckpt_pos:
                best_ckpt_pos = ckpt_pos
                best_ckpt_epoch = ckpt_epoch
                best_ckpt_data = ckpt

        if best_ckpt_pos is not None and best_ckpt_epoch is not None and best_ckpt_data is not None:
            init_aci = _restore_aci_state(horizon, best_ckpt_data)
            df_out = _walk_forward_arm(
                df,
                feats,
                horizon,
                arm,
                target_idx,
                target_idx,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                retrain_cadence=retrain_cadence,
                fit_intervals=True,
                avail_ns=avail_ns,
                full_labels=full_labels,
                peer_cache=eff_peer_cache,
                context_dir=context_dir,
                schedule_anchor=anchor,
                walk_from=best_ckpt_epoch,
                initial_aci=init_aci,
            )
        else:
            df_out = _walk_forward_arm(
                df,
                feats,
                horizon,
                arm,
                target_idx,
                target_idx,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                retrain_cadence=retrain_cadence,
                fit_intervals=True,
                avail_ns=avail_ns,
                full_labels=full_labels,
                peer_cache=eff_peer_cache,
                context_dir=context_dir,
                schedule_anchor=anchor,
            )

    if isinstance(df_out, tuple):
        df_out = df_out[0]
    if df_out.empty:
        raise ValueError(f"Failed to produce scheduled prediction for origin {target_idx}")
    return df_out.iloc[-1].to_dict()


def warm_nq_aci_for_live_origin(
    market: pd.DataFrame,
    features: pd.DataFrame,
    horizon: int,
    arm: str,
    *,
    training_sessions: int = TRAINING_SESSIONS,
    calibration_sessions: int = CALIBRATION_SESSIONS,
    retrain_cadence: int = RETRAIN_CADENCE,
    peer_cache: PeerPanelCache | None = None,
    context_dir: Path | str | None = None,
) -> AdaptiveConformalInterval | None:
    """Replay strictly matured pre-live origins up to `len(market) - 2` to warm up ACI state."""
    if arm not in NQ_WAVE_ARMS or len(market) < 2:
        return None
    last_idx = len(market) - 1
    eligible = features["eligible"].fillna(False).to_numpy(dtype=bool)
    avail_ns = parse_avail_ns(market["available_at"])
    _validate_avail_ns(avail_ns, last_idx, market)
    matured_only = matured_labels(market, horizon).to_numpy(dtype=float)
    earliest = _earliest_fit_origin(
        eligible, matured_only, horizon, training_sessions, calibration_sessions, last_idx, avail_ns=avail_ns
    )
    warm_window = min(max(calibration_sessions, 30), 126)
    warm_start = max(earliest, last_idx - warm_window)
    if warm_start >= last_idx:
        return AdaptiveConformalInterval.for_horizon(horizon, alpha=0.20, mode="symmetric")
    _, aci_state = _walk_forward_arm(
        market,
        features,
        horizon,
        arm,
        warm_start,
        last_idx - 1,
        training_sessions=training_sessions,
        calibration_sessions=calibration_sessions,
        retrain_cadence=retrain_cadence,
        fit_intervals=True,
        avail_ns=avail_ns,
        full_labels=matured_only,
        peer_cache=peer_cache,
        context_dir=context_dir,
        return_aci=True,
    )
    if aci_state is not None:
        aci_state.update_matured(last_idx, matured_only, horizon, avail_ns=avail_ns)
        if {"index_close", "index_low"}.issubset(market.columns):
            c_arr = market["index_close"].to_numpy(dtype=float)
            l_arr = market["index_low"].to_numpy(dtype=float)
        elif {"close", "low"}.issubset(market.columns):
            c_arr = market["close"].to_numpy(dtype=float)
            l_arr = market["low"].to_numpy(dtype=float)
        else:
            c_arr = l_arr = None
        if c_arr is not None and l_arr is not None:
            seg_arr = market["segment"].to_numpy() if "segment" in market.columns else None
            matured_low_only = compute_holding_period_low_returns(c_arr, l_arr, horizon, segments=seg_arr)
            aci_state.update_matured_path_low(last_idx, matured_low_only, horizon, avail_ns=avail_ns)
    return aci_state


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
        "selective": selective_classification_diagnostics(
            actual,
            prob,
            directional["meta_confidence"].to_numpy(dtype=float)
            if "meta_confidence" in directional.columns
            else None,
            block=block,
        ),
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

    if (
        "path_low_q20_return" in mature.columns
        and mature["path_low_q20_return"].notna().any()
        and (
            {"index_close", "index_low"}.issubset(market.columns)
            or {"close", "low"}.issubset(market.columns)
        )
    ):
        mkt_reset_low = market.reset_index(drop=True)
        if {"index_close", "index_low"}.issubset(mkt_reset_low.columns):
            c_col_l, l_col_l = "index_close", "index_low"
        else:
            c_col_l, l_col_l = "close", "low"
        seg_arr_l = mkt_reset_low["segment"].to_numpy() if "segment" in mkt_reset_low.columns else None
        avail_ns_mkt_l = (
            parse_avail_ns(mkt_reset_low["available_at"])
            if "available_at" in mkt_reset_low.columns
            else None
        )
        real_low_arr = compute_holding_period_low_returns(
            mkt_reset_low[c_col_l].to_numpy(dtype=float),
            mkt_reset_low[l_col_l].to_numpy(dtype=float),
            horizon,
            segments=seg_arr_l,
            avail_ns=avail_ns_mkt_l,
            fit_idx=len(mkt_reset_low) - 1,
        )
        low_truth = pd.DataFrame(
            {"date": mkt_reset_low["date"], "realized_min_low_return": real_low_arr}
        )
        pl_merged = mature.loc[
            mature["path_low_q20_return"].notna(), ["date", "path_low_q20_return"]
        ].merge(low_truth, on="date", validate="one_to_one")
        pl_valid = pl_merged[pl_merged["realized_min_low_return"].notna()]
        if not pl_valid.empty:
            real_low = pl_valid["realized_min_low_return"].to_numpy(dtype=float)
            pred_low = pl_valid["path_low_q20_return"].to_numpy(dtype=float)
            summary.setdefault("interval", {})
            summary["interval"]["path_low_nominal_coverage"] = 0.90
            summary["interval"]["path_low_coverage"] = float(np.mean(real_low >= pred_low))

    if (
        "p_downside_breach" in predictions.columns
        and predictions["p_downside_breach"].notna().any()
        and (
            {"index_close", "index_high", "index_low"}.issubset(market.columns)
            or {"close", "high", "low"}.issubset(market.columns)
        )
    ):
        mkt_reset = market.reset_index(drop=True)
        if {"index_close", "index_high", "index_low"}.issubset(mkt_reset.columns):
            c_col, h_col, l_col = "index_close", "index_high", "index_low"
        else:
            c_col, h_col, l_col = "close", "high", "low"
        seg_arr = mkt_reset["segment"].to_numpy() if "segment" in mkt_reset.columns else None
        avail_ns_mkt = parse_avail_ns(mkt_reset["available_at"]) if "available_at" in mkt_reset.columns else None
        if "barrier_target_mode" in predictions.columns:
            row_modes = predictions["barrier_target_mode"].fillna("triple_barrier").astype(str)
        else:
            row_modes = pd.Series("triple_barrier", index=predictions.index)
        has_support = bool((row_modes == "support_breach").any())
        has_triple = bool((row_modes != "support_breach").any())
        if "barrier_elevated_threshold" in predictions.columns:
            pred_thr_series = pd.to_numeric(predictions["barrier_elevated_threshold"], errors="coerce")
        else:
            pred_thr_series = pd.Series(0.30, index=predictions.index, dtype=float)
        preds_br = predictions.assign(_barrier_elevated_threshold=pred_thr_series)

        truth_parts: list[pd.DataFrame] = []
        if has_support:
            sb = compute_support_breach_labels(
                mkt_reset[c_col].to_numpy(dtype=float),
                mkt_reset[l_col].to_numpy(dtype=float),
                horizon,
                sl_mult=1.10,
                segments=seg_arr,
                avail_ns=avail_ns_mkt,
                fit_idx=len(mkt_reset) - 1,
            )
            sb_df = pd.DataFrame({"date": mkt_reset["date"], "downside_breach": sb["support_breach"]})
            sup_preds = preds_br.loc[
                row_modes == "support_breach",
                ["date", "p_downside_breach", "_barrier_elevated_threshold"],
            ]
            truth_parts.append(sup_preds.merge(sb_df, on="date", validate="one_to_one"))
        if has_triple:
            tb_preds = preds_br.loc[row_modes != "support_breach"]
            if "barrier_stop_return" in tb_preds.columns and tb_preds["barrier_stop_return"].notna().any():
                stop_map = pd.Series(
                    -tb_preds["barrier_stop_return"].to_numpy(dtype=float) / 1.10,
                    index=tb_preds["date"].to_numpy(),
                )
                vol_scale_mkt = mkt_reset["date"].map(stop_map).to_numpy(dtype=float)
            else:
                close_s = mkt_reset[c_col].astype(float)
                high_s = mkt_reset[h_col].astype(float)
                low_s = mkt_reset[l_col].astype(float)
                prev_s = close_s.shift(1)
                tr_s = pd.concat(
                    [high_s - low_s, (high_s - prev_s).abs(), (low_s - prev_s).abs()], axis=1
                ).max(axis=1)
                vol_scale_mkt = (tr_s.rolling(14, min_periods=14).mean() / close_s).to_numpy(dtype=float) * np.sqrt(
                    float(horizon)
                )
            tb = compute_triple_barrier_labels(
                mkt_reset[c_col].to_numpy(dtype=float),
                mkt_reset[h_col].to_numpy(dtype=float),
                mkt_reset[l_col].to_numpy(dtype=float),
                vol_scale_mkt,
                horizon,
                pt_mult=1.35,
                sl_mult=1.10,
                segments=seg_arr,
                avail_ns=avail_ns_mkt,
                fit_idx=len(mkt_reset) - 1,
            )
            tb_df = pd.DataFrame({"date": mkt_reset["date"], "downside_breach": tb["downside_breach"]})
            truth_parts.append(
                tb_preds[["date", "p_downside_breach", "_barrier_elevated_threshold"]].merge(
                    tb_df, on="date", validate="one_to_one"
                )
            )

        if has_support and has_triple:
            barrier_mode_label = "mixed"
        elif has_support:
            barrier_mode_label = "support_breach"
        else:
            barrier_mode_label = "triple_barrier"

        br_merged = (
            pd.concat(truth_parts, ignore_index=True)
            if truth_parts
            else pd.DataFrame(
                columns=["date", "p_downside_breach", "_barrier_elevated_threshold", "downside_breach"]
            )
        )
        br_valid = br_merged[
            br_merged["p_downside_breach"].notna() & br_merged["downside_breach"].notna()
        ]
        if not br_valid.empty:
            y_b = br_valid["downside_breach"].to_numpy(dtype=float)
            p_b = br_valid["p_downside_breach"].to_numpy(dtype=float)
            ev_rate = float(np.mean(y_b))
            brier_b = float(np.mean((p_b - y_b) ** 2))
            base_brier = float(np.mean((ev_rate - y_b) ** 2))
            auc_b = float(roc_auc_score(y_b > 0.5, p_b)) if np.unique(y_b > 0.5).size == 2 else None
            breach_mask = y_b > 0.5
            thr_raw = br_valid["_barrier_elevated_threshold"].to_numpy(dtype=float)
            thr_arr = np.where(np.isfinite(thr_raw), thr_raw, 0.30)
            flagged = p_b >= thr_arr
            high_risk_recall = float(np.mean(flagged[breach_mask])) if np.any(breach_mask) else None
            high_risk_precision = float(np.mean(breach_mask[flagged])) if np.any(flagged) else None
            summary["downside_barrier"] = {
                "n": int(len(br_valid)),
                "target_mode": barrier_mode_label,
                "event_rate": ev_rate,
                "brier": brier_b,
                "baseline_brier": base_brier,
                "roc_auc": auc_b,
                "high_risk_recall": high_risk_recall,
                "high_risk_precision": high_risk_precision,
                "mean_elevated_threshold": float(np.mean(thr_arr)),
                "alerts_fired": int(np.sum(flagged)),
                "true_breaches": int(np.sum(breach_mask)),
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
    peer_cache: PeerPanelCache | None = None,
    context_dir: Path | str | None = None,
) -> tuple[int, dict[str, Any], dict[str, Any], pd.DataFrame, dict[str, dict[str, Any]]]:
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

    avail_ns = parse_avail_ns(market["available_at"])
    full_labels = matured_labels(market, horizon).to_numpy(dtype=float)

    dev_end_date = str(market["date"].iloc[dev_last])
    ho_start_date = str(market["date"].iloc[holdout_first])

    dev_metrics: dict[str, Any] = {}
    dev_frames: dict[str, pd.DataFrame] = {}
    nq_ho_preds: dict[str, pd.DataFrame] = {}
    aci_ckpts_by_arm: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        feats = ctrl_features if arm == "wave_ordinary_control" else std_features
        if arm in NQ_WAVE_ARMS:
            arm_ckpts: dict[int, dict[str, Any]] = {}
            all_preds = _walk_forward_arm(
                market,
                feats,
                horizon,
                arm,
                dev_first,
                holdout_last,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                retrain_cadence=retrain_cadence,
                fit_intervals=True,
                avail_ns=avail_ns,
                full_labels=full_labels,
                peer_cache=peer_cache,
                context_dir=context_dir,
                schedule_anchor=dev_first,
                epoch_aci_out=arm_ckpts,
            )
            aci_ckpts_by_arm[arm] = {str(k): v for k, v in arm_ckpts.items()}
            if all_preds.empty:
                dev_preds = all_preds.copy()
                nq_ho_preds[arm] = all_preds.copy()
            else:
                dev_preds = all_preds[all_preds["date"] <= dev_end_date].reset_index(drop=True)
                nq_ho_preds[arm] = all_preds[all_preds["date"] >= ho_start_date].reset_index(drop=True)
        else:
            dev_preds = _walk_forward_arm(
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
                peer_cache=peer_cache,
                context_dir=context_dir,
                schedule_anchor=dev_first,
                walk_from=dev_first,
            )
        metrics, scored = _score_arm(dev_preds, market, horizon)
        dev_metrics[arm] = metrics
        dev_frames[arm] = scored

    # Select best wave arm strictly on development period (never peeking at holdout).
    # Within a tiny statistical Brier equivalence tolerance (0.00015), prefer balanced
    # two-class discrimination (balanced_accuracy >= 0.50, higher balanced_accuracy /
    # accuracy / down_recall) so near-tied noise does not discard stronger downside detection.
    candidate_arms = (
        tuple(a for a in WAVE_CANDIDATE_ARMS if a != "nq_macro_wave")
        if _context_fingerprint(context_dir) == "offline"
        else WAVE_CANDIDATE_ARMS
    )
    brier_tol = 0.00015
    min_dev_brier = min(dev_metrics[a].get("brier", float("inf")) for a in candidate_arms)
    near_best = [
        a for a in candidate_arms if dev_metrics[a].get("brier", float("inf")) <= min_dev_brier + brier_tol
    ] or list(candidate_arms)
    best_wave_arm = max(
        near_best,
        key=lambda a: (
            1 if (dev_metrics[a].get("balanced_accuracy") or 0.0) >= 0.50 else 0,
            float(dev_metrics[a].get("balanced_accuracy") or 0.0),
            float(dev_metrics[a].get("accuracy") or 0.0),
            float(dev_metrics[a].get("down_recall") or 0.0),
            -float(dev_metrics[a].get("brier", float("inf"))),
        ),
    )
    best_dm = dev_metrics[best_wave_arm]
    freq_dm = dev_metrics["frequency"]
    ctrl_dm = dev_metrics["wave_ordinary_control"]
    dev_qualified = bool(
        (best_dm.get("balanced_accuracy") or 0.0) > 0.50
        and (best_dm.get("balanced_accuracy") or 0.0) >= (freq_dm.get("balanced_accuracy") or 0.0)
        and (best_dm.get("accuracy") or 0.0) > (freq_dm.get("accuracy") or 0.0)
        and (best_dm.get("accuracy") or 0.0) > (ctrl_dm.get("accuracy") or 0.0)
        and best_dm.get("brier", float("inf")) < ctrl_dm.get("brier", float("inf"))
        and best_dm.get("brier", float("inf")) <= freq_dm.get("brier", float("inf")) + 0.00020
    )

    # Multiple-comparison reality check vs frequency baseline on dev
    base_dev = dev_frames["frequency"]
    base_dev = base_dev[base_dev["realized_return"].notna() & (base_dev["realized_return"] != 0.0)].set_index("date")
    base_loss = (base_dev["p_up"] - (base_dev["realized_return"] > 0.0)) ** 2
    diffs = []
    for arm in REALITY_CHECK_ARMS:
        f_arm = dev_frames[arm].set_index("date").reindex(base_dev.index)
        diffs.append(base_loss - (f_arm["p_up"] - (f_arm["realized_return"] > 0.0)) ** 2)
    aligned_diffs = pd.concat(diffs, axis=1).dropna()
    rc = (
        reality_check(aligned_diffs.to_numpy(), block=max(20, 2 * horizon), seed=SEED)
        if len(aligned_diffs) >= 4
        else {"bootstrap_p": None}
    )

    # Evaluate ALL arms cleanly on the purged holdout period
    holdout_metrics: dict[str, Any] = {}
    holdout_frames: dict[str, pd.DataFrame] = {}
    interval_arms = {best_wave_arm, "wave_faithful_boost"}
    for arm in ARMS:
        if arm in NQ_WAVE_ARMS:
            preds = nq_ho_preds[arm]
        else:
            feats = ctrl_features if arm == "wave_ordinary_control" else std_features
            do_iv = arm in interval_arms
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
                fit_intervals=do_iv,
                avail_ns=avail_ns,
                full_labels=full_labels,
                peer_cache=peer_cache,
                context_dir=context_dir,
                schedule_anchor=dev_first,
                walk_from=holdout_first,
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
    return horizon, h_summary, event_stats, combined_scored, aci_ckpts_by_arm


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
    for h_str in tuple(summary["horizons"].keys()):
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
            pl_note = (
                f"（盘中防插针单侧 90% 目标实际守住率 **{iv['path_low_coverage']:.1%}**）"
                if iv.get("path_low_coverage") is not None
                else ""
            )
            lines += [
                "",
                f"- **八成价格范围准不准**：系统画出来的「八成可能落入的价格范围」，近 2 年实际有 **{iv['coverage']:.1%}** 的时间真的落在了范围里（范围平均宽约 {iv['mean_width_return']:.2%}）{pl_note}。",
            ]
        sel = ho[best].get("selective")
        if sel and sel.get("n", 0) > 0:
            b50 = (sel.get("buckets") or {}).get("50%")
            if b50:
                aurc_txt = f"{sel['aurc']:.4f}" if sel.get("aurc") is not None else "—"
                lines.append(
                    f"- **高把握出手 vs 观望（精选前 50% 交易日）**：50% 覆盖率猜对率 **{b50['accuracy']:.2%}**，"
                    f"相对同期「闭眼一直猜涨」（{b50['always_up_accuracy']:.2%}）净胜率 **{b50['gain_vs_always_up']:+.2%}**，"
                    f"风险-覆盖面积 AURC = `{aurc_txt}`（越低越好）。"
                )
        db_stat = ho[best].get("downside_barrier")
        if db_stat and db_stat.get("n", 0) > 0:
            auc_txt = f"{db_stat['roc_auc']:.3f}" if db_stat.get("roc_auc") is not None else "—"
            rec_txt = f"{db_stat['high_risk_recall']:.1%}" if db_stat.get("high_risk_recall") is not None else "—"
            prec_txt = (
                f"，高危精确率 {db_stat['high_risk_precision']:.1%}"
                if db_stat.get("high_risk_precision") is not None
                else ""
            )
            mode_zh = (
                "结构支撑+非对称左尾"
                if db_stat.get("target_mode") == "support_breach"
                else "三重障碍"
            )
            lines.append(
                f"- **路径防暴跌破位预警（{mode_zh}）**：近 2 年路径跌破支撑破位轨频率 {db_stat['event_rate']:.1%}，"
                f"预警 Brier = **{db_stat['brier']:.4f}**（基准 {db_stat['baseline_brier']:.4f}），"
                f"区分度 ROC-AUC = `{auc_txt}`，高危预警召回率 {rec_txt}{prec_txt}。"
            )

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


def _verify_cached_study(
    directory: Path, expected_request: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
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
    ckpt_path = directory / "aci-checkpoints.json"
    aci_checkpoints = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    return summary, events, aci_checkpoints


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
    context_dir: Path | str | None = None,
    promote_latest: bool | None = None,
) -> dict[str, Any]:
    """Run (or verify-and-reuse cached) strictly causal walk-forward backtest for h ∈ (1, 5, 21)."""
    raw_df = market.reset_index(drop=True)
    if raw_df.empty:
        raise ValueError("Empty market dataframe for wave backtest")
    full_market_end = str(raw_df["date"].iloc[-1])
    df = raw_df[raw_df["date"] <= as_of].reset_index(drop=True) if as_of is not None else raw_df
    if df.empty:
        raise ValueError("Empty market dataframe for wave backtest")
    do_promote = (
        (as_of is None or str(as_of) >= full_market_end)
        if promote_latest is None
        else bool(promote_latest)
    )

    max_h = max(horizons)
    anchor_max_h = max(max_h, max(WAVE_HORIZONS))
    last_origin = len(df) - max_h - 1
    holdout_first = last_origin - holdout_sessions + 1
    dev_last = holdout_first - max_h - 1
    # Anchor global schedule grid on max(WAVE_HORIZONS)=21 regardless of subset horizons
    dev_first = default_schedule_anchor(training_sessions, calibration_sessions, max_horizon=anchor_max_h)
    if dev_first > dev_last:
        raise ValueError(
            f"Insufficient market length ({len(df)}) for training={training_sessions}, "
            f"calibration={calibration_sessions}, holdout={holdout_sessions}, max_h={max_h}"
        )
    _validate_avail_ns(parse_avail_ns(df["available_at"]), len(df) - 1, df)

    m_hash = market_sha256 or frame_digest(df)
    resolved_ctx = lock_wave_context_snapshot(project, context_dir)
    code_hash = wave_code_digest()
    request = {
        "market_sha256": m_hash,
        "wave_code_sha256": code_hash,
        "context_fingerprint": _context_fingerprint(resolved_ctx),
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
            summary, events, aci_checkpoints = cached
            if do_promote:
                _promote_wave_symlink(project.artifacts / "wave-studies", study_id)
            return {
                "study_id": study_id,
                "directory": str(directory),
                "report_path": str(directory / "report.md"),
                "cached": True,
                "summary": summary,
                "event_stats": events,
                "aci_checkpoints": aci_checkpoints,
            }

    base_std_features = build_wave_features(df, ordinary_control=False)
    std_features = build_enriched_wave_features(df, context_dir=resolved_ctx, base_wave=base_std_features)
    ctrl_features = build_wave_features(df, ordinary_control=True)
    peer_cache = build_peer_panel_cache(df, horizons=horizons, context_dir=resolved_ctx)

    horizon_summaries: dict[str, Any] = {}
    event_stats: dict[str, Any] = {}
    scored_tables: dict[int, pd.DataFrame] = {}
    aci_checkpoints_raw: dict[str, Any] = {}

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
                peer_cache=peer_cache,
                context_dir=resolved_ctx,
            ): h
            for h in horizons
        }
        for future in as_completed(futures):
            h, h_summary, h_events, scored_df, h_aci_ckpts = future.result()
            horizon_summaries[str(h)] = h_summary
            event_stats[str(h)] = h_events
            scored_tables[h] = scored_df
            aci_checkpoints_raw[str(h)] = h_aci_ckpts

    aci_checkpoints = {
        "_meta": {
            "schedule_anchor": int(dev_first),
            "retrain_cadence": int(retrain_cadence),
            "training_sessions": int(training_sessions),
            "calibration_sessions": int(calibration_sessions),
        },
        **{str(h): aci_checkpoints_raw[str(h)] for h in horizons},
    }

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
    sealed_files: list[str] = ["summary.json", "event-stats.json", "aci-checkpoints.json", "report.md"]
    write_json(directory / "summary.json", summary)
    write_json(directory / "event-stats.json", {str(h): event_stats[str(h)] for h in horizons})
    write_json(directory / "aci-checkpoints.json", aci_checkpoints)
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
    if do_promote:
        _promote_wave_symlink(project.artifacts / "wave-studies", study_id)
    prune_wave_studies(project, keep=20, protect_ids={study_id})
    return {
        "study_id": study_id,
        "directory": str(directory),
        "report_path": str(directory / "report.md"),
        "cached": False,
        "summary": summary,
        "event_stats": event_stats,
        "aci_checkpoints": aci_checkpoints,
    }


def _promote_wave_symlink(parent_dir: Path, target_name: str, link_name: str = "latest") -> None:
    """Atomically point ``parent_dir / link_name`` at relative directory ``target_name``."""
    try:
        parent_dir.mkdir(parents=True, exist_ok=True)
        link_path = parent_dir / link_name
        tmp_link = parent_dir / f".{link_name}.{uuid.uuid4().hex}.tmp"
        os.symlink(target_name, tmp_link)
        os.replace(tmp_link, link_path)
    except OSError:
        pass


def prune_wave_studies(
    project: Project,
    *,
    keep: int | None = 20,
    protect_ids: set[str] | None = None,
) -> list[str]:
    """Prune old ``artifacts/wave-studies`` folders while protecting ``latest`` and forecast references."""
    if keep is None or int(keep) <= 0:
        return []
    studies_root = project.artifacts / "wave-studies"
    if not studies_root.is_dir():
        return []

    protected: set[str] = set(protect_ids or ())
    latest_link = studies_root / "latest"
    if latest_link.is_symlink():
        try:
            protected.add(latest_link.resolve().name)
        except OSError:
            pass

    wf_root = project.artifacts / "wave-forecasts"
    if wf_root.is_dir():
        import re as _re

        study_attr_re = _re.compile(r'data-backtest-study-id="([^"]+)"')
        for entry in wf_root.iterdir():
            if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
                continue
            fjson = entry / "forecast.json"
            if fjson.is_file():
                try:
                    fdata = json.loads(fjson.read_text(encoding="utf-8"))
                    bs = fdata.get("backtest_summary")
                    if isinstance(bs, dict) and bs.get("study_id"):
                        protected.add(str(bs["study_id"]))
                    brp = fdata.get("backtest_report_path")
                    if brp:
                        protected.add(Path(str(brp)).parent.name)
                except Exception:
                    pass
            fhtml = entry / "chart.html"
            if fhtml.is_file():
                try:
                    htext = fhtml.read_text(encoding="utf-8", errors="ignore")
                    for m in study_attr_re.finditer(htext):
                        sid = m.group(1).strip()
                        if sid:
                            protected.add(sid)
                except Exception:
                    pass

    candidates: list[tuple[float, Path]] = []
    for entry in studies_root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            mtime = (entry / "seal.json").stat().st_mtime if (entry / "seal.json").is_file() else entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        candidates.append((mtime, entry))

    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    kept_names = {entry.name for _m, entry in candidates[: int(keep)]} | protected
    pruned: list[str] = []
    for _m, entry in candidates:
        if entry.name not in kept_names:
            shutil.rmtree(entry, ignore_errors=True)
            pruned.append(entry.name)
    return sorted(pruned)
