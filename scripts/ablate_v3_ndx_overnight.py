#!/usr/bin/env python3
"""Strictly causal 18-year Dev-only ablation for V3-07 spot NDX overnight/RTH decomposition.

V3 Iron Rule #1:
  This script evaluates ONLY the 18-year Development split (``dev_first..dev_last``,
  excluding the final ``HOLDOUT_SESSIONS=504`` Holdout sessions plus a ``21``-session
  purge gap). Holdout data is NEVER scored, computed, or printed.

Compares on ``h=1`` and ``h=5``:
  1. ``baseline_futures``       : ``spot_ndx_df=None`` (CME Globex NQ1! 1h maintenance break proxy)
  2. ``cand_ndx_strict_avail``  : ``spot_ndx_df=tv_ndx`` with default ``spot_session_verified_regular=False``
                                  (raw ``spot.available_at <= market.available_at`` gate)
  3. ``cand_ndx_regular_cash``  : ``spot_ndx_df=tv_ndx`` with ``spot_session_verified_regular=True``
                                  (true US cash-equity 09:30-16:00 ET regular-session alignment)

Read-only with respect to ``--data-dir``: never writes to the market/context data directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from violet_nas_preview_gen.calibration import (
    MonotonicShrinkageCalibrator,
    NAT_NS,
    compute_afml_sample_weights,
    dmspe_combine_probabilities,
    matured_label_mask,
    parse_avail_ns,
    prior_adjusted_probabilities,
    regularized_horizon_prior,
)
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.intraday_proxy import (
    INTRADAY_PROXY_BASE_FEATURES,
    INTRADAY_PROXY_FEATURES,
    build_intraday_proxy_features,
)
from violet_nas_preview_gen.nq_context import build_peer_panel_frames
from violet_nas_preview_gen.project import digest
from violet_nas_preview_gen.wave.backtest import (
    CALIBRATION_SESSIONS,
    HOLDOUT_SESSIONS,
    RETRAIN_CADENCE,
    SEED,
    TRAINING_SESSIONS,
    _score_arm,
    _select_matured_indices,
    arm_feature_columns,
)
from violet_nas_preview_gen.wave.features import (
    ALL_WAVE_FEATURES,
    CORE_CTX_WAVE_COLS,
    CORE_PURE_WAVE_COLS,
    build_enriched_wave_features,
    build_wave_features,
)
from violet_nas_preview_gen.wave.nq_arms import (
    NqWaveEnsembleClassifier,
    PeerPanelCache,
    _AFML_HALF_LIFE,
    _H1_MICRO_COLS,
    _H1_OVERNIGHT_RTH_COLS,
    _LAMBDA_BASE,
    _ORTHO_RIDGE_LAM,
    _fit_arm_experts,
    _fit_ortho_rsz_expert,
    build_peer_panel_cache,
    fit_nq_wave_components,
)

DEFAULT_DATA_DIR = Path(
    "/Users/chenhebin/Documents/violet/life/money/副业[codex]/纳指100/violet-nas-preview-gen/data"
)

_H5_OVERNIGHT_RTH_COLS: tuple[str, ...] = _H1_OVERNIGHT_RTH_COLS + ("ov_rth_tug_20",)


@dataclass(frozen=True)
class AblationJob:
    horizon: int
    variant: str
    mode: str  # "prod_macro", "h5_with_m3", "standalone_m3"
    label: str


def _resolve_active_market_readonly(data_dir: Path) -> Path:
    """Resolve the active continuous.parquet strictly read-only (no SQLite WAL writes)."""
    db_path = data_dir / "registry.sqlite3"
    project_root = data_dir.parent
    if db_path.is_file():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT path FROM snapshots WHERE symbol = ? ORDER BY created_at DESC LIMIT 1",
                ("CME_MINI:NQ1!",),
            ).fetchone()
        finally:
            conn.close()
        if row is not None:
            source = Path(row[0])
            if not source.is_absolute():
                source = project_root / source
            manifest_path = source.parent / "continuous-manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                path = project_root / manifest["path"] if "path" in manifest else source.parent / "continuous.parquet"
                if digest(path) != manifest["sha256"]:
                    raise ValueError(f"Continuous market data checksum mismatch: {path}")
                return path
    candidates = sorted((data_dir / "derived").glob("*/continuous.parquet"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No continuous.parquet found under {data_dir}")
    return candidates[-1]


def _audit_ndx_timestamps(market: pd.DataFrame, spot_ndx_df: pd.DataFrame) -> None:
    """Print read-only diagnostic audit of tv_ndx.parquet timestamps & overnight/RTH variance share."""
    m = market[["date", "available_at", "session_end", "index_open", "index_close", "segment"]].merge(
        spot_ndx_df[["date", "available_at", "session_end", "open", "high", "low", "close"]],
        on="date",
        how="left",
        suffixes=("_nq", "_ndx"),
    )
    matched = m["close"].notna()
    n_matched = int(matched.sum())
    n_missing = int((~matched).sum())

    m_ok = m.loc[matched].copy()
    nq_ts = pd.to_datetime(m_ok["available_at_nq"], utc=True)
    ndx_ts = pd.to_datetime(m_ok["available_at_ndx"], utc=True)
    diff_min = (ndx_ts - nq_ts).dt.total_seconds() / 60.0
    n_strict_pass = int((ndx_ts <= nq_ts).sum())

    # Compare variance decomposition on consecutive matched sessions
    consec = matched & matched.shift(1, fill_value=False) & (m["segment"] == m["segment"].shift(1))
    nq_ov = np.log(m["index_open"] / m["index_close"].shift(1))
    nq_rth = np.log(m["index_close"] / m["index_open"])
    ndx_ov = np.log(m["open"] / m["close"].shift(1))
    ndx_rth = np.log(m["close"] / m["open"])

    nq_ov_share = float((nq_ov[consec] ** 2).sum() / ((nq_ov[consec] ** 2).sum() + (nq_rth[consec] ** 2).sum()))
    ndx_ov_share = float((ndx_ov[consec] ** 2).sum() / ((ndx_ov[consec] ** 2).sum() + (ndx_rth[consec] ** 2).sum()))

    print("=== V3-07 tv_ndx.parquet Timestamp & Decomposition Audit ===", flush=True)
    print(
        f"  NQ rows: {len(market)} ({market['date'].iloc[0]}..{market['date'].iloc[-1]}) | "
        f"NDX rows: {len(spot_ndx_df)} ({spot_ndx_df['date'].iloc[0]}..{spot_ndx_df['date'].iloc[-1]})",
        flush=True,
    )
    print(
        f"  Matched dates: {n_matched}/{len(market)} (missing cash holidays/half-days: {n_missing})",
        flush=True,
    )
    print(
        f"  Raw available_at check (ndx <= nq): {n_strict_pass}/{n_matched} | "
        f"median(ndx - nq) = {diff_min.median():+.1f} min "
        f"(min={diff_min.min():+.1f}, max={diff_min.max():+.1f})",
        flush=True,
    )
    print(
        f"  Sample tail timestamps -> NQ avail={m_ok['available_at_nq'].iloc[-1]} | "
        f"NDX session_end={m_ok['session_end_ndx'].iloc[-1]} | "
        f"NDX avail={m_ok['available_at_ndx'].iloc[-1]}",
        flush=True,
    )
    print(
        f"  NQ1! (1h Globex break) : ov_std={nq_ov[consec].std():.5f}, rth_std={nq_rth[consec].std():.5f}, "
        f"ov_var_share={nq_ov_share*100:.2f}%",
        flush=True,
    )
    print(
        f"  NDX  (true US cash RTH): ov_std={ndx_ov[consec].std():.5f}, rth_std={ndx_rth[consec].std():.5f}, "
        f"ov_var_share={ndx_ov_share*100:.2f}% | "
        f"corr(ov)={nq_ov[consec].corr(ndx_ov[consec]):.3f}, corr(rth)={nq_rth[consec].corr(ndx_rth[consec]):.3f}",
        flush=True,
    )


def _fit_h5_with_m3_origin(
    *,
    columns: tuple[str, ...],
    x_arm: np.ndarray,
    atr_frac: np.ndarray,
    y: np.ndarray,
    eligible: np.ndarray,
    training_roll: np.ndarray,
    calibration: np.ndarray,
    peer_cache: PeerPanelCache | None,
    avail_ns: np.ndarray,
    standalone_only: bool = False,
) -> tuple[NqWaveEnsembleClassifier, MonotonicShrinkageCalibrator]:
    horizon = 5
    fit_idx = len(y) - 1
    y = np.where(matured_label_mask(len(y), horizon, fit_idx, avail_ns), y, np.nan)
    avail_prefix = avail_ns[: len(y)]
    usable = eligible & np.isfinite(y) & (avail_prefix != NAT_NS)
    elig_matured = np.flatnonzero(usable)
    calibration = calibration[usable[calibration]]
    cal_start = int(calibration[0])
    cal_min_ts = int(np.min(np.minimum(avail_prefix[calibration], avail_prefix[calibration + horizon])))

    training_roll = training_roll[
        usable[training_roll]
        & (training_roll + horizon < cal_start)
        & (avail_prefix[training_roll] < cal_min_ts)
        & (avail_prefix[training_roll + horizon] < cal_min_ts)
    ]
    train_exp = elig_matured[
        (elig_matured + horizon < cal_start)
        & (avail_prefix[elig_matured] < cal_min_ts)
        & (avail_prefix[elig_matured + horizon] < cal_min_ts)
    ]
    tr_exp_dir = train_exp[y[train_exp] != 0.0]
    tr_roll_dir = training_roll[y[training_roll] != 0.0]
    cal_nonflat_mask = y[calibration] != 0.0
    cal_dir = calibration[cal_nonflat_mask]

    def up_rate(indices: np.ndarray) -> float:
        return float((np.sum(y[indices] > 0.0) + 1.0) / (len(indices) + 2.0))

    clf_prior_up = regularized_horizon_prior(up_rate(tr_exp_dir), up_rate(tr_roll_dir[-252:]), horizon)
    cal_prior_up = regularized_horizon_prior(up_rate(np.r_[tr_exp_dir, cal_dir]), up_rate(cal_dir), horizon)

    col_idx = {name: i for i, name in enumerate(columns)}
    pure_idx = tuple(col_idx[c] for c in CORE_PURE_WAVE_COLS if c in col_idx)
    wave_idx = tuple(col_idx[c] for c in ALL_WAVE_FEATURES if c in col_idx)
    ctx_idx = tuple(col_idx[c] for c in CORE_CTX_WAVE_COLS if c in col_idx)
    micro_idx = tuple(col_idx[c] for c in _H1_MICRO_COLS if c in col_idx)
    ov_idx = tuple(col_idx[c] for c in _H5_OVERNIGHT_RTH_COLS if c in col_idx)
    stress_col = col_idx["p_stress"]

    hl = _AFML_HALF_LIFE.get(horizon, 1260.0)
    lam_r = _LAMBDA_BASE.get(horizon, 180.0)
    y_ca = (y[cal_dir] > 0.0).astype(float)

    def _fit_bundle(
        tr_e: np.ndarray,
        tr_r: np.ndarray,
        ev_i: np.ndarray,
        p_min_ts: int,
        min_obs: int,
    ) -> tuple[list[str], list[Any], Any | None, list[np.ndarray], list[float]]:
        y_e = (y[tr_e] > 0.0).astype(float)
        sw_e = compute_afml_sample_weights(y[tr_e], atr_frac[tr_e], horizon, half_life=hl, positions=tr_e)
        wb_e = float(np.average(y_e, weights=sw_e))
        exp_ov, z_ov = _fit_ortho_rsz_expert(
            x_arm,
            pure_idx,
            ov_idx,
            tr_e,
            y_e,
            sw_e,
            ev_i,
            lam_r * 1.8,
            ortho_lam=_ORTHO_RIDGE_LAM,
            min_finite_rows=min_obs,
        )
        if standalone_only:
            if exp_ov is not None and z_ov is not None:
                return ["overnight_rth"], [exp_ov], None, [z_ov], [wb_e]
            return [], [], None, [np.zeros(len(ev_i), dtype=float)], [wb_e]

        names, experts, panel_exp, z_parts, b_rates = _fit_arm_experts(
            arm="nq_macro_wave",
            horizon=horizon,
            columns=columns,
            x_arm=x_arm,
            atr_frac=atr_frac,
            y=y,
            tr_exp_dir=tr_e,
            tr_roll_dir=tr_r,
            eval_idx=ev_i,
            fit_idx=fit_idx,
            seed=SEED,
            peer_cache=peer_cache,
            avail_prefix=avail_prefix,
            purge_min_ts=p_min_ts,
            pure_idx=pure_idx,
            wave_idx=wave_idx,
            ctx_idx=ctx_idx,
            micro_idx=micro_idx,
            overnight_idx=(),
            phase3_idx=(),
            stress_col=stress_col,
            hl=hl,
            lam_r=lam_r,
            min_peer_obs=min_obs,
        )
        has_panel = panel_exp is not None and len(names) > 0 and names[-1] == "panel"
        if has_panel:
            p_name, p_z, p_br = names.pop(), z_parts.pop(), b_rates.pop()
        if exp_ov is not None and z_ov is not None:
            names.append("overnight_rth")
            experts.append(exp_ov)
            z_parts.append(z_ov)
            b_rates.append(wb_e)
        if has_panel:
            names.append(p_name)
            z_parts.append(p_z)
            b_rates.append(p_br)
        return names, experts, panel_exp, z_parts, b_rates

    exp_names, experts, panel_expert, z_cal_parts, _ = _fit_bundle(tr_exp_dir, tr_roll_dir, calibration, cal_min_ts, 60)

    expert_weights: tuple[float, ...] = tuple(1.0 / float(max(len(exp_names), 1)) for _ in exp_names)
    if len(exp_names) > 1 and len(tr_exp_dir) >= 80:
        n_val = min(max(35, len(tr_exp_dir) // 5), 160)
        if n_val < len(tr_exp_dir):
            val_in = tr_exp_dir[-n_val:]
            val_start = int(val_in[0])
            val_min_ts = int(np.min(np.minimum(avail_prefix[val_in], avail_prefix[val_in + horizon])))
            tr_in = tr_exp_dir[
                (tr_exp_dir + horizon < val_start)
                & (avail_prefix[tr_exp_dir] < val_min_ts)
                & (avail_prefix[tr_exp_dir + horizon] < val_min_ts)
            ]
            if len(tr_in) >= 35 and np.unique(y[tr_in] > 0.0).size == 2:
                tr_roll_in = tr_roll_dir[
                    (tr_roll_dir + horizon < val_start)
                    & (avail_prefix[tr_roll_dir] < val_min_ts)
                    & (avail_prefix[tr_roll_dir + horizon] < val_min_ts)
                ]
                if len(tr_roll_in) < 20:
                    tr_roll_in = tr_in[-min(len(tr_in), max(len(tr_roll_dir), 35)) :]
                in_names, _, _, z_val_parts, in_base_rates = _fit_bundle(
                    tr_in, tr_roll_in, val_in, val_min_ts, max(20, min(60, len(tr_in) // 2))
                )
                unweighted_in_prior = up_rate(tr_in)
                expert_val_probs: dict[str, np.ndarray] = {}
                for name, z_val, b_rate in zip(in_names, z_val_parts, in_base_rates):
                    b_clip = float(np.clip(b_rate, 1e-4, 1.0 - 1e-4))
                    raw_val = expit(np.clip(float(logit(b_clip)) + 0.12 * z_val, -12.0, 12.0))
                    expert_val_probs[name] = prior_adjusted_probabilities(
                        raw_val,
                        weighted_base_rate=b_clip,
                        unweighted_prior=unweighted_in_prior,
                    )
                y_val_in = (y[val_in] > 0.0).astype(float)
                eff_n_val = float(len(val_in)) / float(horizon)
                _, w_dict = dmspe_combine_probabilities(
                    expert_val_probs,
                    expert_val_probs,
                    y_val_in,
                    effective_n=eff_n_val,
                    prior_prob=unweighted_in_prior,
                    temperature=0.85,
                    equal_weight_shrinkage=0.20,
                )
                default_w = 1.0 / float(len(exp_names))
                raw_w = np.array([float(w_dict.get(name, default_w)) for name in exp_names], dtype=float)
                raw_w_sum = float(np.sum(raw_w))
                if raw_w_sum > 1e-12:
                    expert_weights = tuple(float(v) for v in (raw_w / raw_w_sum))

    clf = NqWaveEnsembleClassifier(
        experts=experts,
        panel_expert=panel_expert,
        prior_up=clf_prior_up,
        expert_weights=expert_weights,
    )
    w_arr = np.asarray(expert_weights, dtype=float) if len(expert_weights) == len(z_cal_parts) else np.ones(len(z_cal_parts))
    z_cal_comb = w_arr @ np.vstack(z_cal_parts)
    pl = float(logit(np.clip(clf_prior_up, 1e-4, 1.0 - 1e-4)))
    cal_raw_probs = expit(np.clip(pl + 0.12 * z_cal_comb[cal_nonflat_mask], -12.0, 12.0))
    eff_n = float(len(cal_dir)) / float(horizon)
    calibrator = MonotonicShrinkageCalibrator(
        l2_slope=3.5,
        l2_intercept=30.0,
        max_slope=0.45,
        standardize_logits=True,
        intercept_max_delta=0.35,
    ).fit(cal_raw_probs, y_ca, prior_prob=cal_prior_up, effective_n=eff_n)
    return clf, calibrator


def _fit_standalone_m3_h1_origin(
    *,
    columns: tuple[str, ...],
    x_arm: np.ndarray,
    atr_frac: np.ndarray,
    y: np.ndarray,
    eligible: np.ndarray,
    training_roll: np.ndarray,
    calibration: np.ndarray,
    avail_ns: np.ndarray,
) -> tuple[NqWaveEnsembleClassifier, MonotonicShrinkageCalibrator]:
    horizon = 1
    fit_idx = len(y) - 1
    y = np.where(matured_label_mask(len(y), horizon, fit_idx, avail_ns), y, np.nan)
    avail_prefix = avail_ns[: len(y)]
    usable = eligible & np.isfinite(y) & (avail_prefix != NAT_NS)
    elig_matured = np.flatnonzero(usable)
    calibration = calibration[usable[calibration]]
    cal_start = int(calibration[0])
    cal_min_ts = int(np.min(np.minimum(avail_prefix[calibration], avail_prefix[calibration + horizon])))

    training_roll = training_roll[
        usable[training_roll]
        & (training_roll + horizon < cal_start)
        & (avail_prefix[training_roll] < cal_min_ts)
        & (avail_prefix[training_roll + horizon] < cal_min_ts)
    ]
    train_exp = elig_matured[
        (elig_matured + horizon < cal_start)
        & (avail_prefix[elig_matured] < cal_min_ts)
        & (avail_prefix[elig_matured + horizon] < cal_min_ts)
    ]
    tr_exp_dir = train_exp[y[train_exp] != 0.0]
    tr_roll_dir = training_roll[y[training_roll] != 0.0]
    cal_nonflat_mask = y[calibration] != 0.0
    cal_dir = calibration[cal_nonflat_mask]

    def up_rate(indices: np.ndarray) -> float:
        return float((np.sum(y[indices] > 0.0) + 1.0) / (len(indices) + 2.0))

    clf_prior_up = regularized_horizon_prior(up_rate(tr_exp_dir), up_rate(tr_roll_dir[-252:]), horizon)
    cal_prior_up = regularized_horizon_prior(up_rate(np.r_[tr_exp_dir, cal_dir]), up_rate(cal_dir), horizon)

    col_idx = {name: i for i, name in enumerate(columns)}
    pure_idx = tuple(col_idx[c] for c in CORE_PURE_WAVE_COLS if c in col_idx)
    ov_idx = tuple(col_idx[c] for c in _H1_OVERNIGHT_RTH_COLS if c in col_idx)

    hl = _AFML_HALF_LIFE[1]
    lam_r = _LAMBDA_BASE[1]
    y_e = (y[tr_exp_dir] > 0.0).astype(float)
    sw_e = compute_afml_sample_weights(y[tr_exp_dir], atr_frac[tr_exp_dir], horizon, half_life=hl, positions=tr_exp_dir)
    exp_ov, z_ov = _fit_ortho_rsz_expert(
        x_arm,
        pure_idx,
        ov_idx,
        tr_exp_dir,
        y_e,
        sw_e,
        calibration,
        lam_r * 1.8,
        ortho_lam=_ORTHO_RIDGE_LAM,
        min_finite_rows=60,
    )
    experts = [exp_ov] if exp_ov is not None else []
    z_cal = z_ov if z_ov is not None else np.zeros(len(calibration), dtype=float)
    clf = NqWaveEnsembleClassifier(
        experts=experts,
        panel_expert=None,
        prior_up=clf_prior_up,
        expert_weights=(1.0,) if experts else (),
    )
    pl = float(logit(np.clip(clf_prior_up, 1e-4, 1.0 - 1e-4)))
    cal_raw_probs = expit(np.clip(pl + 0.12 * z_cal[cal_nonflat_mask], -12.0, 12.0))
    calibrator = MonotonicShrinkageCalibrator(
        l2_slope=3.5,
        l2_intercept=30.0,
        max_slope=0.45,
        standardize_logits=True,
        intercept_max_delta=0.35,
    ).fit(cal_raw_probs, (y[cal_dir] > 0.0).astype(float), prior_prob=cal_prior_up, effective_n=float(len(cal_dir)))
    return clf, calibrator


def _walk_forward_dev_only(
    market: pd.DataFrame,
    features: pd.DataFrame,
    job: AblationJob,
    dev_first: int,
    dev_last: int,
    *,
    avail_ns: np.ndarray,
    full_labels: np.ndarray,
    peer_cache: PeerPanelCache,
) -> pd.DataFrame:
    """Walk forward strictly over Dev indices [dev_first, dev_last]. NEVER touches Holdout."""
    dates = market["date"].to_numpy()
    eligible = features["eligible"].fillna(False).to_numpy(dtype=bool) & (avail_ns != NAT_NS)
    columns = arm_feature_columns("nq_macro_wave")
    x_arm = features[list(columns)].to_numpy(dtype=float)
    atr_frac = features["atr_frac"].to_numpy(dtype=float)
    gk_vol_20 = features["gk_vol_20"].to_numpy(dtype=float)
    vol_ratio_5_20 = features["vol_ratio_5_20"].to_numpy(dtype=float)
    vxn_iv = features["vxn_daily_vol_l1"].to_numpy(dtype=float) if "vxn_daily_vol_l1" in features.columns else None
    c_col, h_col, l_col = (
        ("index_close", "index_high", "index_low")
        if {"index_close", "index_high", "index_low"}.issubset(market.columns)
        else ("close", "high", "low")
    )
    m_close = market[c_col].to_numpy(dtype=float)
    m_high = market[h_col].to_numpy(dtype=float)
    m_low = market[l_col].to_numpy(dtype=float)
    m_seg = market["segment"].to_numpy() if "segment" in market.columns else None
    x_panel_full = peer_cache.nq_panel

    rows: list[dict[str, Any]] = []
    pos = dev_first
    h = job.horizon
    with threadpool_limits(limits=1):
        while pos <= dev_last:
            if not eligible[pos]:
                pos += 1
                continue
            tr_idx, cal_idx, y_masked = _select_matured_indices(
                market.iloc[: pos + 1],
                eligible[: pos + 1],
                h,
                TRAINING_SESSIONS,
                CALIBRATION_SESSIONS,
                avail_ns=avail_ns[: pos + 1],
                labels_prefix=full_labels[: pos + 1],
            )
            if job.mode == "prod_macro":
                clf, cal, _, _ = fit_nq_wave_components(
                    arm="nq_macro_wave",
                    horizon=h,
                    columns=columns,
                    x_arm=x_arm[: pos + 1],
                    atr_frac=atr_frac[: pos + 1],
                    gk_vol_20=gk_vol_20[: pos + 1],
                    vol_ratio_5_20=vol_ratio_5_20[: pos + 1],
                    vxn_daily_vol_l1=vxn_iv[: pos + 1] if vxn_iv is not None else None,
                    y=y_masked,
                    eligible=eligible[: pos + 1],
                    training_roll=tr_idx,
                    calibration=cal_idx,
                    fit_intervals=False,
                    seed=SEED,
                    peer_cache=peer_cache,
                    avail_ns=avail_ns[: pos + 1],
                    market_close=m_close[: pos + 1],
                    market_high=m_high[: pos + 1],
                    market_low=m_low[: pos + 1],
                    market_segments=m_seg[: pos + 1] if m_seg is not None else None,
                )
            elif job.mode == "h5_with_m3":
                clf, cal = _fit_h5_with_m3_origin(
                    columns=columns,
                    x_arm=x_arm[: pos + 1],
                    atr_frac=atr_frac[: pos + 1],
                    y=y_masked,
                    eligible=eligible[: pos + 1],
                    training_roll=tr_idx,
                    calibration=cal_idx,
                    peer_cache=peer_cache,
                    avail_ns=avail_ns[: pos + 1],
                    standalone_only=False,
                )
            elif job.mode == "standalone_m3" and h == 5:
                clf, cal = _fit_h5_with_m3_origin(
                    columns=columns,
                    x_arm=x_arm[: pos + 1],
                    atr_frac=atr_frac[: pos + 1],
                    y=y_masked,
                    eligible=eligible[: pos + 1],
                    training_roll=tr_idx,
                    calibration=cal_idx,
                    peer_cache=None,
                    avail_ns=avail_ns[: pos + 1],
                    standalone_only=True,
                )
            elif job.mode == "standalone_m3" and h == 1:
                clf, cal = _fit_standalone_m3_h1_origin(
                    columns=columns,
                    x_arm=x_arm[: pos + 1],
                    atr_frac=atr_frac[: pos + 1],
                    y=y_masked,
                    eligible=eligible[: pos + 1],
                    training_roll=tr_idx,
                    calibration=cal_idx,
                    avail_ns=avail_ns[: pos + 1],
                )
            else:
                raise ValueError(f"Unsupported job: {job}")

            stop = min(dev_last + 1, pos + RETRAIN_CADENCE)
            batch_idx = np.arange(pos, stop)
            batch_idx = batch_idx[eligible[batch_idx]]
            if len(batch_idx):
                xp_b = x_panel_full[batch_idx] if job.mode != "standalone_m3" else None
                raw_p = clf.predict_proba(x_arm[batch_idx], x_panel=xp_b)[:, 1]
                p_base = cal.predict_proba(raw_p)
                p_up = clf.apply_regime_prior(p_base, x_arm[batch_idx])
                for k in range(len(batch_idx)):
                    rows.append({"date": str(dates[batch_idx[k]]), "p_up": float(p_up[k])})
            pos = stop
    return pd.DataFrame(rows)


_SHARED: dict[str, Any] = {}


def _init_worker(state: dict[str, Any]) -> None:
    _SHARED.update(state)


def _run_job(job: AblationJob) -> tuple[AblationJob, dict[str, Any], float]:
    t0 = time.perf_counter()
    market = _SHARED["market"]
    features = _SHARED["features_by_variant"][job.variant]
    peer_cache = _SHARED["peer_cache"]
    avail_ns = _SHARED["avail_ns"]
    labels = _SHARED["labels_by_h"][job.horizon]
    dev_first = _SHARED["dev_first"]
    dev_last = _SHARED["dev_last"]

    df_dev = _walk_forward_dev_only(
        market,
        features,
        job,
        dev_first,
        dev_last,
        avail_ns=avail_ns,
        full_labels=labels,
        peer_cache=peer_cache,
    )
    m_dev, _ = _score_arm(df_dev, market, job.horizon)
    return job, m_dev, time.perf_counter() - t0


def _fmt_row(name: str, m: dict[str, Any], ref_brier: float) -> str:
    brier = float(m["brier"])
    dbrier = brier - ref_brier
    acc = float(m["accuracy"]) * 100.0
    bal = float(m["balanced_accuracy"]) * 100.0 if m.get("balanced_accuracy") is not None else float("nan")
    dr = float(m["down_recall"]) * 100.0 if m.get("down_recall") is not None else 0.0
    auc = float(m["roc_auc"]) if m.get("roc_auc") is not None else float("nan")
    pdn = int(m.get("predicted_down", 0))
    n_obs = int(m.get("n", 0))
    return (
        f"  {name:34s} | n={n_obs:4d} | Brier={brier:.5f} ({dbrier:+.5f}) | "
        f"Acc={acc:5.2f}% | BalAcc={bal:5.2f}% | DownRec={dr:5.2f}% (n_dn={pdn:4d}) | AUC={auc:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="18-year Dev-only ablation for V3-07 spot NDX overnight/RTH proxy.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Read-only market/context data dir")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = args.data_dir.resolve()
    ctx_dir = data_dir / "context" / "latest"
    market_path = _resolve_active_market_readonly(data_dir)
    market = pd.read_parquet(market_path).reset_index(drop=True)
    spot_ndx_df = pd.read_parquet(ctx_dir / "tv_ndx.parquet").reset_index(drop=True)

    _audit_ndx_timestamps(market, spot_ndx_df)

    # Exact Dev split boundaries matching wave/backtest.py (Holdout + 21d purge gap strictly excluded).
    max_h = 21
    last_origin = len(market) - max_h - 1
    holdout_first = last_origin - HOLDOUT_SESSIONS + 1
    dev_last = holdout_first - max_h - 1
    dev_first = 252 + TRAINING_SESSIONS + CALIBRATION_SESSIONS + 2 * max_h + 2

    print(
        f"\n=== 18-Year Dev-Only Evaluation Split (V3 Iron Rule #1: Holdout Untouched) ===\n"
        f"  Dev range : {market['date'].iloc[dev_first]} .. {market['date'].iloc[dev_last]} "
        f"({dev_last - dev_first + 1} sessions, idx {dev_first}..{dev_last})\n"
        f"  Excluded  : {max_h}-session purge gap + final {HOLDOUT_SESSIONS}-session Holdout (NOT evaluated)",
        flush=True,
    )

    base_wave = build_wave_features(market, ordinary_control=False)
    base_enriched = build_enriched_wave_features(market, context_dir=ctx_dir, base_wave=base_wave)
    peer_frames = build_peer_panel_frames(market, context_dir=ctx_dir)
    peer_cache = build_peer_panel_cache(market, horizons=(1, 5, 21), context_dir=ctx_dir)
    avail_ns = parse_avail_ns(market["available_at"])

    # Build the 3 intraday_proxy variants
    proxy_variants: dict[str, pd.DataFrame] = {
        "baseline_futures": build_intraday_proxy_features(market, peer_frames=peer_frames, spot_ndx_df=None),
        "cand_ndx_strict_avail": build_intraday_proxy_features(
            market,
            peer_frames=peer_frames,
            spot_ndx_df=spot_ndx_df,
            spot_session_verified_regular=False,
        ),
        "cand_ndx_regular_cash": build_intraday_proxy_features(
            market,
            peer_frames=peer_frames,
            spot_ndx_df=spot_ndx_df,
            spot_session_verified_regular=True,
        ),
    }

    # Verify how many Dev rows differ from baseline_futures in each candidate
    base_ov = proxy_variants["baseline_futures"]["overnight_ret_1"].iloc[dev_first : dev_last + 1].to_numpy()
    for vname in ("cand_ndx_strict_avail", "cand_ndx_regular_cash"):
        cand_ov = proxy_variants[vname]["overnight_ret_1"].iloc[dev_first : dev_last + 1].to_numpy()
        diff_cnt = int(np.sum(np.isfinite(cand_ov) & np.isfinite(base_ov) & (np.abs(cand_ov - base_ov) > 1e-12)))
        print(f"  Dev rows with spot NDX overnight_ret_1 active [{vname}]: {diff_cnt}/{dev_last - dev_first + 1}", flush=True)

    features_by_variant: dict[str, pd.DataFrame] = {}
    for vname, p_df in proxy_variants.items():
        feat = base_enriched.copy()
        for col in INTRADAY_PROXY_FEATURES:
            feat[col] = p_df[col].to_numpy(dtype=float)
        features_by_variant[vname] = feat

    jobs: list[AblationJob] = [
        # h=1: exact production nq_macro_wave (includes M3 overnight_rth expert)
        AblationJob(1, "baseline_futures", "prod_macro", "h=1 prod_macro [futures_1h]"),
        AblationJob(1, "cand_ndx_strict_avail", "prod_macro", "h=1 prod_macro [ndx_strict_avail]"),
        AblationJob(1, "cand_ndx_regular_cash", "prod_macro", "h=1 prod_macro [ndx_regular_cash]"),
        # h=1: standalone M3 ortho-RSZ expert diagnostic
        AblationJob(1, "baseline_futures", "standalone_m3", "h=1 standalone_m3 [futures_1h]"),
        AblationJob(1, "cand_ndx_regular_cash", "standalone_m3", "h=1 standalone_m3 [ndx_regular_cash]"),
        # h=5: production nq_macro_wave (no M3) + nq_macro_wave with M3 across variants + standalone M3
        AblationJob(5, "baseline_futures", "prod_macro", "h=5 prod_macro [no_m3_baseline]"),
        AblationJob(5, "baseline_futures", "h5_with_m3", "h=5 macro+m3 [futures_1h]"),
        AblationJob(5, "cand_ndx_strict_avail", "h5_with_m3", "h=5 macro+m3 [ndx_strict_avail]"),
        AblationJob(5, "cand_ndx_regular_cash", "h5_with_m3", "h=5 macro+m3 [ndx_regular_cash]"),
        AblationJob(5, "baseline_futures", "standalone_m3", "h=5 standalone_m3 [futures_1h]"),
        AblationJob(5, "cand_ndx_regular_cash", "standalone_m3", "h=5 standalone_m3 [ndx_regular_cash]"),
    ]

    labels_by_h = {h: matured_labels(market, h).to_numpy(dtype=float) for h in (1, 5)}
    shared = {
        "market": market,
        "features_by_variant": features_by_variant,
        "peer_cache": peer_cache,
        "avail_ns": avail_ns,
        "labels_by_h": labels_by_h,
        "dev_first": dev_first,
        "dev_last": dev_last,
    }

    n_workers = min(len(jobs), max(1, (os.cpu_count() or 4) - 1))
    print(f"\nRunning {len(jobs)} Dev-only walk-forward jobs across {n_workers} workers (prep {time.perf_counter() - t0:.1f}s)...", flush=True)

    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(shared,)) as pool:
        futs = {pool.submit(_run_job, job): job for job in jobs}
        done = 0
        for fut in as_completed(futs):
            job, m_dev, dt = fut.result()
            results[job.label] = m_dev
            done += 1
            print(f"  [{done:2d}/{len(jobs)}] {job.label:36s} ({dt:.1f}s)", flush=True)

    print("\n================ 18-YEAR DEV-ONLY ABLATION RESULTS (h=1) ================")
    ref_h1 = float(results["h=1 prod_macro [futures_1h]"]["brier"])
    for lbl in (
        "h=1 prod_macro [futures_1h]",
        "h=1 prod_macro [ndx_strict_avail]",
        "h=1 prod_macro [ndx_regular_cash]",
    ):
        print(_fmt_row(lbl, results[lbl], ref_h1))
    ref_h1_m3 = float(results["h=1 standalone_m3 [futures_1h]"]["brier"])
    print("  --- Standalone M3 Orthogonalized Overnight/RTH Expert (h=1) ---")
    for lbl in (
        "h=1 standalone_m3 [futures_1h]",
        "h=1 standalone_m3 [ndx_regular_cash]",
    ):
        print(_fmt_row(lbl, results[lbl], ref_h1_m3))

    print("\n================ 18-YEAR DEV-ONLY ABLATION RESULTS (h=5) ================")
    ref_h5 = float(results["h=5 prod_macro [no_m3_baseline]"]["brier"])
    for lbl in (
        "h=5 prod_macro [no_m3_baseline]",
        "h=5 macro+m3 [futures_1h]",
        "h=5 macro+m3 [ndx_strict_avail]",
        "h=5 macro+m3 [ndx_regular_cash]",
    ):
        print(_fmt_row(lbl, results[lbl], ref_h5))
    ref_h5_m3 = float(results["h=5 standalone_m3 [futures_1h]"]["brier"])
    print("  --- Standalone M3 Orthogonalized Overnight/RTH Expert (h=5) ---")
    for lbl in (
        "h=5 standalone_m3 [futures_1h]",
        "h=5 standalone_m3 [ndx_regular_cash]",
    ):
        print(_fmt_row(lbl, results[lbl], ref_h5_m3))

    print(f"\nTotal Dev-only ablation wall time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
