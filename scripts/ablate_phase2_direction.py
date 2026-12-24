#!/usr/bin/env python3
"""Strictly causal 27-year walk-forward ablation for Wave 2A directional modules (M1 & M3).

Evaluates exact Dev (2006-08-07..2024-10-22) and purged Holdout (2024-11-21..2026-11-23)
splits matching ``violet_nas_preview_gen.wave.backtest`` across h in (1, 5, 21):
  (A) Baseline      : exact current nq_macro_wave (and nq_pure_wave)
  (B) +M1           : Orthogonalized Macro Liquidity/Breadth + DP Jump Model expert & h=21 JM prior
  (C) +M3           : Orthogonalized Overnight/RTH Behavioral Proxy expert
  (D) +M1 + M3      : Combined M1 + M3
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import math
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from violet_nas_preview_gen import cli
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
)
from violet_nas_preview_gen.nq_context import (
    NQ_MACRO_BREADTH_FEATURES,
    PANEL_FEATURES,
)
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.regime import OnlineOrthogonalizer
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
    _LAMBDA_BASE,
    _RidgeExpert,
    _RszExpert,
    _fit_arm_experts,
    _fit_ridge_core,
    _fit_rsz_expert,
    build_peer_panel_cache,
)

M1_MACRO_JM_COLS: tuple[str, ...] = NQ_MACRO_BREADTH_FEATURES + (
    "jm_p_bear",
    "jm_bear_accel5",
)

M1_SIGN_CONSTRAINTS: dict[str, int] = {
    "net_liq_chg20_l1": 1,
    "net_liq_accel20_l1": 1,
    "net_liq_z252_l1": 1,
    "breadth_eq_cap_ret20_l1": 1,
    "semi_lead_ret20_l1": 1,
    "jm_p_bear": -1,
}


@dataclass(frozen=True)
class AblationConfig:
    name: str
    arm: str = "nq_macro_wave"
    m1_expert: str = "none"  # "none", "rsz", "ridge"
    regime_prior_mode: str = "p_stress"  # "p_stress", "jm_bear", "blend50", "jm_bear_thresh35"
    m3_expert: str = "none"  # "none", "ridge", "rsz"
    ortho_lam: float = 25.0


@dataclass
class _OrthoRszExpert:
    base_cols: tuple[int, ...]
    extra_cols: tuple[int, ...]
    ortho: OnlineOrthogonalizer
    inner: _RszExpert

    def predict_z(self, x: np.ndarray) -> np.ndarray:
        xb = x[:, self.base_cols]
        xe = x[:, self.extra_cols]
        ortho_xe = self.ortho.transform(xb, xe)
        ortho_xe = np.where(np.isfinite(xe), ortho_xe, np.nan)
        return self.inner.predict_z(ortho_xe)


@dataclass
class _OrthoRidgeExpert:
    base_cols: tuple[int, ...]
    extra_cols: tuple[int, ...]
    ortho: OnlineOrthogonalizer
    inner: _RidgeExpert

    def predict_z(self, x: np.ndarray) -> np.ndarray:
        xb = x[:, self.base_cols]
        xe = x[:, self.extra_cols]
        ortho_xe = self.ortho.transform(xb, xe)
        ortho_xe = np.where(np.isfinite(xe), ortho_xe, np.nan)
        return self.inner.predict_z(ortho_xe)


def _fit_ortho_expert(
    *,
    x_arm: np.ndarray,
    base_cols: tuple[int, ...],
    extra_cols: tuple[int, ...],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    eval_idx: np.ndarray,
    lam: float,
    kind: str,
    ortho_lam: float = 25.0,
    sign_constraints: tuple[int, ...] | None = None,
    min_finite_rows: int = 60,
) -> tuple[Any | None, np.ndarray | None]:
    xe_tr = x_arm[tr_idx][:, extra_cols]
    finite_per_col = np.sum(np.isfinite(xe_tr), axis=0)
    if int(np.max(finite_per_col, initial=0)) < min_finite_rows:
        return None, None
    xb_tr = x_arm[tr_idx][:, base_cols]
    ortho = OnlineOrthogonalizer().fit(xb_tr, xe_tr, sample_weight=sw, ridge_lam=ortho_lam)

    res_tr = np.where(np.isfinite(xe_tr), ortho.transform(xb_tr, xe_tr), np.nan)
    xb_ev = x_arm[eval_idx][:, base_cols]
    xe_ev = x_arm[eval_idx][:, extra_cols]
    res_ev = np.where(np.isfinite(xe_ev), ortho.transform(xb_ev, xe_ev), np.nan)

    q = len(extra_cols)
    local_cols = tuple(range(q))
    if kind == "rsz":
        # Pack train + eval so _fit_rsz_expert can index cleanly
        n_tr = len(tr_idx)
        n_ev = len(eval_idx)
        stacked = np.vstack([res_tr, res_ev])
        inner, z_ev = _fit_rsz_expert(
            stacked,
            local_cols,
            np.arange(n_tr),
            y_tr,
            sw,
            np.arange(n_tr, n_tr + n_ev),
            lam,
            sign_constraints=sign_constraints,
        )
        return _OrthoRszExpert(base_cols, extra_cols, ortho, inner), z_ev
    else:
        inner, _, z_ev = _fit_ridge_core(res_tr, y_tr, sw, res_ev, lam, None)
        return _OrthoRidgeExpert(base_cols, extra_cols, ortho, inner), z_ev


def _fit_ablation_experts(
    *,
    cfg: AblationConfig,
    horizon: int,
    columns: tuple[str, ...],
    x_arm: np.ndarray,
    atr_frac: np.ndarray,
    y: np.ndarray,
    tr_exp_dir: np.ndarray,
    tr_roll_dir: np.ndarray,
    eval_idx: np.ndarray,
    fit_idx: int,
    seed: int,
    peer_cache: PeerPanelCache | None,
    avail_prefix: np.ndarray | None,
    purge_min_ts: int | None,
    pure_idx: tuple[int, ...],
    wave_idx: tuple[int, ...],
    ctx_idx: tuple[int, ...],
    micro_idx: tuple[int, ...],
    m1_idx: tuple[int, ...],
    m3_idx: tuple[int, ...],
    stress_col: int,
    hl: float,
    lam_r: float,
    min_peer_obs: int = 60,
) -> tuple[list[str], list[Any], _RidgeExpert | None, list[np.ndarray], list[float]]:
    names, experts, panel_expert, z_eval_parts, base_rates = _fit_arm_experts(
        arm=cfg.arm,
        horizon=horizon,
        columns=columns,
        x_arm=x_arm,
        atr_frac=atr_frac,
        y=y,
        tr_exp_dir=tr_exp_dir,
        tr_roll_dir=tr_roll_dir,
        eval_idx=eval_idx,
        fit_idx=fit_idx,
        seed=seed,
        peer_cache=peer_cache,
        avail_prefix=avail_prefix,
        purge_min_ts=purge_min_ts,
        pure_idx=pure_idx,
        wave_idx=wave_idx,
        ctx_idx=ctx_idx,
        micro_idx=micro_idx,
        stress_col=stress_col,
        hl=hl,
        lam_r=lam_r,
        min_peer_obs=min_peer_obs,
    )

    y_tr_exp = (y[tr_exp_dir] > 0.0).astype(float)
    sw_exp = compute_afml_sample_weights(
        y[tr_exp_dir], atr_frac[tr_exp_dir], horizon, half_life=hl, positions=tr_exp_dir
    )
    w_base_exp = float(np.average(y_tr_exp, weights=sw_exp))

    # Keep panel_expert LAST to match NqWaveEnsembleClassifier.score_z_and_disagreement ordering!
    has_panel = panel_expert is not None and len(names) > 0 and names[-1] == "panel"
    if has_panel:
        panel_name = names.pop()
        panel_z = z_eval_parts.pop()
        panel_br = base_rates.pop()

    if cfg.m1_expert != "none" and len(m1_idx) > 0:
        m1_signs = tuple(M1_SIGN_CONSTRAINTS.get(columns[i], 0) for i in m1_idx)
        exp_m1, z_m1 = _fit_ortho_expert(
            x_arm=x_arm,
            base_cols=pure_idx,
            extra_cols=m1_idx,
            tr_idx=tr_exp_dir,
            y_tr=y_tr_exp,
            sw=sw_exp,
            eval_idx=eval_idx,
            lam=lam_r * 1.5,
            kind=cfg.m1_expert,
            ortho_lam=cfg.ortho_lam,
            sign_constraints=m1_signs if cfg.m1_expert == "rsz" else None,
        )
        if exp_m1 is not None and z_m1 is not None:
            names.append("macro_breadth_liq")
            experts.append(exp_m1)
            z_eval_parts.append(z_m1)
            base_rates.append(w_base_exp)

    if cfg.m3_expert != "none" and len(m3_idx) > 0:
        exp_m3, z_m3 = _fit_ortho_expert(
            x_arm=x_arm,
            base_cols=pure_idx,
            extra_cols=m3_idx,
            tr_idx=tr_exp_dir,
            y_tr=y_tr_exp,
            sw=sw_exp,
            eval_idx=eval_idx,
            lam=lam_r * 1.8,
            kind=cfg.m3_expert,
            ortho_lam=cfg.ortho_lam,
            sign_constraints=None,
        )
        if exp_m3 is not None and z_m3 is not None:
            names.append("overnight_rth")
            experts.append(exp_m3)
            z_eval_parts.append(z_m3)
            base_rates.append(w_base_exp)

    if has_panel:
        names.append(panel_name)
        z_eval_parts.append(panel_z)
        base_rates.append(panel_br)

    return names, experts, panel_expert, z_eval_parts, base_rates


@dataclass
class _AblationEnsemble(NqWaveEnsembleClassifier):
    regime_prior_secondary: tuple[float, float, int] | None = None
    regime_blend_weight: float = 1.0  # weight on primary regime_prior

    def apply_regime_prior(self, calibrated_probs: np.ndarray, x_arm: np.ndarray) -> np.ndarray:
        probs = np.asarray(calibrated_probs, dtype=float).reshape(-1)
        if self.regime_prior is None or probs.size == 0:
            return probs
        if self.regime_prior_secondary is None or self.regime_blend_weight >= 1.0:
            return super().apply_regime_prior(probs, x_arm)
        calm1, stress1, col1 = self.regime_prior
        calm2, stress2, col2 = self.regime_prior_secondary
        base_prior = self.regime_base_prior if self.regime_base_prior is not None else self.prior_up
        base_logit = float(logit(np.clip(base_prior, 1e-5, 1.0 - 1e-5)))

        raw1 = x_arm[:, col1]
        raw2 = x_arm[:, col2]
        fin1 = np.isfinite(raw1)
        fin2 = np.isfinite(raw2)
        w1 = float(self.regime_blend_weight)
        p1 = np.where(fin1, np.clip(raw1, 0.0, 1.0), 0.0)
        p2 = np.where(fin2, np.clip(raw2, 0.0, 1.0), 0.0)
        c1 = np.clip((1.0 - p1) * calm1 + p1 * stress1, 1e-5, 1.0 - 1e-5)
        c2 = np.clip((1.0 - p2) * calm2 + p2 * stress2, 1e-5, 1.0 - 1e-5)
        d1 = np.where(fin1, logit(c1) - base_logit, 0.0)
        d2 = np.where(fin2, logit(c2) - base_logit, 0.0)
        delta = np.where(fin1 & fin2, w1 * d1 + (1.0 - w1) * d2, np.where(fin1, d1, d2))
        base_cal_logit = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
        return np.clip(expit(np.clip(base_cal_logit + delta, -12.0, 12.0)), 1e-15, 1.0 - 1e-15)


def _fit_ablation_origin(
    *,
    cfg: AblationConfig,
    horizon: int,
    columns: tuple[str, ...],
    x_arm: np.ndarray,
    atr_frac: np.ndarray,
    y: np.ndarray,
    eligible: np.ndarray,
    training_roll: np.ndarray,
    calibration: np.ndarray,
    peer_cache: PeerPanelCache | None,
    avail_ns: np.ndarray,
) -> tuple[_AblationEnsemble, MonotonicShrinkageCalibrator]:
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
    m1_idx = tuple(col_idx[c] for c in M1_MACRO_JM_COLS if c in col_idx)
    m3_pool = INTRADAY_PROXY_FEATURES if cfg.arm == "nq_macro_wave" else INTRADAY_PROXY_BASE_FEATURES
    m3_idx = tuple(col_idx[c] for c in m3_pool if c in col_idx)
    stress_col = col_idx["p_stress"]
    jm_bear_col = col_idx.get("jm_p_bear", stress_col)

    hl = _AFML_HALF_LIFE.get(horizon, 1260.0)
    lam_r = _LAMBDA_BASE.get(horizon, 180.0)
    y_ca = (y[cal_dir] > 0.0).astype(float)

    exp_names, experts, panel_expert, z_cal_parts, _ = _fit_ablation_experts(
        cfg=cfg,
        horizon=horizon,
        columns=columns,
        x_arm=x_arm,
        atr_frac=atr_frac,
        y=y,
        tr_exp_dir=tr_exp_dir,
        tr_roll_dir=tr_roll_dir,
        eval_idx=calibration,
        fit_idx=fit_idx,
        seed=SEED,
        peer_cache=peer_cache,
        avail_prefix=avail_prefix,
        purge_min_ts=cal_min_ts,
        pure_idx=pure_idx,
        wave_idx=wave_idx,
        ctx_idx=ctx_idx,
        micro_idx=micro_idx,
        m1_idx=m1_idx,
        m3_idx=m3_idx,
        stress_col=stress_col,
        hl=hl,
        lam_r=lam_r,
        min_peer_obs=60,
    )

    expert_weights: tuple[float, ...] = tuple(1.0 / float(len(exp_names)) for _ in exp_names)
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
                in_names, _, _, z_val_parts, in_base_rates = _fit_ablation_experts(
                    cfg=cfg,
                    horizon=horizon,
                    columns=columns,
                    x_arm=x_arm,
                    atr_frac=atr_frac,
                    y=y,
                    tr_exp_dir=tr_in,
                    tr_roll_dir=tr_roll_in,
                    eval_idx=val_in,
                    fit_idx=fit_idx,
                    seed=SEED,
                    peer_cache=peer_cache,
                    avail_prefix=avail_prefix,
                    purge_min_ts=val_min_ts,
                    pure_idx=pure_idx,
                    wave_idx=wave_idx,
                    ctx_idx=ctx_idx,
                    micro_idx=micro_idx,
                    m1_idx=m1_idx,
                    m3_idx=m3_idx,
                    stress_col=stress_col,
                    hl=hl,
                    lam_r=lam_r,
                    min_peer_obs=max(20, min(60, len(tr_in) // 2)),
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

    regime_prior: tuple[float, float, int] | None = None
    regime_prior_sec: tuple[float, float, int] | None = None
    regime_blend_w = 1.0
    regime_base_prior: float | None = None

    def _fit_rp(col_i: int, thr: float = 0.50, shrink: float = 4.0) -> tuple[float, float, int]:
        all_dir = np.r_[tr_exp_dir, cal_dir]
        vals = x_arm[all_dir, col_i]
        fin = np.isfinite(vals)
        c_idx = all_dir[fin & (vals < thr)]
        s_idx = all_dir[fin & (vals >= thr)]
        c_pr = float((np.sum(y[c_idx] > 0.0) + shrink * cal_prior_up) / (len(c_idx) + shrink)) if len(c_idx) else cal_prior_up
        s_pr = float((np.sum(y[s_idx] > 0.0) + shrink * cal_prior_up) / (len(s_idx) + shrink)) if len(s_idx) else cal_prior_up
        s_pr = min(s_pr, cal_prior_up)
        return (
            float(np.clip(c_pr, 1e-5, 1.0 - 1e-5)),
            float(np.clip(s_pr, 1e-5, 1.0 - 1e-5)),
            col_i,
        )

    if horizon == 21:
        regime_base_prior = cal_prior_up
        if cfg.regime_prior_mode == "p_stress":
            regime_prior = _fit_rp(stress_col, thr=0.50)
        elif cfg.regime_prior_mode == "jm_bear":
            regime_prior = _fit_rp(jm_bear_col, thr=0.50)
        elif cfg.regime_prior_mode == "jm_bear_thresh35":
            regime_prior = _fit_rp(jm_bear_col, thr=0.35)
        elif cfg.regime_prior_mode == "blend50":
            regime_prior = _fit_rp(jm_bear_col, thr=0.50)
            regime_prior_sec = _fit_rp(stress_col, thr=0.50)
            regime_blend_w = 0.65

    clf = _AblationEnsemble(
        experts=experts,
        panel_expert=panel_expert,
        prior_up=clf_prior_up,
        expert_weights=expert_weights,
        regime_prior=regime_prior,
        regime_base_prior=regime_base_prior,
        regime_prior_secondary=regime_prior_sec,
        regime_blend_weight=regime_blend_w,
    )

    w_arr = np.asarray(expert_weights, dtype=float)
    z_cal_mat = np.vstack(z_cal_parts)
    z_cal_comb = w_arr @ z_cal_mat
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


def _walk_forward_ablation(
    market: pd.DataFrame,
    features: pd.DataFrame,
    horizon: int,
    cfg: AblationConfig,
    first_origin: int,
    last_origin: int,
    *,
    avail_ns: np.ndarray,
    full_labels: np.ndarray,
    peer_cache: PeerPanelCache | None,
) -> pd.DataFrame:
    dates = market["date"].to_numpy()
    eligible = features["eligible"].fillna(False).to_numpy(dtype=bool) & (avail_ns != NAT_NS)
    columns = arm_feature_columns(cfg.arm)
    x_arm = features[list(columns)].to_numpy(dtype=float)
    atr_frac = features["atr_frac"].to_numpy(dtype=float)
    x_panel_full = peer_cache.nq_panel if (peer_cache is not None and cfg.arm == "nq_macro_wave") else None

    rows: list[dict[str, Any]] = []
    pos = first_origin
    with threadpool_limits(limits=1):
        while pos <= last_origin:
            if not eligible[pos]:
                pos += 1
                continue
            tr_idx, cal_idx, y_masked = _select_matured_indices(
                market.iloc[: pos + 1],
                eligible[: pos + 1],
                horizon,
                TRAINING_SESSIONS,
                CALIBRATION_SESSIONS,
                avail_ns=avail_ns[: pos + 1],
                labels_prefix=full_labels[: pos + 1],
            )
            clf, cal = _fit_ablation_origin(
                cfg=cfg,
                horizon=horizon,
                columns=columns,
                x_arm=x_arm[: pos + 1],
                atr_frac=atr_frac[: pos + 1],
                y=y_masked,
                eligible=eligible[: pos + 1],
                training_roll=tr_idx,
                calibration=cal_idx,
                peer_cache=peer_cache,
                avail_ns=avail_ns[: pos + 1],
            )
            stop = min(last_origin + 1, pos + RETRAIN_CADENCE)
            batch_idx = np.arange(pos, stop)
            batch_idx = batch_idx[eligible[batch_idx]]
            if len(batch_idx):
                xp_b = x_panel_full[batch_idx] if x_panel_full is not None else None
                raw_p = clf.predict_proba(x_arm[batch_idx], x_panel=xp_b)[:, 1]
                p_base = cal.predict_proba(raw_p)
                p_up = clf.apply_regime_prior(p_base, x_arm[batch_idx])
                for k in range(len(batch_idx)):
                    pv = float(p_up[k])
                    rows.append({"date": str(dates[batch_idx[k]]), "p_up": pv})
            pos = stop
    return pd.DataFrame(rows)


def _fmt_metrics(m: dict[str, Any]) -> str:
    acc = m.get("accuracy")
    br = m.get("brier")
    auc = m.get("roc_auc")
    dr = m.get("down_recall")
    pdn = m.get("predicted_down", 0)
    ba = m.get("balanced_accuracy")
    return (
        f"Acc={acc*100:5.2f}%  Brier={br:.5f}  AUC={auc if auc is not None else float('nan'):.4f}  "
        f"BalAcc={ba*100 if ba is not None else float('nan'):5.2f}%  DownRec={dr*100 if dr is not None else 0.0:4.1f}% (n_dn={pdn:3d})"
    )


_SHARED_STATE: dict[str, Any] = {}


def _init_worker(state: dict[str, Any]) -> None:
    _SHARED_STATE.update(state)


def _run_one_worker(args: tuple[int, AblationConfig]) -> tuple[int, str, dict[str, Any], dict[str, Any], float]:
    h, cfg = args
    t_start = time.perf_counter()
    market = _SHARED_STATE["market"]
    features = _SHARED_STATE["features"]
    peer_cache = _SHARED_STATE["peer_cache"]
    avail_ns = _SHARED_STATE["avail_ns"]
    labels = _SHARED_STATE["labels_by_h"][h]
    dev_first = _SHARED_STATE["dev_first"]
    dev_last = _SHARED_STATE["dev_last"]
    holdout_first = _SHARED_STATE["holdout_first"]
    last_origin = _SHARED_STATE["last_origin"]

    pc = peer_cache if cfg.arm == "nq_macro_wave" else None
    df_dev = _walk_forward_ablation(
        market, features, h, cfg, dev_first, dev_last, avail_ns=avail_ns, full_labels=labels, peer_cache=pc
    )
    df_ho = _walk_forward_ablation(
        market, features, h, cfg, holdout_first, last_origin, avail_ns=avail_ns, full_labels=labels, peer_cache=pc
    )
    m_dev, _ = _score_arm(df_dev, market, h)
    m_ho, _ = _score_arm(df_ho, market, h)
    return h, cfg.name, m_dev, m_ho, time.perf_counter() - t_start


def main() -> None:
    t0 = time.perf_counter()
    project = Project()
    market_path = cli.load_market(project)
    market = pd.read_parquet(market_path).reset_index(drop=True)
    base_wave = build_wave_features(market, ordinary_control=False)
    features = build_enriched_wave_features(market, base_wave=base_wave)
    peer_cache = build_peer_panel_cache(market, horizons=(1, 5, 21))
    avail_ns = parse_avail_ns(market["available_at"])

    max_h = 21
    last_origin = len(market) - max_h - 1
    holdout_first = last_origin - HOLDOUT_SESSIONS + 1
    dev_last = holdout_first - max_h - 1
    dev_first = 252 + TRAINING_SESSIONS + CALIBRATION_SESSIONS + 2 * max_h + 2

    print(
        f"Dataset: {len(market)} rows ({market['date'].iloc[0]}..{market['date'].iloc[-1]}) | "
        f"Dev: {market['date'].iloc[dev_first]}..{market['date'].iloc[dev_last]} | "
        f"Holdout: {market['date'].iloc[holdout_first]}..{market['date'].iloc[last_origin]} "
        f"(prep {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    configs: list[AblationConfig] = [
        # Macro arm ablations
        AblationConfig("A_baseline_macro", arm="nq_macro_wave"),
        AblationConfig("B1_m1_rsz_only", arm="nq_macro_wave", m1_expert="rsz", regime_prior_mode="p_stress"),
        AblationConfig("B2_m1_jm_prior_only", arm="nq_macro_wave", m1_expert="none", regime_prior_mode="jm_bear"),
        AblationConfig("B3_m1_jm_prior35_only", arm="nq_macro_wave", m1_expert="none", regime_prior_mode="jm_bear_thresh35"),
        AblationConfig("B4_m1_blend_prior_only", arm="nq_macro_wave", m1_expert="none", regime_prior_mode="blend50"),
        AblationConfig("B_m1_full_rsz_jmbear", arm="nq_macro_wave", m1_expert="rsz", regime_prior_mode="jm_bear"),
        AblationConfig("B_m1_full_rsz_blend", arm="nq_macro_wave", m1_expert="rsz", regime_prior_mode="blend50"),
        AblationConfig("B_m1_full_ridge_jmbear", arm="nq_macro_wave", m1_expert="ridge", regime_prior_mode="jm_bear"),
        AblationConfig("C1_m3_ridge_macro", arm="nq_macro_wave", m3_expert="ridge"),
        AblationConfig("C2_m3_rsz_macro", arm="nq_macro_wave", m3_expert="rsz"),
        AblationConfig("D1_m1_rsz_jmbear_m3_ridge", arm="nq_macro_wave", m1_expert="rsz", regime_prior_mode="jm_bear", m3_expert="ridge"),
        AblationConfig("D2_m1_rsz_jmbear_m3_rsz", arm="nq_macro_wave", m1_expert="rsz", regime_prior_mode="jm_bear", m3_expert="rsz"),
        # Pure-NQ offline arm ablations
        AblationConfig("P_A_baseline_pure", arm="nq_pure_wave"),
        AblationConfig("P_B_jmbear_pure", arm="nq_pure_wave", regime_prior_mode="jm_bear"),
        AblationConfig("P_C1_m3_ridge_pure", arm="nq_pure_wave", m3_expert="ridge"),
        AblationConfig("P_C2_m3_rsz_pure", arm="nq_pure_wave", m3_expert="rsz"),
    ]

    labels_by_h = {h: matured_labels(market, h).to_numpy(dtype=float) for h in (1, 5, 21)}

    # Deduplicate jobs that are identical for h != 21 (regime_prior_mode only applies to h == 21)
    h21_only_names = {
        "B2_m1_jm_prior_only",
        "B3_m1_jm_prior35_only",
        "B4_m1_blend_prior_only",
        "B_m1_full_rsz_jmbear",
        "B_m1_full_rsz_blend",
        "P_B_jmbear_pure",
    }
    jobs: list[tuple[int, AblationConfig]] = []
    for h in (1, 5, 21):
        for cfg in configs:
            if h != 21 and cfg.name in h21_only_names:
                continue
            jobs.append((h, cfg))

    shared = {
        "market": market,
        "features": features,
        "peer_cache": peer_cache,
        "avail_ns": avail_ns,
        "labels_by_h": labels_by_h,
        "dev_first": dev_first,
        "dev_last": dev_last,
        "holdout_first": holdout_first,
        "last_origin": last_origin,
    }
    n_workers = min(len(jobs), max(1, (os.cpu_count() or 4) - 1))
    print(f"Running {len(jobs)} ablation jobs across {n_workers} processes...", flush=True)

    results: dict[tuple[int, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(shared,)) as pool:
        futs = {pool.submit(_run_one_worker, job): job for job in jobs}
        done = 0
        for fut in as_completed(futs):
            h, cname, m_dev, m_ho, dt = fut.result()
            results[(h, cname)] = (m_dev, m_ho)
            done += 1
            print(f"  [{done:2d}/{len(jobs)}] h={h:2d} {cname:28s} ({dt:.1f}s)", flush=True)

    for h in (1, 5, 21):
        print(f"\n================ HORIZON h={h} ================")
        base_macro = results[(h, "A_baseline_macro")]
        base_pure = results[(h, "P_A_baseline_pure")]
        for cfg in configs:
            key = (h, cfg.name)
            if key not in results:
                continue
            m_dev, m_ho = results[key]
            ref_dev, ref_ho = base_pure if cfg.arm == "nq_pure_wave" else base_macro
            db_dev = m_dev["brier"] - ref_dev["brier"]
            db_ho = m_ho["brier"] - ref_ho["brier"]
            print(f"  {cfg.name:28s}")
            print(f"    DEV: {_fmt_metrics(m_dev)}  (dBrier={db_dev:+.5f})")
            print(f"    HO : {_fmt_metrics(m_ho)}  (dBrier={db_ho:+.5f})")

    print(f"\nTotal ablation wall time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
