"""NQ-specific causal multi-expert directional, barrier-risk, meta-filter, and CQR/ACI interval models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier

from ..barrier_risk import (
    AsymmetricBarrierRiskModel,
    BARRIER_CORE_FEATURES,
    BARRIER_EXTRA_FEATURES,
    fit_asymmetric_barrier_model,
)
from ..calibration import (
    MonotonicShrinkageCalibrator,
    NAT_NS,
    compute_afml_sample_weights,
    compute_holding_period_low_returns,
    compute_triple_barrier_labels,
    confidence_tier,
    conformal_quantile,
    dmspe_combine_probabilities,
    matured_label_mask,
    parse_avail_ns,
    prior_adjusted_probabilities,
    regularized_horizon_prior,
    weighted_quantiles,
)
from ..nq_context import (
    OPTIONAL_MICRO_DEALER_FEATURES,
    PANEL_FEATURES,
    build_panel_feature_matrix,
    build_peer_panel_frames,
)
from ..regime import OnlineOrthogonalizer
from .features import (
    ALL_WAVE_FEATURES,
    CORE_CTX_WAVE_COLS,
    CORE_PURE_WAVE_COLS,
)

NQ_WAVE_ARMS: tuple[str, ...] = ("nq_pure_wave", "nq_macro_wave")

_AFML_HALF_LIFE: dict[int, float] = {1: 756.0, 5: 1260.0, 21: 1764.0}
_LAMBDA_BASE: dict[int, float] = {1: 100.0, 5: 180.0, 21: 320.0}
_INTERVAL_HALF_LIFE: dict[int, float] = {1: 504.0, 5: 630.0, 21: 756.0}
_INTERVAL_CAL_TARGET: dict[int, int] = {1: 252, 5: 378, 21: 504}

_H1_MICRO_COLS: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "close_loc",
    "upper_wick",
    "lower_wick",
    "vol_ratio_5_20",
    "downside_vol_20",
    "short_term_inversion_l1",
    "vxn_chg5_l1",
    "nq_es_ret5",
)

# Short-horizon full-27y Overnight/RTH behavioral proxy subset verified positive on h=1 Dev+Holdout.
_H1_OVERNIGHT_RTH_COLS: tuple[str, ...] = (
    "overnight_ret_1",
    "rth_ret_1",
    "ov_rth_tug_5",
    "gap_fade_quadrant",
    "gap_fade_5",
    "rth_body_efficiency",
    "overnight_var_share_20",
    "nq_es_ov_spread_5",
)

_H1_SPOT_OVERNIGHT_RTH_COLS: tuple[str, ...] = (
    "spot_overnight_ret_1",
    "spot_rth_ret_1",
    "spot_ov_rth_tug_5",
    "spot_gap_fade_quadrant",
    "spot_gap_fade_5",
    "spot_rth_body_efficiency",
    "spot_overnight_var_share_20",
    "nq_es_ov_spread_5",
)

_H5_OVERNIGHT_RTH_COLS: tuple[str, ...] = _H1_OVERNIGHT_RTH_COLS + ("ov_rth_tug_20",)
_H5_SPOT_OVERNIGHT_RTH_COLS: tuple[str, ...] = _H1_SPOT_OVERNIGHT_RTH_COLS + ("spot_ov_rth_tug_20",)

_ORTHO_RIDGE_LAM: float = 25.0

_BARRIER_RISK_COLS: tuple[str, ...] = (
    "p_stress",
    "gk_vol_20",
    "vol_ratio_5_20",
    "downside_vol_20",
    "ch_breakdown_di",
    "skew_x_inversion_l1",
    "short_term_inversion_l1",
    "hy_oas_z60_l1",
    "hy_oas_chg20_l1",
    "us10y_z60_l1",
    "vrp_vxn_var_l1",
)

_BARRIER_RISK_SIGNS: dict[str, int] = {
    "p_stress": 1,
    "vol_ratio_5_20": 1,
    "downside_vol_20": 1,
    "ch_breakdown_di": -1,
    "skew_x_inversion_l1": 1,
    "short_term_inversion_l1": 1,
    "hy_oas_z60_l1": 1,
    "hy_oas_chg20_l1": 1,
    "us10y_z60_l1": 1,
}

_RSZ_BASE_SIGNS: dict[str, int] = {
    "skew_x_inversion_l1": -1,
    "hy_oas_chg20_l1": -1,
    "hy_oas_z60_l1": -1,
    "us10y_z60_l1": -1,
}

_BARRIER_PT_MULT: float = 1.35
_BARRIER_SL_MULT: float = 1.10


def _segment_pair_equal(seg: np.ndarray, h: int) -> np.ndarray:
    """Return boolean array indicating seg[t] == seg[t + h] with non-missing values."""
    s0 = seg[: len(seg) - h]
    s1 = seg[h:]
    not_na = pd.notna(s0) & pd.notna(s1)
    if seg.dtype == object:
        eq = np.fromiter(
            (bool(a == b) if ok else False for a, b, ok in zip(s0.tolist(), s1.tolist(), not_na.tolist())),
            dtype=bool,
            count=len(s0),
        )
        return eq
    return not_na & (s0 == s1)


def _compute_segmented_forward_returns(
    frame: pd.DataFrame,
    horizons: tuple[int, ...],
) -> dict[int, np.ndarray]:
    c_col = "index_close" if "index_close" in frame.columns else "close"
    close = pd.to_numeric(frame[c_col], errors="coerce").to_numpy(dtype=float)
    seg = frame["segment"].to_numpy() if "segment" in frame.columns else None
    n = len(close)
    ret_by_h: dict[int, np.ndarray] = {}
    for h in horizons:
        h_int = int(h)
        y_p = np.full(n, np.nan, dtype=float)
        if n > h_int:
            c0 = close[: n - h_int]
            c1 = close[h_int:]
            valid = np.isfinite(c0) & np.isfinite(c1) & (c0 > 0.0)
            if seg is not None:
                valid &= _segment_pair_equal(seg, h_int)
            y_p[: n - h_int] = np.where(valid, c1 / np.where(valid, c0, 1.0) - 1.0, np.nan)
        ret_by_h[h_int] = y_p
    return ret_by_h


@dataclass
class PeerPanelCache:
    """Precomputed strictly causal index & peer panel arrays for fast walk-forward slicing."""

    nq_panel: np.ndarray
    peers: list[tuple[np.ndarray, np.ndarray | None, dict[int, np.ndarray]]] = field(default_factory=list)
    nq_ret_by_h: dict[int, np.ndarray] = field(default_factory=dict)


def build_peer_panel_cache(
    market: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 21),
    *,
    context_dir: Path | str | None = None,
) -> PeerPanelCache:
    """Precompute NQ and CME/CBOT peer (ES, YM, RTY) causal panel matrices aligned to market."""
    nq_panel_df = build_panel_feature_matrix(market)
    nq_panel = nq_panel_df[list(PANEL_FEATURES)].to_numpy(dtype=float)
    nq_ret_by_h = _compute_segmented_forward_returns(market, horizons)

    peer_frames = build_peer_panel_frames(market, context_dir=context_dir)
    peers: list[tuple[np.ndarray, np.ndarray | None, dict[int, np.ndarray]]] = []
    for sym in ("ES", "YM", "RTY"):
        pf = peer_frames.get(sym)
        if pf is None or pf.empty:
            continue
        x_peer = build_panel_feature_matrix(pf)[list(PANEL_FEATURES)].to_numpy(dtype=float)
        ret_by_h = _compute_segmented_forward_returns(pf, horizons)
        peer_avail_ns = parse_avail_ns(pf["available_at"]) if "available_at" in pf else None
        peers.append((x_peer, peer_avail_ns, ret_by_h))
    return PeerPanelCache(nq_panel=nq_panel, peers=peers, nq_ret_by_h=nq_ret_by_h)


@dataclass
class _RszExpert:
    cols: tuple[int, ...]
    mu: np.ndarray
    sd: np.ndarray
    beta: np.ndarray
    score_mu: float
    score_sd: float
    cal_mu: float
    cal_sd: float

    def predict_z(self, x: np.ndarray) -> np.ndarray:
        sub = x[:, self.cols]
        if self.score_sd < 1e-8 or self.cal_sd < 1e-8:
            return np.zeros(len(x), dtype=float)
        z = np.clip(
            np.where(np.isfinite(sub), (sub - self.mu[None, :]) / self.sd[None, :], 0.0),
            -4.0,
            4.0,
        )
        raw = np.clip(((z @ self.beta) - self.score_mu) / self.score_sd, -4.0, 4.0)
        return np.clip((raw - self.cal_mu) / self.cal_sd, -4.0, 4.0)


@dataclass
class _RidgeExpert:
    cols: tuple[int, ...] | None
    med: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    beta: np.ndarray
    score_sd: float
    cal_mu: float
    cal_sd: float

    def predict_raw_unit(self, sub: np.ndarray) -> np.ndarray:
        if self.score_sd < 1e-8:
            return np.zeros(len(sub), dtype=float)
        xf = np.where(np.isfinite(sub), sub, self.med[None, :])
        z = np.clip((xf - self.mu[None, :]) / self.sd[None, :], -4.0, 4.0)
        return np.clip((z @ self.beta) / self.score_sd, -4.0, 4.0)

    def predict_z(self, x: np.ndarray) -> np.ndarray:
        if self.score_sd < 1e-8 or self.cal_sd < 1e-8:
            return np.zeros(len(x), dtype=float)
        sub = x if self.cols is None else x[:, self.cols]
        raw = self.predict_raw_unit(sub)
        return np.clip((raw - self.cal_mu) / self.cal_sd, -4.0, 4.0)


@dataclass
class _RegimeDualExpert:
    calm: _RidgeExpert
    stress: _RidgeExpert
    stress_col: int
    cal_mu: float
    cal_sd: float

    def predict_z(self, x: np.ndarray) -> np.ndarray:
        if self.cal_sd < 1e-8:
            return np.zeros(len(x), dtype=float)
        jm = np.where(np.isfinite(x[:, self.stress_col]), np.clip(x[:, self.stress_col], 0.0, 1.0), 0.35)
        sub_c = x[:, self.calm.cols] if self.calm.cols is not None else x
        sub_s = x[:, self.stress.cols] if self.stress.cols is not None else x
        raw = (1.0 - jm) * self.calm.predict_raw_unit(sub_c) + jm * self.stress.predict_raw_unit(sub_s)
        return np.clip((raw - self.cal_mu) / self.cal_sd, -4.0, 4.0)


@dataclass
class _GbdtWaveExpert:
    cols: tuple[int, ...]
    all_nan_mask: np.ndarray
    model: HistGradientBoostingClassifier
    cal_mu: float
    cal_sd: float

    def predict_z(self, x: np.ndarray) -> np.ndarray:
        if self.cal_sd < 1e-8:
            return np.zeros(len(x), dtype=float)
        sub = x[:, self.cols]
        if self.all_nan_mask.any():
            sub = sub.copy()
            sub[:, self.all_nan_mask] = 0.0
        probs = np.clip(self.model.predict_proba(sub)[:, 1], 1e-4, 1.0 - 1e-4)
        raw = logit(probs)
        return np.clip((raw - self.cal_mu) / self.cal_sd, -4.0, 4.0)


def _fit_rsz_expert(
    x_full: np.ndarray,
    cols: tuple[int, ...],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    cal_idx: np.ndarray,
    shrink_lam: float,
    sign_constraints: Sequence[int] | None = None,
) -> tuple[_RszExpert, np.ndarray]:
    if sign_constraints is not None and len(sign_constraints) != len(cols):
        raise ValueError("sign_constraints length must match cols")
    x_tr = x_full[tr_idx][:, cols]
    x_ca = x_full[cal_idx][:, cols]
    w_sum = float(np.sum(sw)) + 1e-12
    p0 = float(np.clip(np.sum(sw * y_tr) / w_sum, 1e-4, 1.0 - 1e-4))
    y_c = y_tr - p0
    var_y = max(p0 * (1.0 - p0), 0.05)

    fin = np.isfinite(x_tr)
    w_col = np.where(fin, sw[:, None], 0.0)
    w_col_sum = np.sum(w_col, axis=0)
    min_obs = min(80.0, max(15.0, 0.25 * len(tr_idx)))
    valid = w_col_sum >= min_obs

    x_zero = np.where(fin, x_tr, 0.0)
    mu = np.divide(np.sum(w_col * x_zero, axis=0), np.maximum(w_col_sum, 1e-12))
    dx = np.where(fin, x_tr - mu[None, :], 0.0)
    var = np.divide(np.sum(w_col * dx * dx, axis=0), np.maximum(w_col_sum, 1e-12))
    sd = np.where(var > 1e-10, np.sqrt(var), 1.0)
    if len(y_tr) == 0 or float(np.sum(sw)) <= 0.0 or float(np.ptp(y_tr)) < 1e-12:
        exp = _RszExpert(cols, mu, sd, np.zeros(len(cols), dtype=float), 0.0, 0.0, 0.0, 0.0)
        return exp, np.zeros(len(cal_idx), dtype=float)

    z_tr = np.clip(np.where(fin, dx / sd[None, :], 0.0), -4.0, 4.0)
    num = np.sum(w_col * z_tr * y_c[:, None], axis=0)
    den = var_y * np.sum(w_col * z_tr * z_tr, axis=0) + shrink_lam
    beta = np.where(valid, num / den, 0.0)
    if sign_constraints is not None:
        signs = np.asarray(sign_constraints, dtype=int)
        beta = np.where(
            signs > 0,
            np.maximum(beta, 0.0),
            np.where(signs < 0, np.minimum(beta, 0.0), beta),
        )

    s_tr = z_tr @ beta
    s_mu = float(np.average(s_tr, weights=sw))
    s_sd = float(np.sqrt(np.average((s_tr - s_mu) ** 2, weights=sw)))
    if s_sd < 1e-8:
        exp = _RszExpert(cols, mu, sd, beta, 0.0, 0.0, 0.0, 0.0)
        return exp, np.zeros(len(cal_idx), dtype=float)

    if len(cal_idx) == 0:
        return _RszExpert(cols, mu, sd, beta, s_mu, s_sd, 0.0, 0.0), np.zeros(0, dtype=float)

    z_ca = np.clip(
        np.where(np.isfinite(x_ca), (x_ca - mu[None, :]) / sd[None, :], 0.0),
        -4.0,
        4.0,
    )
    raw_ca = np.clip(((z_ca @ beta) - s_mu) / s_sd, -4.0, 4.0)
    c_mu = float(np.mean(raw_ca))
    c_sd = float(np.std(raw_ca))
    if not math.isfinite(c_sd) or c_sd < 1e-8:
        c_mu_safe = c_mu if math.isfinite(c_mu) else 0.0
        exp = _RszExpert(cols, mu, sd, beta, s_mu, s_sd, c_mu_safe, 0.0)
        return exp, np.zeros(len(cal_idx), dtype=float)
    z_cal_out = np.clip((raw_ca - c_mu) / c_sd, -4.0, 4.0)
    return _RszExpert(cols, mu, sd, beta, s_mu, s_sd, c_mu, c_sd), z_cal_out


def _fit_ridge_core(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    x_ca: np.ndarray,
    lam: float,
    cols: tuple[int, ...] | None,
) -> tuple[_RidgeExpert, np.ndarray, np.ndarray]:
    if len(y_tr) == 0 or float(np.sum(sw)) <= 0.0 or float(np.ptp(y_tr)) < 1e-12:
        d = x_tr.shape[1]
        z_zero = np.zeros(len(x_ca), dtype=float)
        return (
            _RidgeExpert(
                cols,
                np.zeros(d, dtype=float),
                np.zeros(d, dtype=float),
                np.ones(d, dtype=float),
                np.zeros(d, dtype=float),
                0.0,
                0.0,
                0.0,
            ),
            z_zero,
            z_zero,
        )
    all_nan = ~np.isfinite(x_tr).any(axis=0)
    x_tr_clean = x_tr.copy()
    if all_nan.any():
        x_tr_clean[:, all_nan] = 0.0
    med = np.nanmedian(x_tr_clean, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    xf = np.where(np.isfinite(x_tr), x_tr, med[None, :])
    mu = np.average(xf, axis=0, weights=sw)
    sd = np.sqrt(np.average((xf - mu[None, :]) ** 2, axis=0, weights=sw))
    sd = np.where(sd > 1e-8, sd, 1.0)
    z_tr = np.clip((xf - mu[None, :]) / sd[None, :], -4.0, 4.0)

    p0 = float(np.average(y_tr, weights=sw))
    yc = y_tr - p0
    d = z_tr.shape[1]
    a_mat = (z_tr.T * sw) @ z_tr
    a_mat[np.arange(d), np.arange(d)] += lam
    b_vec = (z_tr.T * sw) @ yc
    try:
        beta = np.linalg.solve(a_mat, b_vec)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(a_mat, b_vec, rcond=None)[0]

    s_tr = z_tr @ beta
    s_sd = float(np.sqrt(np.average(s_tr * s_tr, weights=sw)))
    if not math.isfinite(s_sd) or s_sd < 1e-8 or len(x_ca) == 0:
        z_zero = np.zeros(len(x_ca), dtype=float)
        return _RidgeExpert(cols, med, mu, sd, beta, 0.0, 0.0, 0.0), z_zero, z_zero

    z_ca = np.clip((np.where(np.isfinite(x_ca), x_ca, med[None, :]) - mu[None, :]) / sd[None, :], -4.0, 4.0)
    raw_ca = np.clip((z_ca @ beta) / s_sd, -4.0, 4.0)
    c_mu = float(np.mean(raw_ca))
    c_sd = float(np.std(raw_ca))
    valid_c = math.isfinite(c_sd) and c_sd >= 1e-8
    c_mu_safe = c_mu if math.isfinite(c_mu) else 0.0
    z_cal_out = np.clip((raw_ca - c_mu_safe) / c_sd, -4.0, 4.0) if valid_c else np.zeros(len(x_ca), dtype=float)
    return _RidgeExpert(cols, med, mu, sd, beta, s_sd, c_mu_safe, c_sd if valid_c else 0.0), raw_ca, z_cal_out


def _rsz_sign_constraints(columns: tuple[str, ...], cols: tuple[int, ...], horizon: int) -> tuple[int, ...]:
    signs: list[int] = []
    for idx in cols:
        name = columns[idx]
        if name == "vrp_vxn_var_l1" and horizon >= 5:
            signs.append(1)
        else:
            signs.append(_RSZ_BASE_SIGNS.get(name, 0))
    return tuple(signs)


@dataclass
class _OrthoRszExpert:
    """Strictly causal orthogonalized RSZ expert (projects extra block orthogonal to base block)."""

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


def _fit_ortho_rsz_expert(
    x_arm: np.ndarray,
    base_cols: tuple[int, ...],
    extra_cols: tuple[int, ...],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    eval_idx: np.ndarray,
    shrink_lam: float,
    *,
    ortho_lam: float = _ORTHO_RIDGE_LAM,
    sign_constraints: Sequence[int] | None = None,
    min_finite_rows: int = 60,
) -> tuple[_OrthoRszExpert | None, np.ndarray | None]:
    if not extra_cols or not base_cols or len(tr_idx) == 0:
        return None, None
    xe_tr = x_arm[tr_idx][:, extra_cols]
    if int(np.max(np.sum(np.isfinite(xe_tr), axis=0), initial=0)) < min_finite_rows:
        return None, None
    xb_tr = x_arm[tr_idx][:, base_cols]
    ortho = OnlineOrthogonalizer().fit(xb_tr, xe_tr, sample_weight=sw, ridge_lam=ortho_lam)
    res_tr = np.where(np.isfinite(xe_tr), ortho.transform(xb_tr, xe_tr), np.nan)
    xb_ev = x_arm[eval_idx][:, base_cols]
    xe_ev = x_arm[eval_idx][:, extra_cols]
    res_ev = np.where(np.isfinite(xe_ev), ortho.transform(xb_ev, xe_ev), np.nan)
    n_tr = len(tr_idx)
    n_ev = len(eval_idx)
    stacked = np.vstack([res_tr, res_ev])
    local_cols = tuple(range(len(extra_cols)))
    inner, z_ev = _fit_rsz_expert(
        stacked,
        local_cols,
        np.arange(n_tr),
        y_tr,
        sw,
        np.arange(n_tr, n_tr + n_ev),
        shrink_lam,
        sign_constraints=sign_constraints,
    )
    if inner.score_sd < 1e-8 or inner.cal_sd < 1e-8:
        return None, None
    return _OrthoRszExpert(base_cols, extra_cols, ortho, inner), z_ev


@dataclass
class NqBarrierRiskModel:
    """Strictly causal downside stop-barrier breach probability model."""

    horizon: int
    sl_mult: float
    pt_mult: float
    risk_cols: tuple[int, ...]
    expert: _RszExpert | _RidgeExpert
    calibrator: MonotonicShrinkageCalibrator
    prior_breach: float
    elevated_threshold: float = 0.30
    moderate_threshold: float = 0.15
    cal_elevated_precision: float | None = None
    cal_elevated_recall: float | None = None
    cal_alert_rate: float | None = None

    def classify_risk_tier(self, prob: float) -> str:
        """Classify a downside breach probability into 'low', 'moderate', or 'high'."""
        p = float(prob)
        if not math.isfinite(p):
            return "low"
        if p >= self.elevated_threshold:
            return "high"
        if p >= self.moderate_threshold:
            return "moderate"
        return "low"

    def predict_proba(self, x_arm: np.ndarray) -> np.ndarray:
        z = self.expert.predict_z(x_arm)
        pl = float(logit(np.clip(self.prior_breach, 1e-4, 1.0 - 1e-4)))
        raw_p = expit(np.clip(pl + 0.12 * z, -12.0, 12.0))
        return self.calibrator.predict_proba(raw_p)


@dataclass
class NqMetaFilterModel:
    """Second-stage selective-action meta-confidence filter calibrated on direction hits."""

    calibrator: MonotonicShrinkageCalibrator
    q50_conf: float
    q70_conf: float
    degree_align_col: int | None = None
    vol_ratio_col: int | None = None
    barrier_hedge_threshold: float = 0.45
    min_action_edge: float = 0.03
    use_edge_fallback: bool = False

    def _is_collapsed(self) -> bool:
        return (
            bool(self.use_edge_fallback)
            or float(self.calibrator.slope) <= 1e-6
            or abs(float(self.q70_conf) - float(self.q50_conf)) < 1e-4
        )

    def score_meta(
        self,
        p_up: np.ndarray,
        expert_disagreement: np.ndarray,
        x_arm: np.ndarray,
    ) -> np.ndarray:
        p_arr = np.asarray(p_up, dtype=float).reshape(-1)
        dis = np.asarray(expert_disagreement, dtype=float).reshape(-1)
        n = p_arr.size
        if self.degree_align_col is not None and x_arm.shape[1] > self.degree_align_col:
            da_raw = x_arm[:, self.degree_align_col]
            abs_da = np.where(np.isfinite(da_raw), np.abs(da_raw), 0.0)
        else:
            abs_da = np.zeros(n, dtype=float)
        if self.vol_ratio_col is not None and x_arm.shape[1] > self.vol_ratio_col:
            vr_raw = x_arm[:, self.vol_ratio_col]
            vol_ratio = np.where(np.isfinite(vr_raw), vr_raw, 1.0)
        else:
            vol_ratio = np.ones(n, dtype=float)
        dis_clean = np.where(np.isfinite(dis), np.maximum(dis, 0.0), 0.0)
        p_clean = np.where(np.isfinite(p_arr), np.clip(p_arr, 0.0, 1.0), 0.5)
        return (
            2.4 * np.abs(p_clean - 0.5)
            - 0.18 * dis_clean
            + 0.10 * abs_da
            - 0.10 * np.maximum(vol_ratio - 1.35, 0.0)
        )

    def predict_meta_with_tiers(
        self,
        probs: np.ndarray,
        z_std: np.ndarray,
        x_arm: np.ndarray,
        barrier_probs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[str], list[str], list[str]]:
        """Predict non-collapsible meta confidence, selective actions, confidence tiers, and rank tiers."""
        p_arr = np.asarray(probs, dtype=float).reshape(-1)
        p_clean = np.where(np.isfinite(p_arr), np.clip(p_arr, 0.0, 1.0), 0.5)
        collapsed = self._is_collapsed()

        if collapsed:
            meta_conf = 0.5 + np.abs(p_clean - 0.5)
            eff_q50 = max(float(self.q50_conf), 0.53) if self.use_edge_fallback else 0.53
            eff_q70 = (
                max(float(self.q70_conf), eff_q50 + 0.01, 0.55)
                if self.use_edge_fallback
                else max(eff_q50 + 0.01, 0.55)
            )
        else:
            s_meta = self.score_meta(p_arr, z_std, x_arm)
            meta_conf = self.calibrator.predict_proba(s_meta)
            eff_q50 = float(self.q50_conf)
            eff_q70 = max(float(self.q70_conf), eff_q50 + 0.005)

        if barrier_probs is not None:
            breach_arr = np.asarray(barrier_probs, dtype=float).reshape(-1)
        else:
            breach_arr = np.full(p_arr.size, np.nan, dtype=float)

        actions: list[str] = []
        tiers: list[str] = []
        rank_tiers: list[str] = []
        for i in range(p_arr.size):
            mc = float(meta_conf[i])
            pi = float(p_arr[i])
            edge = abs(pi - 0.5) if math.isfinite(pi) else 0.0
            bi = float(breach_arr[i]) if i < breach_arr.size else math.nan
            if mc >= eff_q50 and edge >= self.min_action_edge:
                actions.append("act_long" if pi >= 0.5 else "act_short")
            elif math.isfinite(bi) and bi >= self.barrier_hedge_threshold:
                actions.append("hedge_downside_risk")
            else:
                actions.append("abstain")
            tiers.append(confidence_tier(pi))
            if edge >= 0.05 and mc > eff_q70:
                rank_tiers.append("top30")
            elif edge >= 0.03 and mc >= eff_q50:
                rank_tiers.append("top50")
            else:
                rank_tiers.append("bottom50")
        return meta_conf, actions, tiers, rank_tiers

    def predict_meta(
        self,
        p_up: np.ndarray,
        expert_disagreement: np.ndarray,
        x_arm: np.ndarray,
        p_downside_breach: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[str], list[str]]:
        meta_conf, actions, tiers, _ = self.predict_meta_with_tiers(
            p_up, expert_disagreement, x_arm, barrier_probs=p_downside_breach
        )
        return meta_conf, actions, tiers


@dataclass
class NqWaveEnsembleClassifier:
    """Multi-expert standardized z-combination classifier compatible with sklearn `.predict_proba`."""

    experts: list[Any]
    panel_expert: _RidgeExpert | None
    prior_up: float
    expert_weights: tuple[float, ...] = ()
    regime_prior: tuple[float, float, int] | None = None
    regime_base_prior: float | None = None
    barrier_model: NqBarrierRiskModel | AsymmetricBarrierRiskModel | None = None
    meta_model: NqMetaFilterModel | None = None

    def score_z_and_disagreement(
        self,
        x_arm: np.ndarray,
        x_panel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        parts: list[np.ndarray] = [exp.predict_z(x_arm) for exp in self.experts]
        has_panel = self.panel_expert is not None and x_panel is not None
        if has_panel:
            parts.append(self.panel_expert.predict_z(x_panel))
        n = len(x_arm)
        if not parts:
            zeros = np.zeros(n, dtype=float)
            return zeros, zeros.copy()

        k = len(parts)
        if len(self.expert_weights) == k:
            w = np.asarray(self.expert_weights, dtype=float)
        elif self.panel_expert is not None and not has_panel and len(self.expert_weights) == k + 1:
            w = np.asarray(self.expert_weights[:k], dtype=float)
        else:
            w = np.ones(k, dtype=float)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            w = np.full(k, 1.0 / float(k), dtype=float)
        else:
            w = w / w_sum

        z_mat = np.vstack(parts)  # (k, n)
        z_comb = w @ z_mat
        diff = z_mat - z_comb[None, :]
        z_var = np.maximum(w @ (diff * diff), 0.0)
        z_std = np.sqrt(z_var)
        return z_comb, z_std

    def score_z(self, x_arm: np.ndarray, x_panel: np.ndarray | None = None) -> np.ndarray:
        z_comb, _ = self.score_z_and_disagreement(x_arm, x_panel=x_panel)
        return z_comb

    def predict_proba_and_disagreement(
        self,
        x_arm: np.ndarray,
        x_panel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        z_comb, z_std = self.score_z_and_disagreement(x_arm, x_panel=x_panel)
        pl = float(logit(np.clip(self.prior_up, 1e-4, 1.0 - 1e-4)))
        p1 = expit(np.clip(pl + 0.12 * z_comb, -12.0, 12.0))
        return np.column_stack([1.0 - p1, p1]), z_std

    def predict_proba(self, x_arm: np.ndarray, x_panel: np.ndarray | None = None) -> np.ndarray:
        probs, _ = self.predict_proba_and_disagreement(x_arm, x_panel=x_panel)
        return probs

    def apply_regime_prior(self, calibrated_probs: np.ndarray, x_arm: np.ndarray) -> np.ndarray:
        """Apply causal h == 21 conditional regime prior logit offset after base calibration."""
        probs = np.asarray(calibrated_probs, dtype=float).reshape(-1)
        if self.regime_prior is None or probs.size == 0:
            return probs
        calm_prior, stress_prior, stress_col = self.regime_prior
        if stress_col < 0 or stress_col >= x_arm.shape[1]:
            return probs
        base_prior = self.regime_base_prior if self.regime_base_prior is not None else self.prior_up
        base_logit = float(logit(np.clip(base_prior, 1e-5, 1.0 - 1e-5)))
        raw_ps = x_arm[:, stress_col]
        finite_ps = np.isfinite(raw_ps)
        p_s = np.where(finite_ps, np.clip(raw_ps, 0.0, 1.0), 0.0)
        cond_prior = np.clip((1.0 - p_s) * calm_prior + p_s * stress_prior, 1e-5, 1.0 - 1e-5)
        delta_logit = np.where(finite_ps, logit(cond_prior) - base_logit, 0.0)
        base_cal_logit = logit(np.clip(probs, 1e-6, 1.0 - 1e-6))
        shifted = expit(np.clip(base_cal_logit + delta_logit, -12.0, 12.0))
        return np.clip(shifted, 1e-15, 1.0 - 1e-15)


@dataclass
class NqIntervalModel:
    """Volatility-scaled weighted empirical quantiles + purged Split-CQR nonconformity scores."""

    horizon: int
    use_implied_vol: bool
    q10_norm: float
    q50_norm: float
    q90_norm: float
    cal_scores_sym: np.ndarray
    q10_eps: float | None = None
    q90_eps: float | None = None
    eps_grid_probs: np.ndarray | None = None
    eps_quantile_grid: np.ndarray | None = None
    q20_low_norm: float | None = None
    cal_scores_path_low: np.ndarray | None = None

    def conditional_median_norm(self, p_up: np.ndarray | float) -> np.ndarray:
        """Compute direction-coherent normalized median mu(p) = -Q_eps(1 - p) with mu(0.5) == 0."""
        p_arr = np.asarray(p_up, dtype=np.float64)
        orig_shape = p_arr.shape
        p_flat = p_arr.reshape(-1)
        p_clean = np.where(np.isfinite(p_flat), p_flat, 0.5)
        p_clip = np.clip(p_clean, 0.02, 0.98)
        q_prob = 1.0 - p_clip

        if (
            self.eps_grid_probs is not None
            and self.eps_quantile_grid is not None
            and len(self.eps_grid_probs) >= 3
            and len(self.eps_grid_probs) == len(self.eps_quantile_grid)
        ):
            mu = -np.interp(q_prob, self.eps_grid_probs, self.eps_quantile_grid)
        else:
            from scipy.stats import norm

            spread = max(float(self.q90_norm - self.q10_norm) / (2.0 * 1.2815515655446004), 1e-6)
            mu = spread * norm.ppf(p_clip)

        mu = np.where(np.abs(p_clean - 0.5) <= 1e-15, 0.0, mu)
        return mu.reshape(orig_shape)

    def predict_interval_returns(
        self,
        scale: np.ndarray | float,
        p_up: np.ndarray | float | None = None,
        pad_norm: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict direction-coherent (q10_ret, q50_ret, q90_ret) with guaranteed q10 <= q50 <= q90."""
        scale_arr = np.asarray(scale, dtype=np.float64)
        s = np.where(np.isfinite(scale_arr) & (scale_arr > 0.0), scale_arr, 0.0)

        if p_up is None:
            mu_norm = np.asarray(float(self.q50_norm), dtype=np.float64)
            base_lo_norm = np.asarray(float(self.q10_norm), dtype=np.float64)
            base_hi_norm = np.asarray(float(self.q90_norm), dtype=np.float64)
        else:
            mu_norm = self.conditional_median_norm(p_up)
            q10_e = float(self.q10_eps) if self.q10_eps is not None else float(self.q10_norm - self.q50_norm)
            q90_e = float(self.q90_eps) if self.q90_eps is not None else float(self.q90_norm - self.q50_norm)
            base_lo_norm = mu_norm + q10_e
            base_hi_norm = mu_norm + q90_e

        if pad_norm is None:
            pad = np.asarray(conformal_quantile(self.cal_scores_sym, 0.20), dtype=np.float64)
        else:
            pad_raw = np.asarray(pad_norm, dtype=np.float64)
            pad = np.where(np.isfinite(pad_raw), pad_raw, 0.0)

        s_b, mu_b, lo_b, hi_b, pad_b = np.broadcast_arrays(s, mu_norm, base_lo_norm, base_hi_norm, pad)
        q50_ret = mu_b * s_b
        q10_ret = np.minimum((lo_b - pad_b) * s_b, q50_ret)
        q90_ret = np.maximum((hi_b + pad_b) * s_b, q50_ret)
        return q10_ret, q50_ret, q90_ret

    def predict_path_low_return(
        self,
        scale: np.ndarray | float,
        q10_terminal_return: np.ndarray | float | None = None,
        alpha: float = 0.20,
    ) -> np.ndarray:
        """Predict one-sided conformal holding-period path-low drawdown bound <= q10_terminal_return."""
        scale_arr = np.asarray(scale, dtype=np.float64)
        s = np.where(np.isfinite(scale_arr) & (scale_arr > 0.0), scale_arr, 0.0)

        if self.q20_low_norm is not None:
            pad_low = (
                conformal_quantile(self.cal_scores_path_low, alpha)
                if self.cal_scores_path_low is not None and len(self.cal_scores_path_low) > 0
                else 0.0
            )
            raw_low_ret = (float(self.q20_low_norm) - float(pad_low)) * s
        else:
            pad_sym = conformal_quantile(self.cal_scores_sym, alpha)
            raw_low_ret = (float(self.q10_norm) - float(pad_sym)) * s

        if q10_terminal_return is not None:
            q10_arr = np.asarray(q10_terminal_return, dtype=np.float64)
            raw_low_ret, q10_b = np.broadcast_arrays(raw_low_ret, q10_arr)
            raw_low_ret = np.where(np.isfinite(q10_b), np.minimum(raw_low_ret, q10_b), raw_low_ret)

        return np.maximum(raw_low_ret, -0.95)


def compute_nq_vol_scale(
    atr_frac: np.ndarray,
    gk_vol_20: np.ndarray,
    vol_ratio_5_20: np.ndarray,
    vxn_daily_vol_l1: np.ndarray | None,
    horizon: int,
    *,
    use_implied_vol: bool,
) -> np.ndarray:
    """Compute strictly PIT conditional volatility scale (HAR realized + optional Lag-1 VXN)."""
    atr_s = np.maximum(np.where(np.isfinite(atr_frac), atr_frac, 0.01), 0.002)
    gk_s = np.where(np.isfinite(gk_vol_20) & (gk_vol_20 > 0.002), gk_vol_20, atr_s)
    vr_s = np.clip(np.where(np.isfinite(vol_ratio_5_20), vol_ratio_5_20, 1.0), 0.5, 2.2)
    fast_s = gk_s * vr_s
    pure_daily = 0.40 * atr_s + 0.35 * gk_s + 0.25 * fast_s
    if not use_implied_vol or vxn_daily_vol_l1 is None:
        return pure_daily * np.sqrt(float(horizon))
    iv_ok = np.isfinite(vxn_daily_vol_l1) & (vxn_daily_vol_l1 > 0.002)
    iv_s = np.where(iv_ok, vxn_daily_vol_l1, pure_daily)
    ctx_daily = np.where(iv_ok, 0.25 * atr_s + 0.15 * gk_s + 0.10 * fast_s + 0.50 * iv_s, pure_daily)
    return ctx_daily * np.sqrt(float(horizon))


def _fit_arm_experts(
    *,
    arm: str,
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
    overnight_idx: tuple[int, ...] = (),
    phase3_idx: tuple[int, ...] = (),
    stress_col: int,
    hl: float,
    lam_r: float,
    min_peer_obs: int = 60,
) -> tuple[list[str], list[Any], _RidgeExpert | None, list[np.ndarray], list[float]]:
    """Fit all directional experts for one arm on a purged training set and evaluate on eval_idx."""
    y_tr_exp = (y[tr_exp_dir] > 0.0).astype(float)
    sw_exp = compute_afml_sample_weights(
        y[tr_exp_dir], atr_frac[tr_exp_dir], horizon, half_life=hl, positions=tr_exp_dir
    )
    w_base_exp = float(np.average(y_tr_exp, weights=sw_exp))
    w_base_roll = (
        float(np.mean(y[tr_roll_dir] > 0.0)) if len(tr_roll_dir) > 0 else w_base_exp
    )

    names: list[str] = []
    experts: list[Any] = []
    z_eval_parts: list[np.ndarray] = []
    base_rates: list[float] = []
    panel_expert: _RidgeExpert | None = None

    if arm == "nq_pure_wave":
        pure_signs = _rsz_sign_constraints(columns, pure_idx, horizon)
        exp_rsz, z_rsz = _fit_rsz_expert(
            x_arm, pure_idx, tr_exp_dir, y_tr_exp, sw_exp, eval_idx, lam_r * 1.5, sign_constraints=pure_signs
        )
        names.append("rsz_pure")
        experts.append(exp_rsz)
        z_eval_parts.append(z_rsz)
        base_rates.append(w_base_exp)

        exp_rw, _, z_rw = _fit_ridge_core(
            x_arm[tr_exp_dir][:, wave_idx], y_tr_exp, sw_exp, x_arm[eval_idx][:, wave_idx], lam_r * 2.0, wave_idx
        )
        names.append("ridge_wave")
        experts.append(exp_rw)
        z_eval_parts.append(z_rw)
        base_rates.append(w_base_exp)

        if horizon == 1 and len(micro_idx) > 0:
            exp_mc, _, z_mc = _fit_ridge_core(
                x_arm[tr_exp_dir][:, micro_idx],
                y_tr_exp,
                sw_exp,
                x_arm[eval_idx][:, micro_idx],
                lam_r * 1.2,
                micro_idx,
            )
            names.append("micro_h1")
            experts.append(exp_mc)
            z_eval_parts.append(z_mc)
            base_rates.append(w_base_exp)

        if horizon <= 5 and len(tr_roll_dir) >= 20 and np.unique(y[tr_roll_dir] > 0.0).size == 2:
            pw_idx = tuple(dict.fromkeys(pure_idx + wave_idx))
            sub_tr = x_arm[tr_roll_dir][:, pw_idx]
            all_nan = ~np.isfinite(sub_tr).any(axis=0)
            if all_nan.any():
                sub_tr = sub_tr.copy()
                sub_tr[:, all_nan] = 0.0
            min_leaf = min(40, max(10, len(tr_roll_dir) // 4))
            gb = HistGradientBoostingClassifier(
                max_iter=50,
                max_leaf_nodes=7,
                min_samples_leaf=min_leaf,
                max_bins=63,
                learning_rate=0.05,
                l2_regularization=5.0,
                early_stopping=False,
                random_state=seed,
            )
            gb.fit(sub_tr, (y[tr_roll_dir] > 0.0).astype(int))
            sub_ca = x_arm[eval_idx][:, pw_idx]
            if all_nan.any():
                sub_ca = sub_ca.copy()
                sub_ca[:, all_nan] = 0.0
            raw_gb = logit(np.clip(gb.predict_proba(sub_ca)[:, 1], 1e-4, 1.0 - 1e-4))
            g_mu, g_sd = float(np.mean(raw_gb)), float(np.std(raw_gb))
            exp_gb = _GbdtWaveExpert(pw_idx, all_nan, gb, g_mu, g_sd if g_sd >= 1e-8 else 0.0)
            names.append("gbdt_wave")
            experts.append(exp_gb)
            z_eval_parts.append(
                np.clip((raw_gb - g_mu) / g_sd, -4.0, 4.0) if g_sd >= 1e-8 else np.zeros(len(eval_idx))
            )
            base_rates.append(w_base_roll)
        else:
            jm_tr = np.where(
                np.isfinite(x_arm[tr_exp_dir, stress_col]), np.clip(x_arm[tr_exp_dir, stress_col], 0.0, 1.0), 0.35
            )
            jm_ca = np.where(
                np.isfinite(x_arm[eval_idx, stress_col]), np.clip(x_arm[eval_idx, stress_col], 0.0, 1.0), 0.35
            )
            mc, rc_ca, _ = _fit_ridge_core(
                x_arm[tr_exp_dir][:, pure_idx],
                y_tr_exp,
                sw_exp * (0.15 + 0.85 * (1.0 - jm_tr)),
                x_arm[eval_idx][:, pure_idx],
                lam_r * 2.0,
                pure_idx,
            )
            ms, rs_ca, _ = _fit_ridge_core(
                x_arm[tr_exp_dir][:, pure_idx],
                y_tr_exp,
                sw_exp * (0.15 + 0.85 * jm_tr),
                x_arm[eval_idx][:, pure_idx],
                lam_r * 2.0,
                pure_idx,
            )
            raw_reg = (1.0 - jm_ca) * rc_ca + jm_ca * rs_ca
            r_mu, r_sd = float(np.mean(raw_reg)), float(np.std(raw_reg))
            names.append("regime_dual")
            experts.append(_RegimeDualExpert(mc, ms, stress_col, r_mu, r_sd if r_sd >= 1e-8 else 0.0))
            z_eval_parts.append(
                np.clip((raw_reg - r_mu) / r_sd, -4.0, 4.0) if r_sd >= 1e-8 else np.zeros(len(eval_idx))
            )
            base_rates.append(w_base_exp)

    else:  # arm == "nq_macro_wave"
        core_idx = tuple(dict.fromkeys(pure_idx + ctx_idx))
        core_signs = _rsz_sign_constraints(columns, core_idx, horizon)

        exp_rsz, z_rsz = _fit_rsz_expert(
            x_arm, core_idx, tr_exp_dir, y_tr_exp, sw_exp, eval_idx, lam_r * 1.5, sign_constraints=core_signs
        )
        names.append("rsz_core")
        experts.append(exp_rsz)
        z_eval_parts.append(z_rsz)
        base_rates.append(w_base_exp)

        exp_rc, _, z_rc = _fit_ridge_core(
            x_arm[tr_exp_dir][:, core_idx], y_tr_exp, sw_exp, x_arm[eval_idx][:, core_idx], lam_r * 1.5, core_idx
        )
        names.append("ridge_core")
        experts.append(exp_rc)
        z_eval_parts.append(z_rc)
        base_rates.append(w_base_exp)

        if horizon == 1 and len(micro_idx) > 0:
            exp_mc, _, z_mc = _fit_ridge_core(
                x_arm[tr_exp_dir][:, micro_idx],
                y_tr_exp,
                sw_exp,
                x_arm[eval_idx][:, micro_idx],
                lam_r * 1.2,
                micro_idx,
            )
            names.append("micro_h1")
            experts.append(exp_mc)
            z_eval_parts.append(z_mc)
            base_rates.append(w_base_exp)

        # Jump-Model Soft-Routed Dual Regime expert on core_idx
        jm_tr = np.where(
            np.isfinite(x_arm[tr_exp_dir, stress_col]), np.clip(x_arm[tr_exp_dir, stress_col], 0.0, 1.0), 0.35
        )
        jm_ca = np.where(
            np.isfinite(x_arm[eval_idx, stress_col]), np.clip(x_arm[eval_idx, stress_col], 0.0, 1.0), 0.35
        )
        mc, rc_ca, _ = _fit_ridge_core(
            x_arm[tr_exp_dir][:, core_idx],
            y_tr_exp,
            sw_exp * (0.15 + 0.85 * (1.0 - jm_tr)),
            x_arm[eval_idx][:, core_idx],
            lam_r * 2.0,
            core_idx,
        )
        ms, rs_ca, _ = _fit_ridge_core(
            x_arm[tr_exp_dir][:, core_idx],
            y_tr_exp,
            sw_exp * (0.15 + 0.85 * jm_tr),
            x_arm[eval_idx][:, core_idx],
            lam_r * 2.0,
            core_idx,
        )
        raw_reg = (1.0 - jm_ca) * rc_ca + jm_ca * rs_ca
        r_mu, r_sd = float(np.mean(raw_reg)), float(np.std(raw_reg))
        names.append("regime_dual")
        experts.append(_RegimeDualExpert(mc, ms, stress_col, r_mu, r_sd if r_sd >= 1e-8 else 0.0))
        z_eval_parts.append(
            np.clip((raw_reg - r_mu) / r_sd, -4.0, 4.0) if r_sd >= 1e-8 else np.zeros(len(eval_idx))
        )
        base_rates.append(w_base_exp)

        # Wave Structure Expert: nonlinear GBDT on h in (1, 5), linear Ridge on h == 21
        if horizon <= 5 and len(tr_roll_dir) >= 20 and np.unique(y[tr_roll_dir] > 0.0).size == 2:
            sub_tr = x_arm[tr_roll_dir][:, wave_idx]
            all_nan = ~np.isfinite(sub_tr).any(axis=0)
            if all_nan.any():
                sub_tr = sub_tr.copy()
                sub_tr[:, all_nan] = 0.0
            min_leaf = min(40, max(10, len(tr_roll_dir) // 4))
            gb = HistGradientBoostingClassifier(
                max_iter=55,
                max_leaf_nodes=7,
                min_samples_leaf=min_leaf,
                max_bins=63,
                learning_rate=0.05,
                l2_regularization=3.0,
                early_stopping=False,
                random_state=seed,
            )
            gb.fit(sub_tr, (y[tr_roll_dir] > 0.0).astype(int))
            sub_ca = x_arm[eval_idx][:, wave_idx]
            if all_nan.any():
                sub_ca = sub_ca.copy()
                sub_ca[:, all_nan] = 0.0
            raw_gb = logit(np.clip(gb.predict_proba(sub_ca)[:, 1], 1e-4, 1.0 - 1e-4))
            g_mu, g_sd = float(np.mean(raw_gb)), float(np.std(raw_gb))
            names.append("gbdt_wave")
            experts.append(_GbdtWaveExpert(wave_idx, all_nan, gb, g_mu, g_sd if g_sd >= 1e-8 else 0.0))
            z_eval_parts.append(
                np.clip((raw_gb - g_mu) / g_sd, -4.0, 4.0) if g_sd >= 1e-8 else np.zeros(len(eval_idx))
            )
            base_rates.append(w_base_roll)
        else:
            exp_rw, _, z_rw = _fit_ridge_core(
                x_arm[tr_exp_dir][:, wave_idx], y_tr_exp, sw_exp, x_arm[eval_idx][:, wave_idx], lam_r * 2.0, wave_idx
            )
            names.append("ridge_wave")
            experts.append(exp_rw)
            z_eval_parts.append(z_rw)
            base_rates.append(w_base_exp)

        # M3: Orthogonalized Overnight/RTH Behavioral Proxy expert (active on h in (1, 5) for nq_macro_wave)
        if horizon in (1, 5) and len(overnight_idx) > 0:
            exp_ov, z_ov = _fit_ortho_rsz_expert(
                x_arm,
                pure_idx,
                overnight_idx,
                tr_exp_dir,
                y_tr_exp,
                sw_exp,
                eval_idx,
                lam_r * 1.8,
                ortho_lam=_ORTHO_RIDGE_LAM,
                min_finite_rows=min_peer_obs,
            )
            if exp_ov is not None and z_ov is not None:
                names.append("overnight_rth")
                experts.append(exp_ov)
                z_eval_parts.append(z_ov)
                base_rates.append(w_base_exp)

        # Phase-3 plug-and-play optional intraday microstructure & options dealer-GEX expert
        # Activates automatically only when external Phase-3 feeds supply >= min_peer_obs finite rows.
        if horizon <= 5 and len(phase3_idx) > 0:
            exp_p3, z_p3 = _fit_ortho_rsz_expert(
                x_arm,
                pure_idx,
                phase3_idx,
                tr_exp_dir,
                y_tr_exp,
                sw_exp,
                eval_idx,
                lam_r * 1.8,
                ortho_lam=_ORTHO_RIDGE_LAM,
                min_finite_rows=min_peer_obs,
            )
            if exp_p3 is not None and z_p3 is not None:
                names.append("micro_dealer")
                experts.append(exp_p3)
                z_eval_parts.append(z_p3)
                base_rates.append(w_base_exp)

        # Cross-index panel expert (NQ + ES + YM + RTY when available) appended LAST to match score_z_and_disagreement
        if peer_cache is not None and len(peer_cache.nq_panel) > int(eval_idx[-1]):
            x_nq_p = peer_cache.nq_panel
            xs = [x_nq_p[tr_exp_dir]]
            ys = [y_tr_exp]
            ws = [sw_exp * 1.5]
            vol_col = PANEL_FEATURES.index("vol_20") if "vol_20" in PANEL_FEATURES else 0
            max_need_idx = max(int(tr_exp_dir[-1]) + horizon, int(eval_idx[-1]))
            for x_peer, peer_avail_ns, ret_map in peer_cache.peers:
                if len(x_peer) <= max_need_idx:
                    continue
                y_pf = ret_map.get(horizon)
                if y_pf is None or len(y_pf) <= int(tr_exp_dir[-1]):
                    continue
                if peer_avail_ns is not None and len(peer_avail_ns) <= int(tr_exp_dir[-1]) + horizon:
                    continue
                yp = y_pf[tr_exp_dir]
                ok = np.isfinite(yp) & (yp != 0.0) & np.isfinite(x_peer[tr_exp_dir, vol_col])
                if avail_prefix is not None and peer_avail_ns is not None:
                    peer_mature = matured_label_mask(
                        len(y),
                        horizon,
                        fit_idx,
                        avail_prefix,
                        origin_avail_ns=peer_avail_ns,
                        endpoint_avail_ns=peer_avail_ns,
                    )
                    ok &= peer_mature[tr_exp_dir]
                    if purge_min_ts is not None:
                        ok &= (peer_avail_ns[tr_exp_dir] < purge_min_ts) & (
                            peer_avail_ns[tr_exp_dir + horizon] < purge_min_ts
                        )
                n_ok = int(np.sum(ok))
                if n_ok >= min_peer_obs:
                    idx_ok = tr_exp_dir[ok]
                    yp_ok = yp[ok]
                    yn_ok = y[idx_ok]
                    if n_ok >= 20:
                        std_p = float(np.std(yp_ok))
                        std_n = float(np.std(yn_ok))
                        if std_p > 1e-12 and std_n > 1e-12:
                            rho = float(np.corrcoef(yp_ok, yn_ok)[0, 1])
                            if not math.isfinite(rho):
                                rho = 0.5
                        else:
                            rho = 0.5
                    else:
                        rho = 0.5
                    disc = float(np.clip(1.0 - 0.65 * (max(rho, 0.0) ** 2), 0.35, 1.0))
                    w_peer = compute_afml_sample_weights(
                        yp_ok, x_peer[idx_ok, vol_col], horizon, half_life=hl, positions=idx_ok
                    )
                    xs.append(x_peer[idx_ok])
                    ys.append((yp_ok > 0.0).astype(float))
                    ws.append(w_peer * disc)
            y_pan_all = np.concatenate(ys)
            w_pan_all = np.concatenate(ws)
            panel_expert, _, z_pn = _fit_ridge_core(
                np.vstack(xs), y_pan_all, w_pan_all, x_nq_p[eval_idx], lam_r * 4.0, None
            )
            names.append("panel")
            z_eval_parts.append(z_pn)
            base_rates.append(float(np.average(y_pan_all, weights=w_pan_all)))

    return names, experts, panel_expert, z_eval_parts, base_rates


def _fit_barrier_risk_model(
    *,
    horizon: int,
    columns: tuple[str, ...],
    x_arm: np.ndarray,
    scale_full: np.ndarray,
    market_close: np.ndarray,
    market_high: np.ndarray,
    market_low: np.ndarray,
    market_segments: np.ndarray | None,
    eligible: np.ndarray,
    calibration: np.ndarray,
    avail_prefix: np.ndarray | None,
    fit_idx: int,
    hl: float,
    lam_r: float,
    use_asymmetric: bool = True,
) -> NqBarrierRiskModel | AsymmetricBarrierRiskModel | None:
    col_idx = {name: i for i, name in enumerate(columns)}
    if use_asymmetric and any(c in col_idx for c in BARRIER_CORE_FEATURES):
        asym = fit_asymmetric_barrier_model(
            horizon=horizon,
            columns=columns,
            x_matrix=x_arm,
            market_close=market_close,
            market_high=market_high,
            market_low=market_low,
            eligible=eligible,
            calibration=calibration,
            scale_full=scale_full,
            market_segments=market_segments,
            avail_prefix=avail_prefix,
            fit_idx=fit_idx,
            sl_mult=_BARRIER_SL_MULT,
            pt_mult=_BARRIER_PT_MULT,
            target_mode="support_breach",
            feature_names=BARRIER_EXTRA_FEATURES,
            use_orthogonalizer=True,
            model_type="l2_logistic",
        )
        if asym is not None:
            return asym

    risk_cols = tuple(col_idx[c] for c in _BARRIER_RISK_COLS if c in col_idx)
    if not risk_cols:
        return None

    tb = compute_triple_barrier_labels(
        market_close,
        market_high,
        market_low,
        scale_full,
        horizon,
        pt_mult=_BARRIER_PT_MULT,
        sl_mult=_BARRIER_SL_MULT,
        segments=market_segments,
        avail_ns=avail_prefix,
        fit_idx=fit_idx,
    )
    y_breach = tb["downside_breach"]
    usable_b = eligible & np.isfinite(y_breach)
    if avail_prefix is not None:
        usable_b &= avail_prefix != NAT_NS

    cal_b = calibration[usable_b[calibration]]
    if len(cal_b) < 15:
        return None
    cal_b_start = int(cal_b[0])

    elig_b = np.flatnonzero(usable_b)
    tr_b = elig_b[elig_b + horizon < cal_b_start]
    if avail_prefix is not None and len(tr_b) > 0:
        path_win = np.lib.stride_tricks.sliding_window_view(avail_prefix, horizon + 1)
        cal_b_min_ts = int(np.min(path_win[cal_b]))
        tr_b_max_ts = np.max(path_win[tr_b], axis=1)
        tr_b = tr_b[tr_b_max_ts < cal_b_min_ts]
    if len(tr_b) < 30:
        return None

    y_tr_b = y_breach[tr_b].astype(float)
    y_ca_b = y_breach[cal_b].astype(float)
    age_b = (tr_b[-1] - tr_b).astype(float)
    w_tr_b = np.exp(-math.log(2.0) * age_b / max(hl, 1.0))
    w_mean = float(np.mean(w_tr_b))
    w_tr_b = w_tr_b / (w_mean if w_mean > 1e-12 else 1.0)

    train_rate = float((np.sum(y_tr_b) + 1.0) / (len(y_tr_b) + 2.0))
    cal_rate = float((np.sum(y_ca_b) + 1.0) / (len(y_ca_b) + 2.0))
    prior_breach = regularized_horizon_prior(train_rate, cal_rate, horizon)

    risk_signs: list[int] = []
    for c_idx in risk_cols:
        cname = columns[c_idx]
        if cname == "vrp_vxn_var_l1" and horizon >= 5:
            risk_signs.append(-1)
        elif cname == "gk_vol_20" and horizon >= 5:
            risk_signs.append(-1)
        else:
            risk_signs.append(_BARRIER_RISK_SIGNS.get(cname, 0))

    exp_b, z_ca_b = _fit_rsz_expert(
        x_arm,
        risk_cols,
        tr_b,
        y_tr_b,
        w_tr_b,
        cal_b,
        lam_r * 2.0,
        sign_constraints=tuple(risk_signs),
    )
    pl_b = float(logit(np.clip(prior_breach, 1e-4, 1.0 - 1e-4)))
    raw_ca_b = expit(np.clip(pl_b + 0.12 * z_ca_b, -12.0, 12.0))
    eff_n_b = float(len(cal_b)) / float(horizon)
    cal_b_model = MonotonicShrinkageCalibrator(
        l2_slope=4.0,
        l2_intercept=30.0,
        max_slope=0.35,
        standardize_logits=True,
        intercept_max_delta=0.25,
    ).fit(raw_ca_b, y_ca_b, prior_prob=prior_breach, effective_n=eff_n_b)

    p_cal_final = np.clip(cal_b_model.predict_proba(raw_ca_b), 1e-6, 1.0 - 1e-6)
    elevated_thr = float(
        np.clip(max(1.15 * prior_breach, float(np.quantile(p_cal_final, 0.70))), 0.18, 0.48)
    )
    moderate_thr = float(
        np.clip(min(0.75 * elevated_thr, float(np.quantile(p_cal_final, 0.40))), 0.08, elevated_thr - 0.03)
    )
    flagged_ca = p_cal_final >= elevated_thr
    n_flag = int(np.sum(flagged_ca))
    hits = float(np.sum(y_ca_b[flagged_ca] > 0.5)) if n_flag > 0 else 0.0
    if n_flag >= 5:
        cal_elevated_precision = float((hits + 2.0 * prior_breach) / (float(n_flag) + 2.0))
    else:
        cal_elevated_precision = float(prior_breach)
    total_pos = float(np.sum(y_ca_b > 0.5))
    cal_elevated_recall = float((hits + 1.0) / (total_pos + 2.0)) if total_pos > 0.0 else 0.0
    cal_alert_rate = float(np.mean(flagged_ca))

    return NqBarrierRiskModel(
        horizon=horizon,
        sl_mult=_BARRIER_SL_MULT,
        pt_mult=_BARRIER_PT_MULT,
        risk_cols=risk_cols,
        expert=exp_b,
        calibrator=cal_b_model,
        prior_breach=prior_breach,
        elevated_threshold=elevated_thr,
        moderate_threshold=moderate_thr,
        cal_elevated_precision=cal_elevated_precision,
        cal_elevated_recall=cal_elevated_recall,
        cal_alert_rate=cal_alert_rate,
    )


def fit_nq_wave_components(
    *,
    arm: str,
    horizon: int,
    columns: tuple[str, ...],
    x_arm: np.ndarray,
    atr_frac: np.ndarray,
    gk_vol_20: np.ndarray,
    vol_ratio_5_20: np.ndarray,
    vxn_daily_vol_l1: np.ndarray | None,
    y: np.ndarray,
    eligible: np.ndarray,
    training_roll: np.ndarray,
    calibration: np.ndarray,
    fit_intervals: bool,
    seed: int,
    peer_cache: PeerPanelCache | None = None,
    avail_ns: np.ndarray | None = None,
    market_close: np.ndarray | None = None,
    market_high: np.ndarray | None = None,
    market_low: np.ndarray | None = None,
    market_segments: np.ndarray | None = None,
) -> tuple[NqWaveEnsembleClassifier, MonotonicShrinkageCalibrator, float, NqIntervalModel | None]:
    """Fit strictly purged multi-expert NQ directional model, monotonic calibrator, barrier/meta models, and CQR base."""
    fit_idx = len(y) - 1
    y = np.where(matured_label_mask(len(y), horizon, fit_idx, avail_ns), y, np.nan)
    usable = eligible & np.isfinite(y)
    avail_prefix: np.ndarray | None = None
    if avail_ns is not None:
        if len(avail_ns) < len(y):
            usable = np.zeros(len(y), dtype=bool)
        else:
            avail_prefix = avail_ns[: len(y)]
            usable = usable & (avail_prefix != NAT_NS)
    elig_matured = np.flatnonzero(usable)
    calibration = calibration[usable[calibration]]
    if not len(calibration):
        raise ValueError("Missing mature training or calibration direction labels")
    cal_start = int(calibration[0])
    training_roll = training_roll[usable[training_roll] & (training_roll + horizon < cal_start)]
    train_exp = elig_matured[elig_matured + horizon < cal_start]
    cal_min_ts: int | None = None
    if avail_prefix is not None:
        cal_min_ts = int(np.min(np.minimum(avail_prefix[calibration], avail_prefix[calibration + horizon])))
        training_roll = training_roll[
            (avail_prefix[training_roll] < cal_min_ts) & (avail_prefix[training_roll + horizon] < cal_min_ts)
        ]
        train_exp = train_exp[
            (avail_prefix[train_exp] < cal_min_ts) & (avail_prefix[train_exp + horizon] < cal_min_ts)
        ]
    tr_exp_dir = train_exp[y[train_exp] != 0.0]
    tr_roll_dir = training_roll[y[training_roll] != 0.0]
    cal_nonflat_mask = y[calibration] != 0.0
    cal_dir = calibration[cal_nonflat_mask]
    if not len(tr_exp_dir) or not len(cal_dir):
        raise ValueError("Missing mature training or calibration direction labels")

    def up_rate(indices: np.ndarray) -> float:
        return float((np.sum(y[indices] > 0.0) + 1.0) / (len(indices) + 2.0))

    clf_prior_up = regularized_horizon_prior(up_rate(tr_exp_dir), up_rate(tr_roll_dir[-252:]), horizon)
    cal_prior_up = regularized_horizon_prior(up_rate(np.r_[tr_exp_dir, cal_dir]), up_rate(cal_dir), horizon)

    col_idx = {name: i for i, name in enumerate(columns)}
    pure_idx = tuple(col_idx[c] for c in CORE_PURE_WAVE_COLS if c in col_idx)
    wave_idx = tuple(col_idx[c] for c in ALL_WAVE_FEATURES if c in col_idx)
    ctx_idx = tuple(col_idx[c] for c in CORE_CTX_WAVE_COLS if c in col_idx)
    micro_idx = tuple(col_idx[c] for c in _H1_MICRO_COLS if c in col_idx)
    if horizon == 1:
        ov_cols = _H1_SPOT_OVERNIGHT_RTH_COLS if "spot_overnight_ret_1" in col_idx else _H1_OVERNIGHT_RTH_COLS
        overnight_idx = tuple(col_idx[c] for c in ov_cols if c in col_idx)
    elif horizon == 5:
        ov_cols = _H5_SPOT_OVERNIGHT_RTH_COLS if "spot_overnight_ret_1" in col_idx else _H5_OVERNIGHT_RTH_COLS
        overnight_idx = tuple(col_idx[c] for c in ov_cols if c in col_idx)
    else:
        overnight_idx = ()
    phase3_idx = tuple(col_idx[c] for c in OPTIONAL_MICRO_DEALER_FEATURES if c in col_idx)
    stress_col = col_idx["p_stress"]

    hl = _AFML_HALF_LIFE.get(horizon, 1260.0)
    lam_r = _LAMBDA_BASE.get(horizon, 180.0)
    y_ca = (y[cal_dir] > 0.0).astype(float)

    # 1. Fit full-train directional experts first (evaluated on calibration for calibration scaling)
    exp_names, experts, panel_expert, z_cal_parts, _ = _fit_arm_experts(
        arm=arm,
        horizon=horizon,
        columns=columns,
        x_arm=x_arm,
        atr_frac=atr_frac,
        y=y,
        tr_exp_dir=tr_exp_dir,
        tr_roll_dir=tr_roll_dir,
        eval_idx=calibration,
        fit_idx=fit_idx,
        seed=seed,
        peer_cache=peer_cache,
        avail_prefix=avail_prefix,
        purge_min_ts=cal_min_ts,
        pure_idx=pure_idx,
        wave_idx=wave_idx,
        ctx_idx=ctx_idx,
        micro_idx=micro_idx,
        overnight_idx=overnight_idx,
        phase3_idx=phase3_idx,
        stress_col=stress_col,
        hl=hl,
        lam_r=lam_r,
        min_peer_obs=60,
    )

    # 2. Internal time-purged DMSPE split strictly inside tr_exp_dir (never touches calibration labels!)
    expert_weights: tuple[float, ...] = tuple(1.0 / float(len(exp_names)) for _ in exp_names)
    if len(exp_names) > 1 and len(tr_exp_dir) >= 80:
        n_val = min(max(35, len(tr_exp_dir) // 5), 160)
        if n_val < len(tr_exp_dir):
            val_in = tr_exp_dir[-n_val:]
            val_start = int(val_in[0])
            tr_in = tr_exp_dir[tr_exp_dir + horizon < val_start]
            val_min_ts: int | None = None
            if avail_prefix is not None:
                val_min_ts = int(np.min(np.minimum(avail_prefix[val_in], avail_prefix[val_in + horizon])))
                tr_in = tr_in[
                    (avail_prefix[tr_in] < val_min_ts) & (avail_prefix[tr_in + horizon] < val_min_ts)
                ]
            if len(tr_in) >= 35 and np.unique(y[tr_in] > 0.0).size == 2:
                tr_roll_in = tr_roll_dir[tr_roll_dir + horizon < val_start]
                if avail_prefix is not None and val_min_ts is not None:
                    tr_roll_in = tr_roll_in[
                        (avail_prefix[tr_roll_in] < val_min_ts)
                        & (avail_prefix[tr_roll_in + horizon] < val_min_ts)
                    ]
                if len(tr_roll_in) < 20:
                    tr_roll_in = tr_in[-min(len(tr_in), max(len(tr_roll_dir), 35)) :]
                in_names, _, _, z_val_parts, in_base_rates = _fit_arm_experts(
                    arm=arm,
                    horizon=horizon,
                    columns=columns,
                    x_arm=x_arm,
                    atr_frac=atr_frac,
                    y=y,
                    tr_exp_dir=tr_in,
                    tr_roll_dir=tr_roll_in,
                    eval_idx=val_in,
                    fit_idx=fit_idx,
                    seed=seed,
                    peer_cache=peer_cache,
                    avail_prefix=avail_prefix,
                    purge_min_ts=val_min_ts,
                    pure_idx=pure_idx,
                    wave_idx=wave_idx,
                    ctx_idx=ctx_idx,
                    micro_idx=micro_idx,
                    overnight_idx=overnight_idx,
                    phase3_idx=phase3_idx,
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

    # 3. h == 21 causal conditional regime prior
    regime_prior: tuple[float, float, int] | None = None
    regime_base_prior: float | None = None
    if horizon == 21:
        all_dir = np.r_[tr_exp_dir, cal_dir]
        ps_all = x_arm[all_dir, stress_col]
        ps_fin = np.isfinite(ps_all)
        calm_idx = all_dir[ps_fin & (ps_all < 0.50)]
        stress_idx = all_dir[ps_fin & (ps_all >= 0.50)]
        if len(calm_idx) > 0:
            calm_prior = float((np.sum(y[calm_idx] > 0.0) + 4.0 * cal_prior_up) / (len(calm_idx) + 4.0))
        else:
            calm_prior = cal_prior_up
        if len(stress_idx) > 0:
            stress_prior = float(
                (np.sum(y[stress_idx] > 0.0) + 4.0 * cal_prior_up) / (len(stress_idx) + 4.0)
            )
        else:
            stress_prior = cal_prior_up
        stress_prior = min(stress_prior, cal_prior_up)
        calm_prior = float(np.clip(calm_prior, 1e-5, 1.0 - 1e-5))
        stress_prior = float(np.clip(stress_prior, 1e-5, 1.0 - 1e-5))
        regime_prior = (calm_prior, stress_prior, stress_col)
        regime_base_prior = cal_prior_up

    clf = NqWaveEnsembleClassifier(
        experts=experts,
        panel_expert=panel_expert,
        prior_up=clf_prior_up,
        expert_weights=expert_weights,
        regime_prior=regime_prior,
        regime_base_prior=regime_base_prior,
    )

    # 4. Monotonic shrinkage calibration on directional calibration set
    w_arr = np.asarray(expert_weights, dtype=float)
    z_cal_mat = np.vstack(z_cal_parts)
    z_cal_comb = w_arr @ z_cal_mat
    diff_cal = z_cal_mat - z_cal_comb[None, :]
    z_cal_std = np.sqrt(np.maximum(w_arr @ (diff_cal * diff_cal), 0.0))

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

    # 5. Conditional volatility scale (shared by barrier risk model & interval model)
    use_iv = arm == "nq_macro_wave"
    scale_full: np.ndarray | None = None
    if fit_intervals or (market_close is not None and market_high is not None and market_low is not None):
        scale_full = compute_nq_vol_scale(
            atr_frac,
            gk_vol_20,
            vol_ratio_5_20,
            vxn_daily_vol_l1,
            horizon,
            use_implied_vol=use_iv,
        )

    # 6. Causal asymmetric left-tail / triple-barrier downside risk model (when OHLC provided)
    barrier_model: NqBarrierRiskModel | AsymmetricBarrierRiskModel | None = None
    if (
        market_close is not None
        and market_high is not None
        and market_low is not None
        and scale_full is not None
    ):
        barrier_model = _fit_barrier_risk_model(
            horizon=horizon,
            columns=columns,
            x_arm=x_arm,
            scale_full=scale_full,
            market_close=market_close,
            market_high=market_high,
            market_low=market_low,
            market_segments=market_segments,
            eligible=eligible,
            calibration=calibration,
            avail_prefix=avail_prefix,
            fit_idx=fit_idx,
            hl=hl,
            lam_r=lam_r,
        )
    clf.barrier_model = barrier_model

    # 7. Second-stage selective meta-filter model via chronologically purged two-stage split of cal_dir
    #    (eliminates in-sample Stage-1 calibrator reuse when fitting Stage-2 meta-confidence).
    degree_align_col = col_idx.get("degree_alignment")
    vol_ratio_col = col_idx.get("vol_ratio_5_20")
    hedge_thr = barrier_model.elevated_threshold if barrier_model is not None else 0.30
    meta_cal = MonotonicShrinkageCalibrator(
        l2_slope=3.0,
        l2_intercept=18.0,
        max_slope=0.80,
        standardize_logits=True,
        inputs_are_logits=True,
        intercept_max_delta=0.30,
    )
    meta_model = NqMetaFilterModel(
        calibrator=meta_cal,
        q50_conf=0.5,
        q70_conf=0.5,
        degree_align_col=degree_align_col,
        vol_ratio_col=vol_ratio_col,
        barrier_hedge_threshold=hedge_thr,
    )
    z_cal_std_dir = z_cal_std[cal_nonflat_mask]
    n_cd = len(cal_dir)
    split_s2 = n_cd // 2
    s2_local = np.arange(split_s2, n_cd)
    s1_local = np.empty(0, dtype=np.int64)
    if len(s2_local) >= 12 and split_s2 > 0:
        cal_s2_idx = cal_dir[s2_local]
        s1_cand_idx = cal_dir[:split_s2]
        s1_mask = s1_cand_idx + horizon < int(cal_s2_idx[0])
        if avail_prefix is not None:
            s2_min_ts = int(np.min(np.minimum(avail_prefix[cal_s2_idx], avail_prefix[cal_s2_idx + horizon])))
            s1_mask &= (avail_prefix[s1_cand_idx] < s2_min_ts) & (
                avail_prefix[s1_cand_idx + horizon] < s2_min_ts
            )
        s1_local = np.flatnonzero(s1_mask)

    if len(s1_local) >= 12 and len(s2_local) >= 12:
        s1_prior = regularized_horizon_prior(
            clf_prior_up,
            float((np.sum(y_ca[s1_local] > 0.5) + 1.0) / (len(s1_local) + 2.0)),
            horizon,
        )
        proxy_cal = MonotonicShrinkageCalibrator(
            l2_slope=3.5,
            l2_intercept=30.0,
            max_slope=0.45,
            standardize_logits=True,
            intercept_max_delta=0.35,
        ).fit(
            cal_raw_probs[s1_local],
            y_ca[s1_local],
            prior_prob=s1_prior,
            effective_n=float(len(s1_local)) / float(horizon),
        )
        p_s2_base = proxy_cal.predict_proba(cal_raw_probs[s2_local])
        if horizon == 21:
            s1_all = np.r_[tr_exp_dir, cal_dir[s1_local]]
            ps_s1 = x_arm[s1_all, stress_col]
            ps_s1_fin = np.isfinite(ps_s1)
            c_idx = s1_all[ps_s1_fin & (ps_s1 < 0.50)]
            st_idx = s1_all[ps_s1_fin & (ps_s1 >= 0.50)]
            c_pr = float((np.sum(y[c_idx] > 0.0) + 4.0 * s1_prior) / (len(c_idx) + 4.0)) if len(c_idx) else s1_prior
            st_pr = (
                float((np.sum(y[st_idx] > 0.0) + 4.0 * s1_prior) / (len(st_idx) + 4.0))
                if len(st_idx)
                else s1_prior
            )
            st_pr = min(st_pr, s1_prior)
            proxy_clf = NqWaveEnsembleClassifier(
                experts=[],
                panel_expert=None,
                prior_up=clf_prior_up,
                regime_prior=(
                    float(np.clip(c_pr, 1e-5, 1.0 - 1e-5)),
                    float(np.clip(st_pr, 1e-5, 1.0 - 1e-5)),
                    stress_col,
                ),
                regime_base_prior=s1_prior,
            )
            p_s2_final = proxy_clf.apply_regime_prior(p_s2_base, x_arm[cal_dir[s2_local]])
        else:
            p_s2_final = p_s2_base
        m_s2 = ((p_s2_final >= 0.5) == (y_ca[s2_local] > 0.5)).astype(float)
        meta_prior = float((np.sum(m_s2) + 2.0 * 0.5) / (len(m_s2) + 2.0))
        s_meta_s2 = meta_model.score_meta(p_s2_final, z_cal_std_dir[s2_local], x_arm[cal_dir[s2_local]])
        meta_cal.fit(
            s_meta_s2,
            m_s2,
            prior_prob=meta_prior,
            effective_n=float(len(s2_local)) / float(horizon),
        )
        meta_conf_s2 = meta_cal.predict_proba(s_meta_s2)
        q50_raw = float(np.quantile(meta_conf_s2, 0.50))
        q70_raw = float(np.quantile(meta_conf_s2, 0.70))
        if meta_cal.slope <= 1e-6 or (q70_raw - q50_raw) < 1e-3:
            p_cal_all = calibrator.predict_proba(cal_raw_probs)
            if horizon == 21 and n_cd:
                p_cal_all = clf.apply_regime_prior(p_cal_all, x_arm[cal_dir])
            edge_conf_all = 0.5 + np.abs(p_cal_all - 0.5)
            q50_c = max(float(np.quantile(edge_conf_all, 0.50)), 0.53)
            q70_c = max(float(np.quantile(edge_conf_all, 0.70)), q50_c + 0.01, 0.55)
            meta_model.use_edge_fallback = True
            meta_model.q50_conf = q50_c
            meta_model.q70_conf = q70_c
        else:
            meta_model.use_edge_fallback = False
            meta_model.q50_conf = q50_raw
            meta_model.q70_conf = max(q70_raw, q50_raw + 0.005)
    else:
        # Short calibration window fallback: fixed positive monotone shrinkage around neutral 0.55 prior
        # without ever fitting Stage-2 weights on Stage-1 in-sample hits.
        meta_cal.prior_prob = 0.55
        meta_cal.intercept = float(logit(0.55))
        meta_cal.slope = 0.25
        p_cal_fb = calibrator.predict_proba(cal_raw_probs) if n_cd else np.empty(0, dtype=float)
        if horizon == 21 and n_cd:
            p_cal_fb = clf.apply_regime_prior(p_cal_fb, x_arm[cal_dir])
        s_meta_fb = (
            meta_model.score_meta(p_cal_fb, z_cal_std_dir, x_arm[cal_dir])
            if n_cd
            else np.empty(0, dtype=float)
        )
        fin_fb = s_meta_fb[np.isfinite(s_meta_fb)]
        if fin_fb.size >= 2 and float(np.ptp(fin_fb)) > 1e-8:
            meta_cal.logit_center = float(np.median(fin_fb))
            meta_cal.logit_scale = float(max(np.std(fin_fb), 0.10))
            meta_conf_fb = meta_cal.predict_proba(fin_fb)
            q50_fb = float(np.quantile(meta_conf_fb, 0.50))
            meta_model.q50_conf = q50_fb
            meta_model.q70_conf = float(max(np.quantile(meta_conf_fb, 0.70), q50_fb + 0.005))
        else:
            meta_cal.logit_center = float(np.median(fin_fb)) if fin_fb.size else 0.0
            meta_cal.logit_scale = 0.25
            meta_model.q50_conf = 0.55
            meta_model.q70_conf = 0.60
    clf.meta_model = meta_model

    # 8. Volatility-scaled Split-CQR interval base model (direction-coherent conditional median + path-low bound)
    iv_model: NqIntervalModel | None = None
    if fit_intervals and scale_full is not None:
        max_cal_iv = max(len(calibration), min(_INTERVAL_CAL_TARGET.get(horizon, 252), len(elig_matured) // 3))
        cal_iv = elig_matured[-max_cal_iv:]
        cal_iv_start = int(cal_iv[0])
        tr_iv = elig_matured[elig_matured + horizon < cal_iv_start]
        if avail_prefix is not None:
            cal_iv_min_ts = int(np.min(np.minimum(avail_prefix[cal_iv], avail_prefix[cal_iv + horizon])))
            tr_iv = tr_iv[
                (avail_prefix[tr_iv] < cal_iv_min_ts) & (avail_prefix[tr_iv + horizon] < cal_iv_min_ts)
            ]
        tr_iv = tr_iv[-1512:]
        if len(tr_iv) < 20:
            tr_iv = training_roll if len(training_roll) else train_exp
            cal_iv = calibration

        hl_iv = _INTERVAL_HALF_LIFE.get(horizon, 630.0)
        w_iv = np.exp(-np.log(2.0) * (tr_iv[-1] - tr_iv).astype(float) / hl_iv)
        z_tr_iv = y[tr_iv] / scale_full[tr_iv]
        q10_n, q50_n, q90_n = weighted_quantiles(z_tr_iv, w_iv, probs=(0.10, 0.50, 0.90))
        eps_tr = z_tr_iv - q50_n
        q10_eps = float(q10_n - q50_n)
        q90_eps = float(q90_n - q50_n)

        grid_probs = np.linspace(0.005, 0.995, 199)
        eps_q_vals = np.asarray(
            weighted_quantiles(eps_tr, w_iv, probs=tuple(float(p) for p in grid_probs)),
            dtype=np.float64,
        )
        eps_q_vals[99] = 0.0
        eps_q_vals[:99] = np.minimum(eps_q_vals[:99], 0.0)
        eps_q_vals[100:] = np.maximum(eps_q_vals[100:], 0.0)

        q20_low_norm: float | None = None
        scores_low: np.ndarray | None = None
        if market_close is not None and market_low is not None:
            y_low = compute_holding_period_low_returns(
                market_close,
                market_low,
                horizon,
                segments=market_segments,
                avail_ns=avail_prefix,
                fit_idx=fit_idx,
            )
            tr_low_mask = np.isfinite(y_low[tr_iv])
            cal_low_mask = np.isfinite(y_low[cal_iv])
            tr_low = tr_iv[tr_low_mask]
            cal_low = cal_iv[cal_low_mask]
            if len(tr_low) >= 5 and len(cal_low) >= 3:
                w_low = w_iv[tr_low_mask]
                z_tr_low = y_low[tr_low] / scale_full[tr_low]
                q20_low_norm = float(weighted_quantiles(z_tr_low, w_low, probs=(0.20,))[0])
                scores_low = q20_low_norm - (y_low[cal_low] / scale_full[cal_low])

        iv_model = NqIntervalModel(
            horizon=horizon,
            use_implied_vol=use_iv,
            q10_norm=q10_n,
            q50_norm=q50_n,
            q90_norm=q90_n,
            cal_scores_sym=np.empty(0, dtype=np.float64),
            q10_eps=q10_eps,
            q90_eps=q90_eps,
            eps_grid_probs=grid_probs,
            eps_quantile_grid=eps_q_vals,
            q20_low_norm=q20_low_norm,
            cal_scores_path_low=scores_low,
        )

        x_panel_iv = (
            peer_cache.nq_panel[cal_iv]
            if (peer_cache is not None and len(peer_cache.nq_panel) > int(cal_iv[-1]))
            else None
        )
        raw_p_iv = clf.predict_proba(x_arm[cal_iv], x_panel=x_panel_iv)[:, 1]
        p_cal_iv = calibrator.predict_proba(raw_p_iv)
        if horizon == 21:
            p_cal_iv = clf.apply_regime_prior(p_cal_iv, x_arm[cal_iv])
        mu_cal = iv_model.conditional_median_norm(p_cal_iv)
        z_ca_iv = y[cal_iv] / scale_full[cal_iv]
        iv_model.cal_scores_sym = np.maximum((mu_cal + q10_eps) - z_ca_iv, z_ca_iv - (mu_cal + q90_eps))

    return clf, calibrator, cal_prior_up, iv_model
