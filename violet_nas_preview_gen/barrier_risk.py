"""Strictly causal Asymmetric Left-Tail & Support-Distance Path-Breach Risk Engine.

Implements Wave 2B (M2) standalone barrier-risk features, support/left-tail
path-breach labels, and ``AsymmetricBarrierRiskModel`` using only ``numpy``,
``pandas``, ``scipy``, and ``sklearn`` with zero lookahead.

Key Mathematical Insights
-------------------------
1. **Volatility-scaling sign inversion**: Standard volatility-scaled triple
   barriers (``sl = -sl_mult * vol_scale_t``) widen dramatically during high-vol
   regimes. Over multi-week horizons (5d / 21d), volatility mean-reversion causes
   instantaneous vol/stress levels to negatively correlate with breaching the
   widened barrier—so hard-coded positive signs fail out-of-sample.
2. **Asymmetric support-distance & left-tail features**: Distance above recent
   structural support lows (``dist_low5_gjr``, ``dist_low20_gjr``, ``dist_low60_gjr``),
   drawdown depth (``dist_high20_gjr``), GJR-EWMA downside volatility asymmetry
   (``gjr_asym_ratio``), volatility mean-reversion z-score (``vol_mean_rev_z60``),
   rolling left-tail moments (``tail_skew_60``, ``downside_var_share_60``,
   ``cf_left10_mult``), and optional Lag-1 Jump-Model / macro / liquidity /
   breadth / overnight behavioral proxies capture both volatility-scaled and
   structural support-breach risk without hard-coded sign errors.
3. **Purged data-driven estimation + effective-N shrinkage calibration**:
   Trains strictly on path-purged historical origins (``tr_b + horizon < cal_b_start``
   and ``avail_ns`` path-window isolation) using weighted L2-regularized logistic
   regression (or Ridge) with optional ``OnlineOrthogonalizer``, anchored to the
   long-run expanding prior and combined with ``MonotonicShrinkageCalibrator`` via
   principled effective-sample-size shrinkage so calibration windows at 21d do not
   inject lagging-regime prior inversion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit, logit

from .calibration import (
    MonotonicShrinkageCalibrator,
    NAT_NS,
    _compute_sample_uniqueness,
    compute_triple_barrier_labels,
    prior_adjusted_probabilities,
    validate_market_timeline,
)
from .regime import (
    OnlineOrthogonalizer,
    compute_gjr_ewma_vol,
    compute_rolling_left_tail_stats,
)

__all__ = [
    "AsymmetricBarrierRiskModel",
    "BARRIER_CORE_FEATURES",
    "BARRIER_EXTRA_FEATURES",
    "BARRIER_OPTIONAL_FEATURES",
    "build_barrier_risk_features",
    "compute_support_breach_labels",
    "fit_asymmetric_barrier_model",
]

BARRIER_CORE_FEATURES: tuple[str, ...] = (
    "gjr_vol",
    "gjr_asym_ratio",
    "dist_low5_gjr",
    "dist_low20_gjr",
    "dist_low60_gjr",
    "dist_high20_gjr",
    "tail_skew_60",
    "downside_var_share_60",
    "cf_left10_mult",
    "vol_mean_rev_z60",
    "ret_5_gjr",
    "ret_20_gjr",
)

BARRIER_OPTIONAL_FEATURES: tuple[str, ...] = (
    "jm_p_bear",
    "jm_bear_accel5",
    "short_term_inversion_l1",
    "vrp_vxn_var_l1",
    "hy_oas_chg20_l1",
    "net_liq_chg20_l1",
    "breadth_eq_cap_ret20_l1",
    "overnight_var_share_20",
    "gap_fade_5",
)

BARRIER_EXTRA_FEATURES: tuple[str, ...] = BARRIER_CORE_FEATURES + BARRIER_OPTIONAL_FEATURES

_MIN_VOL_FLOOR: float = 0.002
_SD_EPS: float = 1e-10
_CLIP_Z: float = 4.0
_DEFAULT_SL_MULT: float = 1.10
_DEFAULT_PT_MULT: float = 1.35

_DEFAULT_HALF_LIFE: dict[int, float] = {1: 2520.0, 5: 2520.0, 21: 2520.0}
_DEFAULT_L2_LAMBDA: dict[int, float] = {1: 200.0, 5: 500.0, 21: 1200.0}
_DEFAULT_CAL_TARGET: dict[int, int] = {1: 252, 5: 504, 21: 756}


def _segment_run_ids(df: pd.DataFrame) -> np.ndarray:
    """Assign contiguous run IDs incrementing on every segment change or NaN."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if "segment" not in df.columns:
        return np.zeros(n, dtype=np.int64)

    vals = df["segment"].to_numpy()
    run_ids = np.zeros(n, dtype=np.int64)
    cur = 0
    prev = vals[0]
    prev_na = bool(pd.isna(prev))
    for i in range(1, n):
        v = vals[i]
        cur_na = bool(pd.isna(v))
        if cur_na or prev_na or v != prev:
            cur += 1
        run_ids[i] = cur
        prev = v
        prev_na = cur_na
    return run_ids


def _extract_hlc(market_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract float64 (high, low, close) preferring roll-adjusted ``index_*`` columns."""
    if {"index_high", "index_low", "index_close"}.issubset(market_df.columns):
        h_col, l_col, c_col = "index_high", "index_low", "index_close"
    elif {"high", "low", "close"}.issubset(market_df.columns):
        h_col, l_col, c_col = "high", "low", "close"
    else:
        raise KeyError("market_df must contain ('index_high','index_low','index_close') or ('high','low','close')")
    h = pd.to_numeric(market_df[h_col], errors="coerce").to_numpy(dtype=np.float64)
    l = pd.to_numeric(market_df[l_col], errors="coerce").to_numpy(dtype=np.float64)
    c = pd.to_numeric(market_df[c_col], errors="coerce").to_numpy(dtype=np.float64)
    return h, l, c


def _extract_optional_col(
    target_index: pd.Index,
    n_rows: int,
    col_name: str,
    sources: Sequence[pd.DataFrame | None],
) -> np.ndarray:
    """Pull an optional column from the first provided source DataFrame containing it."""
    for src in sources:
        if src is None or src.empty or col_name not in src.columns:
            continue
        if len(src) == n_rows and src.index.equals(target_index):
            s = pd.to_numeric(src[col_name], errors="coerce")
        else:
            s = pd.to_numeric(src[col_name].reindex(target_index), errors="coerce")
        arr = s.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return arr
    return np.full(n_rows, np.nan, dtype=np.float64)


def _compute_segment_core_features(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly causal core barrier-risk features within one contiguous segment."""
    n = close.size
    out = {col: np.full(n, np.nan, dtype=np.float64) for col in BARRIER_CORE_FEATURES}
    if n == 0:
        return out

    c = np.where(np.isfinite(close) & (close > 0.0), close, np.nan)
    h = np.where(np.isfinite(high) & (high > 0.0), high, np.nan)
    l = np.where(np.isfinite(low) & (low > 0.0), low, np.nan)

    ret_1 = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            ret_1[1:] = c[1:] / c[:-1] - 1.0

    gjr_vol = compute_gjr_ewma_vol(ret_1, min_vol=_MIN_VOL_FLOOR)

    r_ser = pd.Series(ret_1, dtype="float64")
    sym_vol_20 = r_ser.rolling(20, min_periods=20).std().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        sym_denom = np.where(np.isfinite(sym_vol_20), np.maximum(sym_vol_20, _MIN_VOL_FLOOR), np.nan)
        gjr_asym_ratio = gjr_vol / sym_denom

    c_ser = pd.Series(c, dtype="float64")
    h_ser = pd.Series(h, dtype="float64")
    l_ser = pd.Series(l, dtype="float64")

    low_5 = l_ser.rolling(5, min_periods=5).min().to_numpy(dtype=np.float64)
    low_20 = l_ser.rolling(20, min_periods=20).min().to_numpy(dtype=np.float64)
    low_60 = l_ser.rolling(60, min_periods=60).min().to_numpy(dtype=np.float64)
    high_20 = h_ser.rolling(20, min_periods=20).max().to_numpy(dtype=np.float64)

    gjr_safe = np.where(np.isfinite(gjr_vol) & (gjr_vol > 0.0), np.maximum(gjr_vol, _MIN_VOL_FLOOR), np.nan)
    price_vol = c * gjr_safe
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_low5_gjr = (c - low_5) / price_vol
        dist_low20_gjr = (c - low_20) / price_vol
        dist_low60_gjr = (c - low_60) / price_vol
        dist_high20_gjr = (high_20 - c) / price_vol

    left_tail = compute_rolling_left_tail_stats(ret_1, window=60)

    gjr_ser = pd.Series(gjr_vol, dtype="float64")
    gjr_mean_60 = gjr_ser.rolling(60, min_periods=20).mean().to_numpy(dtype=np.float64)
    gjr_std_60 = gjr_ser.rolling(60, min_periods=20).std().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_mean_rev_z60 = np.where(
            np.isfinite(gjr_std_60) & (gjr_std_60 > 1e-12),
            (gjr_vol - gjr_mean_60) / gjr_std_60,
            np.nan,
        )

    ret_5 = np.full(n, np.nan, dtype=np.float64)
    ret_20 = np.full(n, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if n > 5:
            ret_5[5:] = c[5:] / c[:-5] - 1.0
        if n > 20:
            ret_20[20:] = c[20:] / c[:-20] - 1.0
        ret_5_gjr = ret_5 / (gjr_safe * math.sqrt(5.0))
        ret_20_gjr = ret_20 / (gjr_safe * math.sqrt(20.0))

    out["gjr_vol"] = gjr_vol
    out["gjr_asym_ratio"] = gjr_asym_ratio
    out["dist_low5_gjr"] = dist_low5_gjr
    out["dist_low20_gjr"] = dist_low20_gjr
    out["dist_low60_gjr"] = dist_low60_gjr
    out["dist_high20_gjr"] = dist_high20_gjr
    out["tail_skew_60"] = left_tail["tail_skew_60"].to_numpy(dtype=np.float64, copy=False)
    out["downside_var_share_60"] = left_tail["downside_var_share_60"].to_numpy(dtype=np.float64, copy=False)
    out["cf_left10_mult"] = left_tail["cf_left10_mult"].to_numpy(dtype=np.float64, copy=False)
    out["vol_mean_rev_z60"] = vol_mean_rev_z60
    out["ret_5_gjr"] = ret_5_gjr
    out["ret_20_gjr"] = ret_20_gjr
    return out


def build_barrier_risk_features(
    market_df: pd.DataFrame,
    *,
    context_df: pd.DataFrame | None = None,
    macro_breadth_df: pd.DataFrame | None = None,
    jm_df: pd.DataFrame | None = None,
    intraday_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal, segment-isolated asymmetric barrier-risk features.

    Output row ``t`` depends exclusively on rows ``<= t`` within the same
    continuous ``segment`` (plus aligned Lag-1 / causal optional frames) and is
    bit-for-bit invariant to future mutation or truncation.
    """
    if market_df.empty:
        return pd.DataFrame(
            {col: pd.Series(dtype="float64", index=market_df.index) for col in BARRIER_EXTRA_FEATURES},
            index=market_df.index,
        )

    if "date" in market_df.columns:
        validate_market_timeline(market_df, require_monotonic_avail=True, allow_nat_avail=True)

    high, low, close = _extract_hlc(market_df)
    seg_ids = _segment_run_ids(market_df)
    n = len(market_df)

    splits = np.flatnonzero(seg_ids[1:] != seg_ids[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [n]))

    core_out = {col: np.full(n, np.nan, dtype=np.float64) for col in BARRIER_CORE_FEATURES}
    for s, e in zip(starts, ends):
        part = _compute_segment_core_features(high[s:e], low[s:e], close[s:e])
        for col in BARRIER_CORE_FEATURES:
            core_out[col][s:e] = part[col]

    # Optional passthroughs: search specialized frames first, then context_df / market_df as fallbacks.
    optional_lookup: dict[str, tuple[pd.DataFrame | None, ...]] = {
        "jm_p_bear": (jm_df, context_df),
        "jm_bear_accel5": (jm_df, context_df),
        "short_term_inversion_l1": (context_df,),
        "vrp_vxn_var_l1": (context_df,),
        "hy_oas_chg20_l1": (context_df,),
        "net_liq_chg20_l1": (macro_breadth_df, context_df),
        "breadth_eq_cap_ret20_l1": (macro_breadth_df, context_df),
        "overnight_var_share_20": (intraday_df, context_df),
        "gap_fade_5": (intraday_df, context_df),
    }

    data: dict[str, np.ndarray] = dict(core_out)
    for col in BARRIER_OPTIONAL_FEATURES:
        data[col] = _extract_optional_col(market_df.index, n, col, optional_lookup[col])

    out = pd.DataFrame(data, index=market_df.index, dtype="float64")[list(BARRIER_EXTRA_FEATURES)]
    return out.replace([np.inf, -np.inf], np.nan)


def compute_support_breach_labels(
    index_close: ArrayLike,
    index_low: ArrayLike,
    horizon: int,
    *,
    support_window: int = 5,
    sl_mult: float = _DEFAULT_SL_MULT,
    med_vol_window: int = 252,
    med_vol_min_periods: int = 60,
    segments: ArrayLike | None = None,
    avail_ns: np.ndarray | None = None,
    fit_idx: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal GJR-asymmetric / fixed-horizon left-tail support breach labels.

    For each valid origin ``t`` with full path ``t .. t + horizon`` matured at
    ``fit_idx`` inside one continuous segment, defines the downside breach price:

        ``support_stop[t] = min(rolling_low_{support_window}[t],
                                close[t] * (1 - sl_mult * med_gjr_vol[t] * sqrt(horizon)))``

    where ``med_gjr_vol[t]`` is the strictly causal rolling median of GJR-EWMA
    daily volatility (avoiding instantaneous vol-spike goalpost widening).
    ``support_breach[t] = 1.0`` iff ``min(low[t+1 .. t+horizon]) <= support_stop[t]``.
    """
    c = np.asarray(index_close, dtype=np.float64).reshape(-1)
    l = np.asarray(index_low, dtype=np.float64).reshape(-1)
    n = c.size
    if l.size != n:
        raise ValueError("index_close and index_low must have identical lengths")

    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1")
    swin = int(support_window)
    if swin < 1:
        raise ValueError("support_window must be >= 1")
    if not math.isfinite(sl_mult) or sl_mult <= 0.0:
        raise ValueError("sl_mult must be positive and finite")

    seg_arr: np.ndarray | None = None
    if segments is not None:
        seg_arr = np.asarray(segments).reshape(-1)
        if seg_arr.size != n:
            raise ValueError("segments must match the length of index_close")

    avail_arr: np.ndarray | None = None
    if avail_ns is not None:
        avail_arr = np.asarray(avail_ns, dtype=np.int64).reshape(-1)
        if avail_arr.size != n:
            raise ValueError("avail_ns must match the length of index_close")

    support_breach = np.full(n, np.nan, dtype=np.float64)
    stop_price = np.full(n, np.nan, dtype=np.float64)
    stop_return = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return {
            "support_breach": support_breach,
            "stop_price": stop_price,
            "stop_return": stop_return,
        }

    # Build contiguous segment runs for causal rolling_low and med_gjr_vol.
    run_ids = np.zeros(n, dtype=np.int64)
    if seg_arr is not None:
        cur = 0
        prev = seg_arr[0]
        prev_na = bool(pd.isna(prev))
        for i in range(1, n):
            v = seg_arr[i]
            cur_na = bool(pd.isna(v))
            if cur_na or prev_na or v != prev:
                cur += 1
            run_ids[i] = cur
            prev = v
            prev_na = cur_na

    splits = np.flatnonzero(run_ids[1:] != run_ids[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [n]))

    roll_low = np.full(n, np.nan, dtype=np.float64)
    med_vol = np.full(n, np.nan, dtype=np.float64)
    for s, e in zip(starts, ends):
        c_seg = np.where(np.isfinite(c[s:e]) & (c[s:e] > 0.0), c[s:e], np.nan)
        l_seg = np.where(np.isfinite(l[s:e]) & (l[s:e] > 0.0), l[s:e], np.nan)
        r_seg = np.full(e - s, np.nan, dtype=np.float64)
        if e - s > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                r_seg[1:] = c_seg[1:] / c_seg[:-1] - 1.0
        gv_seg = compute_gjr_ewma_vol(r_seg, min_vol=_MIN_VOL_FLOOR)
        roll_low[s:e] = pd.Series(l_seg, dtype="float64").rolling(swin, min_periods=swin).min().to_numpy(dtype=np.float64)
        med_vol[s:e] = (
            pd.Series(gv_seg, dtype="float64")
            .rolling(med_vol_window, min_periods=min(med_vol_min_periods, med_vol_window))
            .median()
            .to_numpy(dtype=np.float64)
        )

    vol_ok = np.isfinite(med_vol) & (med_vol > 0.0) & np.isfinite(c) & (c > 0.0) & np.isfinite(roll_low)
    if np.any(vol_ok):
        mv_eff = np.maximum(med_vol[vol_ok], _MIN_VOL_FLOOR)
        vol_factor = np.maximum(1.0 - float(sl_mult) * mv_eff * math.sqrt(float(h)), 0.05)
        vol_stop = c[vol_ok] * vol_factor
        sp = np.minimum(roll_low[vol_ok], vol_stop)
        stop_price[vol_ok] = sp
        stop_return[vol_ok] = sp / c[vol_ok] - 1.0

    cur_idx = (n - 1) if fit_idx is None else int(fit_idx)
    max_origin = min(n - 1, cur_idx) - h
    if max_origin < 0 or cur_idx < 0:
        return {
            "support_breach": support_breach,
            "stop_price": stop_price,
            "stop_return": stop_return,
        }
    if avail_arr is not None and (cur_idx >= n or avail_arr[cur_idx] == NAT_NS):
        return {
            "support_breach": support_breach,
            "stop_price": stop_price,
            "stop_return": stop_return,
        }

    m = max_origin + 1
    valid_origin = vol_ok[:m].copy()

    # Gate 1: full path availability t .. t + h <= avail_ns[cur_idx].
    if avail_arr is not None:
        cutoff = int(avail_arr[cur_idx])
        bad_avail = (avail_arr == NAT_NS) | (avail_arr > cutoff)
        bad_avail_cs = np.empty(n + 1, dtype=np.int64)
        bad_avail_cs[0] = 0
        np.cumsum(bad_avail, out=bad_avail_cs[1:])
        valid_origin &= (bad_avail_cs[h + 1 : m + h + 1] - bad_avail_cs[:m]) == 0

    # Gate 2: finite positive close & low across t .. t + h.
    bad_px = ~(np.isfinite(c) & (c > 0.0) & np.isfinite(l) & (l > 0.0))
    bad_px_cs = np.empty(n + 1, dtype=np.int64)
    bad_px_cs[0] = 0
    np.cumsum(bad_px, out=bad_px_cs[1:])
    valid_origin &= (bad_px_cs[h + 1 : m + h + 1] - bad_px_cs[:m]) == 0

    # Gate 3: identical contiguous segment run across t .. t + h.
    if seg_arr is not None:
        seg_change = run_ids[1:] != run_ids[:-1]
        seg_cs = np.empty(n, dtype=np.int64)
        seg_cs[0] = 0
        np.cumsum(seg_change, out=seg_cs[1:])
        valid_origin &= (seg_cs[h : m + h] - seg_cs[:m]) == 0

    origins = np.flatnonzero(valid_origin)
    if origins.size > 0:
        lo_wins = np.lib.stride_tricks.sliding_window_view(l, h)[1:]
        chunk_rows = max(1, 262_144 // h)
        for start in range(0, origins.size, chunk_rows):
            idx = origins[start : start + chunk_rows]
            hit_lo = np.any(lo_wins[idx] <= stop_price[idx, None], axis=1)
            support_breach[idx] = hit_lo.astype(np.float64)

    return {
        "support_breach": support_breach,
        "stop_price": stop_price,
        "stop_return": stop_return,
    }


def _row_indep_dot(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Compute mat @ vec row-independently for 0-ULP batch/single-row bit identity."""
    out = np.zeros(mat.shape[0], dtype=np.float64)
    for j in range(mat.shape[1]):
        w_j = float(vec[j])
        if w_j != 0.0:
            out += mat[:, j] * w_j
    return out


def _fit_standardizer(
    x_tr: np.ndarray,
    sw: np.ndarray,
    min_obs_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit weighted median imputer and z-score standardizer on training rows."""
    n_rows, n_cols = x_tr.shape
    w_sum = max(float(np.sum(sw)), 1e-12)
    fin = np.isfinite(x_tr)
    obs_w = np.sum(np.where(fin, sw[:, None], 0.0), axis=0)
    has_obs = obs_w >= min_obs_weight

    med = np.zeros(n_cols, dtype=np.float64)
    mu = np.zeros(n_cols, dtype=np.float64)
    sd = np.ones(n_cols, dtype=np.float64)
    active = np.zeros(n_cols, dtype=bool)
    z_tr = np.zeros((n_rows, n_cols), dtype=np.float64)

    for j in np.flatnonzero(has_obs):
        col = x_tr[:, j]
        f_col = fin[:, j]
        m_med = float(np.median(col[f_col]))
        med[j] = m_med
        imp = np.where(f_col, col, m_med)
        m_mu = float(np.dot(sw, imp) / w_sum)
        diff = imp - m_mu
        m_var = float(np.dot(sw, diff * diff) / w_sum)
        mu[j] = m_mu
        if math.isfinite(m_var) and m_var > _SD_EPS:
            m_sd = math.sqrt(m_var)
            sd[j] = m_sd
            active[j] = True
            z_tr[:, j] = np.clip(diff / m_sd, -_CLIP_Z, _CLIP_Z)

    return med, mu, sd, active, z_tr


def _fit_weighted_l2_logistic(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    active: np.ndarray,
    l2_lambda: float,
) -> tuple[np.ndarray, float]:
    """Solve weighted L2-regularized binary logistic regression via L-BFGS-B."""
    d = z_tr.shape[1]
    w_sum = max(float(np.sum(sw)), 1e-12)
    p0 = float(np.clip(np.dot(sw, y_tr) / w_sum, 1e-4, 1.0 - 1e-4))
    b0 = float(logit(p0))
    if not np.any(active) or float(np.ptp(y_tr)) < 1e-12:
        return np.zeros(d, dtype=np.float64), b0

    lam_scaled = float(l2_lambda) / w_sum

    def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = float(params[d])
        eta = z_tr @ w + b
        bce = float(np.dot(sw, np.logaddexp(0.0, eta) - y_tr * eta)) / w_sum
        loss = bce + 0.5 * lam_scaled * float(np.dot(w, w))
        resid = expit(eta) - y_tr
        gw = (z_tr.T @ (sw * resid)) / w_sum + lam_scaled * w
        gb = float(np.dot(sw, resid)) / w_sum
        return loss, np.append(gw, gb)

    x0 = np.zeros(d + 1, dtype=np.float64)
    x0[d] = b0
    res = minimize(
        objective_and_grad,
        x0=x0,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 150},
    )
    w_hat = np.asarray(res.x[:d], dtype=np.float64)
    b_hat = float(res.x[d])
    w_hat = np.where(active & np.isfinite(w_hat), w_hat, 0.0)
    if not math.isfinite(b_hat):
        b_hat = b0
    return w_hat, b_hat


def _fit_weighted_ridge_logit(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    sw: np.ndarray,
    active: np.ndarray,
    l2_lambda: float,
) -> tuple[np.ndarray, float]:
    """Closed-form weighted Ridge linear-probability scorer converted to log-odds scale."""
    d = z_tr.shape[1]
    w_sum = max(float(np.sum(sw)), 1e-12)
    p0 = float(np.clip(np.dot(sw, y_tr) / w_sum, 1e-4, 1.0 - 1e-4))
    b0 = float(logit(p0))
    if not np.any(active) or float(np.ptp(y_tr)) < 1e-12:
        return np.zeros(d, dtype=np.float64), b0

    yc = y_tr - p0
    var_y = max(p0 * (1.0 - p0), 0.05)
    gram = (z_tr.T * sw) @ z_tr
    gram[np.diag_indices(d)] += float(l2_lambda)
    rhs = (z_tr.T * sw) @ yc
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    # Convert linear-probability slope dp/dz to log-odds slope deta/dz = (1 / (p0*(1-p0))) * dp/dz
    w_hat = np.where(active & np.isfinite(beta), beta / var_y, 0.0)
    return w_hat, b0


@dataclass
class AsymmetricBarrierRiskModel:
    """Strictly causal asymmetric left-tail & support-distance breach risk model.

    Drop-in compatible with ``NqBarrierRiskModel`` (exposes ``horizon``,
    ``sl_mult``, ``pt_mult``, ``prior_breach``, ``moderate_threshold``,
    ``elevated_threshold``, ``cal_elevated_precision``, ``cal_elevated_recall``,
    ``cal_alert_rate``, ``risk_cols``, ``calibrator``, ``.predict_proba(x)``,
    and ``.classify_risk_tier(prob)``).
    """

    horizon: int
    sl_mult: float
    pt_mult: float
    risk_cols: tuple[int, ...]
    base_local_cols: tuple[int, ...]
    extra_local_cols: tuple[int, ...]
    med: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    active: np.ndarray
    coef: np.ndarray
    intercept: float
    weighted_base_rate: float
    calibrator: MonotonicShrinkageCalibrator
    prior_breach: float
    cal_blend_weight: float
    elevated_threshold: float = 0.30
    orthogonalizer: OnlineOrthogonalizer | None = None
    target_mode: str = "triple_barrier"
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

    def _transform_features(self, x_mat: np.ndarray) -> np.ndarray:
        sub = x_mat[:, self.risk_cols]
        if self.orthogonalizer is not None and self.extra_local_cols:
            xb = sub[:, self.base_local_cols]
            xe = sub[:, self.extra_local_cols]
            zb = np.clip(
                (np.where(np.isfinite(xb), xb, self.med[None, :]) - self.mu[None, :]) / self.sd[None, :],
                -_CLIP_Z,
                _CLIP_Z,
            )
            ze = self.orthogonalizer.transform(xb, xe)
            ze = np.where(np.isfinite(xe), ze, 0.0)
            z = np.hstack([zb, ze])
        else:
            xf = np.where(np.isfinite(sub), sub, self.med[None, :])
            z = np.clip((xf - self.mu[None, :]) / self.sd[None, :], -_CLIP_Z, _CLIP_Z)
        if not np.all(self.active):
            z[:, ~self.active] = 0.0
        return z

    def predict_raw_proba(self, x_arm: ArrayLike) -> np.ndarray:
        """Predict prior-anchored L2-logistic breach probabilities before calibrator blending."""
        x_arr = np.asarray(x_arm, dtype=np.float64)
        if x_arr.ndim == 1:
            if x_arr.size == 0:
                return np.empty(0, dtype=np.float64)
            x_arr = x_arr.reshape(1, -1)
        elif x_arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D array, got shape {x_arr.shape}")
        if x_arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if not self.risk_cols:
            return np.full(x_arr.shape[0], self.prior_breach, dtype=np.float64)

        z = self._transform_features(x_arr)
        eta = _row_indep_dot(z, self.coef) + float(self.intercept)
        raw_p = expit(np.clip(eta, -12.0, 12.0))
        return prior_adjusted_probabilities(
            raw_p,
            weighted_base_rate=self.weighted_base_rate,
            unweighted_prior=self.prior_breach,
        )

    def predict_proba(self, x_arm: ArrayLike) -> np.ndarray:
        """Predict calibrated 1D downside breach probabilities strictly in (0, 1)."""
        p_direct = self.predict_raw_proba(x_arm)
        if p_direct.size == 0:
            return p_direct
        p_cal = self.calibrator.predict_proba(p_direct)
        w_cal = float(np.clip(self.cal_blend_weight, 0.0, 1.0))
        p_out = w_cal * p_cal + (1.0 - w_cal) * p_direct
        return np.clip(np.where(np.isfinite(p_out), p_out, self.prior_breach), 1e-6, 1.0 - 1e-6)


def fit_asymmetric_barrier_model(
    *,
    horizon: int,
    columns: Sequence[str],
    x_matrix: np.ndarray,
    market_close: np.ndarray,
    market_high: np.ndarray,
    market_low: np.ndarray,
    eligible: np.ndarray,
    calibration: np.ndarray | None = None,
    scale_full: np.ndarray | None = None,
    market_segments: np.ndarray | None = None,
    avail_prefix: np.ndarray | None = None,
    fit_idx: int | None = None,
    sl_mult: float = _DEFAULT_SL_MULT,
    pt_mult: float = _DEFAULT_PT_MULT,
    target_mode: str = "triple_barrier",
    y_breach_override: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    half_life: float | None = None,
    l2_lambda: float | None = None,
    use_orthogonalizer: bool = False,
    model_type: str = "l2_logistic",
    use_afml_uniqueness: bool = True,
    cal_target_sessions: int | None = None,
    support_window: int = 5,
    min_train_samples: int = 30,
    min_cal_samples: int = 15,
) -> AsymmetricBarrierRiskModel | None:
    """Fit a strictly causal, path-purged ``AsymmetricBarrierRiskModel``.

    Parameters
    ----------
    horizon:
        Forecast horizon in trading sessions (e.g. ``1``, ``5``, ``21``).
    columns:
        Column names corresponding to columns of ``x_matrix``.
    x_matrix:
        2D float feature matrix of length ``N``.
    market_close, market_high, market_low:
        Roll-adjusted (or raw) OHLC price arrays of length ``N``.
    eligible:
        Boolean eligibility mask of length ``N``.
    calibration:
        Optional base calibration index array; if shorter than ``cal_target_sessions``
        and more matured history is available, expands up to ``min(cal_target, len(elig)//3)``
        while maintaining strict ``tr_b + horizon < cal_b_start`` and ``avail_prefix`` purging.
    scale_full:
        Conditional volatility scale array required when ``target_mode == "triple_barrier"``
        and ``y_breach_override`` is ``None``.
    target_mode:
        ``"triple_barrier"`` (exact ``compute_triple_barrier_labels``) or
        ``"support_breach"`` (GJR-asymmetric / median-vol support breach via
        ``compute_support_breach_labels``).
    use_orthogonalizer:
        When ``True`` and optional features are present alongside core features,
        projects optional features onto weighted-Ridge residuals orthogonal to core features.
    model_type:
        ``"l2_logistic"`` (default), ``"ridge"``, or ``"blend"``.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1")
    if target_mode not in {"triple_barrier", "support_breach"}:
        raise ValueError("target_mode must be 'triple_barrier' or 'support_breach'")
    if model_type not in {"l2_logistic", "ridge", "blend"}:
        raise ValueError("model_type must be 'l2_logistic', 'ridge', or 'blend'")

    x_arr = np.asarray(x_matrix, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError("x_matrix must be 2D")
    n = x_arr.shape[0]
    if n == 0:
        return None
    if len(columns) != x_arr.shape[1]:
        raise ValueError("columns length must match x_matrix.shape[1]")

    cur_idx = (n - 1) if fit_idx is None else int(fit_idx)
    if cur_idx < 0 or cur_idx >= n:
        return None

    col_idx = {str(name): i for i, name in enumerate(columns)}
    selected_names = tuple(feature_names) if feature_names is not None else BARRIER_EXTRA_FEATURES
    risk_cols = tuple(col_idx[c] for c in selected_names if c in col_idx)
    if not risk_cols:
        return None

    avail_arr: np.ndarray | None = None
    if avail_prefix is not None:
        avail_arr = np.asarray(avail_prefix, dtype=np.int64).reshape(-1)
        if avail_arr.size < cur_idx + 1:
            return None
        avail_arr = avail_arr[: cur_idx + 1]

    elig_arr = np.asarray(eligible, dtype=bool).reshape(-1)[: cur_idx + 1]
    c_pref = np.asarray(market_close, dtype=np.float64).reshape(-1)[: cur_idx + 1]
    h_pref = np.asarray(market_high, dtype=np.float64).reshape(-1)[: cur_idx + 1]
    l_pref = np.asarray(market_low, dtype=np.float64).reshape(-1)[: cur_idx + 1]
    seg_pref = np.asarray(market_segments).reshape(-1)[: cur_idx + 1] if market_segments is not None else None

    if y_breach_override is not None:
        y_ov_full = np.asarray(y_breach_override, dtype=np.float64).reshape(-1)
        if y_ov_full.size < cur_idx + 1:
            raise ValueError(
                f"y_breach_override length {y_ov_full.size} must be >= fit_idx + 1 ({cur_idx + 1})"
            )
        y_breach = y_ov_full[: cur_idx + 1].copy()
        # Enforce strict endpoint maturity even on override labels
        y_breach[max(0, cur_idx - h + 1) :] = np.nan
        if avail_arr is not None:
            if avail_arr[cur_idx] == NAT_NS:
                return None
            cutoff = int(avail_arr[cur_idx])
            m = cur_idx - h + 1
            if m > 0:
                bad_av = (avail_arr == NAT_NS) | (avail_arr > cutoff)
                cs = np.empty(cur_idx + 2, dtype=np.int64)
                cs[0] = 0
                np.cumsum(bad_av, out=cs[1:])
                not_matured = (cs[h + 1 : m + h + 1] - cs[:m]) > 0
                y_breach[:m] = np.where(not_matured, np.nan, y_breach[:m])
    elif target_mode == "triple_barrier":
        if scale_full is None:
            raise ValueError("scale_full is required when target_mode='triple_barrier'")
        sc_pref = np.asarray(scale_full, dtype=np.float64).reshape(-1)[: cur_idx + 1]
        tb = compute_triple_barrier_labels(
            c_pref,
            h_pref,
            l_pref,
            sc_pref,
            h,
            pt_mult=pt_mult,
            sl_mult=sl_mult,
            segments=seg_pref,
            avail_ns=avail_arr,
            fit_idx=cur_idx,
        )
        y_breach = tb["downside_breach"]
    else:
        sb = compute_support_breach_labels(
            c_pref,
            l_pref,
            h,
            support_window=support_window,
            sl_mult=sl_mult,
            segments=seg_pref,
            avail_ns=avail_arr,
            fit_idx=cur_idx,
        )
        y_breach = sb["support_breach"]

    usable_b = elig_arr & np.isfinite(y_breach)
    if avail_arr is not None:
        usable_b &= avail_arr != NAT_NS

    elig_b = np.flatnonzero(usable_b)
    if len(elig_b) < min_train_samples + min_cal_samples + h:
        return None

    cal_target = _DEFAULT_CAL_TARGET.get(h, 504) if cal_target_sessions is None else int(cal_target_sessions)
    if calibration is not None:
        cal_in = np.asarray(calibration, dtype=np.int64).reshape(-1)
        cal_in = cal_in[(cal_in >= 0) & (cal_in <= cur_idx)]
        cal_base = cal_in[usable_b[cal_in]]
        cal_len = max(len(cal_base), min(cal_target, len(elig_b) // 3))
    else:
        cal_len = min(cal_target, len(elig_b) // 3)
    cal_len = max(cal_len, min_cal_samples)
    if cal_len >= len(elig_b):
        return None

    cal_b = elig_b[-cal_len:]
    if len(cal_b) < min_cal_samples:
        return None
    cal_b_start = int(cal_b[0])

    tr_b = elig_b[elig_b + h < cal_b_start]
    if avail_arr is not None and len(tr_b) > 0:
        path_win = np.lib.stride_tricks.sliding_window_view(avail_arr, h + 1)
        cal_b_min_ts = int(np.min(path_win[cal_b]))
        tr_b_max_ts = np.max(path_win[tr_b], axis=1)
        tr_b = tr_b[tr_b_max_ts < cal_b_min_ts]
    if len(tr_b) < min_train_samples:
        return None

    y_tr_b = np.clip(y_breach[tr_b].astype(np.float64), 0.0, 1.0)
    y_ca_b = np.clip(y_breach[cal_b].astype(np.float64), 0.0, 1.0)

    # AFML uniqueness x exponential recency sample weights normalized to mean 1.
    hl = _DEFAULT_HALF_LIFE.get(h, 2520.0) if half_life is None else float(half_life)
    if not math.isfinite(hl) or hl <= 0.0:
        raise ValueError("half_life must be positive and finite")
    age_b = np.maximum((tr_b[-1] - tr_b).astype(np.float64), 0.0)
    decay = np.exp(-math.log(2.0) * np.minimum(age_b / hl, 500.0))
    if use_afml_uniqueness and h > 1:
        uniq = _compute_sample_uniqueness(tr_b.astype(np.int64, copy=False), h)
        raw_w = np.maximum(uniq * decay, 1e-12)
    else:
        raw_w = np.maximum(decay, 1e-12)
    w_tr_b = raw_w / max(float(np.mean(raw_w)), 1e-12)

    # Anchor prior to unweighted long-run expanding breach rate (avoids lagging-regime prior inversion at 21d).
    all_y = np.concatenate([y_tr_b, y_ca_b])
    prior_breach = float(np.clip((np.sum(all_y) + 1.0) / (len(all_y) + 2.0), 1e-4, 1.0 - 1e-4))
    w_base_rate = float(np.clip(np.average(y_tr_b, weights=w_tr_b), 1e-4, 1.0 - 1e-4))

    x_sub_tr = x_arr[tr_b][:, risk_cols]
    x_sub_ca = x_arr[cal_b][:, risk_cols]

    # Partition local indices into core vs optional for optional causal orthogonalization.
    core_set = frozenset(BARRIER_CORE_FEATURES)
    risk_names = [str(columns[idx]) for idx in risk_cols]
    base_local = tuple(i for i, nm in enumerate(risk_names) if nm in core_set)
    extra_local = tuple(i for i, nm in enumerate(risk_names) if nm not in core_set)

    w_sum = float(np.sum(w_tr_b))
    min_obs_w = min(120.0, max(20.0, 0.20 * w_sum))

    ortho: OnlineOrthogonalizer | None = None
    if use_orthogonalizer and base_local and extra_local:
        xb_tr = x_sub_tr[:, base_local]
        xe_tr = x_sub_tr[:, extra_local]
        med_b, mu_b, sd_b, act_b, zb_tr = _fit_standardizer(xb_tr, w_tr_b, min_obs_w)

        fin_e = np.isfinite(xe_tr)
        obs_w_e = np.sum(np.where(fin_e, w_tr_b[:, None], 0.0), axis=0)
        has_obs_e = obs_w_e >= min_obs_w

        ortho = OnlineOrthogonalizer().fit(xb_tr, xe_tr, sample_weight=w_tr_b, ridge_lam=25.0)
        ze_tr = ortho.transform(xb_tr, xe_tr)
        ze_tr = np.where(fin_e, ze_tr, 0.0)
        act_e = has_obs_e & (~ortho.degenerate_mask_)
        if not np.all(act_e):
            ze_tr[:, ~act_e] = 0.0

        z_tr = np.hstack([zb_tr, ze_tr])
        active = np.concatenate([act_b, act_e])
        med, mu, sd = med_b, mu_b, sd_b
    else:
        base_local = tuple(range(len(risk_cols)))
        extra_local = ()
        med, mu, sd, active, z_tr = _fit_standardizer(x_sub_tr, w_tr_b, min_obs_w)

    lam = _DEFAULT_L2_LAMBDA.get(h, 500.0) if l2_lambda is None else float(l2_lambda)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError("l2_lambda must be non-negative and finite")

    if model_type == "l2_logistic":
        coef, intercept = _fit_weighted_l2_logistic(z_tr, y_tr_b, w_tr_b, active, lam)
    elif model_type == "ridge":
        coef, intercept = _fit_weighted_ridge_logit(z_tr, y_tr_b, w_tr_b, active, lam)
    else:
        w_log, b_log = _fit_weighted_l2_logistic(z_tr, y_tr_b, w_tr_b, active, lam)
        w_rdg, b_rdg = _fit_weighted_ridge_logit(z_tr, y_tr_b, w_tr_b, active, lam)
        coef = 0.5 * (w_log + w_rdg)
        intercept = 0.5 * (b_log + b_rdg)

    # Evaluate raw probabilities on purged calibration set & fit MonotonicShrinkageCalibrator.
    if ortho is not None and extra_local:
        xb_ca = x_sub_ca[:, base_local]
        xe_ca = x_sub_ca[:, extra_local]
        zb_ca = np.clip((np.where(np.isfinite(xb_ca), xb_ca, med[None, :]) - mu[None, :]) / sd[None, :], -_CLIP_Z, _CLIP_Z)
        ze_ca = ortho.transform(xb_ca, xe_ca)
        ze_ca = np.where(np.isfinite(xe_ca), ze_ca, 0.0)
        z_ca = np.hstack([zb_ca, ze_ca])
    else:
        xf_ca = np.where(np.isfinite(x_sub_ca), x_sub_ca, med[None, :])
        z_ca = np.clip((xf_ca - mu[None, :]) / sd[None, :], -_CLIP_Z, _CLIP_Z)
    if not np.all(active):
        z_ca[:, ~active] = 0.0

    eta_ca = _row_indep_dot(z_ca, coef) + float(intercept)
    p_raw_ca = prior_adjusted_probabilities(
        expit(np.clip(eta_ca, -12.0, 12.0)),
        weighted_base_rate=w_base_rate,
        unweighted_prior=prior_breach,
    )

    eff_n_b = float(len(cal_b)) / float(h)
    cal_model = MonotonicShrinkageCalibrator(
        l2_slope=1.5,
        l2_intercept=150.0,
        max_slope=1.5,
        standardize_logits=False,
        inputs_are_logits=False,
        intercept_max_delta=0.06,
    ).fit(p_raw_ca, y_ca_b, prior_prob=prior_breach, effective_n=eff_n_b)

    # Principled effective-sample-size shrinkage weight between MonotonicShrinkageCalibrator
    # and full-history prior-anchored L2-logistic probabilities.
    cal_blend_weight = eff_n_b / (eff_n_b + 60.0)
    w_cal = float(np.clip(cal_blend_weight, 0.0, 1.0))
    p_cal_raw = cal_model.predict_proba(p_raw_ca)
    p_blend_ca = w_cal * p_cal_raw + (1.0 - w_cal) * p_raw_ca
    p_cal_final = np.clip(
        np.where(np.isfinite(p_blend_ca), p_blend_ca, prior_breach),
        1e-6,
        1.0 - 1e-6,
    )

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

    return AsymmetricBarrierRiskModel(
        horizon=h,
        sl_mult=float(sl_mult),
        pt_mult=float(pt_mult),
        risk_cols=risk_cols,
        base_local_cols=base_local,
        extra_local_cols=extra_local,
        med=med,
        mu=mu,
        sd=sd,
        active=active,
        coef=coef,
        intercept=float(intercept),
        weighted_base_rate=w_base_rate,
        calibrator=cal_model,
        prior_breach=prior_breach,
        cal_blend_weight=cal_blend_weight,
        elevated_threshold=elevated_thr,
        orthogonalizer=ortho,
        target_mode=target_mode,
        moderate_threshold=moderate_thr,
        cal_elevated_precision=cal_elevated_precision,
        cal_elevated_recall=cal_elevated_recall,
        cal_alert_rate=cal_alert_rate,
    )
