"""Causal probability calibration, AFML weighting, jump-regime filtering, and ACI intervals."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import datetime as _dt
import math
import re as _re

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import expit, logit

__all__ = [
    "AdaptiveConformalInterval",
    "CausalJumpRegimeFilter",
    "MonotonicShrinkageCalibrator",
    "NAT_NS",
    "is_endpoint_matured",
    "matured_label_mask",
    "parse_avail_ns",
    "parse_session_dates_ns",
    "validate_market_timeline",
    "compute_afml_sample_weights",
    "compute_holding_period_low_returns",
    "compute_segmented_stress_prob",
    "compute_triple_barrier_labels",
    "confidence_tier",
    "conformal_quantile",
    "dmspe_combine_probabilities",
    "prior_adjusted_probabilities",
    "regularized_horizon_prior",
    "ridge_standardized_score",
    "rsz_standardized_score",
    "systematic_resample_indices",
    "weighted_quantiles",
]

_RECENT_PRIOR_WEIGHTS: dict[int, float] = {1: 0.45, 5: 0.25, 21: 0.10}
_DEFAULT_HALF_LIVES: dict[int, float] = {1: 756.0, 5: 1008.0, 21: 1512.0}


NAT_NS: int = int(np.iinfo(np.int64).min)


def _mask_raw_numeric_temporal_inputs(values: ArrayLike) -> tuple[pd.Series, np.ndarray]:
    """Coerce raw int/float/bool temporal inputs to NaT so epoch numbers never masquerade as 1970 dates."""
    s = values.reset_index(drop=True) if isinstance(values, pd.Series) else pd.Series(list(values) if not isinstance(values, np.ndarray) or values.ndim == 0 else values)
    if s.empty:
        return s, np.zeros(0, dtype=bool)
    if pd.api.types.is_bool_dtype(s.dtype) or pd.api.types.is_numeric_dtype(s.dtype):
        return pd.Series([pd.NaT] * len(s), dtype="object"), np.ones(len(s), dtype=bool)
    if s.dtype == object:
        bad = np.fromiter(
            (isinstance(v, (int, float, np.number, bool, np.bool_)) and not isinstance(v, pd.Timestamp) for v in s),
            dtype=bool,
            count=len(s),
        )
        if bad.any():
            s = s.mask(bad, pd.NaT)
        return s, bad
    return s, np.zeros(len(s), dtype=bool)


def _datetime_index_to_ns(dates: pd.DatetimeIndex) -> np.ndarray:
    try:
        return dates.as_unit("ns").asi8
    except pd.errors.OutOfBoundsDatetime:
        valid = (dates >= pd.Timestamp.min.tz_localize("UTC")) & (dates <= pd.Timestamp.max.tz_localize("UTC"))
        return dates.where(valid).as_unit("ns").asi8


def parse_avail_ns(values: ArrayLike) -> np.ndarray:
    """Parse UTC availability, explicitly converting pandas' variable resolution to ns."""
    cleaned, _ = _mask_raw_numeric_temporal_inputs(values)
    if cleaned.empty:
        return np.empty(0, dtype=np.int64)
    dates = pd.DatetimeIndex(pd.to_datetime(cleaned, utc=True, format="mixed", errors="coerce"))
    return _datetime_index_to_ns(dates)


_STRICT_SESSION_DATE_RE = _re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]00:00:00(?:\.0+)?(?:Z|z|[+-]00:?00)?)?$"
)


def _is_valid_strict_session_date_elem(v: object) -> bool:
    if v is None or v is pd.NaT:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    if isinstance(v, str):
        return _STRICT_SESSION_DATE_RE.fullmatch(v.strip()) is not None
    if isinstance(v, _dt.datetime):
        if v.tzinfo is not None and v.utcoffset() != _dt.timedelta(0):
            return False
        return (v.hour, v.minute, v.second, v.microsecond, getattr(v, "nanosecond", 0)) == (0, 0, 0, 0, 0)
    if isinstance(v, (_dt.date, np.datetime64)):
        return True
    return True


def parse_session_dates_ns(values: ArrayLike, *, strict_calendar_day: bool = True) -> np.ndarray:
    """Parse session calendar dates to UTC midnight int64 nanoseconds."""
    cleaned, _ = _mask_raw_numeric_temporal_inputs(values)
    if cleaned.empty:
        return np.empty(0, dtype=np.int64)
    if strict_calendar_day:
        obj = cleaned.astype("object")
        bad_elem = np.fromiter(
            (not _is_valid_strict_session_date_elem(v) for v in obj),
            dtype=bool,
            count=len(obj),
        )
        if bad_elem.any():
            obj = obj.mask(bad_elem, pd.NaT)
        cleaned = obj
    parsed = pd.DatetimeIndex(pd.to_datetime(cleaned, utc=True, format="mixed", errors="coerce"))
    norm = parsed.normalize()
    if strict_calendar_day:
        non_midnight = parsed.notna() & (parsed != norm)
        if non_midnight.any():
            norm = norm.where(~non_midnight)
    return _datetime_index_to_ns(norm)


def validate_market_timeline(
    market_df: pd.DataFrame,
    *,
    require_monotonic_avail: bool = True,
    allow_nat_avail: bool = False,
    avail_ns: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Enforce chronological session dates, `available_at >= date`, and optional cutoff monotonicity."""
    if "date" not in market_df.columns:
        raise ValueError("market_df must contain a 'date' column")
    if market_df.empty:
        empty_avail = np.empty(0, dtype=np.int64) if ("available_at" in market_df.columns or avail_ns is not None) else None
        return np.empty(0, dtype=np.int64), empty_avail
    dates_ns = parse_session_dates_ns(market_df["date"], strict_calendar_day=True)
    if np.any(dates_ns == NAT_NS) or (len(dates_ns) > 1 and np.any(np.diff(dates_ns) <= 0)):
        raise ValueError("market_df dates must be valid, unique and strictly increasing")

    if avail_ns is None:
        if "available_at" not in market_df.columns:
            return dates_ns, None
        avail_arr = parse_avail_ns(market_df["available_at"])
    else:
        avail_arr = np.asarray(avail_ns, dtype=np.int64)
        if len(avail_arr) != len(dates_ns):
            raise ValueError("available_at length must match market_df")

    if not allow_nat_avail and np.any(avail_arr == NAT_NS):
        raise ValueError("available_at must be valid and non-decreasing")
    valid = avail_arr != NAT_NS
    if np.any(valid):
        if np.any(avail_arr[valid] < dates_ns[valid]):
            raise ValueError("available_at cannot precede session date")
        if require_monotonic_avail and int(np.sum(valid)) > 1 and np.any(np.diff(avail_arr[valid]) < 0):
            raise ValueError("available_at must be valid and non-decreasing")
    return dates_ns, avail_arr


def is_endpoint_matured(
    origin_idx: int,
    horizon: int,
    current_idx: int,
    avail_ns: np.ndarray | None = None,
    origin_avail_ns: np.ndarray | None = None,
    endpoint_avail_ns: np.ndarray | None = None,
) -> bool:
    """Require both observations of a return to be known at the current cutoff."""
    end = origin_idx + horizon
    if origin_idx < 0 or horizon < 0 or end > current_idx:
        return False
    if avail_ns is None:
        return True
    origins = avail_ns if origin_avail_ns is None else origin_avail_ns
    endpoints = avail_ns if endpoint_avail_ns is None else endpoint_avail_ns
    if current_idx >= len(avail_ns) or origin_idx >= len(origins) or end >= len(endpoints):
        return False
    cutoff = avail_ns[current_idx]
    return bool(NAT_NS < origins[origin_idx] <= cutoff and NAT_NS < endpoints[end] <= cutoff)


def matured_label_mask(
    n: int,
    horizon: int,
    fit_idx: int,
    avail_ns: np.ndarray | None,
    endpoint_avail_ns: np.ndarray | None = None,
    origin_avail_ns: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized is_endpoint_matured for all n origins, including the unobserved tail."""
    mask = np.zeros(n, dtype=bool)
    count = min(n, fit_idx - horizon + 1)
    if horizon < 0 or count <= 0:
        return mask
    if avail_ns is None:
        mask[:count] = True
        return mask
    if fit_idx >= len(avail_ns) or avail_ns[fit_idx] == NAT_NS:
        return mask
    cutoff = avail_ns[fit_idx]
    origins = avail_ns if origin_avail_ns is None else origin_avail_ns
    endpoints = avail_ns if endpoint_avail_ns is None else endpoint_avail_ns
    count = min(count, len(origins), len(endpoints) - horizon)
    if count > 0:
        start = origins[:count]
        end = endpoints[horizon:horizon + count]
        mask[:count] = (start != NAT_NS) & (start <= cutoff) & (end != NAT_NS) & (end <= cutoff)
    return mask


def regularized_horizon_prior(
    training_up_rate: float,
    calibration_up_rate: float,
    horizon: int,
) -> float:
    """Horizon-aware blend of long-run training up-rate and recent calibration up-rate."""
    h = max(int(horizon), 1)
    w_recent = _RECENT_PRIOR_WEIGHTS.get(h, min(0.45, 0.5 / math.sqrt(float(h))))

    train_ok = math.isfinite(training_up_rate)
    cal_ok = math.isfinite(calibration_up_rate)
    if train_ok and cal_ok:
        prior = (1.0 - w_recent) * float(training_up_rate) + w_recent * float(calibration_up_rate)
    elif train_ok:
        prior = float(training_up_rate)
    elif cal_ok:
        prior = float(calibration_up_rate)
    else:
        prior = 0.5
    return float(np.clip(prior, 1e-5, 1.0 - 1e-5))


@dataclass
class MonotonicShrinkageCalibrator:
    """Monotone shrinkage logistic calibrator constrained to non-negative slope."""

    l2_slope: float = 3.0
    l2_intercept: float = 6.0
    max_slope: float = 1.0
    min_prob: float = 1e-5
    standardize_logits: bool = False
    inputs_are_logits: bool = False
    intercept_max_delta: float | None = None

    slope: float = field(default=0.0, init=False)
    intercept: float = field(default=0.0, init=False)
    logit_center: float = field(default=0.0, init=False)
    logit_scale: float = field(default=1.0, init=False)
    prior_prob: float = field(default=0.5, init=False)
    effective_n: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.l2_slope < 0.0 or self.l2_intercept < 0.0:
            raise ValueError("L2 penalties must be non-negative")
        if self.max_slope < 0.0:
            raise ValueError("max_slope must be non-negative")
        if not (0.0 < self.min_prob < 0.5):
            raise ValueError("min_prob must lie in (0, 0.5)")
        if self.intercept_max_delta is not None and (
            not math.isfinite(self.intercept_max_delta) or self.intercept_max_delta < 0.0
        ):
            raise ValueError("intercept_max_delta must be non-negative and finite")

    def fit(
        self,
        raw_probs: ArrayLike,
        y_binary: ArrayLike,
        prior_prob: float,
        effective_n: float,
    ) -> MonotonicShrinkageCalibrator:
        """Fit monotone shrunk logistic mapping p = sigmoid(a * (z - mu_z) + b)."""
        p_prior = 0.5 if not math.isfinite(prior_prob) else float(prior_prob)
        p_prior = float(np.clip(p_prior, self.min_prob, 1.0 - self.min_prob))
        prior_logit = float(logit(p_prior))

        self.prior_prob = p_prior
        self.effective_n = float(effective_n) if math.isfinite(effective_n) else 0.0
        self.logit_scale = 1.0

        probs = np.asarray(raw_probs, dtype=np.float64).reshape(-1)
        targets = np.asarray(y_binary, dtype=np.float64).reshape(-1)
        if probs.size != targets.size:
            raise ValueError("raw_probs and y_binary must have the same length")

        if self.inputs_are_logits:
            valid = np.isfinite(targets)
            targets = targets[valid]
            raw_valid = probs[valid]
            z = np.where(np.isfinite(raw_valid), raw_valid, 0.0)
        else:
            valid = np.isfinite(probs) & np.isfinite(targets)
            probs = probs[valid]
            targets = targets[valid]
            z = (
                logit(np.clip(probs, self.min_prob, 1.0 - self.min_prob))
                if probs.size > 0
                else np.empty(0, dtype=np.float64)
            )

        if z.size == 0:
            self.logit_center = 0.0
            self.slope = 0.0
            self.intercept = prior_logit
            return self

        mu_z = float(np.mean(z))
        d = z - mu_z
        self.logit_center = mu_z

        y = np.clip(targets, 0.0, 1.0)
        single_class = bool(np.all(y == y[0]))
        if self.standardize_logits:
            sd_z = float(np.std(d))
            if single_class or not math.isfinite(sd_z) or sd_z < 1e-8:
                self.slope = 0.0
                self.intercept = prior_logit
                return self
            self.logit_scale = sd_z
            d_fit = np.clip(d / sd_z, -3.5, 3.5)
        else:
            constant_input = bool(np.ptp(d) < 1e-12)
            if single_class or constant_input:
                self.slope = 0.0
                self.intercept = prior_logit
                return self
            d_fit = d

        n_eff = max(self.effective_n, 5.0)
        lam_a = float(self.l2_slope) / n_eff
        lam_b = float(self.l2_intercept) / n_eff
        inv_n = 1.0 / float(z.size)

        def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a = float(params[0])
            b = float(params[1])
            eta = a * d_fit + b
            # Numerically stable mean binary cross-entropy: log(1 + exp(eta)) - y * eta
            bce = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
            diff_b = b - prior_logit
            loss = bce + 0.5 * lam_a * (a * a) + 0.5 * lam_b * (diff_b * diff_b)

            resid = expit(eta) - y
            grad_a = float(np.dot(resid, d_fit)) * inv_n + lam_a * a
            grad_b = float(np.sum(resid)) * inv_n + lam_b * diff_b
            return loss, np.array([grad_a, grad_b], dtype=np.float64)

        if self.intercept_max_delta is None:
            b_lo, b_hi = -2.5, 2.5
        else:
            delta = float(self.intercept_max_delta)
            b_lo = max(-2.5, prior_logit - delta)
            b_hi = min(2.5, prior_logit + delta)
            if b_lo > b_hi:
                b_lo = b_hi = float(np.clip(prior_logit, -2.5, 2.5))

        b_init = float(np.clip(prior_logit, b_lo, b_hi))
        x0 = np.array([0.0, b_init], dtype=np.float64)
        bounds = [(0.0, float(self.max_slope)), (b_lo, b_hi)]

        result = minimize(
            objective_and_grad,
            x0=x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 200},
        )
        opt_a = float(np.clip(result.x[0], 0.0, float(self.max_slope)))
        opt_b = float(np.clip(result.x[1], b_lo, b_hi))
        if opt_a < 1e-12:
            opt_a = 0.0
        self.slope = opt_a
        self.intercept = opt_b
        return self

    def predict_proba(self, raw_probs: ArrayLike) -> np.ndarray:
        """Transform raw probabilities or logits into calibrated 1D probabilities in (0, 1)."""
        arr = np.asarray(raw_probs, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return np.empty(0, dtype=np.float64)

        if self.inputs_are_logits:
            z = np.where(np.isfinite(arr), arr, 0.0)
        else:
            finite = np.isfinite(arr)
            z = np.full(arr.size, self.logit_center, dtype=np.float64)
            if np.any(finite):
                clipped = np.clip(arr[finite], self.min_prob, 1.0 - self.min_prob)
                z[finite] = logit(clipped)

        d = z - self.logit_center
        if self.standardize_logits:
            d = np.clip(d / self.logit_scale, -3.5, 3.5)

        eta = self.slope * d + self.intercept
        probs = expit(eta)
        return np.clip(probs, 1e-15, 1.0 - 1e-15)


def weighted_quantiles(
    values: ArrayLike,
    weights: ArrayLike,
    probs: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> tuple[float, ...]:
    """Compute centered-CDF weighted quantiles for finite values with positive weights."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if v.size != w.size:
        raise ValueError("values and weights must have identical lengths")

    p_arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    if p_arr.size == 0:
        return ()

    valid = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(valid):
        return tuple(0.0 for _ in range(p_arr.size))

    v_ok = v[valid]
    w_ok = w[valid]
    if v_ok.size == 1:
        val = float(v_ok[0])
        return tuple(val for _ in range(p_arr.size))

    order = np.argsort(v_ok, kind="mergesort")
    v_sorted = v_ok[order]
    w_sorted = w_ok[order]
    cum_w = np.cumsum(w_sorted)
    cdf = (cum_w - 0.5 * w_sorted) / float(cum_w[-1])
    interp = np.interp(p_arr, cdf, v_sorted)
    return tuple(float(x) for x in interp)


def prior_adjusted_probabilities(
    raw_probs: ArrayLike,
    weighted_base_rate: float,
    unweighted_prior: float,
    *,
    min_prob: float = 1e-5,
) -> np.ndarray:
    """Re-anchor weighted-fit probabilities to the unweighted empirical prior in log-odds space."""
    if not math.isfinite(min_prob) or not (0.0 < min_prob < 0.5):
        raise ValueError("min_prob must lie in (0, 0.5)")
    eps = float(min_prob)
    prior_val = 0.5 if not math.isfinite(unweighted_prior) else float(unweighted_prior)
    prior_clipped = float(np.clip(prior_val, eps, 1.0 - eps))
    base_val = prior_clipped if not math.isfinite(weighted_base_rate) else float(weighted_base_rate)
    base_clipped = float(np.clip(base_val, eps, 1.0 - eps))

    arr = np.asarray(raw_probs, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)

    out = np.full(arr.size, prior_clipped, dtype=np.float64)
    finite = np.isfinite(arr)
    if np.any(finite):
        p_clipped = np.clip(arr[finite], eps, 1.0 - eps)
        shifted_logit = logit(p_clipped) - float(logit(base_clipped)) + float(logit(prior_clipped))
        out[finite] = expit(shifted_logit)
    return out


def _compute_sample_uniqueness(pos_idx: np.ndarray, horizon: int) -> np.ndarray:
    """Compute López de Prado (AFML Ch. 4) average uniqueness u_i over active intervals [p_i, p_i + h - 1]."""
    n = pos_idx.size
    if n == 0 or horizon <= 1:
        return np.ones(n, dtype=np.float64)

    p_min = int(np.min(pos_idx))
    p_max = int(np.max(pos_idx))
    span = p_max - p_min + horizon

    if span <= 250_000:
        shifted = (pos_idx - p_min).astype(np.int64, copy=False)
        diff = np.bincount(shifted, minlength=span + 1).astype(np.int64, copy=False)
        diff -= np.bincount(shifted + horizon, minlength=span + 1).astype(np.int64, copy=False)
        conc = np.cumsum(diff[:-1])
        inv_c = np.zeros(span, dtype=np.float64)
        nz = conc > 0
        inv_c[nz] = 1.0 / conc[nz].astype(np.float64)
        prefix = np.empty(span + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(inv_c, out=prefix[1:])
        return (prefix[shifted + horizon] - prefix[shifted]) / float(horizon)

    # Sparse sweep-line for very wide spans so memory stays O(n).
    events: dict[int, int] = {}
    starts_list = pos_idx.tolist()
    for s in starts_list:
        e = s + horizon
        events[s] = events.get(s, 0) + 1
        events[e] = events.get(e, 0) - 1

    coords = sorted(events.keys())
    coord_to_idx: dict[int, int] = {x: idx for idx, x in enumerate(coords)}
    prefix_vals = [0.0] * len(coords)
    active = 0
    acc = 0.0
    for idx in range(len(coords) - 1):
        active += events[coords[idx]]
        seg_len = coords[idx + 1] - coords[idx]
        if active > 0:
            acc += float(seg_len) / float(active)
        prefix_vals[idx + 1] = acc

    inv_h = 1.0 / float(horizon)
    u = np.empty(n, dtype=np.float64)
    for i, s in enumerate(starts_list):
        u[i] = (prefix_vals[coord_to_idx[s + horizon]] - prefix_vals[coord_to_idx[s]]) * inv_h
    return u


def compute_afml_sample_weights(
    returns: ArrayLike,
    vol_scale: ArrayLike | float,
    horizon: int,
    half_life: float | None = None,
    positions: ArrayLike | None = None,
    *,
    include_uniqueness: bool = True,
) -> np.ndarray:
    """Compute AFML uniqueness x return-magnitude x exponential recency sample weights normalized to mean 1."""
    ret = np.asarray(returns, dtype=np.float64).reshape(-1)
    n = ret.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    ret_clean = np.where(np.isfinite(ret), ret, 0.0)
    vol_arr = np.broadcast_to(np.asarray(vol_scale, dtype=np.float64), (n,))
    vol_clean = np.where(np.isfinite(vol_arr) & (vol_arr > 0.0), vol_arr, 0.0)

    h = max(int(horizon), 1)
    denom = np.maximum(vol_clean * math.sqrt(float(h)), 0.002)
    mag = 0.25 + np.minimum(np.abs(ret_clean) / denom, 2.5)

    if positions is None:
        pos_clean = np.arange(n, dtype=np.float64)
        age = np.arange(n - 1, -1, -1, dtype=np.float64)
    else:
        pos = np.asarray(positions, dtype=np.float64).reshape(-1)
        if pos.size != n:
            raise ValueError("positions must match the length of returns")
        finite_pos = pos[np.isfinite(pos)]
        max_pos = float(np.max(finite_pos)) if finite_pos.size > 0 else 0.0
        pos_clean = np.where(np.isfinite(pos), pos, max_pos)
        age = np.maximum(max_pos - pos_clean, 0.0)

    hl = _DEFAULT_HALF_LIVES.get(h, 1008.0) if half_life is None else float(half_life)
    if not math.isfinite(hl) or hl <= 0.0:
        raise ValueError("half_life must be a positive finite float")

    decay = np.exp(-math.log(2.0) * np.minimum(age / hl, 500.0))
    if include_uniqueness and h > 1:
        if positions is None:
            pos_int = np.arange(n, dtype=np.int64)
        else:
            pos_int = np.rint(pos_clean).astype(np.int64)
        uniqueness = _compute_sample_uniqueness(pos_int, h)
    else:
        uniqueness = 1.0

    raw = np.maximum(uniqueness * mag * decay, 1e-12)
    mean_raw = float(np.mean(raw))
    return raw / mean_raw


def systematic_resample_indices(
    weights: ArrayLike,
    n_out: int | None = None,
) -> np.ndarray:
    """Deterministic Kitagawa low-variance systematic resampling."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    n = w.size
    m = n if n_out is None else int(n_out)
    if m < 0:
        raise ValueError("n_out must be non-negative")
    if m == 0:
        return np.empty(0, dtype=np.int64)
    if n == 0:
        raise ValueError("Cannot resample from empty weights")
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and non-negative")

    total = float(np.sum(w))
    if total <= 0.0:
        probs = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        probs = w / total

    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u = (np.arange(m, dtype=np.float64) + 0.5) / float(m)
    idx = np.searchsorted(cdf, u, side="left")
    return np.clip(idx, 0, n - 1).astype(np.int64)


def _causal_forward_fill_positive(values: np.ndarray) -> np.ndarray:
    """Causally forward-fill non-finite or non-positive prices without look-ahead."""
    if np.all(np.isfinite(values)) and np.all(values > 0.0):
        return values
    out = values.copy()
    last = 1.0
    for i in range(out.size):
        v = out[i]
        if math.isfinite(v) and v > 0.0:
            last = v
        else:
            out[i] = last
    return out


def _causal_rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Bit-exact causal trailing mean using fixed lag additions."""
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = x.copy()
    limit = min(window, n)
    for lag in range(1, limit):
        out[lag:] += x[:-lag]
    counts = np.minimum(np.arange(1, n + 1, dtype=np.float64), float(window))
    out /= counts
    return out


def _causal_rolling_max(x: np.ndarray, window: int) -> np.ndarray:
    """Bit-exact causal trailing maximum using fixed lag comparisons."""
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = x.copy()
    limit = min(window, n)
    for lag in range(1, limit):
        np.maximum(out[lag:], x[:-lag], out=out[lag:])
    return out


def _logaddexp_scalar(a: float, b: float) -> float:
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@dataclass
class CausalJumpRegimeFilter:
    """Strictly causal 2-state Statistical Jump Model (Calm=0 vs Stress=1) filter."""

    jump_penalty: float = 15.0
    min_history: int = 126
    temperature: float = 3.0
    calm_center: float = -0.35
    stress_center: float = 1.35
    z_clip: tuple[float, float] = (-3.0, 4.0)
    prior_stress: float = 0.15
    adaptive_centers: bool = True
    center_lr: float = 0.01

    def __post_init__(self) -> None:
        if self.jump_penalty < 0.0:
            raise ValueError("jump_penalty must be non-negative")
        if self.min_history < 2:
            raise ValueError("min_history must be >= 2")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if not (0.0 < self.prior_stress < 1.0):
            raise ValueError("prior_stress must lie in (0, 1)")
        if not math.isfinite(self.center_lr) or not (0.0 <= self.center_lr <= 0.5):
            raise ValueError("center_lr must lie in [0.0, 0.5]")

    def compute_stress_probability(
        self,
        close: ArrayLike,
        high: ArrayLike,
        low: ArrayLike,
        jump_penalty: float | None = None,
        min_history: int | None = None,
    ) -> np.ndarray:
        """Compute strictly causal filtered Stress regime probability p_stress[t] in [0, 1]."""
        c = np.asarray(close, dtype=np.float64).reshape(-1)
        h = np.asarray(high, dtype=np.float64).reshape(-1)
        l = np.asarray(low, dtype=np.float64).reshape(-1)
        n = c.size
        if h.size != n or l.size != n:
            raise ValueError("close, high, and low must have identical lengths")
        if n == 0:
            return np.empty(0, dtype=np.float64)

        penalty = self.jump_penalty if jump_penalty is None else float(jump_penalty)
        warmup = self.min_history if min_history is None else int(min_history)
        if penalty < 0.0:
            raise ValueError("jump_penalty must be non-negative")
        warmup = max(warmup, 2)

        c = _causal_forward_fill_positive(c)
        h = _causal_forward_fill_positive(h)
        l = _causal_forward_fill_positive(l)

        # Strictly local causal log-returns and shocks
        r = np.zeros(n, dtype=np.float64)
        if n > 1:
            r[1:] = np.log(c[1:] / c[:-1])

        ret_5 = np.zeros(n, dtype=np.float64)
        if n > 5:
            ret_5[5:] = np.log(c[5:] / c[:-5])
        early_end = min(5, n)
        if early_end > 1:
            ret_5[1:early_end] = np.log(c[1:early_end] / c[0])
        neg_ret_5 = np.maximum(0.0, -ret_5)

        r2 = r * r
        neg_r = np.minimum(r, 0.0)
        neg_r2 = neg_r * neg_r

        eff_high = np.maximum(h, c)
        eff_low = np.minimum(l, c)
        hl_range = np.log(eff_high / np.maximum(eff_low, 1e-12))

        rv_5 = np.sqrt(_causal_rolling_mean(r2, 5))
        rv_20 = np.sqrt(_causal_rolling_mean(r2, 20))
        down_sv_20 = np.sqrt(_causal_rolling_mean(neg_r2, 20))
        roll_high_20 = _causal_rolling_max(eff_high, 20)
        dd_20 = np.maximum(0.0, 1.0 - c / np.maximum(roll_high_20, 1e-12))
        hl_5 = _causal_rolling_mean(hl_range, 5)

        # Six stress-oriented features (higher => higher stress), log-compressed against outliers
        feats = np.empty((n, 6), dtype=np.float64)
        feats[:, 0] = np.log(rv_5 + 1e-4)
        feats[:, 1] = np.log(rv_20 + 1e-4)
        feats[:, 2] = np.log(down_sv_20 + 1e-4)
        feats[:, 3] = np.log1p(dd_20 / 0.01)
        feats[:, 4] = np.log1p(neg_ret_5 / 0.01)
        feats[:, 5] = np.log(hl_5 + 1e-4)

        p_stress = np.full(n, float(self.prior_stress), dtype=np.float64)
        if n <= warmup:
            return p_stress

        # Strictly sequential Welford expanding mean/variance + 2-state jump forward filter.
        # Sequential updates guarantee 0.0-ULP prefix invariance under future mutation or truncation.
        z_lo, z_hi = float(self.z_clip[0]), float(self.z_clip[1])
        c0 = float(self.calm_center)
        c1 = float(self.stress_center)
        tau = float(self.temperature)
        lam_scaled = penalty / tau
        adapt_centers = bool(self.adaptive_centers) and (self.center_lr > 0.0)
        center_lr = float(self.center_lr)

        # Unpack 6-feature Welford accumulators as scalars for maximum CPython loop speed
        m0 = m1 = m2 = m3 = m4 = m5 = 0.0
        s0 = s1 = s2 = s3 = s4 = s5 = 0.0

        log_odds = math.log(self.prior_stress / (1.0 - self.prior_stress))

        f0_col = feats[:, 0].tolist()
        f1_col = feats[:, 1].tolist()
        f2_col = feats[:, 2].tolist()
        f3_col = feats[:, 3].tolist()
        f4_col = feats[:, 4].tolist()
        f5_col = feats[:, 5].tolist()

        for t in range(n):
            inv_k = 1.0 / float(t + 1)

            x0 = f0_col[t]
            d0 = x0 - m0
            m0 += d0 * inv_k
            s0 += d0 * (x0 - m0)

            x1 = f1_col[t]
            d1 = x1 - m1
            m1 += d1 * inv_k
            s1 += d1 * (x1 - m1)

            x2 = f2_col[t]
            d2 = x2 - m2
            m2 += d2 * inv_k
            s2 += d2 * (x2 - m2)

            x3 = f3_col[t]
            d3 = x3 - m3
            m3 += d3 * inv_k
            s3 += d3 * (x3 - m3)

            x4 = f4_col[t]
            d4 = x4 - m4
            m4 += d4 * inv_k
            s4 += d4 * (x4 - m4)

            x5 = f5_col[t]
            d5 = x5 - m5
            m5 += d5 * inv_k
            s5 += d5 * (x5 - m5)

            if t < warmup:
                continue

            inv_dof = 1.0 / float(t)
            z_sum = 0.0
            active = 0

            v0 = s0 * inv_dof
            if v0 > 1e-16:
                z = (x0 - m0) / math.sqrt(v0)
                if z < z_lo:
                    z = z_lo
                elif z > z_hi:
                    z = z_hi
                z_sum += z
                active += 1

            v1 = s1 * inv_dof
            if v1 > 1e-16:
                z = (x1 - m1) / math.sqrt(v1)
                if z < z_lo:
                    z = z_lo
                elif z > z_hi:
                    z = z_hi
                z_sum += z
                active += 1

            v2 = s2 * inv_dof
            if v2 > 1e-16:
                z = (x2 - m2) / math.sqrt(v2)
                if z < z_lo:
                    z = z_lo
                elif z > z_hi:
                    z = z_hi
                z_sum += z
                active += 1

            v3 = s3 * inv_dof
            if v3 > 1e-16:
                z = (x3 - m3) / math.sqrt(v3)
                if z < z_lo:
                    z = z_lo
                elif z > z_hi:
                    z = z_hi
                z_sum += z
                active += 1

            v4 = s4 * inv_dof
            if v4 > 1e-16:
                z = (x4 - m4) / math.sqrt(v4)
                if z < z_lo:
                    z = z_lo
                elif z > z_hi:
                    z = z_hi
                z_sum += z
                active += 1

            v5 = s5 * inv_dof
            if v5 > 1e-16:
                z = (x5 - m5) / math.sqrt(v5)
                if z < z_lo:
                    z = z_lo
                elif z > z_hi:
                    z = z_hi
                z_sum += z
                active += 1

            z_bar = (z_sum / float(active)) if active > 0 else 0.0
            # Transition prediction step in exact log-odds form
            if lam_scaled > 0.0:
                pred_log_odds = _logaddexp_scalar(log_odds, -lam_scaled) - _logaddexp_scalar(
                    log_odds - lam_scaled, 0.0
                )
            else:
                pred_log_odds = 0.0

            center_gap = c1 - c0
            center_mid = 0.5 * (c0 + c1)
            emission_scale = 5.0 * center_gap / tau
            log_odds = pred_log_odds + emission_scale * (z_bar - center_mid)
            if log_odds >= 0.0:
                prob = 1.0 / (1.0 + math.exp(-log_odds))
            else:
                e_lo = math.exp(log_odds)
                prob = e_lo / (1.0 + e_lo)
            p_stress[t] = prob

            if adapt_centers:
                lr0 = center_lr * (1.0 - prob)
                lr1 = center_lr * prob
                c0 = min(max((1.0 - lr0) * c0 + lr0 * z_bar, -1.2), 0.2)
                c1_floor = c0 + 0.8
                if c1_floor < 0.6:
                    c1_floor = 0.6
                c1 = min(max((1.0 - lr1) * c1 + lr1 * z_bar, c1_floor), 2.8)

        return p_stress


def compute_segmented_stress_prob(
    market_df: pd.DataFrame,
    jump_filter: CausalJumpRegimeFilter | None = None,
) -> np.ndarray:
    """Compute causal stress probability per continuous price segment."""
    if market_df.empty:
        return np.empty(0, dtype=np.float64)

    if {"index_close", "index_high", "index_low"}.issubset(market_df.columns):
        close_col, high_col, low_col = "index_close", "index_high", "index_low"
    else:
        close_col, high_col, low_col = "close", "high", "low"

    flt = jump_filter if jump_filter is not None else CausalJumpRegimeFilter()
    close_arr = market_df[close_col].to_numpy(dtype=np.float64, copy=False)
    high_arr = market_df[high_col].to_numpy(dtype=np.float64, copy=False)
    low_arr = market_df[low_col].to_numpy(dtype=np.float64, copy=False)

    if "segment" not in market_df.columns:
        return flt.compute_stress_probability(close_arr, high_arr, low_arr)

    out = np.empty(len(market_df), dtype=np.float64)
    pos_series = pd.Series(np.arange(len(market_df), dtype=np.intp))
    for _, grp_pos in pos_series.groupby(market_df["segment"].to_numpy(), sort=False, dropna=False):
        idx = grp_pos.to_numpy(dtype=np.intp, copy=False)
        out[idx] = flt.compute_stress_probability(close_arr[idx], high_arr[idx], low_arr[idx])
    return out


def conformal_quantile(scores: ArrayLike, alpha_level: float) -> float:
    """Finite-sample conformal order statistic at index ceil((n + 1) * (1 - alpha)) - 1."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    s = s[np.isfinite(s)]
    n = s.size
    if n == 0:
        return 0.0
    alpha = float(np.clip(alpha_level, 0.0, 1.0))
    rank = int(math.ceil((n + 1) * (1.0 - alpha) - 1e-12)) - 1
    rank = min(max(rank, 0), n - 1)
    return float(np.partition(s, rank)[rank])


@dataclass
class AdaptiveConformalInterval:
    """Strictly causal delayed-feedback CQR + Asymmetric/Symmetric ACI."""

    alpha: float = 0.20
    gamma: float = 0.05
    mode: str = "asymmetric"
    alpha_min: float = 0.0
    alpha_max: float | None = None
    damping: float = 0.0

    alpha_lo: float = field(init=False)
    alpha_hi: float = field(init=False)
    alpha_sym: float = field(init=False)
    path_low_alpha_target: float = field(init=False)
    alpha_path_low: float = field(init=False)
    n_updates: int = field(default=0, init=False)
    n_path_low_updates: int = field(default=0, init=False)
    _pending: deque[tuple[int, float, float]] = field(default_factory=deque, init=False, repr=False)
    _pending_path_low: deque[tuple[int, float]] = field(default_factory=deque, init=False, repr=False)
    _tail_max: float = field(init=False, repr=False)
    _sym_max: float = field(init=False, repr=False)
    _last_cutoff_ns: int = field(default=NAT_NS, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if self.gamma < 0.0:
            raise ValueError("gamma must be non-negative")
        if self.mode not in {"asymmetric", "symmetric"}:
            raise ValueError("mode must be 'asymmetric' or 'symmetric'")
        if self.alpha_min < 0.0 or self.alpha_min >= 1.0:
            raise ValueError("alpha_min must lie in [0, 1)")
        if not math.isfinite(self.damping) or not (0.0 <= self.damping <= 1.0):
            raise ValueError("damping must lie in [0, 1]")

        self._tail_max = (
            min(1.0, max(0.5, self.alpha))
            if self.alpha_max is None
            else float(np.clip(self.alpha_max, self.alpha_min, 1.0))
        )
        self._sym_max = (
            1.0
            if self.alpha_max is None
            else float(np.clip(self.alpha_max, self.alpha_min, 1.0))
        )
        self.alpha_lo = float(np.clip(0.5 * self.alpha, self.alpha_min, self._tail_max))
        self.alpha_hi = float(np.clip(0.5 * self.alpha, self.alpha_min, self._tail_max))
        self.alpha_sym = float(np.clip(self.alpha, self.alpha_min, self._sym_max))
        self.path_low_alpha_target = float(0.5 * self.alpha)
        self.alpha_path_low = self.path_low_alpha_target

    @classmethod
    def for_horizon(
        cls,
        horizon: int,
        alpha: float = 0.20,
        mode: str = "symmetric",
    ) -> AdaptiveConformalInterval:
        """Construct an overlap-safe damped ACI preset scaled to forecast horizon."""
        h = max(int(horizon), 1)
        if mode == "symmetric":
            return cls(
                alpha=alpha,
                gamma=0.008 / float(h),
                mode="symmetric",
                alpha_min=0.04,
                alpha_max=0.38,
                damping=0.005 / float(h),
            )
        if mode == "asymmetric":
            return cls(
                alpha=alpha,
                gamma=0.006 / float(h),
                mode="asymmetric",
                alpha_min=0.02,
                alpha_max=0.22,
                damping=0.005 / float(h),
            )
        raise ValueError("mode must be 'asymmetric' or 'symmetric'")

    @property
    def pending_count(self) -> int:
        """Number of predictions currently awaiting label maturity."""
        return len(self._pending)

    @property
    def pending_path_low_count(self) -> int:
        """Number of path-low predictions currently awaiting full-path maturity."""
        return len(self._pending_path_low)

    @staticmethod
    def conformal_quantile(scores: ArrayLike, alpha_level: float) -> float:
        """Finite-sample conformal order statistic helper."""
        return conformal_quantile(scores, alpha_level)

    def record_prediction(self, origin_idx: int, q10_ret: float, q90_ret: float) -> None:
        """Enqueue a prediction interval for delayed feedback upon maturity."""
        self._pending.append((int(origin_idx), float(q10_ret), float(q90_ret)))

    def record_path_low_prediction(self, origin_idx: int, path_low_ret: float) -> None:
        """Enqueue a one-sided holding-period path-low prediction for delayed feedback."""
        self._pending_path_low.append((int(origin_idx), float(path_low_ret)))

    def update_matured_path_low(
        self,
        current_idx: int,
        realized_low_returns: ArrayLike,
        horizon: int,
        avail_ns: np.ndarray | None = None,
    ) -> int:
        """Pop and apply one-sided path-low ACI updates strictly after full path maturity."""
        h = max(int(horizon), 1)
        cur = int(current_idx)
        if avail_ns is not None and 0 <= cur < len(avail_ns) and avail_ns[cur] != NAT_NS:
            cur_ts = int(avail_ns[cur])
            if self._last_cutoff_ns != NAT_NS and cur_ts < self._last_cutoff_ns:
                raise ValueError("available_at cutoff must be non-decreasing")
            self._last_cutoff_ns = cur_ts
        low_ret = np.asarray(realized_low_returns, dtype=np.float64).reshape(-1)
        n_ret = low_ret.size

        updated = 0
        remaining: deque[tuple[int, float]] = deque()
        target_low = self.path_low_alpha_target
        max_alpha_low = min(0.35, self._sym_max)

        while self._pending_path_low:
            origin_idx, pred_low_ret = self._pending_path_low.popleft()
            if not is_endpoint_matured(origin_idx, h, cur, avail_ns) or origin_idx >= n_ret:
                remaining.append((origin_idx, pred_low_ret))
                continue
            if avail_ns is not None:
                if origin_idx + h >= len(avail_ns):
                    remaining.append((origin_idx, pred_low_ret))
                    continue
                cur_ts = int(avail_ns[cur])
                path_avail = avail_ns[origin_idx : origin_idx + h + 1]
                if not bool(np.all((path_avail != NAT_NS) & (path_avail <= cur_ts))):
                    remaining.append((origin_idx, pred_low_ret))
                    continue
            y_low_real = float(low_ret[origin_idx])
            if not math.isfinite(y_low_real):
                # Drop permanently un-scorable matured spans (e.g., contract-roll segment breaks).
                continue
            err_low = 1.0 if y_low_real < pred_low_ret else 0.0
            if self.damping > 0.0:
                next_pl = (
                    (1.0 - self.damping) * self.alpha_path_low
                    + self.damping * target_low
                    + self.gamma * (target_low - err_low)
                )
            else:
                next_pl = self.alpha_path_low + self.gamma * (target_low - err_low)
            self.alpha_path_low = float(np.clip(next_pl, 0.01, max_alpha_low))
            self.n_path_low_updates += 1
            updated += 1

        self._pending_path_low = remaining
        return updated

    def update_matured(
        self,
        current_idx: int,
        realized_returns: ArrayLike,
        horizon: int,
        avail_ns: np.ndarray | None = None,
    ) -> int:
        """Pop and apply ACI updates ONLY for matured queue entries with finite realized returns."""
        h = max(int(horizon), 1)
        cur = int(current_idx)
        if avail_ns is not None and 0 <= cur < len(avail_ns) and avail_ns[cur] != NAT_NS:
            cur_ts = int(avail_ns[cur])
            if self._last_cutoff_ns != NAT_NS and cur_ts < self._last_cutoff_ns:
                raise ValueError("available_at cutoff must be non-decreasing")
            self._last_cutoff_ns = cur_ts
        ret = np.asarray(realized_returns, dtype=np.float64).reshape(-1)
        n_ret = ret.size

        updated = 0
        remaining: deque[tuple[int, float, float]] = deque()
        target_tail = 0.5 * self.alpha

        while self._pending:
            origin_idx, q_lo_ret, q_hi_ret = self._pending.popleft()
            if not is_endpoint_matured(origin_idx, h, cur, avail_ns):
                remaining.append((origin_idx, q_lo_ret, q_hi_ret))
                continue
            if origin_idx >= n_ret:
                remaining.append((origin_idx, q_lo_ret, q_hi_ret))
                continue
            y_real = float(ret[origin_idx])
            if not math.isfinite(y_real):
                remaining.append((origin_idx, q_lo_ret, q_hi_ret))
                continue

            if self.mode == "asymmetric":
                err_lo = 1.0 if y_real < q_lo_ret else 0.0
                err_hi = 1.0 if y_real > q_hi_ret else 0.0
                if self.damping > 0.0:
                    next_lo = (
                        (1.0 - self.damping) * self.alpha_lo
                        + self.damping * target_tail
                        + self.gamma * (target_tail - err_lo)
                    )
                    next_hi = (
                        (1.0 - self.damping) * self.alpha_hi
                        + self.damping * target_tail
                        + self.gamma * (target_tail - err_hi)
                    )
                else:
                    next_lo = self.alpha_lo + self.gamma * (target_tail - err_lo)
                    next_hi = self.alpha_hi + self.gamma * (target_tail - err_hi)
                self.alpha_lo = float(np.clip(next_lo, self.alpha_min, self._tail_max))
                self.alpha_hi = float(np.clip(next_hi, self.alpha_min, self._tail_max))
            else:
                err = 1.0 if (y_real < q_lo_ret or y_real > q_hi_ret) else 0.0
                if self.damping > 0.0:
                    next_sym = (
                        (1.0 - self.damping) * self.alpha_sym
                        + self.damping * self.alpha
                        + self.gamma * (self.alpha - err)
                    )
                else:
                    next_sym = self.alpha_sym + self.gamma * (self.alpha - err)
                self.alpha_sym = float(np.clip(next_sym, self.alpha_min, self._sym_max))
            updated += 1
            self.n_updates += 1

        self._pending = remaining
        return updated

    def adjust(
        self,
        raw_q10: float,
        raw_q50: float,
        raw_q90: float,
        scale: float,
        cal_scores_lo: ArrayLike,
        cal_scores_hi: ArrayLike,
        cal_scores_sym: ArrayLike | None = None,
    ) -> tuple[float, float, float]:
        """Apply conformal quantile adjustment, rescale to return units, and enforce q10 <= q50 <= q90."""
        rq10, rq50, rq90 = sorted((float(raw_q10), float(raw_q50), float(raw_q90)))
        s = max(float(scale), 0.0) if math.isfinite(scale) else 0.0

        if self.mode == "asymmetric":
            adj_lo = conformal_quantile(cal_scores_lo, self.alpha_lo)
            adj_hi = conformal_quantile(cal_scores_hi, self.alpha_hi)
            q10_norm = rq10 - adj_lo
            q50_norm = rq50
            q90_norm = rq90 + adj_hi
        else:
            if cal_scores_sym is not None:
                sym_scores = cal_scores_sym
            else:
                lo_arr = np.asarray(cal_scores_lo, dtype=np.float64).reshape(-1)
                hi_arr = np.asarray(cal_scores_hi, dtype=np.float64).reshape(-1)
                if lo_arr.size == hi_arr.size and lo_arr.size > 0:
                    sym_scores = np.maximum(lo_arr, hi_arr)
                else:
                    sym_scores = np.concatenate((lo_arr, hi_arr))
            adj = conformal_quantile(sym_scores, self.alpha_sym)
            q10_norm = rq10 - adj
            q50_norm = rq50
            q90_norm = rq90 + adj

        q10_ret = q10_norm * s
        q50_ret = q50_norm * s
        q90_ret = q90_norm * s

        if q10_ret > q90_ret:
            mid = 0.5 * (q10_ret + q90_ret)
            q10_ret = mid
            q90_ret = mid
        q50_ret = min(max(q50_ret, q10_ret), q90_ret)
        return (float(q10_ret), float(q50_ret), float(q90_ret))


def dmspe_combine_probabilities(
    expert_cal_probs: Mapping[str, ArrayLike],
    expert_target_probs: Mapping[str, ArrayLike],
    y_cal: ArrayLike,
    effective_n: float,
    prior_prob: float | None = None,
    temperature: float = 0.5,
    equal_weight_shrinkage: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Combine expert probabilities using Brier-score DMSPE softmax weights."""
    names = list(expert_cal_probs.keys())
    if not names:
        raise ValueError("expert_cal_probs must contain at least one expert")
    if set(names) != set(expert_target_probs.keys()):
        raise ValueError("expert_cal_probs and expert_target_probs must have identical expert keys")

    fallback = (
        0.5
        if (prior_prob is None or not math.isfinite(prior_prob))
        else float(np.clip(prior_prob, 1e-5, 1.0 - 1e-5))
    )

    y = np.asarray(y_cal, dtype=np.float64).reshape(-1)
    y_valid = np.isfinite(y)
    y_clean = np.clip(y[y_valid], 0.0, 1.0)

    cal_arrays: dict[str, np.ndarray] = {}
    target_arrays: dict[str, np.ndarray] = {}
    target_len: int | None = None

    for name in names:
        cal_arr = np.asarray(expert_cal_probs[name], dtype=np.float64).reshape(-1)
        if cal_arr.size != y.size:
            raise ValueError(f"Calibration length mismatch for expert '{name}'")
        cal_arrays[name] = np.clip(np.where(np.isfinite(cal_arr), cal_arr, fallback), 0.0, 1.0)

        tgt_arr = np.asarray(expert_target_probs[name], dtype=np.float64).reshape(-1)
        if target_len is None:
            target_len = tgt_arr.size
        elif tgt_arr.size != target_len:
            raise ValueError(f"Target length mismatch for expert '{name}'")
        target_arrays[name] = np.clip(np.where(np.isfinite(tgt_arr), tgt_arr, fallback), 0.0, 1.0)

    k = len(names)
    n_eff = max(float(effective_n), 0.0) if math.isfinite(effective_n) else 0.0
    temp = max(float(temperature), 0.0) if math.isfinite(temperature) else 0.0

    if y_clean.size == 0 or n_eff == 0.0 or temp == 0.0:
        w = np.full(k, 1.0 / float(k), dtype=np.float64)
    else:
        briers = np.array(
            [float(np.mean((cal_arrays[name][y_valid] - y_clean) ** 2)) for name in names],
            dtype=np.float64,
        )
        min_brier = float(np.min(briers))
        logits = -temp * n_eff * (briers - min_brier)
        unnorm = np.exp(logits)
        w = unnorm / float(np.sum(unnorm))

    if equal_weight_shrinkage > 0.0:
        shrink = float(np.clip(equal_weight_shrinkage, 0.0, 1.0))
        w = (1.0 - shrink) * w + shrink / float(k)

    weight_dict = {name: float(weight) for name, weight in zip(names, w)}

    if target_len == 0:
        return np.empty(0, dtype=np.float64), weight_dict

    combined = np.zeros(target_len, dtype=np.float64)
    for name, weight in zip(names, w):
        combined += float(weight) * target_arrays[name]
    combined = np.clip(combined, 0.0, 1.0)
    return combined, weight_dict


def _prepare_scorer_matrices(
    x_train: ArrayLike,
    y_train: ArrayLike,
    sample_weights: ArrayLike | None,
    x_evals: tuple[ArrayLike, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Validate and coerce training/evaluation design matrices, targets, and sample weights."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    if x_tr.ndim == 1:
        x_tr = x_tr.reshape(-1, 1)
    elif x_tr.ndim != 2:
        raise ValueError("x_train must be a 1D or 2D array")

    n_samples, n_features = x_tr.shape
    y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
    if y_tr.size != n_samples:
        raise ValueError("x_train and y_train must have the same number of rows")

    if sample_weights is None:
        w_tr = np.ones(n_samples, dtype=np.float64)
    else:
        w_tr = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if w_tr.size != n_samples:
            raise ValueError("sample_weights must match the number of rows in x_train")
        if np.any(w_tr < 0.0):
            raise ValueError("sample_weights must be non-negative")

    eval_mats: list[np.ndarray] = []
    for x_ev in x_evals:
        ev = np.asarray(x_ev, dtype=np.float64)
        if ev.ndim == 1:
            if n_features == 1:
                ev = ev.reshape(-1, 1)
            elif ev.size == 0:
                ev = np.empty((0, n_features), dtype=np.float64)
            elif ev.size == n_features:
                ev = ev.reshape(1, n_features)
            else:
                raise ValueError("x_eval feature dimension must match x_train")
        elif ev.ndim == 2:
            if ev.shape[1] != n_features:
                raise ValueError("x_eval feature dimension must match x_train")
        else:
            raise ValueError("Each x_eval must be a 1D or 2D array")
        eval_mats.append(ev)

    return x_tr, y_tr, w_tr, eval_mats


def _zero_eval_scores(eval_mats: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    return tuple(np.zeros(ev.shape[0], dtype=np.float64) for ev in eval_mats)


def _weighted_median_1d(values: np.ndarray, weights: np.ndarray) -> float:
    """Deterministic weighted median reducing identically to standard median for uniform weights."""
    pos = weights > 0.0
    if not np.any(pos):
        return float(np.median(values))
    v = values[pos]
    w = weights[pos]
    if v.size == 1:
        return float(v[0])
    order = np.argsort(v, kind="mergesort")
    v_sorted = v[order]
    cum_w = np.cumsum(w[order])
    half = 0.5 * float(cum_w[-1])
    lo = min(int(np.searchsorted(cum_w, half, side="left")), v_sorted.size - 1)
    hi = min(int(np.searchsorted(cum_w, half, side="right")), v_sorted.size - 1)
    return 0.5 * float(v_sorted[lo] + v_sorted[hi])


def rsz_standardized_score(
    x_train: ArrayLike,
    y_train: ArrayLike,
    sample_weights: ArrayLike | None,
    *x_evals: ArrayLike,
    shrink_lam: float = 200.0,
    min_effective_obs: float = 60.0,
    sign_constraints: Sequence[int] | None = None,
) -> tuple[np.ndarray, ...]:
    """Rapach-Strauss-Zhou univariate L2-shrunk combination forecast z-standardized to unit variance."""
    if not math.isfinite(shrink_lam) or shrink_lam < 0.0:
        raise ValueError("shrink_lam must be non-negative and finite")
    if not math.isfinite(min_effective_obs) or min_effective_obs < 0.0:
        raise ValueError("min_effective_obs must be non-negative and finite")

    x_tr, y_tr, w_tr, eval_mats = _prepare_scorer_matrices(x_train, y_train, sample_weights, x_evals)
    signs_arr: np.ndarray | None = None
    if sign_constraints is not None:
        signs_arr = np.asarray(sign_constraints, dtype=int)
        if signs_arr.ndim != 1 or signs_arr.size != x_tr.shape[1]:
            raise ValueError("sign_constraints length must match x_train feature dimension")
    if not eval_mats:
        return ()
    if x_tr.shape[1] == 0:
        return _zero_eval_scores(eval_mats)

    valid_y = np.isfinite(y_tr) & np.isfinite(w_tr) & (w_tr > 0.0)
    n_valid = int(np.sum(valid_y))
    if n_valid < 2:
        return _zero_eval_scores(eval_mats)

    y_v = y_tr[valid_y]
    if float(np.ptp(y_v)) < 1e-12:
        return _zero_eval_scores(eval_mats)

    w_raw = w_tr[valid_y]
    w_total = float(np.sum(w_raw))
    if not math.isfinite(w_total) or w_total <= 0.0:
        return _zero_eval_scores(eval_mats)
    w_v = w_raw * (float(n_valid) / w_total)

    x_v = x_tr[valid_y]
    fin = np.isfinite(x_v)
    w_mat = np.where(fin, w_v[:, None], 0.0)
    w_sum = np.sum(w_mat, axis=0)
    w_sq_sum = np.sum(w_mat * w_mat, axis=0)
    n_eff_col = np.where(w_sq_sum > 0.0, (w_sum * w_sum) / np.maximum(w_sq_sum, 1e-30), 0.0)

    w_sum_safe = np.maximum(w_sum, 1e-30)
    x_zero = np.where(fin, x_v, 0.0)
    mu_x = np.sum(w_mat * x_zero, axis=0) / w_sum_safe
    dx = np.where(fin, x_v - mu_x, 0.0)
    var_x = np.sum(w_mat * dx * dx, axis=0) / w_sum_safe
    sd_x = np.sqrt(np.maximum(var_x, 0.0))

    col_ok = (n_eff_col >= float(min_effective_obs)) & (w_sum > 0.0) & (sd_x >= 1e-12)
    if not np.any(col_ok):
        return _zero_eval_scores(eval_mats)

    active = np.flatnonzero(col_ok)
    fin_a = fin[:, active]
    w_a = w_mat[:, active]
    w_sum_a = w_sum[active]
    mu_a = mu_x[active]
    sd_a = sd_x[active]

    z_tr = np.where(fin_a, (x_v[:, active] - mu_a) / sd_a, 0.0)
    mu_y_a = (w_a.T @ y_v) / w_sum_a
    dy_a = np.where(fin_a, y_v[:, None] - mu_y_a[None, :], 0.0)

    cov_zy = np.sum(w_a * z_tr * dy_a, axis=0)
    beta_a = cov_zy / (w_sum_a + float(shrink_lam))
    if signs_arr is not None:
        signs_a = signs_arr[active]
        beta_a = np.where(
            signs_a > 0,
            np.maximum(beta_a, 0.0),
            np.where(signs_a < 0, np.minimum(beta_a, 0.0), beta_a),
        )

    raw_tr = z_tr @ beta_a
    mu_s = float(np.mean(raw_tr))
    sd_s = float(np.std(raw_tr))
    if not math.isfinite(sd_s) or sd_s < 1e-12:
        return _zero_eval_scores(eval_mats)

    outputs: list[np.ndarray] = []
    for ev in eval_mats:
        if ev.shape[0] == 0:
            outputs.append(np.empty(0, dtype=np.float64))
            continue
        ev_sub = ev[:, active]
        z_ev = np.where(np.isfinite(ev_sub), (ev_sub - mu_a) / sd_a, 0.0)
        score = ((z_ev @ beta_a) - mu_s) / sd_s
        outputs.append(np.where(np.isfinite(score), score, 0.0))
    return tuple(outputs)


def ridge_standardized_score(
    x_train: ArrayLike,
    y_train: ArrayLike,
    sample_weights: ArrayLike | None,
    *x_evals: ArrayLike,
    l2_penalty: float = 150.0,
) -> tuple[np.ndarray, ...]:
    """Weighted median-imputed z-scored closed-form Ridge linear-probability scorer."""
    if not math.isfinite(l2_penalty) or l2_penalty < 0.0:
        raise ValueError("l2_penalty must be non-negative and finite")

    x_tr, y_tr, w_tr, eval_mats = _prepare_scorer_matrices(x_train, y_train, sample_weights, x_evals)
    if not eval_mats:
        return ()
    n_features = x_tr.shape[1]
    if n_features == 0:
        return _zero_eval_scores(eval_mats)

    valid_y = np.isfinite(y_tr) & np.isfinite(w_tr) & (w_tr > 0.0)
    n_valid = int(np.sum(valid_y))
    if n_valid < 2:
        return _zero_eval_scores(eval_mats)

    y_v = y_tr[valid_y]
    if float(np.ptp(y_v)) < 1e-12:
        return _zero_eval_scores(eval_mats)

    w_raw = w_tr[valid_y]
    w_total = float(np.sum(w_raw))
    if not math.isfinite(w_total) or w_total <= 0.0:
        return _zero_eval_scores(eval_mats)
    w_v = w_raw * (float(n_valid) / w_total)
    p_v = w_v / float(n_valid)

    x_v = x_tr[valid_y]
    fin = np.isfinite(x_v)
    has_obs = np.any(fin, axis=0)
    if not np.any(has_obs):
        return _zero_eval_scores(eval_mats)

    obs_cols = np.flatnonzero(has_obs)
    medians = np.empty(obs_cols.size, dtype=np.float64)
    x_obs = x_v[:, obs_cols]
    fin_obs = fin[:, obs_cols]
    for idx in range(obs_cols.size):
        f_col = fin_obs[:, idx]
        medians[idx] = _weighted_median_1d(x_obs[f_col, idx], w_v[f_col])

    x_imp = np.where(fin_obs, x_obs, medians[None, :])
    mu_x = p_v @ x_imp
    dx = x_imp - mu_x
    var_x = p_v @ (dx * dx)
    sd_x = np.sqrt(np.maximum(var_x, 0.0))

    non_const = sd_x >= 1e-12
    if not np.any(non_const):
        return _zero_eval_scores(eval_mats)

    active = obs_cols[non_const]
    med_a = medians[non_const]
    mu_a = mu_x[non_const]
    sd_a = sd_x[non_const]
    z_tr = dx[:, non_const] / sd_a

    y_bar = float(np.dot(p_v, y_v))
    y_c = y_v - y_bar

    k = active.size
    gram = z_tr.T @ (w_v[:, None] * z_tr)
    gram[np.diag_indices(k)] += float(l2_penalty)
    rhs = z_tr.T @ (w_v * y_c)

    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(gram, rhs, rcond=None)

    raw_tr = z_tr @ beta
    mu_s = float(np.mean(raw_tr))
    sd_s = float(np.std(raw_tr))
    if not math.isfinite(sd_s) or sd_s < 1e-12:
        return _zero_eval_scores(eval_mats)

    outputs: list[np.ndarray] = []
    for ev in eval_mats:
        if ev.shape[0] == 0:
            outputs.append(np.empty(0, dtype=np.float64))
            continue
        ev_sub = ev[:, active]
        ev_imp = np.where(np.isfinite(ev_sub), ev_sub, med_a[None, :])
        z_ev = (ev_imp - mu_a) / sd_a
        score = ((z_ev @ beta) - mu_s) / sd_s
        outputs.append(np.where(np.isfinite(score), score, 0.0))
    return tuple(outputs)


def _segments_equal(a: object, b: object) -> bool:
    try:
        if pd.isna(a) or pd.isna(b):
            return False
    except (TypeError, ValueError):
        pass
    try:
        eq = a == b
    except Exception:
        return False
    if isinstance(eq, (bool, np.bool_)):
        return bool(eq)
    return False


def compute_triple_barrier_labels(
    index_close: ArrayLike,
    index_high: ArrayLike,
    index_low: ArrayLike,
    vol_scale: ArrayLike,
    horizon: int,
    *,
    pt_mult: float = 1.35,
    sl_mult: float = 1.10,
    segments: ArrayLike | None = None,
    avail_ns: np.ndarray | None = None,
    fit_idx: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal volatility-scaled triple-barrier labels with full-path maturity gating."""
    c = np.asarray(index_close, dtype=np.float64).reshape(-1)
    h_arr = np.asarray(index_high, dtype=np.float64).reshape(-1)
    l_arr = np.asarray(index_low, dtype=np.float64).reshape(-1)
    vol = np.asarray(vol_scale, dtype=np.float64).reshape(-1)

    n = c.size
    if h_arr.size != n or l_arr.size != n or vol.size != n:
        raise ValueError("index_close, index_high, index_low, and vol_scale must have identical lengths")

    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1")
    if not math.isfinite(pt_mult) or pt_mult <= 0.0:
        raise ValueError("pt_mult must be positive and finite")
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

    downside_breach = np.full(n, np.nan, dtype=np.float64)
    upside_hit = np.full(n, np.nan, dtype=np.float64)
    barrier_direction = np.full(n, np.nan, dtype=np.float64)
    stop_return = np.full(n, np.nan, dtype=np.float64)
    target_return = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return {
            "downside_breach": downside_breach,
            "upside_hit": upside_hit,
            "barrier_direction": barrier_direction,
            "stop_return": stop_return,
            "target_return": target_return,
        }

    vol_valid = np.isfinite(vol) & (vol > 0.0)
    if np.any(vol_valid):
        scaled_vol = np.maximum(vol[vol_valid], 0.002)
        stop_return[vol_valid] = -float(sl_mult) * scaled_vol
        target_return[vol_valid] = float(pt_mult) * scaled_vol

    cur_idx = (n - 1) if fit_idx is None else int(fit_idx)
    max_origin = min(n - 1, cur_idx) - h
    if max_origin < 0 or cur_idx < 0:
        return {
            "downside_breach": downside_breach,
            "upside_hit": upside_hit,
            "barrier_direction": barrier_direction,
            "stop_return": stop_return,
            "target_return": target_return,
        }
    if avail_arr is not None and (cur_idx >= n or avail_arr[cur_idx] == NAT_NS):
        return {
            "downside_breach": downside_breach,
            "upside_hit": upside_hit,
            "barrier_direction": barrier_direction,
            "stop_return": stop_return,
            "target_return": target_return,
        }

    m = max_origin + 1
    valid_origin = np.ones(m, dtype=bool)

    # Gate 1 + 2: endpoint maturity and full path availability t .. t + h <= avail_ns[cur_idx].
    if avail_arr is not None:
        cutoff = int(avail_arr[cur_idx])
        bad_avail = (avail_arr == NAT_NS) | (avail_arr > cutoff)
        bad_avail_cs = np.empty(n + 1, dtype=np.int64)
        bad_avail_cs[0] = 0
        np.cumsum(bad_avail, out=bad_avail_cs[1:])
        valid_origin &= (bad_avail_cs[h + 1 : m + h + 1] - bad_avail_cs[:m]) == 0

    # Gate 3: finite positive OHLC across t .. t + h.
    bad_ohlc = ~(
        np.isfinite(c) & (c > 0.0) & np.isfinite(h_arr) & (h_arr > 0.0) & np.isfinite(l_arr) & (l_arr > 0.0)
    )
    bad_ohlc_cs = np.empty(n + 1, dtype=np.int64)
    bad_ohlc_cs[0] = 0
    np.cumsum(bad_ohlc, out=bad_ohlc_cs[1:])
    valid_origin &= (bad_ohlc_cs[h + 1 : m + h + 1] - bad_ohlc_cs[:m]) == 0

    # Gate 4: identical segment across t .. t + h.
    if seg_arr is not None:
        if seg_arr.dtype == object:
            seg_list = seg_arr.tolist()
            seg_change = np.fromiter(
                (not _segments_equal(seg_list[i], seg_list[i + 1]) for i in range(n - 1)),
                dtype=bool,
                count=n - 1,
            )
        else:
            seg_change = seg_arr[1:] != seg_arr[:-1]
        seg_cs = np.empty(n, dtype=np.int64)
        seg_cs[0] = 0
        np.cumsum(seg_change, out=seg_cs[1:])
        valid_origin &= (seg_cs[h : m + h] - seg_cs[:m]) == 0

    origins = np.flatnonzero(valid_origin)
    if origins.size == 0:
        return {
            "downside_breach": downside_breach,
            "upside_hit": upside_hit,
            "barrier_direction": barrier_direction,
            "stop_return": stop_return,
            "target_return": target_return,
        }

    fallback_sigma = 0.01 * math.sqrt(float(h))
    sigma_all = np.where(vol_valid, np.maximum(vol, 0.002), fallback_sigma)
    pt = float(pt_mult)
    sl = float(sl_mult)

    hi_wins = np.lib.stride_tricks.sliding_window_view(h_arr, h)[1:]
    lo_wins = np.lib.stride_tricks.sliding_window_view(l_arr, h)[1:]

    chunk_rows = max(1, 262_144 // h)
    for start in range(0, origins.size, chunk_rows):
        idx = origins[start : start + chunk_rows]
        c0 = c[idx]
        sig = sigma_all[idx]
        upper = c0 * (1.0 + pt * sig)
        lower = c0 * (1.0 - sl * sig)

        hit_hi = hi_wins[idx] >= upper[:, None]
        hit_lo = lo_wins[idx] <= lower[:, None]

        any_hi = np.any(hit_hi, axis=1)
        any_lo = np.any(hit_lo, axis=1)

        first_hi = np.where(any_hi, np.argmax(hit_hi, axis=1), h)
        first_lo = np.where(any_lo, np.argmax(hit_lo, axis=1), h)

        c_end = c[idx + h]
        terminal_dir = np.where(c_end > c0, 1.0, np.where(c_end < c0, 0.0, 0.5))
        b_dir = np.where(first_hi < first_lo, 1.0, np.where(first_lo < first_hi, 0.0, terminal_dir))

        upside_hit[idx] = any_hi.astype(np.float64)
        downside_breach[idx] = any_lo.astype(np.float64)
        barrier_direction[idx] = b_dir

    return {
        "downside_breach": downside_breach,
        "upside_hit": upside_hit,
        "barrier_direction": barrier_direction,
        "stop_return": stop_return,
        "target_return": target_return,
    }


def compute_holding_period_low_returns(
    close: ArrayLike,
    low: ArrayLike,
    horizon: int,
    *,
    segments: ArrayLike | None = None,
    avail_ns: np.ndarray | None = None,
    fit_idx: int | None = None,
) -> np.ndarray:
    """Compute strictly causal holding-period minimum low return min_{1<=k<=h} low[t+k] / close[t] - 1.

    Respects continuous ``segments`` and full-path maturity gating up to ``fit_idx``
    so origins with unmatured paths or segment transitions return ``NaN`` with zero lookahead.
    """
    c = np.asarray(close, dtype=np.float64).reshape(-1)
    l_arr = np.asarray(low, dtype=np.float64).reshape(-1)
    n = c.size
    if l_arr.size != n:
        raise ValueError("close and low must have identical lengths")

    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1")

    seg_arr: np.ndarray | None = None
    if segments is not None:
        seg_arr = np.asarray(segments).reshape(-1)
        if seg_arr.size != n:
            raise ValueError("segments must match the length of close")

    avail_arr: np.ndarray | None = None
    if avail_ns is not None:
        avail_arr = np.asarray(avail_ns, dtype=np.int64).reshape(-1)
        if avail_arr.size != n:
            raise ValueError("avail_ns must match the length of close")

    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    eff_fit_idx = (n - 1) if fit_idx is None else int(fit_idx)
    max_origin = min(n - 1, eff_fit_idx) - h
    if max_origin < 0 or eff_fit_idx < 0:
        return out
    if avail_arr is not None and (eff_fit_idx >= n or avail_arr[eff_fit_idx] == NAT_NS):
        return out

    m = max_origin + 1
    valid_origin = matured_label_mask(n, h, eff_fit_idx, avail_arr)[:m].copy()

    # Gate 1: full path availability t .. t + h <= avail_ns[eff_fit_idx].
    if avail_arr is not None:
        cutoff = int(avail_arr[eff_fit_idx])
        bad_avail = (avail_arr == NAT_NS) | (avail_arr > cutoff)
        bad_avail_cs = np.empty(n + 1, dtype=np.int64)
        bad_avail_cs[0] = 0
        np.cumsum(bad_avail, out=bad_avail_cs[1:])
        valid_origin &= (bad_avail_cs[h + 1 : m + h + 1] - bad_avail_cs[:m]) == 0

    # Gate 2: finite positive close[t] and low[t + 1 .. t + h].
    valid_origin &= np.isfinite(c[:m]) & (c[:m] > 0.0)
    bad_low = ~(np.isfinite(l_arr) & (l_arr > 0.0))
    bad_low_cs = np.empty(n + 1, dtype=np.int64)
    bad_low_cs[0] = 0
    np.cumsum(bad_low, out=bad_low_cs[1:])
    valid_origin &= (bad_low_cs[h + 1 : m + h + 1] - bad_low_cs[1 : m + 1]) == 0

    # Gate 3: identical contiguous segment across t .. t + h.
    if seg_arr is not None:
        if seg_arr.dtype == object:
            seg_list = seg_arr.tolist()
            seg_change = np.fromiter(
                (not _segments_equal(seg_list[i], seg_list[i + 1]) for i in range(n - 1)),
                dtype=bool,
                count=n - 1,
            )
        else:
            seg_na = pd.isna(seg_arr)
            seg_change = (seg_arr[1:] != seg_arr[:-1]) | seg_na[1:] | seg_na[:-1]
        seg_cs = np.empty(n, dtype=np.int64)
        seg_cs[0] = 0
        np.cumsum(seg_change, out=seg_cs[1:])
        valid_origin &= (seg_cs[h : m + h] - seg_cs[:m]) == 0

    origins = np.flatnonzero(valid_origin)
    if origins.size == 0:
        return out

    lo_wins = np.lib.stride_tricks.sliding_window_view(l_arr, h)[1:]
    chunk_rows = max(1, 262_144 // h)
    for start in range(0, origins.size, chunk_rows):
        idx = origins[start : start + chunk_rows]
        min_low = np.min(lo_wins[idx], axis=1)
        out[idx] = min_low / c[idx] - 1.0

    return out


def confidence_tier(p_up: float, thresholds: tuple[float, float] = (0.04, 0.08)) -> str:
    """Classify directional conviction into 'low', 'medium', or 'high' from |p_up - 0.5|."""
    lo, hi = float(thresholds[0]), float(thresholds[1])
    if lo > hi:
        raise ValueError("thresholds must satisfy thresholds[0] <= thresholds[1]")
    if not math.isfinite(p_up):
        return "low"
    edge = abs(float(p_up) - 0.5)
    if edge + 1e-12 < lo:
        return "low"
    if edge + 1e-12 < hi:
        return "medium"
    return "high"
