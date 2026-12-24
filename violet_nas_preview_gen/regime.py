"""Strictly causal quantitative regime, tail-risk, and orthogonalization math library.

Implements Wave 1B Phase-2 NQ math foundations using only ``numpy``, ``pandas``,
and ``scipy``:

1. ``StatisticalJumpModel``: Discrete Viterbi DP coordinate-descent Jump Model
   (inspired by Shu, Yu & Mulvey, 2024) with strictly causal forward-only online
   filtering (``predict_online_proba``) and fast walk-forward feature builder
   ``build_jump_model_features``.
2. Non-Gaussian asymmetric volatility & left-tail risk: ``compute_gjr_ewma_vol``
   and ``compute_rolling_left_tail_stats`` (rolling skewness, excess kurtosis,
   downside semi-variance share, and 10% Cornish-Fisher left-tail multiplier).
3. ``OnlineOrthogonalizer``: Weighted Ridge causal orthogonalization mapping extra
   feature blocks onto standardized residuals orthogonal to base features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
import math

import numpy as np
import pandas as pd
from scipy import linalg as scipy_linalg
from scipy.stats import norm as scipy_norm

__all__ = [
    "JUMP_MODEL_FEATURE_COLUMNS",
    "LEFT_TAIL_FEATURE_COLUMNS",
    "OPTIONAL_CONTEXT_REGIME_COLS",
    "OnlineOrthogonalizer",
    "StatisticalJumpModel",
    "build_jump_model_features",
    "compute_gjr_ewma_vol",
    "compute_rolling_left_tail_stats",
]

JUMP_MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    "jm_p_bull",
    "jm_p_fragile",
    "jm_p_bear",
    "jm_bear_accel5",
    "jm_state_duration",
)

LEFT_TAIL_FEATURE_COLUMNS: tuple[str, ...] = (
    "tail_skew_60",
    "tail_kurt_60",
    "downside_var_share_60",
    "cf_left10_mult",
)

OPTIONAL_CONTEXT_REGIME_COLS: tuple[str, ...] = (
    "vxn_level_l1",
    "hy_oas_z60_l1",
    "short_term_inversion_l1",
)

_CLIP_Z = 4.0
_SD_EPS = 1e-12
_RES_SD_EPS = 1e-6
_CF_Z10 = float(scipy_norm.ppf(0.10))
_CF_C1 = (_CF_Z10 * _CF_Z10 - 1.0) / 6.0
_CF_C2 = (_CF_Z10**3 - 3.0 * _CF_Z10) / 24.0
_CF_C3 = (2.0 * (_CF_Z10**3) - 5.0 * _CF_Z10) / 36.0


def _as_2d_float64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    return arr


def _squared_distances_row_indep(z: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Compute (T, K) squared Euclidean distances row-independently for bit-identity."""
    t_len = z.shape[0]
    k_states = centroids.shape[0]
    dist = np.empty((t_len, k_states), dtype=np.float64)
    for k in range(k_states):
        diff = z - centroids[k]
        dist[:, k] = np.einsum("ij,ij->i", diff, diff)
    return dist


def _row_indep_matmul(z: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute Z @ B row-independently to avoid BLAS N-dependent rounding drift."""
    n_rows = z.shape[0]
    n_out = b.shape[1]
    out = np.empty((n_rows, n_out), dtype=np.float64)
    for j in range(n_out):
        out[:, j] = np.einsum("ij,j->i", z, b[:, j])
    return out


def _viterbi_dp_k3(dist: np.ndarray, lam: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact discrete Viterbi DP specialized for K=3 states.

    Uses the uniform-jump identity: after normalizing ``min_j V_{t-1}(j) == 0``,
    ``min_j [V_{t-1}(j) + lam * I(j != k)] == min(V_{t-1}(k), lam)``.
    """
    t_len = dist.shape[0]
    if t_len == 0:
        return (
            np.empty(0, dtype=np.int64),
            0.0,
            np.zeros(3, dtype=np.float64),
        )

    if lam == 0.0:
        states = np.argmin(dist, axis=1).astype(np.int64)
        row_mins = dist[np.arange(t_len), states]
        obj = float(np.sum(row_mins))
        v_last = dist[-1] - float(row_mins[-1])
        return states, obj, v_last.astype(np.float64, copy=True)

    d0 = dist[:, 0].tolist()
    d1 = dist[:, 1].tolist()
    d2 = dist[:, 2].tolist()

    v0 = d0[0]
    v1 = d1[0]
    v2 = d2[0]
    m = v0
    mi = 0
    if v1 < m:
        m = v1
        mi = 1
    if v2 < m:
        m = v2
        mi = 2
    v0 -= m
    v1 -= m
    v2 -= m
    total_cost = m

    # Pack 3 backpointers (2 bits each) per step into a single Python int.
    bp = [0]
    bp_append = bp.append

    for a, b, c in zip(islice(d0, 1, None), islice(d1, 1, None), islice(d2, 1, None)):
        if v0 <= lam:
            p0 = 0
            nv0 = a + v0
        else:
            p0 = mi
            nv0 = a + lam

        if v1 <= lam:
            p1 = 1
            nv1 = b + v1
        else:
            p1 = mi
            nv1 = b + lam

        if v2 <= lam:
            p2 = 2
            nv2 = c + v2
        else:
            p2 = mi
            nv2 = c + lam

        bp_append(p0 | (p1 << 2) | (p2 << 4))

        m = nv0
        mi = 0
        if nv1 < m:
            m = nv1
            mi = 1
        if nv2 < m:
            m = nv2
            mi = 2
        v0 = nv0 - m
        v1 = nv1 - m
        v2 = nv2 - m
        total_cost += m

    states_list = [0] * t_len
    cur = mi
    states_list[t_len - 1] = cur
    for t in range(t_len - 1, 0, -1):
        cur = (bp[t] >> (cur << 1)) & 3
        states_list[t - 1] = cur

    return (
        np.array(states_list, dtype=np.int64),
        float(total_cost),
        np.array([v0, v1, v2], dtype=np.float64),
    )


def _viterbi_dp_general(dist: np.ndarray, lam: float) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact discrete Viterbi DP for arbitrary K >= 1 states."""
    t_len, k_states = dist.shape
    if t_len == 0:
        return (
            np.empty(0, dtype=np.int64),
            0.0,
            np.zeros(k_states, dtype=np.float64),
        )
    if k_states == 1:
        return (
            np.zeros(t_len, dtype=np.int64),
            float(np.sum(dist[:, 0])),
            np.zeros(1, dtype=np.float64),
        )
    if k_states == 3:
        return _viterbi_dp_k3(dist, lam)

    if lam == 0.0:
        states = np.argmin(dist, axis=1).astype(np.int64)
        row_mins = dist[np.arange(t_len), states]
        obj = float(np.sum(row_mins))
        v_last = dist[-1] - float(row_mins[-1])
        return states, obj, v_last.astype(np.float64, copy=True)

    bp = np.empty((t_len, k_states), dtype=np.int64)
    bp[0] = np.arange(k_states, dtype=np.int64)

    v = dist[0].copy()
    mi = int(np.argmin(v))
    m = float(v[mi])
    v -= m
    total_cost = m

    state_ids = np.arange(k_states, dtype=np.int64)
    for t in range(1, t_len):
        stay = v <= lam
        trans = np.where(stay, v, lam)
        bp[t] = np.where(stay, state_ids, mi)
        nv = dist[t] + trans
        mi = int(np.argmin(nv))
        m = float(nv[mi])
        v = nv - m
        total_cost += m

    states = np.empty(t_len, dtype=np.int64)
    cur = mi
    states[t_len - 1] = cur
    for t in range(t_len - 1, 0, -1):
        cur = int(bp[t, cur])
        states[t - 1] = cur

    return states, float(total_cost), v


def _forward_dp_costs(
    dist: np.ndarray,
    lam: float,
    *,
    init_v: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal forward-only DP relative path costs V_t(k) >= 0."""
    t_len, k_states = dist.shape
    if t_len == 0:
        return np.empty((0, k_states), dtype=np.float64)
    if k_states == 1:
        return np.zeros((t_len, 1), dtype=np.float64)
    if lam == 0.0:
        row_mins = np.min(dist, axis=1, keepdims=True)
        return dist - row_mins

    out = np.empty((t_len, k_states), dtype=np.float64)
    if k_states == 3:
        d0 = dist[:, 0].tolist()
        d1 = dist[:, 1].tolist()
        d2 = dist[:, 2].tolist()

        if init_v is None:
            v0 = d0[0]
            v1 = d1[0]
            v2 = d2[0]
            m = v0 if v0 < v1 else v1
            if v2 < m:
                m = v2
            v0 -= m
            v1 -= m
            v2 -= m
            o0 = [v0]
            o1 = [v1]
            o2 = [v2]
            it_d0 = islice(d0, 1, None)
            it_d1 = islice(d1, 1, None)
            it_d2 = islice(d2, 1, None)
        else:
            v0 = float(init_v[0])
            v1 = float(init_v[1])
            v2 = float(init_v[2])
            o0 = []
            o1 = []
            o2 = []
            it_d0 = d0
            it_d1 = d1
            it_d2 = d2

        o0_app = o0.append
        o1_app = o1.append
        o2_app = o2.append
        for a, b, c in zip(it_d0, it_d1, it_d2):
            v0 = a + (v0 if v0 <= lam else lam)
            v1 = b + (v1 if v1 <= lam else lam)
            v2 = c + (v2 if v2 <= lam else lam)
            m = v0 if v0 < v1 else v1
            if v2 < m:
                m = v2
            v0 -= m
            v1 -= m
            v2 -= m
            o0_app(v0)
            o1_app(v1)
            o2_app(v2)

        out[:, 0] = o0
        out[:, 1] = o1
        out[:, 2] = o2
        return out

    if init_v is None:
        v = dist[0] - float(np.min(dist[0]))
        out[0] = v
        start_t = 1
    else:
        v = np.asarray(init_v, dtype=np.float64).copy()
        start_t = 0

    for t in range(start_t, t_len):
        nv = dist[t] + np.minimum(v, lam)
        v = nv - float(np.min(nv))
        out[t] = v
    return out


def _costs_to_proba(costs: np.ndarray, *, temperature: float, n_features: int) -> np.ndarray:
    """Convert normalized forward path costs (min == 0 per row) to probabilities."""
    if costs.shape[0] == 0:
        return np.empty_like(costs, dtype=np.float64)
    d_eff = max(1.0, float(n_features))
    scale = float(temperature) * d_eff
    # Every row of costs has min == 0.0, so logits <= 0.0 with max == 0.0 -> overflow-free.
    logits = -costs / scale
    exp_l = np.exp(logits)
    row_sums = np.sum(exp_l, axis=1, keepdims=True)
    return exp_l / row_sums


@dataclass
class StatisticalJumpModel:
    """Discrete-state Statistical Jump Model with strictly causal online filtering.

    Parameters
    ----------
    n_states : int, default 3
        Number of discrete latent regimes (sorted canonically after fitting:
        state ``0`` = calm/bull, state ``n_states - 1`` = bear/stress).
    jump_penalty : float, default 15.0
        L0 transition penalty ``lambda`` incurred whenever ``s_t != s_{t-1}``.
    max_iter : int, default 25
        Maximum coordinate-descent iterations.
    tol : float, default 1e-5
        Relative objective and centroid convergence tolerance.
    temperature : float, default 1.0
        Softmax temperature scaling forward path costs.
    seed : int, default 73142
        Random seed used for deterministic k-means++ seeding.
    """

    n_states: int = 3
    jump_penalty: float = 15.0
    max_iter: int = 25
    tol: float = 1e-5
    temperature: float = 1.0
    seed: int = 73142

    med_: np.ndarray = field(init=False, repr=False)
    mu_: np.ndarray = field(init=False, repr=False)
    sd_: np.ndarray = field(init=False, repr=False)
    inv_sd_: np.ndarray = field(init=False, repr=False)
    centroids_: np.ndarray = field(init=False, repr=False)
    states_: np.ndarray = field(init=False, repr=False)
    n_features_: int = field(default=0, init=False)
    n_iter_: int = field(default=0, init=False)
    objective_: float = field(default=math.nan, init=False)
    is_fitted_: bool = field(default=False, init=False)
    _converged_exact_: bool = field(default=False, init=False, repr=False)
    _last_v_: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if int(self.n_states) < 1:
            raise ValueError("n_states must be >= 1")
        if not math.isfinite(self.jump_penalty) or self.jump_penalty < 0.0:
            raise ValueError("jump_penalty must be finite and non-negative")
        if int(self.max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        if not math.isfinite(self.tol) or self.tol < 0.0:
            raise ValueError("tol must be finite and non-negative")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and strictly positive")
        self.n_states = int(self.n_states)
        self.jump_penalty = float(self.jump_penalty)
        self.max_iter = int(self.max_iter)
        self.tol = float(self.tol)
        self.temperature = float(self.temperature)
        self.seed = int(self.seed)

    def _fit_standardizer(self, x_arr: np.ndarray) -> np.ndarray:
        n_rows, n_cols = x_arr.shape
        med = np.zeros(n_cols, dtype=np.float64)
        mu = np.zeros(n_cols, dtype=np.float64)
        sd = np.ones(n_cols, dtype=np.float64)
        inv_sd = np.zeros(n_cols, dtype=np.float64)

        for j in range(n_cols):
            col = x_arr[:, j]
            finite_mask = np.isfinite(col)
            if not np.any(finite_mask):
                continue
            vals = col[finite_mask]
            m_med = float(np.median(vals))
            m_mu = float(np.mean(vals))
            m_sd = float(np.std(vals))
            med[j] = m_med
            mu[j] = m_mu
            if math.isfinite(m_sd) and m_sd >= _SD_EPS:
                sd[j] = m_sd
                inv_sd[j] = 1.0 / m_sd
            else:
                sd[j] = 1.0
                inv_sd[j] = 0.0

        self.med_ = med
        self.mu_ = mu
        self.sd_ = sd
        self.inv_sd_ = inv_sd
        self.n_features_ = n_cols
        return self._standardize(x_arr)

    def _standardize(self, x_arr: np.ndarray) -> np.ndarray:
        if x_arr.shape[1] != self.n_features_:
            raise ValueError(
                f"Expected {self.n_features_} features, got {x_arr.shape[1]}"
            )
        if x_arr.shape[0] == 0:
            return np.empty((0, self.n_features_), dtype=np.float64)
        imp = np.where(np.isfinite(x_arr), x_arr, self.med_)
        z = (imp - self.mu_) * self.inv_sd_
        np.clip(z, -_CLIP_Z, _CLIP_Z, out=z)
        return z

    def _init_centroids_quantile(self, z: np.ndarray, ret_col: int) -> np.ndarray:
        t_len, n_cols = z.shape
        k_states = self.n_states
        if k_states == 1:
            return np.mean(z, axis=0, keepdims=True)
        col = z[:, ret_col]
        if t_len >= k_states and float(np.ptp(col)) >= 1e-12:
            order = np.argsort(col, kind="mergesort")[::-1]
            bins = np.array_split(order, k_states)
            return np.vstack([np.mean(z[idx], axis=0) for idx in bins])
        return self._init_centroids_kmeanspp(z)

    def _init_centroids_kmeanspp(self, z: np.ndarray) -> np.ndarray:
        t_len, n_cols = z.shape
        k_states = self.n_states
        rng = np.random.default_rng(self.seed)
        centroids = np.empty((k_states, n_cols), dtype=np.float64)
        first = int(rng.integers(0, t_len))
        centroids[0] = z[first]
        diff = z - centroids[0]
        min_dist = np.einsum("ij,ij->i", diff, diff)
        for k in range(1, k_states):
            total = float(np.sum(min_dist))
            if not math.isfinite(total) or total <= 1e-15:
                idx = int(rng.integers(0, t_len))
            else:
                probs = min_dist / total
                idx = int(rng.choice(t_len, p=probs))
            centroids[k] = z[idx]
            diff = z - centroids[k]
            d_new = np.einsum("ij,ij->i", diff, diff)
            min_dist = np.minimum(min_dist, d_new)
        return centroids

    def _run_coordinate_descent(
        self,
        z: np.ndarray,
        init_centroids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, int, bool, np.ndarray]:
        t_len, n_cols = z.shape
        k_states = self.n_states
        lam = self.jump_penalty

        centroids = np.asarray(init_centroids, dtype=np.float64).copy()
        states = np.full(t_len, -1, dtype=np.int64)
        prev_obj = math.inf
        converged_exact = False
        last_v = np.zeros(k_states, dtype=np.float64)
        obj = math.inf
        n_iter = 0

        for it in range(self.max_iter):
            n_iter = it + 1
            dist = _squared_distances_row_indep(z, centroids)
            new_states, obj, last_v = _viterbi_dp_general(dist, lam)

            if it > 0 and np.array_equal(new_states, states):
                states = new_states
                converged_exact = True
                break

            # Update state centroids; re-seed empty states from highest-cost sample.
            new_centroids = np.empty((k_states, n_cols), dtype=np.float64)
            counts = np.bincount(new_states, minlength=k_states)
            non_empty = np.flatnonzero(counts > 0)
            empty_states = np.flatnonzero(counts == 0)

            for k in non_empty:
                new_centroids[k] = np.mean(z[new_states == k], axis=0)

            reseeded = empty_states.size > 0
            if reseeded:
                # Compute distance of each sample to the nearest populated centroid.
                if non_empty.size > 0:
                    pop_dist = _squared_distances_row_indep(z, new_centroids[non_empty])
                    min_pop = np.min(pop_dist, axis=1)
                else:
                    min_pop = np.zeros(t_len, dtype=np.float64)
                used = np.zeros(t_len, dtype=bool)
                for k in empty_states:
                    scores = np.where(used, -1.0, min_pop)
                    pick = int(np.argmax(scores))
                    if used[pick]:
                        pick = int(np.argmax(min_pop))
                    used[pick] = True
                    new_centroids[k] = z[pick]
                    diff = z - new_centroids[k]
                    d_pick = np.einsum("ij,ij->i", diff, diff)
                    min_pop = np.minimum(min_pop, d_pick)

            centroid_shift = float(np.max(np.abs(new_centroids - centroids)))
            states = new_states
            centroids = new_centroids

            if (
                it > 0
                and not reseeded
                and abs(prev_obj - obj) <= self.tol * max(1.0, abs(prev_obj))
                and centroid_shift <= self.tol
            ):
                break
            prev_obj = obj

        return centroids, states, obj, n_iter, converged_exact, last_v

    def _fit_internal(
        self,
        x: np.ndarray,
        *,
        return_col: int = 0,
        stress_cols: tuple[int, ...] | None = None,
        init_raw_centroids: np.ndarray | None = None,
        single_quantile_start: bool = False,
    ) -> StatisticalJumpModel:
        x_arr = _as_2d_float64(x)
        t_len, n_cols = x_arr.shape
        if t_len == 0:
            raise ValueError("X must contain at least one sample")
        if n_cols == 0:
            raise ValueError("X must contain at least one feature")
        if not (-n_cols <= return_col < n_cols):
            raise ValueError(
                f"return_col={return_col} out of range for {n_cols} features"
            )
        ret_col = return_col % n_cols

        z = self._fit_standardizer(x_arr)

        if init_raw_centroids is not None:
            init_c = np.clip(
                (np.asarray(init_raw_centroids, dtype=np.float64) - self.mu_)
                * self.inv_sd_,
                -_CLIP_Z,
                _CLIP_Z,
            )
            centroids, states, obj, n_iter, converged_exact, last_v = (
                self._run_coordinate_descent(z, init_c)
            )
        else:
            q_init = self._init_centroids_quantile(z, ret_col)
            best = self._run_coordinate_descent(z, q_init)
            if (
                not single_quantile_start
                and self.n_states > 1
                and t_len >= self.n_states
            ):
                kpp_init = self._init_centroids_kmeanspp(z)
                cand = self._run_coordinate_descent(z, kpp_init)
                if cand[2] + 1e-12 < best[2]:
                    best = cand
            centroids, states, obj, n_iter, converged_exact, last_v = best

        # Canonical state ordering:
        # state 0 = calm/bull (highest mean return_col, lowest stress),
        # state K-1 = bear/stress (lowest mean return_col, highest stress).
        counts = np.bincount(states, minlength=self.n_states)
        ret_means = centroids[:, ret_col]
        ret_vols = np.empty(self.n_states, dtype=np.float64)
        for k in range(self.n_states):
            mask = states == k
            if np.any(mask):
                ret_vols[k] = float(np.std(z[mask, ret_col]))
            else:
                ret_vols[k] = 0.0

        if stress_cols:
            valid_stress = [c for c in stress_cols if 0 <= c < n_cols and self.inv_sd_[c] > 0.0]
            if valid_stress:
                stress_means = np.mean(centroids[:, valid_stress], axis=1)
                calm_scores = ret_means - 0.5 * stress_means
            else:
                calm_scores = ret_means
        else:
            calm_scores = ret_means

        populated = [k for k in range(self.n_states) if counts[k] > 0]
        empty = [k for k in range(self.n_states) if counts[k] == 0]

        if empty and len(populated) >= 2:
            # Prevent unvisited empty re-seeded outlier states from hijacking
            # the extreme calm/bull (0) or bear/stress (K-1) canonical slots.
            pop_sorted = sorted(
                populated,
                key=lambda k: (-round(float(calm_scores[k]), 12), float(ret_vols[k]), k),
            )
            # Spread populated states across [0 .. K-1] preserving endpoints 0 and K-1,
            # and interpolate interior empty slots between adjacent populated centroids.
            m_pop = len(pop_sorted)
            pop_slots = np.rint(np.linspace(0, self.n_states - 1, m_pop)).astype(np.int64)
            # Guarantee strictly increasing slots with endpoints 0 and K-1.
            pop_slots[0] = 0
            pop_slots[-1] = self.n_states - 1
            for idx_s in range(1, m_pop):
                if pop_slots[idx_s] <= pop_slots[idx_s - 1]:
                    pop_slots[idx_s] = pop_slots[idx_s - 1] + 1

            final_centroids = np.empty((self.n_states, n_cols), dtype=np.float64)
            inv_order = np.zeros(self.n_states, dtype=np.int64)
            for idx_s, orig_k in enumerate(pop_sorted):
                slot = int(pop_slots[idx_s])
                final_centroids[slot] = centroids[orig_k]
                inv_order[orig_k] = slot

            for idx_s in range(m_pop - 1):
                left_slot = int(pop_slots[idx_s])
                right_slot = int(pop_slots[idx_s + 1])
                gap = right_slot - left_slot
                if gap > 1:
                    c_left = final_centroids[left_slot]
                    c_right = final_centroids[right_slot]
                    for step_g in range(1, gap):
                        w_g = float(step_g) / float(gap)
                        final_centroids[left_slot + step_g] = (
                            (1.0 - w_g) * c_left + w_g * c_right
                        )

            self.centroids_ = np.ascontiguousarray(final_centroids, dtype=np.float64)
            self.states_ = inv_order[states]
            self.objective_ = float(obj)
            self.n_iter_ = int(n_iter)
            self._converged_exact_ = False
            self._last_v_ = np.zeros(self.n_states, dtype=np.float64)
            self.is_fitted_ = True
            return self

        order = sorted(
            range(self.n_states),
            key=lambda k: (-round(float(calm_scores[k]), 12), float(ret_vols[k]), k),
        )
        order_arr = np.array(order, dtype=np.int64)
        inv_order = np.empty(self.n_states, dtype=np.int64)
        inv_order[order_arr] = np.arange(self.n_states, dtype=np.int64)

        self.centroids_ = np.ascontiguousarray(centroids[order_arr], dtype=np.float64)
        self.states_ = inv_order[states]
        self.objective_ = float(obj)
        self.n_iter_ = int(n_iter)
        self._converged_exact_ = bool(converged_exact)
        self._last_v_ = np.ascontiguousarray(last_v[order_arr], dtype=np.float64)
        self.is_fitted_ = True
        return self

    def fit(self, X: np.ndarray, *, return_col: int = 0) -> StatisticalJumpModel:
        """Fit the Statistical Jump Model via exact Viterbi coordinate descent."""
        return self._fit_internal(X, return_col=return_col)

    def predict_online_proba(self, X: np.ndarray) -> np.ndarray:
        """Strictly causal forward-only online state probabilities.

        Row ``t`` depends exclusively on rows ``0..t`` and is bit-for-bit
        invariant to any modification or truncation of rows ``> t``.
        """
        if not self.is_fitted_:
            raise RuntimeError("StatisticalJumpModel must be fitted before prediction")
        x_arr = _as_2d_float64(X)
        if x_arr.shape[0] == 0:
            if x_arr.shape[1] != self.n_features_:
                raise ValueError(
                    f"Expected {self.n_features_} features, got {x_arr.shape[1]}"
                )
            return np.empty((0, self.n_states), dtype=np.float64)

        z = self._standardize(x_arr)
        dist = _squared_distances_row_indep(z, self.centroids_)
        costs = _forward_dp_costs(dist, self.jump_penalty)
        return _costs_to_proba(
            costs,
            temperature=self.temperature,
            n_features=self.n_features_,
        )

    def _predict_online_proba_slice(
        self,
        x_prefix_and_tail: np.ndarray,
        fit_idx: int,
    ) -> np.ndarray:
        """Evaluate online forward probabilities on ``[fit_idx : len(x_prefix_and_tail)]``.

        When the fit on ``[:fit_idx + 1]`` reached an exact discrete fixed point,
        the final forward DP state ``self._last_v_`` is bit-for-bit identical to
        running forward DP from ``0`` to ``fit_idx`` with the converged centroids,
        allowing O(cadence) continuation instead of O(fit_idx) recomputation.
        """
        end = x_prefix_and_tail.shape[0]
        if end <= fit_idx:
            return np.empty((0, self.n_states), dtype=np.float64)
        if self._converged_exact_:
            n_out = end - fit_idx
            costs = np.empty((n_out, self.n_states), dtype=np.float64)
            costs[0] = self._last_v_
            if n_out > 1:
                z_tail = self._standardize(x_prefix_and_tail[fit_idx + 1 : end])
                dist_tail = _squared_distances_row_indep(z_tail, self.centroids_)
                costs[1:] = _forward_dp_costs(
                    dist_tail,
                    self.jump_penalty,
                    init_v=self._last_v_,
                )
            return _costs_to_proba(
                costs,
                temperature=self.temperature,
                n_features=self.n_features_,
            )
        probs_all = self.predict_online_proba(x_prefix_and_tail)
        return probs_all[fit_idx:end]


def compute_gjr_ewma_vol(
    returns: np.ndarray,
    *,
    alpha: float = 0.05,
    gamma: float = 0.09,
    beta: float = 0.86,
    min_vol: float = 0.002,
) -> np.ndarray:
    """Strictly causal GJR-EWMA asymmetric conditional volatility.

    Implements the causal recursion
    ``sigma_t^2 = beta * sigma_{t-1}^2 + (alpha + gamma * I(r_t < 0)) * r_t^2``.
    During the initial 20 finite returns of a contiguous run (or after a
    non-finite gap reset), the prior variance baseline is seeded causally from
    previously observed finite returns in that run (with fallback ``0.01^2``
    when no prior variance is available), never looking ahead and never
    propagating NaNs across non-finite gaps.
    """
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be finite and non-negative")
    if not math.isfinite(min_vol) or min_vol <= 0.0:
        raise ValueError("min_vol must be finite and strictly positive")

    r_arr = np.asarray(returns, dtype=np.float64).reshape(-1)
    n = r_arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    min_var = float(min_vol * min_vol)
    fallback_var = max(min_var, 1e-4)  # 1% daily vol fallback
    alpha_f = float(alpha)
    gamma_f = float(gamma)
    beta_f = float(beta)
    init_window = 20

    r_list = r_arr.tolist()
    count = 0
    sum_r = 0.0
    sum_r2 = 0.0
    var = fallback_var

    for i, r_val in enumerate(r_list):
        if not math.isfinite(r_val):
            # Reset cleanly on non-finite gaps so NaNs never propagate forever.
            count = 0
            sum_r = 0.0
            sum_r2 = 0.0
            var = fallback_var
            continue

        r2 = r_val * r_val
        shock_coeff = alpha_f + gamma_f if r_val < 0.0 else alpha_f

        if count == 0:
            prior_var = r2 if r2 > min_var else fallback_var
        elif count < init_window:
            if count >= 2:
                mean_prev = sum_r / count
                sample_var = (sum_r2 / count) - (mean_prev * mean_prev)
                prior_var = sample_var if sample_var > min_var else min_var
            else:
                prior_var = var
        else:
            prior_var = var

        var = beta_f * prior_var + shock_coeff * r2
        if var < min_var:
            var = min_var

        out[i] = math.sqrt(var)

        if count < init_window:
            sum_r += r_val
            sum_r2 += r2
        count += 1

    return out


def compute_rolling_left_tail_stats(
    returns: np.ndarray,
    *,
    window: int = 60,
) -> pd.DataFrame:
    """Strictly causal rolling left-tail moment & Cornish-Fisher statistics.

    Returns a DataFrame with columns:
    - ``tail_skew_60``: rolling sample skewness
    - ``tail_kurt_60``: rolling excess kurtosis clipped to ``[-2, 12]``
    - ``downside_var_share_60``: rolling share of squared returns from ``r < 0``
    - ``cf_left10_mult``: Cornish-Fisher 10% left-tail quantile multiplier
      clipped to ``[-4.0, -0.5]``
    """
    win = int(window)
    if win < 4:
        raise ValueError("window must be >= 4 for skewness and excess kurtosis")

    if isinstance(returns, pd.Series):
        idx = returns.index
        arr = returns.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(returns, dtype=np.float64).reshape(-1)
        idx = pd.RangeIndex(arr.size)

    if arr.size == 0:
        return pd.DataFrame(
            {col: pd.Series(dtype="float64", index=idx) for col in LEFT_TAIL_FEATURE_COLUMNS},
            index=idx,
        )

    clean = np.where(np.isfinite(arr), arr, np.nan)
    s = pd.Series(clean, index=idx, dtype="float64")

    skew = s.rolling(win, min_periods=win).skew()
    skew = skew.replace([np.inf, -np.inf], np.nan)

    kurt = s.rolling(win, min_periods=win).kurt()
    kurt = kurt.replace([np.inf, -np.inf], np.nan).clip(lower=-2.0, upper=12.0)

    neg_sq = s.clip(upper=0.0).pow(2)
    tot_sq = s.pow(2)
    neg_sum = neg_sq.rolling(win, min_periods=win).sum()
    tot_sum = tot_sq.rolling(win, min_periods=win).sum()
    downside_share = (neg_sum / tot_sum.where(tot_sum > 1e-18)).clip(lower=0.0, upper=1.0)

    cf_mult = (
        _CF_Z10
        + _CF_C1 * skew
        + _CF_C2 * kurt
        - _CF_C3 * (skew * skew)
    )
    cf_mult = cf_mult.replace([np.inf, -np.inf], np.nan).clip(lower=-4.0, upper=-0.5)

    return pd.DataFrame(
        {
            "tail_skew_60": skew.astype("float64"),
            "tail_kurt_60": kurt.astype("float64"),
            "downside_var_share_60": downside_share.astype("float64"),
            "cf_left10_mult": cf_mult.astype("float64"),
        },
        index=idx,
    )


def _build_segment_observable_matrix(
    close: np.ndarray,
    extra_cols: list[np.ndarray],
) -> np.ndarray:
    """Construct strictly causal observable regime feature matrix for one segment."""
    n = close.size
    c = np.where(np.isfinite(close) & (close > 0.0), close, np.nan)

    ret_1 = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        ret_1[1:] = c[1:] / c[:-1] - 1.0

    ret_5 = np.full(n, np.nan, dtype=np.float64)
    if n > 5:
        ret_5[5:] = c[5:] / c[:-5] - 1.0

    ret_20 = np.full(n, np.nan, dtype=np.float64)
    if n > 20:
        ret_20[20:] = c[20:] / c[:-20] - 1.0

    gjr_vol = compute_gjr_ewma_vol(ret_1)

    r_ser = pd.Series(ret_1, dtype="float64")
    neg_sq = r_ser.clip(upper=0.0).pow(2).rolling(20, min_periods=20).sum()
    tot_sq = r_ser.pow(2).rolling(20, min_periods=20).sum()
    downside_share_20 = (
        (neg_sq / tot_sq.where(tot_sq > 1e-18))
        .clip(lower=0.0, upper=1.0)
        .to_numpy(dtype=np.float64, copy=False)
    )

    roll_max_60 = (
        pd.Series(c, dtype="float64")
        .rolling(60, min_periods=1)
        .max()
        .to_numpy(dtype=np.float64, copy=False)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown_60 = np.where(
            np.isfinite(roll_max_60) & (roll_max_60 > 0.0) & np.isfinite(c),
            (roll_max_60 - c) / roll_max_60,
            np.nan,
        )

    # Column 0 is ret_20 (highest return = calm/bull, lowest return = bear/stress).
    cols: list[np.ndarray] = [
        ret_20,
        ret_5,
        gjr_vol,
        downside_share_20,
        drawdown_60,
    ]
    cols.extend(extra_cols)
    return np.column_stack(cols).astype(np.float64, copy=False)


def _compute_segment_jump_features(
    x_seg: np.ndarray,
    *,
    retrain_cadence: int,
    min_train: int,
    jump_penalty: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = x_seg.shape[0]
    p_bull = np.full(n, np.nan, dtype=np.float64)
    p_fragile = np.full(n, np.nan, dtype=np.float64)
    p_bear = np.full(n, np.nan, dtype=np.float64)
    bear_accel5 = np.full(n, np.nan, dtype=np.float64)
    state_duration = np.full(n, np.nan, dtype=np.float64)

    start_idx = max(int(min_train) - 1, 0)
    if n == 0 or start_idx >= n:
        return p_bull, p_fragile, p_bear, bear_accel5, state_duration

    stress_cols = tuple(range(2, x_seg.shape[1]))
    prev_raw_centroids: np.ndarray | None = None
    for step, fit_idx in enumerate(range(start_idx, n, retrain_cadence)):
        end = min(n, fit_idx + retrain_cadence)
        model = StatisticalJumpModel(n_states=3, jump_penalty=jump_penalty)

        # Periodically re-seed causally via deterministic quantile bins to avoid
        # early-sample local-minimum lock-in while retaining warm-start speed.
        reseed = prev_raw_centroids is None or (step % 20 == 0)
        model._fit_internal(
            x_seg[: fit_idx + 1],
            return_col=0,
            stress_cols=stress_cols,
            init_raw_centroids=None if reseed else prev_raw_centroids,
            single_quantile_start=reseed,
        )

        # Save centroids in raw feature coordinates for the next causal refit.
        prev_raw_centroids = model.centroids_ * model.sd_ + model.mu_

        probs = model._predict_online_proba_slice(x_seg[:end], fit_idx)
        p_bull[fit_idx:end] = probs[:, 0]
        p_fragile[fit_idx:end] = probs[:, 1]
        p_bear[fit_idx:end] = probs[:, 2]

    if n > 5:
        bear_accel5[5:] = p_bear[5:] - p_bear[:-5]

    prev_state = -1
    run_len = 0
    for t in range(start_idx, n):
        b = p_bull[t]
        f = p_fragile[t]
        r = p_bear[t]
        if not (math.isfinite(b) and math.isfinite(f) and math.isfinite(r)):
            prev_state = -1
            run_len = 0
            continue
        if b >= f and b >= r:
            st = 0
        elif f >= r:
            st = 1
        else:
            st = 2
        if st == prev_state:
            run_len += 1
        else:
            prev_state = st
            run_len = 1
        state_duration[t] = math.log1p(float(run_len))

    return p_bull, p_fragile, p_bear, bear_accel5, state_duration


def build_jump_model_features(
    market_df: pd.DataFrame,
    *,
    context_df: pd.DataFrame | None = None,
    retrain_cadence: int = 21,
    min_train: int = 252,
    jump_penalty: float = 15.0,
) -> pd.DataFrame:
    """Walk-forward strictly causal 3-state Jump Model regime features.

    Refits ``StatisticalJumpModel(n_states=3, jump_penalty=jump_penalty)`` every
    ``retrain_cadence`` bars strictly on ``[:fit_idx + 1]`` within each continuous
    ``segment``, and evaluates forward-only online probabilities on
    ``[fit_idx : min(n, fit_idx + retrain_cadence)]``.
    """
    cadence = int(retrain_cadence)
    min_tr = int(min_train)
    if cadence < 1:
        raise ValueError("retrain_cadence must be >= 1")
    if min_tr < 3:
        raise ValueError("min_train must be >= 3")
    if not math.isfinite(jump_penalty) or jump_penalty < 0.0:
        raise ValueError("jump_penalty must be finite and non-negative")

    if market_df.empty:
        return pd.DataFrame(
            {col: pd.Series(dtype="float64", index=market_df.index) for col in JUMP_MODEL_FEATURE_COLUMNS},
            index=market_df.index,
        )

    if "index_close" in market_df.columns:
        close_col = "index_close"
    elif "close" in market_df.columns:
        close_col = "close"
    else:
        raise KeyError("market_df must contain 'index_close' or 'close'")

    close_all = market_df[close_col].to_numpy(dtype=np.float64, copy=False)
    n_total = len(market_df)

    context_arrays: list[np.ndarray] = []
    if context_df is not None and not context_df.empty:
        aligned_ctx = (
            context_df
            if (len(context_df) == n_total and context_df.index.equals(market_df.index))
            else context_df.reindex(market_df.index)
        )
        for col in OPTIONAL_CONTEXT_REGIME_COLS:
            if col in aligned_ctx.columns:
                context_arrays.append(
                    aligned_ctx[col].to_numpy(dtype=np.float64, copy=False)
                )

    out_bull = np.full(n_total, np.nan, dtype=np.float64)
    out_fragile = np.full(n_total, np.nan, dtype=np.float64)
    out_bear = np.full(n_total, np.nan, dtype=np.float64)
    out_accel5 = np.full(n_total, np.nan, dtype=np.float64)
    out_dur = np.full(n_total, np.nan, dtype=np.float64)

    if "segment" not in market_df.columns:
        x_seg = _build_segment_observable_matrix(close_all, context_arrays)
        out_bull, out_fragile, out_bear, out_accel5, out_dur = (
            _compute_segment_jump_features(
                x_seg,
                retrain_cadence=cadence,
                min_train=min_tr,
                jump_penalty=float(jump_penalty),
            )
        )
    else:
        seg_vals = market_df["segment"].to_numpy()
        run_ids = np.zeros(n_total, dtype=np.int64)
        cur_run = 0
        prev_v = seg_vals[0]
        prev_na = bool(pd.isna(prev_v))
        for i in range(1, n_total):
            v = seg_vals[i]
            cur_na = bool(pd.isna(v))
            if cur_na or prev_na or v != prev_v:
                cur_run += 1
            run_ids[i] = cur_run
            prev_v = v
            prev_na = cur_na
        splits = np.flatnonzero(run_ids[1:] != run_ids[:-1]) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [n_total]))
        for s_i, e_i in zip(starts, ends):
            idx = np.arange(s_i, e_i, dtype=np.intp)
            seg_extra = [arr[idx] for arr in context_arrays]
            x_seg = _build_segment_observable_matrix(close_all[idx], seg_extra)
            b, f, r, a5, dur = _compute_segment_jump_features(
                x_seg,
                retrain_cadence=cadence,
                min_train=min_tr,
                jump_penalty=float(jump_penalty),
            )
            out_bull[idx] = b
            out_fragile[idx] = f
            out_bear[idx] = r
            out_accel5[idx] = a5
            out_dur[idx] = dur

    return pd.DataFrame(
        {
            "jm_p_bull": out_bull,
            "jm_p_fragile": out_fragile,
            "jm_p_bear": out_bear,
            "jm_bear_accel5": out_accel5,
            "jm_state_duration": out_dur,
        },
        index=market_df.index,
    )


@dataclass
class OnlineOrthogonalizer:
    """Strictly causal weighted-Ridge orthogonalizer for extra feature blocks.

    Learns the weighted Ridge projection ``B = (Z_b^T W Z_b + lam * I)^{-1} Z_b^T W Z_e``
    strictly on training data and transforms arbitrary rows independently into
    standardized orthogonal residuals ``(Z_e - Z_b B) / sigma_res`` clipped to ``[-4, 4]``.
    """

    base_med_: np.ndarray = field(init=False, repr=False)
    base_mu_: np.ndarray = field(init=False, repr=False)
    base_inv_sd_: np.ndarray = field(init=False, repr=False)
    extra_med_: np.ndarray = field(init=False, repr=False)
    extra_mu_: np.ndarray = field(init=False, repr=False)
    extra_inv_sd_: np.ndarray = field(init=False, repr=False)
    coef_: np.ndarray = field(init=False, repr=False)
    res_mu_: np.ndarray = field(init=False, repr=False)
    res_sd_: np.ndarray = field(init=False, repr=False)
    res_inv_sd_: np.ndarray = field(init=False, repr=False)
    degenerate_mask_: np.ndarray = field(init=False, repr=False)
    n_base_: int = field(default=0, init=False)
    n_extra_: int = field(default=0, init=False)
    ridge_lam_: float = field(default=25.0, init=False)
    is_fitted_: bool = field(default=False, init=False)

    @staticmethod
    def _fit_block_stats(
        x: np.ndarray,
        w: np.ndarray,
        w_sum: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_rows, n_cols = x.shape
        med = np.zeros(n_cols, dtype=np.float64)
        mu = np.zeros(n_cols, dtype=np.float64)
        inv_sd = np.zeros(n_cols, dtype=np.float64)
        z = np.zeros((n_rows, n_cols), dtype=np.float64)

        for j in range(n_cols):
            col = x[:, j]
            finite_mask = np.isfinite(col)
            if not np.any(finite_mask):
                continue
            m_med = float(np.median(col[finite_mask]))
            med[j] = m_med
            imp = np.where(finite_mask, col, m_med)
            m_mu = float(np.dot(w, imp) / w_sum)
            diff = imp - m_mu
            m_var = float(np.dot(w, diff * diff) / w_sum)
            m_sd = math.sqrt(max(m_var, 0.0))
            mu[j] = m_mu
            if math.isfinite(m_sd) and m_sd >= _SD_EPS:
                inv_sd[j] = 1.0 / m_sd
                z[:, j] = diff * inv_sd[j]
            else:
                inv_sd[j] = 0.0

        return med, mu, inv_sd, z

    @staticmethod
    def _transform_block(
        x: np.ndarray,
        med: np.ndarray,
        mu: np.ndarray,
        inv_sd: np.ndarray,
        expected_cols: int,
        name: str,
    ) -> np.ndarray:
        if x.shape[1] != expected_cols:
            raise ValueError(
                f"Expected {expected_cols} columns in {name}, got {x.shape[1]}"
            )
        if x.shape[0] == 0 or expected_cols == 0:
            return np.empty((x.shape[0], expected_cols), dtype=np.float64)
        imp = np.where(np.isfinite(x), x, med)
        return (imp - mu) * inv_sd

    def fit(
        self,
        x_base: np.ndarray,
        x_extra: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        ridge_lam: float = 25.0,
    ) -> OnlineOrthogonalizer:
        """Fit weighted Ridge orthogonal projection strictly on training blocks."""
        xb = _as_2d_float64(x_base)
        xe = _as_2d_float64(x_extra)
        if xb.shape[0] != xe.shape[0]:
            raise ValueError(
                f"Row count mismatch: x_base has {xb.shape[0]}, x_extra has {xe.shape[0]}"
            )
        n_rows = xb.shape[0]
        if n_rows == 0:
            raise ValueError("Training matrices must contain at least one row")
        if not math.isfinite(ridge_lam) or ridge_lam < 0.0:
            raise ValueError("ridge_lam must be finite and non-negative")

        if sample_weight is None:
            w_eff = np.ones(n_rows, dtype=np.float64)
        else:
            w_raw = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if w_raw.size != n_rows:
                raise ValueError(
                    f"sample_weight length {w_raw.size} does not match rows {n_rows}"
                )
            if not np.all(np.isfinite(w_raw)) or np.any(w_raw < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")
            w_total = float(np.sum(w_raw))
            if w_total <= 0.0:
                raise ValueError("sample_weight must have strictly positive sum")
            n_pos = float(np.sum(w_raw > 0.0))
            # Scale positive weights to mean 1 so ridge_lam has consistent effective-N scale.
            w_eff = w_raw * (n_pos / w_total)

        w_sum = float(np.sum(w_eff))
        p_dim = xb.shape[1]
        q_dim = xe.shape[1]

        self.base_med_, self.base_mu_, self.base_inv_sd_, zb = self._fit_block_stats(
            xb, w_eff, w_sum
        )
        self.extra_med_, self.extra_mu_, self.extra_inv_sd_, ze = self._fit_block_stats(
            xe, w_eff, w_sum
        )

        if p_dim == 0 or q_dim == 0:
            coef = np.zeros((p_dim, q_dim), dtype=np.float64)
            res = ze.copy()
        else:
            w_zb = w_eff[:, None] * zb
            gram = zb.T @ w_zb
            gram[np.diag_indices(p_dim)] += float(ridge_lam)
            rhs = w_zb.T @ ze
            if ridge_lam > 0.0:
                try:
                    coef = scipy_linalg.solve(gram, rhs, assume_a="pos")
                except scipy_linalg.LinAlgError:
                    coef, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
            else:
                coef, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
            res = ze - _row_indep_matmul(zb, coef)

        res_mu = np.zeros(q_dim, dtype=np.float64)
        res_sd = np.zeros(q_dim, dtype=np.float64)
        res_inv_sd = np.zeros(q_dim, dtype=np.float64)
        degenerate = np.zeros(q_dim, dtype=bool)

        for j in range(q_dim):
            if self.extra_inv_sd_[j] == 0.0:
                degenerate[j] = True
                continue
            col = res[:, j]
            m_mu = float(np.dot(w_eff, col) / w_sum)
            diff = col - m_mu
            m_var = float(np.dot(w_eff, diff * diff) / w_sum)
            m_sd = math.sqrt(max(m_var, 0.0))
            res_mu[j] = m_mu
            res_sd[j] = m_sd
            if not math.isfinite(m_sd) or m_sd < _RES_SD_EPS:
                degenerate[j] = True
                res_inv_sd[j] = 0.0
            else:
                res_inv_sd[j] = 1.0 / m_sd

        self.coef_ = np.ascontiguousarray(coef, dtype=np.float64)
        self.res_mu_ = res_mu
        self.res_sd_ = res_sd
        self.res_inv_sd_ = res_inv_sd
        self.degenerate_mask_ = degenerate
        self.n_base_ = p_dim
        self.n_extra_ = q_dim
        self.ridge_lam_ = float(ridge_lam)
        self.is_fitted_ = True
        return self

    def transform(self, x_base: np.ndarray, x_extra: np.ndarray) -> np.ndarray:
        """Transform ``(x_base, x_extra)`` into clipped standardized orthogonal residuals.

        Row ``t`` depends exclusively on row ``t`` and fitted training parameters,
        guaranteeing bit-for-bit invariance to future rows or truncation.
        """
        if not self.is_fitted_:
            raise RuntimeError("OnlineOrthogonalizer must be fitted before transform")
        xb = _as_2d_float64(x_base)
        xe = _as_2d_float64(x_extra)
        if xb.shape[0] != xe.shape[0]:
            raise ValueError(
                f"Row count mismatch: x_base has {xb.shape[0]}, x_extra has {xe.shape[0]}"
            )
        if xb.shape[0] == 0:
            if xb.shape[1] != self.n_base_ or xe.shape[1] != self.n_extra_:
                raise ValueError("Feature dimension mismatch on empty input")
            return np.empty((0, self.n_extra_), dtype=np.float64)

        zb = self._transform_block(
            xb, self.base_med_, self.base_mu_, self.base_inv_sd_, self.n_base_, "x_base"
        )
        ze = self._transform_block(
            xe, self.extra_med_, self.extra_mu_, self.extra_inv_sd_, self.n_extra_, "x_extra"
        )
        if self.n_extra_ == 0:
            return np.empty((xb.shape[0], 0), dtype=np.float64)

        if self.n_base_ > 0:
            res = ze - _row_indep_matmul(zb, self.coef_)
        else:
            res = ze

        out = (res - self.res_mu_) * self.res_inv_sd_
        if np.any(self.degenerate_mask_):
            out[:, self.degenerate_mask_] = 0.0
        np.clip(out, -_CLIP_Z, _CLIP_Z, out=out)
        return out

    def fit_transform(
        self,
        x_base: np.ndarray,
        x_extra: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        ridge_lam: float = 25.0,
    ) -> np.ndarray:
        """Fit on ``(x_base, x_extra)`` and return orthogonalized training residuals."""
        return self.fit(
            x_base,
            x_extra,
            sample_weight=sample_weight,
            ridge_lam=ridge_lam,
        ).transform(x_base, x_extra)
