"""Deterministic unit tests for calibration, AFML weighting, jump regime filter, and ACI."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

import violet_nas_preview_gen.calibration as cal_mod
from violet_nas_preview_gen.calibration import (
    AdaptiveConformalInterval,
    CausalJumpRegimeFilter,
    MonotonicShrinkageCalibrator,
    compute_afml_sample_weights,
    compute_holding_period_low_returns,
    compute_segmented_stress_prob,
    compute_triple_barrier_labels,
    confidence_tier,
    conformal_quantile,
    dmspe_combine_probabilities,
    prior_adjusted_probabilities,
    regularized_horizon_prior,
    ridge_standardized_score,
    rsz_standardized_score,
    systematic_resample_indices,
    weighted_quantiles,
)
from violet_nas_preview_gen.evaluation import (
    score as evaluate_score,
    selective_classification_diagnostics,
)

SEED = 73142


class TestMonotonicShrinkageCalibrator:
    def test_anticorrelated_labels_clamp_slope_to_zero_and_shrink_to_prior(self) -> None:
        rng = np.random.default_rng(SEED)
        n = 400
        raw_probs = np.linspace(0.15, 0.85, n)
        # Strongly anti-correlated binary outcomes with balanced ~0.55 base rate
        p_true = np.clip(1.10 - raw_probs, 0.05, 0.95)
        y = (rng.random(n) < p_true).astype(float)
        prior_prob = 0.55

        cal = MonotonicShrinkageCalibrator(l2_slope=3.0, l2_intercept=6.0, max_slope=1.0)
        cal.fit(raw_probs, y, prior_prob=prior_prob, effective_n=40.0)

        assert cal.slope == 0.0
        preds = cal.predict_proba(np.array([0.1, 0.3, 0.5, 0.7, 0.9]))
        assert preds.shape == (5,)
        assert np.all(np.isfinite(preds))
        assert np.all((preds > 0.0) & (preds < 1.0))
        # Zero slope produces constant output shrunk tightly toward prior_prob
        assert np.allclose(preds, preds[0], atol=1e-12)
        assert abs(preds[0] - prior_prob) < 0.05

        # With tiny effective_n, shrinkage toward prior_prob is even tighter
        cal_small = MonotonicShrinkageCalibrator(l2_slope=3.0, l2_intercept=6.0)
        cal_small.fit(raw_probs, y, prior_prob=prior_prob, effective_n=5.0)
        assert cal_small.slope == 0.0
        pred_small = cal_small.predict_proba([0.2, 0.8])[0]
        assert abs(pred_small - prior_prob) <= abs(preds[0] - prior_prob) + 1e-12

    def test_positively_correlated_labels_preserve_strict_monotonicity(self) -> None:
        rng = np.random.default_rng(SEED + 1)
        n = 600
        raw_probs = rng.uniform(0.1, 0.9, size=n)
        y = (rng.random(n) < raw_probs).astype(float)

        cal = MonotonicShrinkageCalibrator(l2_slope=3.0, l2_intercept=6.0, max_slope=1.0)
        cal.fit(raw_probs, y, prior_prob=0.52, effective_n=250.0)

        assert 0.0 < cal.slope <= 1.0
        assert -2.5 <= cal.intercept <= 2.5
        assert cal.prior_prob == pytest.approx(0.52)
        assert cal.effective_n == pytest.approx(250.0)

        grid = np.linspace(0.05, 0.95, 25)
        preds = cal.predict_proba(grid)
        assert np.all(np.diff(preds) > 0.0)
        assert np.all((preds > 0.0) & (preds < 1.0))

    def test_kkt_optimality_matches_exact_objective(self) -> None:
        rng = np.random.default_rng(SEED + 2)
        raw_probs = rng.uniform(0.2, 0.8, size=300)
        y = (rng.random(300) < 0.3 + 0.4 * raw_probs).astype(float)
        prior_prob = 0.53
        n_eff = 100.0

        cal = MonotonicShrinkageCalibrator(l2_slope=3.0, l2_intercept=6.0, max_slope=1.0)
        cal.fit(raw_probs, y, prior_prob=prior_prob, effective_n=n_eff)

        z = logit(np.clip(raw_probs, cal.min_prob, 1.0 - cal.min_prob))
        d = z - cal.logit_center
        eta = cal.slope * d + cal.intercept
        resid = expit(eta) - y
        grad_a = float(np.mean(resid * d)) + (3.0 / n_eff) * cal.slope
        grad_b = float(np.mean(resid)) + (6.0 / n_eff) * (cal.intercept - logit(prior_prob))

        # Interior optimum has near-zero gradient
        assert abs(grad_b) < 1e-6
        if 0.0 < cal.slope < cal.max_slope:
            assert abs(grad_a) < 1e-6

    @pytest.mark.parametrize(
        "raw_probs,y_binary",
        [
            (np.full(50, 0.6), np.array([0, 1] * 25, dtype=float)),  # constant probs
            (np.linspace(0.2, 0.8, 50), np.ones(50)),  # single class all 1
            (np.linspace(0.2, 0.8, 50), np.zeros(50)),  # single class all 0
            (np.array([], dtype=float), np.array([], dtype=float)),  # empty
            (np.array([np.nan, np.nan]), np.array([0.0, 1.0])),  # all NaN
        ],
    )
    def test_degenerate_inputs_do_not_crash_and_fallback_to_prior(
        self, raw_probs: np.ndarray, y_binary: np.ndarray
    ) -> None:
        prior_prob = 0.58
        cal = MonotonicShrinkageCalibrator()
        cal.fit(raw_probs, y_binary, prior_prob=prior_prob, effective_n=25.0)

        assert cal.slope == 0.0
        assert cal.intercept == pytest.approx(float(logit(prior_prob)), abs=1e-12)
        preds = cal.predict_proba(np.array([0.1, 0.5, 0.9, np.nan]))
        assert np.allclose(preds, prior_prob, atol=1e-12)
        assert cal.predict_proba(np.array([])).shape == (0,)

    def test_regularized_horizon_prior(self) -> None:
        train_rate, cal_rate = 0.54, 0.74
        p1 = regularized_horizon_prior(train_rate, cal_rate, horizon=1)
        p5 = regularized_horizon_prior(train_rate, cal_rate, horizon=5)
        p21 = regularized_horizon_prior(train_rate, cal_rate, horizon=21)
        p10 = regularized_horizon_prior(train_rate, cal_rate, horizon=10)

        assert p1 == pytest.approx(0.55 * 0.54 + 0.45 * 0.74)
        assert p5 == pytest.approx(0.75 * 0.54 + 0.25 * 0.74)
        assert p21 == pytest.approx(0.90 * 0.54 + 0.10 * 0.74)
        w10 = min(0.45, 0.5 / math.sqrt(10.0))
        assert p10 == pytest.approx((1.0 - w10) * 0.54 + w10 * 0.74)
        # Longer horizons place strictly less weight on recent calibration drift
        assert p1 > p5 > p10 > p21
        assert regularized_horizon_prior(0.55, float("nan"), 5) == pytest.approx(0.55)
        assert regularized_horizon_prior(float("nan"), float("nan"), 5) == pytest.approx(0.5)

    def test_inputs_are_logits_matches_prob_fit_and_replaces_nonfinite_with_zero(self) -> None:
        rng = np.random.default_rng(SEED + 30)
        raw_probs = rng.uniform(0.15, 0.85, size=320)
        raw_logits = logit(raw_probs)
        y = (rng.random(320) < raw_probs).astype(float)

        cal_prob = MonotonicShrinkageCalibrator(inputs_are_logits=False)
        cal_logit = MonotonicShrinkageCalibrator(inputs_are_logits=True)
        cal_prob.fit(raw_probs, y, prior_prob=0.53, effective_n=140.0)
        cal_logit.fit(raw_logits, y, prior_prob=0.53, effective_n=140.0)

        assert cal_logit.logit_scale == 1.0
        assert cal_logit.slope == pytest.approx(cal_prob.slope, abs=1e-10)
        assert cal_logit.intercept == pytest.approx(cal_prob.intercept, abs=1e-10)
        assert cal_logit.logit_center == pytest.approx(cal_prob.logit_center, abs=1e-12)

        eval_probs = np.array([0.2, 0.5, 0.8])
        assert np.allclose(
            cal_logit.predict_proba(logit(eval_probs)),
            cal_prob.predict_proba(eval_probs),
            atol=1e-11,
        )

        # Non-finite scores are replaced by 0.0 during both fit and predict_proba
        logits_with_nan = raw_logits.copy()
        logits_with_nan[[3, 17, 99]] = [np.nan, np.inf, -np.inf]
        logits_zeroed = raw_logits.copy()
        logits_zeroed[[3, 17, 99]] = 0.0

        cal_nan = MonotonicShrinkageCalibrator(inputs_are_logits=True).fit(
            logits_with_nan, y, prior_prob=0.53, effective_n=140.0
        )
        cal_zero = MonotonicShrinkageCalibrator(inputs_are_logits=True).fit(
            logits_zeroed, y, prior_prob=0.53, effective_n=140.0
        )
        assert cal_nan.slope == pytest.approx(cal_zero.slope, abs=1e-12)
        assert cal_nan.intercept == pytest.approx(cal_zero.intercept, abs=1e-12)

        preds_nonfinite = cal_nan.predict_proba(np.array([np.nan, np.inf, -np.inf, 0.0]))
        assert np.all(np.isfinite(preds_nonfinite))
        assert np.allclose(preds_nonfinite, preds_nonfinite[-1], atol=1e-12)

    def test_standardize_logits_scale_invariance_clipping_and_degenerate_fallback(self) -> None:
        rng = np.random.default_rng(SEED + 31)
        z_base = rng.normal(0.0, 1.0, size=400)
        y = (rng.random(400) < expit(0.65 * z_base + 0.1)).astype(float)

        scale_factor = 42.5
        shift_offset = -7.25
        z_rescaled = scale_factor * z_base + shift_offset

        cal_base = MonotonicShrinkageCalibrator(
            inputs_are_logits=True, standardize_logits=True, l2_slope=3.0, l2_intercept=6.0
        ).fit(z_base, y, prior_prob=0.52, effective_n=180.0)
        cal_scaled = MonotonicShrinkageCalibrator(
            inputs_are_logits=True, standardize_logits=True, l2_slope=3.0, l2_intercept=6.0
        ).fit(z_rescaled, y, prior_prob=0.52, effective_n=180.0)

        assert cal_base.logit_scale == pytest.approx(float(np.std(z_base)), rel=1e-12)
        assert cal_scaled.logit_scale == pytest.approx(scale_factor * cal_base.logit_scale, rel=1e-12)
        assert cal_scaled.slope == pytest.approx(cal_base.slope, abs=1e-10)
        assert cal_scaled.intercept == pytest.approx(cal_base.intercept, abs=1e-10)

        z_eval = np.array([-6.0, -3.5, -1.0, 0.0, 1.5, 3.5, 8.0]) * cal_base.logit_scale + cal_base.logit_center
        p_base = cal_base.predict_proba(z_eval)
        p_scaled = cal_scaled.predict_proba(scale_factor * z_eval + shift_offset)
        assert np.allclose(p_base, p_scaled, atol=1e-11)
        # Outliers beyond +/-3.5 * logit_scale are clipped to the +/-3.5 saturation boundary
        assert p_base[0] == pytest.approx(p_base[1], abs=1e-12)
        assert p_base[-1] == pytest.approx(p_base[-2], abs=1e-12)

        # Tiny std (< 1e-8) triggers degenerate fallback to prior_logit
        tiny_z = np.full(60, 1.25) + np.linspace(-1e-10, 1e-10, 60)
        y_alt = np.tile([0.0, 1.0], 30)
        cal_tiny = MonotonicShrinkageCalibrator(
            inputs_are_logits=True, standardize_logits=True
        ).fit(tiny_z, y_alt, prior_prob=0.57, effective_n=100.0)
        assert cal_tiny.slope == 0.0
        assert cal_tiny.logit_scale == 1.0
        assert cal_tiny.intercept == pytest.approx(float(logit(0.57)), abs=1e-12)
        assert np.allclose(cal_tiny.predict_proba([-5.0, 0.0, 5.0]), 0.57, atol=1e-12)

    def test_intercept_max_delta_bounds_calibration_drift_around_prior(self) -> None:
        rng = np.random.default_rng(SEED + 32)
        z = rng.normal(0.0, 1.0, size=300)
        prior_prob = 0.50
        prior_logit = float(logit(prior_prob))
        delta = 0.35

        # High positive base-rate (92%) with huge effective_n pulls unconstrained intercept >> 0.35
        y_high = (rng.random(300) < expit(2.4 + 0.3 * z)).astype(float)
        cal_free = MonotonicShrinkageCalibrator(inputs_are_logits=True, standardize_logits=True).fit(
            z, y_high, prior_prob=prior_prob, effective_n=5000.0
        )
        cal_hi_cap = MonotonicShrinkageCalibrator(
            inputs_are_logits=True, standardize_logits=True, intercept_max_delta=delta
        ).fit(z, y_high, prior_prob=prior_prob, effective_n=5000.0)
        assert cal_free.intercept > prior_logit + delta + 0.5
        assert cal_hi_cap.intercept == pytest.approx(prior_logit + delta, abs=1e-9)

        # Low base-rate (8%) hits lower bound prior_logit - delta
        y_low = 1.0 - y_high
        cal_lo_cap = MonotonicShrinkageCalibrator(
            inputs_are_logits=True, standardize_logits=True, intercept_max_delta=delta
        ).fit(z, y_low, prior_prob=prior_prob, effective_n=5000.0)
        assert cal_lo_cap.intercept == pytest.approx(prior_logit - delta, abs=1e-9)

        with pytest.raises(ValueError):
            MonotonicShrinkageCalibrator(intercept_max_delta=-0.1)


class TestAfmlWeightsAndResampling:
    def test_afml_sample_weights_properties_and_horizon_half_lives(self) -> None:
        n = 500
        returns = np.full(n, 0.01)
        vol = np.full(n, 0.01)

        w1 = compute_afml_sample_weights(returns, vol, horizon=1)
        w5 = compute_afml_sample_weights(returns, vol, horizon=5)
        w21 = compute_afml_sample_weights(returns, vol, horizon=21)

        for w, h in ((w1, 1), (w5, 5), (w21, 21)):
            assert w.shape == (n,)
            assert np.all(np.isfinite(w))
            assert np.all(w > 0.0)
            assert float(np.mean(w)) == pytest.approx(1.0, abs=1e-12)
            # Strictly increasing with recency once full horizon concurrency is reached
            assert np.all(np.diff(w[h - 1 :]) > 0.0)
            # Without uniqueness, recency monotonicity holds over the full series
            w_no_u = compute_afml_sample_weights(
                returns, vol, horizon=h, include_uniqueness=False
            )
            assert np.all(np.diff(w_no_u) > 0.0)

        # Shorter default half-life for h=1 decays oldest sample faster than h=5 and h=21
        assert (w1[-1] / w1[0]) > (w5[-1] / w5[0]) > (w21[-1] / w21[0])

        # Exact expected ratio for h=1 (half_life=756)
        expected_ratio = 2.0 ** ((n - 1) / 756.0)
        assert (w1[-1] / w1[0]) == pytest.approx(expected_ratio, rel=1e-10)

    def test_afml_magnitude_scaling_cap_and_explicit_positions(self) -> None:
        # Same age via explicit positions -> isolates return magnitude factor
        returns = np.array([0.0, 0.005, 0.01, 0.50])
        vol = 0.01
        positions = np.array([10.0, 10.0, 10.0, 10.0])
        w = compute_afml_sample_weights(returns, vol, horizon=1, positions=positions)

        expected_mag = np.array([0.25, 0.25 + 0.5, 0.25 + 1.0, 0.25 + 2.5])
        expected_w = expected_mag / np.mean(expected_mag)
        assert np.allclose(w, expected_w, rtol=1e-12)

        # Floor vol_scale * sqrt(h) at 0.002 and handle empty input
        w_tiny = compute_afml_sample_weights(np.array([0.001, -0.002]), 0.0, horizon=1)
        assert np.all(np.isfinite(w_tiny)) and np.all(w_tiny > 0.0)
        assert compute_afml_sample_weights(np.array([]), 0.01, horizon=1).size == 0

    def test_systematic_resample_indices_low_variance_and_determinism(self) -> None:
        # Uniform weights with n_out=n returns exact identity permutation
        idx_id = systematic_resample_indices(np.ones(20))
        assert np.array_equal(idx_id, np.arange(20, dtype=np.int64))

        # Deterministic and satisfies Kitagawa low-variance count bound |freq_i - p_i| <= 1/m
        weights = np.array([0.5, 1.5, 3.0, 5.0, 10.0])
        probs = weights / np.sum(weights)
        m = 1000
        idx1 = systematic_resample_indices(weights, n_out=m)
        idx2 = systematic_resample_indices(weights, n_out=m)
        assert np.array_equal(idx1, idx2)
        assert idx1.shape == (m,)
        counts = np.bincount(idx1, minlength=len(weights)) / float(m)
        assert np.all(np.abs(counts - probs) <= (1.0 / m) + 1e-12)

        assert systematic_resample_indices(weights, n_out=0).size == 0
        with pytest.raises(ValueError):
            systematic_resample_indices(np.array([1.0, -0.5]))


def _make_synthetic_ohlc(
    n: int,
    seed: int = SEED,
    regime_schedule: list[tuple[int, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic OHLC arrays from piecewise (length, drift, daily_vol) segments."""
    rng = np.random.default_rng(seed)
    if regime_schedule is None:
        regime_schedule = [(n, 0.0004, 0.01)]
    returns_parts: list[np.ndarray] = []
    vol_parts: list[np.ndarray] = []
    for length, drift, vol in regime_schedule:
        returns_parts.append(rng.normal(drift, vol, size=length))
        vol_parts.append(np.full(length, vol))
    log_ret = np.concatenate(returns_parts)[:n]
    vol_arr = np.concatenate(vol_parts)[:n]

    close = 10000.0 * np.exp(np.cumsum(log_ret))
    spread = np.abs(rng.normal(0.0, vol_arr * 0.5)) + 0.001
    high = close * np.exp(spread)
    low = close * np.exp(-spread)
    return close, high, low


class TestCausalJumpRegimeFilter:
    def test_strict_prefix_invariance_under_mutation_and_truncation(self) -> None:
        close, high, low = _make_synthetic_ohlc(
            600,
            seed=SEED + 10,
            regime_schedule=[(250, 0.0005, 0.008), (120, -0.003, 0.030), (230, 0.0004, 0.009)],
        )
        flt = CausalJumpRegimeFilter()
        base = flt.compute_stress_probability(close, high, low, jump_penalty=15.0, min_history=126)

        assert base.shape == (600,)
        assert np.all(np.isfinite(base))
        assert np.all((base >= 0.0) & (base <= 1.0))

        for cut in (125, 126, 260, 380, 500):
            c_mut = close.copy()
            h_mut = high.copy()
            l_mut = low.copy()
            # Aggressively corrupt all bars strictly after `cut`
            c_mut[cut + 1 :] *= np.linspace(0.2, 5.0, len(c_mut) - cut - 1)
            h_mut[cut + 1 :] = c_mut[cut + 1 :] * 1.35
            l_mut[cut + 1 :] = c_mut[cut + 1 :] * 0.65

            mutated = flt.compute_stress_probability(
                c_mut, h_mut, l_mut, jump_penalty=15.0, min_history=126
            )
            truncated = flt.compute_stress_probability(
                close[: cut + 1],
                high[: cut + 1],
                low[: cut + 1],
                jump_penalty=15.0,
                min_history=126,
            )

            assert np.array_equal(base[: cut + 1], mutated[: cut + 1])
            assert np.array_equal(base[: cut + 1], truncated)

    def test_distinguishes_crash_regime_from_calm_regime(self) -> None:
        close, high, low = _make_synthetic_ohlc(
            700,
            seed=SEED + 11,
            regime_schedule=[
                (300, 0.0006, 0.007),  # calm
                (120, -0.0035, 0.032),  # high-vol crash
                (280, 0.0005, 0.007),  # calm recovery
            ],
        )
        flt = CausalJumpRegimeFilter()
        p_stress = flt.compute_stress_probability(
            close, high, low, jump_penalty=15.0, min_history=126
        )

        calm_pre = float(np.mean(p_stress[126:300]))
        crash = float(np.mean(p_stress[310:420]))
        calm_post = float(np.mean(p_stress[460:700]))

        assert crash > 0.75
        assert calm_pre < 0.25
        assert calm_post < 0.25
        assert crash > calm_pre + 0.5
        assert crash > calm_post + 0.5

        # Persistence penalty reduces day-to-day probability chatter vs zero penalty
        p_zero = flt.compute_stress_probability(close, high, low, jump_penalty=0.0, min_history=126)
        tv_penalized = float(np.sum(np.abs(np.diff(p_stress[126:]))))
        tv_zero = float(np.sum(np.abs(np.diff(p_zero[126:]))))
        assert tv_penalized < tv_zero

    def test_runtime_under_budget_on_6500_bars(self) -> None:
        close, high, low = _make_synthetic_ohlc(
            6500,
            seed=SEED + 12,
            regime_schedule=[
                (1500, 0.0004, 0.009),
                (300, -0.0025, 0.032),
                (2000, 0.0005, 0.008),
                (250, -0.0030, 0.035),
                (2450, 0.0004, 0.010),
            ],
        )
        flt = CausalJumpRegimeFilter()
        t0 = time.perf_counter()
        p_stress = flt.compute_stress_probability(
            close, high, low, jump_penalty=15.0, min_history=126
        )
        elapsed = time.perf_counter() - t0

        assert p_stress.shape == (6500,)
        assert np.all(np.isfinite(p_stress))
        assert np.all((p_stress >= 0.0) & (p_stress <= 1.0))
        assert elapsed < 0.5


def test_availability_resolution_and_scalar_vector_maturity_agree() -> None:
    nat = cal_mod.NAT_NS
    ns = cal_mod.parse_avail_ns(["1970-01-01T01:00:01+01:00", None, "invalid", "NaT"])
    np.testing.assert_array_equal(ns, [1_000_000_000, nat, nat, nat])
    assert cal_mod.parse_avail_ns(["1970-01-01T00:00:00.000000001Z"])[0] == 1
    avail = np.array([0, 1, 2, 3, nat, 5, 6])
    starts = np.array([0, nat, 8, 3, 4, 5, 6])
    ends = np.array([0, 1, 2, 3, 4, nat, 6])
    for cutoff in range(-1, len(avail) + 1):
        mask = cal_mod.matured_label_mask(7, 2, cutoff, avail, ends, starts)
        expected = [cal_mod.is_endpoint_matured(i, 2, cutoff, avail, starts, ends) for i in range(7)]
        np.testing.assert_array_equal(mask, expected)
    assert np.flatnonzero(cal_mod.matured_label_mask(7, 2, 6, avail, ends, starts)).tolist() == [0, 4]


class TestAdaptiveConformalInterval:
    def test_late_and_nat_endpoints_do_not_block_other_updates(self) -> None:
        aci = AdaptiveConformalInterval(alpha=0.2, gamma=0.05)
        avail = np.array([0, 1, 2, 9, cal_mod.NAT_NS, 5, cal_mod.NAT_NS, 9])
        for i in range(3):
            aci.record_prediction(i, -0.1, 0.1)
        realized = np.array([1.0, 1.0, 0.0])
        assert aci.update_matured(6, realized, 3, avail) == 0
        assert aci.pending_count == 3
        assert aci.update_matured(5, realized, 3, avail) == 1
        assert [row[0] for row in aci._pending] == [0, 1]
        assert aci.update_matured(7, realized, 3, avail) == 1
        assert [row[0] for row in aci._pending] == [1]

    def test_decreasing_cutoff_timestamp_raises_without_mutating_state(self) -> None:
        aci = AdaptiveConformalInterval(alpha=0.2, gamma=0.05)
        avail = np.array([10, 20, 30, 40, 50, cal_mod.NAT_NS, 45, 60], dtype=np.int64)
        for i in (0, 1, 3):
            aci.record_prediction(i, -0.1, 0.1)
        realized = np.array([1.0, 0.0, 0.0, 0.0])

        assert aci.update_matured(4, realized, 3, avail) == 2
        assert aci.update_matured(4, realized, 3, avail) == 0  # equal cutoff allowed
        assert aci.update_matured(5, realized, 3, avail) == 0  # NAT_NS ignored without resetting last cutoff
        snap = (aci.alpha_lo, aci.alpha_hi, aci.alpha_sym, aci.n_updates, list(aci._pending))

        with pytest.raises(ValueError, match="available_at cutoff must be non-decreasing"):
            aci.update_matured(6, realized, 3, avail)

        assert (aci.alpha_lo, aci.alpha_hi, aci.alpha_sym, aci.n_updates, list(aci._pending)) == snap
        assert aci.update_matured(7, realized, 3, avail) == 1


    def test_conformal_quantile_finite_sample_order_statistic(self) -> None:
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        assert conformal_quantile(scores, 0.2) == pytest.approx(8.0)
        assert conformal_quantile(scores, 0.7) == pytest.approx(3.0)
        assert conformal_quantile(scores, 0.0) == pytest.approx(9.0)
        assert conformal_quantile(scores, 1.0) == pytest.approx(1.0)
        assert conformal_quantile(np.array([np.nan, 4.0, 2.0]), 0.5) == pytest.approx(4.0)
        assert conformal_quantile(np.array([]), 0.1) == 0.0
        assert AdaptiveConformalInterval.conformal_quantile(scores, 0.2) == pytest.approx(8.0)

    def test_strict_delayed_feedback_causality(self) -> None:
        horizon = 5
        n = 40
        rng = np.random.default_rng(SEED + 20)
        realized_base = rng.normal(0.0, 0.02, size=n)

        cal_lo = rng.normal(0.0, 0.5, size=80)
        cal_hi = rng.normal(0.0, 0.5, size=80)

        for mode in ("asymmetric", "symmetric"):
            aci_a = AdaptiveConformalInterval(alpha=0.20, gamma=0.05, mode=mode)
            aci_b = AdaptiveConformalInterval(alpha=0.20, gamma=0.05, mode=mode)

            t_check = 20
            # Poison ALL returns from t_check - horizon + 1 onward (unmatured at t_check)
            realized_poison = realized_base.copy()
            realized_poison[t_check - horizon + 1 :] = 999.0

            for t in range(t_check + 1):
                u_a = aci_a.update_matured(t, realized_base, horizon)
                u_b = aci_b.update_matured(t, realized_poison, horizon)
                assert u_a == u_b

                q_a = aci_a.adjust(-1.0, 0.0, 1.0, 0.01, cal_lo, cal_hi)
                q_b = aci_b.adjust(-1.0, 0.0, 1.0, 0.01, cal_lo, cal_hi)
                assert q_a == q_b

                aci_a.record_prediction(t, q_a[0], q_a[2])
                aci_b.record_prediction(t, q_b[0], q_b[2])

            assert aci_a.alpha_lo == aci_b.alpha_lo
            assert aci_a.alpha_hi == aci_b.alpha_hi
            assert aci_a.alpha_sym == aci_b.alpha_sym
            # At t=20 with horizon=5, origins 16, 17, 18, 19, 20 must remain pending
            assert aci_a.pending_count == horizon

    @pytest.mark.parametrize("mode", ["asymmetric", "symmetric"])
    def test_monotonic_ordering_guaranteed_even_for_crossed_or_negative_scores(
        self, mode: str
    ) -> None:
        aci = AdaptiveConformalInterval(alpha=0.20, gamma=0.05, mode=mode)

        # Crossed raw quantiles
        q10, q50, q90 = aci.adjust(
            raw_q10=0.8,
            raw_q50=-0.2,
            raw_q90=0.1,
            scale=0.02,
            cal_scores_lo=np.array([0.1, 0.2, 0.3]),
            cal_scores_hi=np.array([0.1, 0.2, 0.3]),
        )
        assert q10 <= q50 <= q90

        # Strongly negative nonconformity scores attempting to invert interval
        q10_inv, q50_inv, q90_inv = aci.adjust(
            raw_q10=-0.5,
            raw_q50=0.0,
            raw_q90=0.5,
            scale=0.02,
            cal_scores_lo=np.full(20, -2.0),
            cal_scores_hi=np.full(20, -2.0),
        )
        assert q10_inv <= q50_inv <= q90_inv

    @pytest.mark.parametrize("mode", ["asymmetric", "symmetric"])
    def test_empirical_coverage_converges_near_80pct_under_variance_shift(
        self, mode: str
    ) -> None:
        rng = np.random.default_rng(SEED + 21)
        horizon = 5
        scale = 0.01

        # Heavy-tailed Student-t(df=5) normalized returns scaled to unit std in calibration
        n_cal = 500
        t_std = math.sqrt(5.0 / 3.0)
        y_cal_norm = rng.standard_t(df=5, size=n_cal) / t_std
        raw_q10, raw_q50, raw_q90 = -1.2816, 0.0, 1.2816
        cal_scores_lo = raw_q10 - y_cal_norm
        cal_scores_hi = y_cal_norm - raw_q90
        cal_scores_sym = np.maximum(cal_scores_lo, cal_scores_hi)

        # Heteroskedastic test stream with 1.9x shifted volatility -> static quantiles undercover
        n_test = 600
        vol_mult = np.where(np.arange(n_test) < 300, 1.85, 2.0)
        y_test_ret = (rng.standard_t(df=5, size=n_test) / t_std) * (vol_mult * scale)

        static_cov = float(
            np.mean((y_test_ret >= raw_q10 * scale) & (y_test_ret <= raw_q90 * scale))
        )
        assert static_cov < 0.62

        aci = AdaptiveConformalInterval(alpha=0.20, gamma=0.03, mode=mode)
        covered = np.zeros(n_test, dtype=bool)
        for t in range(n_test):
            aci.update_matured(t, y_test_ret, horizon=horizon)
            q10, q50, q90 = aci.adjust(
                raw_q10,
                raw_q50,
                raw_q90,
                scale,
                cal_scores_lo,
                cal_scores_hi,
                cal_scores_sym=cal_scores_sym,
            )
            assert q10 <= q50 <= q90
            covered[t] = (q10 <= y_test_ret[t]) and (y_test_ret[t] <= q90)
            aci.record_prediction(t, q10, q90)

        # Exclude short initial burn-in while ACI adapts to shifted variance
        settled_cov = float(np.mean(covered[80:]))
        assert 0.74 <= settled_cov <= 0.86
        assert settled_cov > static_cov + 0.15

    def test_asymmetric_mode_widens_downside_tail_independently(self) -> None:
        rng = np.random.default_rng(SEED + 22)
        scale = 0.01
        t_std = math.sqrt(5.0 / 3.0)
        y_cal_norm = rng.standard_t(df=5, size=500) / t_std
        raw_q10, raw_q50, raw_q90 = -1.2816, 0.0, 1.2816
        cal_lo = raw_q10 - y_cal_norm
        cal_hi = y_cal_norm - raw_q90

        # Downside-shifted test returns: negative drift pushes lower-tail misses without upper misses
        n_test = 400
        y_test_ret = (rng.standard_t(df=5, size=n_test) / t_std - 0.8) * scale

        aci = AdaptiveConformalInterval(alpha=0.20, gamma=0.03, mode="asymmetric")
        covered = np.zeros(n_test, dtype=bool)
        for t in range(n_test):
            aci.update_matured(t, y_test_ret, horizon=1)
            q10, q50, q90 = aci.adjust(raw_q10, raw_q50, raw_q90, scale, cal_lo, cal_hi)
            assert q10 <= q50 <= q90
            covered[t] = (q10 <= y_test_ret[t]) and (y_test_ret[t] <= q90)
            aci.record_prediction(t, q10, q90)

        assert aci.alpha_lo < aci.alpha_hi
        assert 0.74 <= float(np.mean(covered[60:])) <= 0.86

    def test_damping_update_formula_and_mean_reversion(self) -> None:
        with pytest.raises(ValueError):
            AdaptiveConformalInterval(alpha=0.20, gamma=0.02, damping=-0.01)
        with pytest.raises(ValueError):
            AdaptiveConformalInterval(alpha=0.20, gamma=0.02, damping=1.01)

        # Exact step-by-step check for symmetric damped update
        alpha, gamma, damping = 0.20, 0.04, 0.10
        aci_sym = AdaptiveConformalInterval(
            alpha=alpha, gamma=gamma, damping=damping, mode="symmetric", alpha_min=0.02, alpha_max=0.40
        )
        realized = np.array([0.05, 0.00, 0.00])  # miss on t=0, covered on t=1, t=2
        expected_sym = alpha
        for t in range(3):
            aci_sym.record_prediction(t, -0.02, 0.02)
            assert aci_sym.update_matured(t + 1, realized, horizon=1) == 1
            err = 1.0 if abs(realized[t]) > 0.02 else 0.0
            expected_sym = float(
                np.clip((1.0 - damping) * expected_sym + damping * alpha + gamma * (alpha - err), 0.02, 0.40)
            )
            assert aci_sym.alpha_sym == pytest.approx(expected_sym, abs=1e-12)

        # Exact step-by-step check for asymmetric damped update + faster recovery toward target_tail
        aci_damped = AdaptiveConformalInterval(
            alpha=0.20, gamma=0.04, damping=0.15, mode="asymmetric", alpha_min=0.01, alpha_max=0.30
        )
        aci_undamped = AdaptiveConformalInterval(
            alpha=0.20, gamma=0.04, damping=0.0, mode="asymmetric", alpha_min=0.01, alpha_max=0.30
        )
        # 5 lower-tail misses followed by 25 nominal 10%-lower-miss steps (1 miss every 10 steps)
        seq = np.concatenate([np.full(5, -0.05), np.where(np.arange(30) % 10 == 0, -0.05, 0.0)])
        target_tail = 0.10
        exp_lo = target_tail
        exp_hi = target_tail
        for t, val in enumerate(seq):
            for inst in (aci_damped, aci_undamped):
                inst.record_prediction(t, -0.02, 0.02)
                inst.update_matured(t + 1, seq, horizon=1)
            err_lo = 1.0 if val < -0.02 else 0.0
            exp_lo = float(np.clip(0.85 * exp_lo + 0.15 * target_tail + 0.04 * (target_tail - err_lo), 0.01, 0.30))
            exp_hi = float(np.clip(0.85 * exp_hi + 0.15 * target_tail + 0.04 * target_tail, 0.01, 0.30))
            assert aci_damped.alpha_lo == pytest.approx(exp_lo, abs=1e-12)
            assert aci_damped.alpha_hi == pytest.approx(exp_hi, abs=1e-12)

        assert abs(aci_damped.alpha_lo - target_tail) < abs(aci_undamped.alpha_lo - target_tail)

    def test_for_horizon_presets_and_overlapping_horizon_stability(self) -> None:
        for h_in, h_exp in ((0, 1), (1, 1), (5, 5), (21, 21)):
            sym = AdaptiveConformalInterval.for_horizon(h_in, alpha=0.20, mode="symmetric")
            assert sym.mode == "symmetric"
            assert sym.alpha == pytest.approx(0.20)
            assert sym.gamma == pytest.approx(0.008 / h_exp)
            assert sym.damping == pytest.approx(0.005 / h_exp)
            assert sym.alpha_min == pytest.approx(0.04)
            assert sym.alpha_max == pytest.approx(0.38)

            asym = AdaptiveConformalInterval.for_horizon(h_in, alpha=0.20, mode="asymmetric")
            assert asym.mode == "asymmetric"
            assert asym.alpha == pytest.approx(0.20)
            assert asym.gamma == pytest.approx(0.006 / h_exp)
            assert asym.damping == pytest.approx(0.005 / h_exp)
            assert asym.alpha_min == pytest.approx(0.02)
            assert asym.alpha_max == pytest.approx(0.22)

        with pytest.raises(ValueError):
            AdaptiveConformalInterval.for_horizon(5, mode="invalid")


class TestDmspeAndConfidenceTier:
    def test_dmspe_weights_match_exact_brier_softmax_and_shrinkage(self) -> None:
        y_cal = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0], dtype=float)
        cal_good = np.where(y_cal == 1.0, 0.80, 0.20)
        cal_mid = np.full_like(y_cal, 0.50)
        cal_bad = np.where(y_cal == 1.0, 0.25, 0.75)

        tgt = {
            "good": np.array([0.70, 0.30]),
            "mid": np.array([0.50, 0.50]),
            "bad": np.array([0.20, 0.80]),
        }
        cal = {"good": cal_good, "mid": cal_mid, "bad": cal_bad}

        combined, weights = dmspe_combine_probabilities(
            cal, tgt, y_cal, effective_n=50.0, prior_prob=0.52, temperature=0.5
        )

        assert set(weights.keys()) == {"good", "mid", "bad"}
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
        assert weights["good"] > weights["mid"] > weights["bad"]

        # Exact manual softmax verification
        b_good = float(np.mean((cal_good - y_cal) ** 2))
        b_mid = float(np.mean((cal_mid - y_cal) ** 2))
        b_bad = float(np.mean((cal_bad - y_cal) ** 2))
        b_min = min(b_good, b_mid, b_bad)
        raw_w = np.exp(-0.5 * 50.0 * np.array([b_good - b_min, b_mid - b_min, b_bad - b_min]))
        exp_w = raw_w / np.sum(raw_w)
        assert weights["good"] == pytest.approx(exp_w[0], abs=1e-12)
        assert weights["mid"] == pytest.approx(exp_w[1], abs=1e-12)
        assert weights["bad"] == pytest.approx(exp_w[2], abs=1e-12)

        expected_combined = (
            weights["good"] * tgt["good"]
            + weights["mid"] * tgt["mid"]
            + weights["bad"] * tgt["bad"]
        )
        assert np.allclose(combined, expected_combined, atol=1e-12)

        # Optional equal-weight shrinkage moves weights toward 1/3
        _, w_shrunk = dmspe_combine_probabilities(
            cal,
            tgt,
            y_cal,
            effective_n=50.0,
            temperature=0.5,
            equal_weight_shrinkage=0.4,
        )
        assert w_shrunk["good"] == pytest.approx(0.6 * weights["good"] + 0.4 / 3.0)
        assert sum(w_shrunk.values()) == pytest.approx(1.0, abs=1e-12)

    def test_dmspe_edge_cases(self) -> None:
        # Empty calibration -> equal weights; NaN target falls back to prior_prob
        combined, weights = dmspe_combine_probabilities(
            {"a": np.array([]), "b": np.array([])},
            {"a": np.array([0.7, np.nan]), "b": np.array([0.3, 0.6])},
            y_cal=np.array([]),
            effective_n=10.0,
            prior_prob=0.55,
        )
        assert weights == {"a": pytest.approx(0.5), "b": pytest.approx(0.5)}
        assert combined[0] == pytest.approx(0.5)
        assert combined[1] == pytest.approx(0.5 * 0.55 + 0.5 * 0.6)

        with pytest.raises(ValueError):
            dmspe_combine_probabilities(
                {"a": [0.5]}, {"b": [0.5]}, y_cal=[1.0], effective_n=10.0
            )

    def test_confidence_tier_classification_and_symmetry(self) -> None:
        assert confidence_tier(0.50) == "low"
        assert confidence_tier(0.539) == "low"
        assert confidence_tier(0.461) == "low"
        assert confidence_tier(0.54) == "medium"
        assert confidence_tier(0.46) == "medium"
        assert confidence_tier(0.579) == "medium"
        assert confidence_tier(0.421) == "medium"
        assert confidence_tier(0.58) == "high"
        assert confidence_tier(0.42) == "high"
        assert confidence_tier(0.95) == "high"
        assert confidence_tier(float("nan")) == "low"
        assert confidence_tier(0.55, thresholds=(0.02, 0.05)) == "high"


class TestLinearCombinationScorers:
    def test_public_exports_present_in_all(self) -> None:
        assert "rsz_standardized_score" in cal_mod.__all__
        assert "ridge_standardized_score" in cal_mod.__all__

    def test_rsz_standardized_score_matches_exact_shrunk_univariate_formula_and_handles_nans(
        self,
    ) -> None:
        rng = np.random.default_rng(SEED + 40)
        n_tr, n_cal = 300, 90
        f0 = rng.normal(0.0, 1.5, size=n_tr + n_cal)
        f1 = rng.normal(2.0, 0.7, size=n_tr + n_cal)
        f_noise = rng.normal(0.0, 1.0, size=n_tr + n_cal)
        latent = 0.8 * (f0 / 1.5) - 0.6 * ((f1 - 2.0) / 0.7)
        y_all = (rng.random(n_tr + n_cal) < expit(latent)).astype(float)

        # Include an all-NaN column, a sparse (< min_effective_obs) column, and a constant column
        x_all = np.column_stack(
            [
                f0,
                f1,
                f_noise,
                np.full(n_tr + n_cal, np.nan),
                np.full(n_tr + n_cal, 3.14),
                rng.normal(0.0, 1.0, size=n_tr + n_cal),
            ]
        )
        # Sparse column has only 20 finite entries in training (< min_effective_obs=60)
        x_all[20:n_tr, 5] = np.nan
        # Inject missing values in valid columns across both train and eval
        x_all[[5, 25, 110], 0] = np.nan
        x_all[[12, 88, n_tr + 4], 1] = np.inf
        x_all[n_tr + 10, :] = np.nan

        x_tr = x_all[:n_tr]
        y_tr = y_all[:n_tr]
        x_cal = x_all[n_tr:]
        x_single = x_cal[0]  # 1D single-row evaluation input
        x_empty = np.empty((0, x_tr.shape[1]), dtype=float)
        weights = compute_afml_sample_weights(rng.normal(0.0, 0.01, size=n_tr), 0.01, horizon=5)

        s_tr, s_cal, s_one, s_empty = rsz_standardized_score(
            x_tr,
            y_tr,
            weights,
            x_tr,
            x_cal,
            x_single,
            x_empty,
            shrink_lam=200.0,
            min_effective_obs=60.0,
        )

        assert s_tr.shape == (n_tr,)
        assert s_cal.shape == (n_cal,)
        assert s_one.shape == (1,)
        assert s_empty.shape == (0,)
        assert np.all(np.isfinite(s_tr)) and np.all(np.isfinite(s_cal))
        assert float(np.mean(s_tr)) == pytest.approx(0.0, abs=1e-12)
        assert float(np.std(s_tr)) == pytest.approx(1.0, abs=1e-12)
        assert s_one[0] == pytest.approx(s_cal[0], abs=1e-12)
        # All-NaN eval row gets neutral 0-imputed z features -> finite deterministic score
        assert math.isfinite(float(s_cal[10]))
        # Strong positive correlation with true out-of-sample latent direction
        assert float(np.corrcoef(s_cal, latent[n_tr:])[0, 1]) > 0.70

        # Exact manual verification on columns [0, 1, 2] (cols 3=all-NaN, 4=const, 5=sparse excluded)
        w_v = weights * (n_tr / float(np.sum(weights)))
        z_cols = []
        betas = []
        for j in (0, 1, 2):
            col = x_tr[:, j]
            fin = np.isfinite(col)
            wj = w_v[fin]
            w_sum = float(np.sum(wj))
            mu_j = float(np.sum(wj * col[fin]) / w_sum)
            sd_j = math.sqrt(float(np.sum(wj * (col[fin] - mu_j) ** 2) / w_sum))
            zj = np.where(fin, (col - mu_j) / sd_j, 0.0)
            mu_y = float(np.sum(wj * y_tr[fin]) / w_sum)
            beta_j = float(np.sum(wj * zj[fin] * (y_tr[fin] - mu_y)) / (w_sum + 200.0))
            z_cols.append(zj)
            betas.append(beta_j)
        raw_manual = np.column_stack(z_cols) @ np.array(betas)
        s_manual = (raw_manual - np.mean(raw_manual)) / np.std(raw_manual)
        assert np.allclose(s_tr, s_manual, atol=1e-12)

    def test_ridge_standardized_score_weighted_median_imputation_and_closed_form(self) -> None:
        rng = np.random.default_rng(SEED + 41)
        n_tr, n_cal = 280, 75
        u = rng.normal(0.0, 1.0, size=n_tr + n_cal)
        # Correlated predictors where multivariate Ridge disentangles signal from shared noise
        shared = rng.normal(0.0, 1.2, size=n_tr + n_cal)
        x0 = u + shared
        x1 = shared + rng.normal(0.0, 0.2, size=n_tr + n_cal)
        y_all = (rng.random(n_tr + n_cal) < expit(1.1 * u)).astype(float)

        x_all = np.column_stack(
            [
                x0,
                x1,
                np.full(n_tr + n_cal, np.nan),  # all-NaN column
                np.full(n_tr + n_cal, -2.0),  # constant column
            ]
        )
        x_all[[2, 19, 77], 0] = np.nan
        x_all[[4, n_tr + 2], 1] = -np.inf
        x_all[n_tr + 5, :] = np.nan

        x_tr = x_all[:n_tr]
        y_tr = y_all[:n_tr]
        x_cal = x_all[n_tr:]
        weights = np.linspace(0.4, 1.6, n_tr)  # mean == 1.0, heavier weight on recent rows

        s_tr, s_cal, s_single = ridge_standardized_score(
            x_tr, y_tr, weights, x_tr, x_cal, x_cal[0], l2_penalty=150.0
        )

        assert s_tr.shape == (n_tr,)
        assert s_cal.shape == (n_cal,)
        assert s_single.shape == (1,)
        assert np.all(np.isfinite(s_tr)) and np.all(np.isfinite(s_cal))
        assert float(np.mean(s_tr)) == pytest.approx(0.0, abs=1e-12)
        assert float(np.std(s_tr)) == pytest.approx(1.0, abs=1e-12)
        assert s_single[0] == pytest.approx(s_cal[0], abs=1e-12)
        assert float(np.corrcoef(s_cal, u[n_tr:])[0, 1]) > 0.55

        # Weighted median helper shifts imputed value toward heavily weighted observations
        vals_test = np.array([1.0, 2.0, 100.0])
        assert cal_mod._weighted_median_1d(vals_test, np.array([1.0, 1.0, 1.0])) == pytest.approx(2.0)
        assert cal_mod._weighted_median_1d(vals_test, np.array([0.1, 0.1, 0.8])) == pytest.approx(100.0)
        assert cal_mod._weighted_median_1d(np.array([1.0, 3.0]), np.array([1.0, 1.0])) == pytest.approx(2.0)

        # Duplicate/collinear columns with l2_penalty=0.0 remain numerically stable and deterministic
        x_dup = np.column_stack([x0[:n_tr], x0[:n_tr]])
        s_dup_a, = ridge_standardized_score(x_dup, y_tr, weights, x_dup, l2_penalty=0.0)
        s_dup_b, = ridge_standardized_score(x_dup, y_tr, weights, x_dup, l2_penalty=0.0)
        assert np.array_equal(s_dup_a, s_dup_b)
        assert float(np.std(s_dup_a)) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("scorer", [rsz_standardized_score, ridge_standardized_score])
    def test_scorers_degenerate_inputs_return_zeros_safely(self, scorer: object) -> None:
        fn = scorer  # type: ignore[assignment]
        w = np.ones(40)
        y_bin = np.tile([0.0, 1.0], 20)
        x_ev = np.ones((7, 3))

        # 1. All-NaN feature matrix
        out_nan, = fn(np.full((40, 3), np.nan), y_bin, w, x_ev)
        assert out_nan.shape == (7,) and np.array_equal(out_nan, np.zeros(7))

        # 2. All-constant feature matrix
        out_const, = fn(np.full((40, 3), 5.0), y_bin, w, x_ev)
        assert out_const.shape == (7,) and np.array_equal(out_const, np.zeros(7))

        # 3. Single-class / constant target y_train
        rng = np.random.default_rng(SEED + 42)
        x_ok = rng.normal(0.0, 1.0, size=(40, 3))
        out_yconst, = fn(x_ok, np.ones(40), w, x_ev)
        assert out_yconst.shape == (7,) and np.array_equal(out_yconst, np.zeros(7))

        # 4. Fewer than 2 valid training rows
        out_tiny, = fn(x_ok[:1], np.array([1.0]), np.ones(1), x_ev)
        assert out_tiny.shape == (7,) and np.array_equal(out_tiny, np.zeros(7))

        # 5. Zero-column design matrix
        out_zerocol, = fn(np.empty((40, 0)), y_bin, w, np.empty((5, 0)))
        assert out_zerocol.shape == (5,) and np.array_equal(out_zerocol, np.zeros(5))

        # 6. Sparse features below min_effective_obs in RSZ
        if fn is rsz_standardized_score:
            x_sparse = np.full((80, 2), np.nan)
            x_sparse[:15, :] = rng.normal(0.0, 1.0, size=(15, 2))
            out_sparse, = rsz_standardized_score(
                x_sparse, np.tile([0.0, 1.0], 40), np.ones(80), np.ones((4, 2)), min_effective_obs=60.0
            )
            assert out_sparse.shape == (4,) and np.array_equal(out_sparse, np.zeros(4))


class TestWave1BCalibrationUpgrades:
    def test_wave1b_exports_present_in_all(self) -> None:
        for name in (
            "weighted_quantiles",
            "compute_segmented_stress_prob",
            "prior_adjusted_probabilities",
            "compute_triple_barrier_labels",
        ):
            assert name in cal_mod.__all__

    def test_weighted_quantiles_filtering_single_element_and_centered_cdf(self) -> None:
        # Empty or no positive finite weights -> all 0.0
        assert weighted_quantiles([], []) == (0.0, 0.0, 0.0)
        assert weighted_quantiles([np.nan, 5.0, 10.0], [1.0, 0.0, -2.0], probs=(0.25, 0.75)) == (
            0.0,
            0.0,
        )

        # Single valid element returns that value for every requested quantile
        assert weighted_quantiles([np.nan, 4.2, 9.0], [1.0, 3.0, 0.0], probs=(0.1, 0.5, 0.9)) == (
            pytest.approx(4.2),
            pytest.approx(4.2),
            pytest.approx(4.2),
        )

        # Unsorted input with centered CDF interpolation
        vals = np.array([30.0, 10.0, 20.0, np.nan, 40.0])
        wts = np.array([1.0, 1.0, 1.0, 5.0, 1.0])
        q10, q50, q90 = weighted_quantiles(vals, wts, probs=(0.1, 0.5, 0.9))
        # Valid sorted values: [10, 20, 30, 40], centered CDF: [0.125, 0.375, 0.625, 0.875]
        assert q10 == pytest.approx(10.0)
        assert q50 == pytest.approx(25.0)
        assert q90 == pytest.approx(40.0)

        # Heavy weight on high tail shifts median upward cleanly
        q_lo, q_med, q_hi = weighted_quantiles([1.0, 2.0, 10.0], [1.0, 1.0, 8.0], probs=(0.1, 0.5, 0.9))
        assert q_lo < q_med <= q_hi
        assert q_med > 5.0

        with pytest.raises(ValueError):
            weighted_quantiles([1.0, 2.0], [1.0])

    def test_compute_segmented_stress_prob_column_priority_and_segment_isolation(self) -> None:
        assert compute_segmented_stress_prob(pd.DataFrame()).shape == (0,)

        c1, h1, l1 = _make_synthetic_ohlc(
            260,
            seed=SEED + 50,
            regime_schedule=[(180, 0.0005, 0.007), (80, -0.004, 0.032)],
        )
        c2, h2, l2 = _make_synthetic_ohlc(
            220,
            seed=SEED + 51,
            regime_schedule=[(220, 0.0004, 0.008)],
        )
        flt = CausalJumpRegimeFilter(min_history=60)
        exp1 = flt.compute_stress_probability(c1, h1, l1)
        exp2 = flt.compute_stress_probability(c2, h2, l2)

        # Prefers index_close/index_high/index_low when all three exist, even if close/high/low differ
        df_seg = pd.DataFrame(
            {
                "index_close": np.concatenate([c1, c2]),
                "index_high": np.concatenate([h1, h2]),
                "index_low": np.concatenate([l1, l2]),
                "close": np.ones(len(c1) + len(c2)),
                "high": np.ones(len(c1) + len(c2)),
                "low": np.ones(len(c1) + len(c2)),
                "segment": ["seg_a"] * len(c1) + ["seg_b"] * len(c2),
            },
            index=np.arange(1000, 1000 + len(c1) + len(c2)),
        )
        seg_prob = compute_segmented_stress_prob(df_seg, jump_filter=flt)
        assert seg_prob.dtype == np.float64
        assert seg_prob.shape == (len(df_seg),)
        assert np.array_equal(seg_prob[: len(c1)], exp1)
        assert np.array_equal(seg_prob[len(c1) :], exp2)
        # Second segment starts fresh at prior_stress during warmup without leaking segment 1 crash
        assert np.all(seg_prob[len(c1) : len(c1) + 60] == flt.prior_stress)

        # Falls back to close/high/low when index_* columns are absent
        df_plain = pd.DataFrame({"close": c1, "high": h1, "low": l1})
        plain_prob = compute_segmented_stress_prob(df_plain, jump_filter=flt)
        assert np.array_equal(plain_prob, exp1)

    def test_afml_overlap_uniqueness_downweights_clustered_samples_dense_and_sparse(self) -> None:
        # 5 tightly clustered samples at positions 0..4 vs 1 isolated sample at position 50
        # Use huge half_life so recency decay is negligible and uniqueness dominates cleanly.
        positions = np.array([0, 1, 2, 3, 4, 50], dtype=float)
        returns = np.full(6, 0.01)
        vol = np.full(6, 0.01)
        h = 5

        w_dense = compute_afml_sample_weights(
            returns, vol, horizon=h, half_life=1e9, positions=positions, include_uniqueness=True
        )
        assert float(np.mean(w_dense)) == pytest.approx(1.0, abs=1e-12)
        # Isolated sample at position 50 has uniqueness 1.0, much larger than every clustered sample
        assert w_dense[5] > 2.0 * np.max(w_dense[:5])
        # Middle sample at pos=2 overlaps all 5 clustered intervals on bar 4 -> lowest uniqueness
        assert w_dense[2] < w_dense[0]

        # Exact manual uniqueness verification:
        # Bars 0..8 have concurrency [1, 2, 3, 4, 5, 4, 3, 2, 1]; bars 50..54 have concurrency [1, 1, 1, 1, 1].
        c_cluster = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1], dtype=float)
        u_expected = np.array(
            [float(np.mean(1.0 / c_cluster[p : p + h])) for p in range(5)] + [1.0],
            dtype=float,
        )
        age = 50.0 - positions
        decay = np.exp(-math.log(2.0) * (age / 1e9))
        raw_expected = u_expected * decay
        expected = raw_expected / float(np.mean(raw_expected))
        assert np.allclose(w_dense, expected, rtol=1e-12, atol=1e-12)

        # Sparse sweep-line path (span > 250_000) matches exact analytical uniqueness without OOM
        sparse_positions = np.array([0, 1, 2, 3, 4, 400_000], dtype=float)
        w_sparse = compute_afml_sample_weights(
            returns, vol, horizon=h, half_life=1e12, positions=sparse_positions, include_uniqueness=True
        )
        age_s = 400_000.0 - sparse_positions
        decay_s = np.exp(-math.log(2.0) * (age_s / 1e12))
        raw_s = u_expected * decay_s
        expected_s = raw_s / float(np.mean(raw_s))
        assert np.allclose(w_sparse, expected_s, rtol=1e-12, atol=1e-12)
        assert w_sparse[5] > 2.0 * np.max(w_sparse[:5])

    def test_prior_adjusted_probabilities_reanchors_weighted_base_rate_and_handles_nonfinite(
        self,
    ) -> None:
        raw = np.array([0.20, 0.45, 0.70, 0.85, np.nan, np.inf])
        weighted_base = 0.70
        unweighted_prior = 0.54

        adj = prior_adjusted_probabilities(raw, weighted_base, unweighted_prior)
        assert adj.shape == raw.shape
        assert np.all(np.isfinite(adj))
        # Input equal to weighted_base_rate maps identically to unweighted_prior
        assert adj[2] == pytest.approx(unweighted_prior, abs=1e-12)
        # Non-finite values fall back cleanly to unweighted_prior
        assert adj[4] == pytest.approx(unweighted_prior, abs=1e-12)
        assert adj[5] == pytest.approx(unweighted_prior, abs=1e-12)
        # Exact log-odds shift formula on finite entries
        expected_finite = expit(logit(raw[:4]) - logit(weighted_base) + logit(unweighted_prior))
        assert np.allclose(adj[:4], expected_finite, atol=1e-12)
        # Strict monotonicity preserved on finite inputs
        assert np.all(np.diff(adj[:4]) > 0.0)
        # Identity when priors match
        same = prior_adjusted_probabilities([0.1, 0.5, 0.9], 0.55, 0.55)
        assert np.allclose(same, [0.1, 0.5, 0.9], atol=1e-12)
        assert prior_adjusted_probabilities([], 0.6, 0.5).size == 0

    def test_adaptive_causal_jump_regime_filter_prefix_invariance_and_validation(self) -> None:
        with pytest.raises(ValueError):
            CausalJumpRegimeFilter(center_lr=-0.01)
        with pytest.raises(ValueError):
            CausalJumpRegimeFilter(center_lr=0.51)

        close, high, low = _make_synthetic_ohlc(
            500,
            seed=SEED + 52,
            regime_schedule=[(220, 0.0005, 0.008), (110, -0.0035, 0.030), (170, 0.0004, 0.008)],
        )
        flt_adapt = CausalJumpRegimeFilter(adaptive_centers=True, center_lr=0.02, min_history=100)
        flt_fixed = CausalJumpRegimeFilter(adaptive_centers=False, center_lr=0.02, min_history=100)

        p_adapt = flt_adapt.compute_stress_probability(close, high, low)
        p_fixed = flt_fixed.compute_stress_probability(close, high, low)

        # Adaptive center updates genuinely evolve posterior trajectories after warmup
        assert not np.allclose(p_adapt[105:], p_fixed[105:])
        # Still cleanly detects stress regime
        assert float(np.mean(p_adapt[230:330])) > 0.70
        assert float(np.mean(p_adapt[100:220])) < 0.25

        # 0.0-ULP bit-exact prefix invariance under future mutation and truncation
        for cut in (99, 100, 240, 360):
            c_mut = close.copy()
            h_mut = high.copy()
            l_mut = low.copy()
            c_mut[cut + 1 :] *= 2.5
            h_mut[cut + 1 :] = c_mut[cut + 1 :] * 1.4
            l_mut[cut + 1 :] = c_mut[cut + 1 :] * 0.6

            p_mut = flt_adapt.compute_stress_probability(c_mut, h_mut, l_mut)
            p_trunc = flt_adapt.compute_stress_probability(
                close[: cut + 1], high[: cut + 1], low[: cut + 1]
            )
            assert np.array_equal(p_adapt[: cut + 1], p_mut[: cut + 1])
            assert np.array_equal(p_adapt[: cut + 1], p_trunc)

    def test_rsz_standardized_score_sign_constraints_truncate_wrong_sign_betas(self) -> None:
        rng = np.random.default_rng(SEED + 53)
        n_tr, n_ev = 260, 80
        f_pos = rng.normal(0.0, 1.0, size=n_tr + n_ev)
        f_neg = rng.normal(0.0, 1.0, size=n_tr + n_ev)
        # True signal: +1.0 * f_pos - 1.0 * f_neg
        y_all = (rng.random(n_tr + n_ev) < expit(1.2 * f_pos - 1.2 * f_neg)).astype(float)
        x_all = np.column_stack([f_pos, f_neg])
        x_tr, y_tr, x_ev = x_all[:n_tr], y_all[:n_tr], x_all[n_tr:]

        # Requiring f_neg to have positive sign (+1) truncates its negative beta to 0, leaving only f_pos
        s_constrained, = rsz_standardized_score(
            x_tr, y_tr, None, x_ev, shrink_lam=50.0, min_effective_obs=30.0, sign_constraints=[1, 1]
        )
        s_only_pos, = rsz_standardized_score(
            x_tr[:, :1], y_tr, None, x_ev[:, :1], shrink_lam=50.0, min_effective_obs=30.0
        )
        assert np.allclose(s_constrained, s_only_pos, atol=1e-12)

        # Matching economic signs [1, -1] matches unconstrained fit identically
        s_matching, = rsz_standardized_score(
            x_tr, y_tr, None, x_ev, shrink_lam=50.0, min_effective_obs=30.0, sign_constraints=[1, -1]
        )
        s_free, = rsz_standardized_score(
            x_tr, y_tr, None, x_ev, shrink_lam=50.0, min_effective_obs=30.0
        )
        assert np.allclose(s_matching, s_free, atol=1e-12)

        # Opposite constraints [-1, 1] truncate ALL active betas to 0 -> returns all-zero scores safely
        s_all_cut, = rsz_standardized_score(
            x_tr, y_tr, None, x_ev, shrink_lam=50.0, min_effective_obs=30.0, sign_constraints=[-1, 1]
        )
        assert np.array_equal(s_all_cut, np.zeros(n_ev))

        with pytest.raises(ValueError):
            rsz_standardized_score(x_tr, y_tr, None, x_ev, sign_constraints=[1])

    def test_compute_triple_barrier_labels_logic_and_causal_leakage_masks(self) -> None:
        # Construct deterministic path with h=3, vol=0.01, pt_mult=1.5 (+1.5%), sl_mult=1.0 (-1.0%)
        # t=0: close=100, upper=101.5, lower=99.0 -> bar 1 hits upper (102.0), bar 2 hits lower (98.5) => upside first (1.0)
        # t=1: close=100, upper=101.5, lower=99.0 -> bar 2 hits lower (98.5), bar 3 hits upper (102.0) => downside first (0.0)
        # t=2: close=100, upper=101.5, lower=99.0 -> bar 3 hits BOTH (high=102.0, low=98.0), terminal close[5]=100.4 > 100 => 1.0
        # t=3: close=100, upper=101.5, lower=99.0 -> no barrier hit in bars 4..6, terminal close[6]=99.7 < 100 => 0.0
        # t=4: close=100, upper=101.5, lower=99.0 -> no barrier hit in bars 5..7, terminal close[7]=100.0 == 100 => 0.5
        close = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.4, 99.7, 100.0])
        high = np.array([100.2, 102.0, 100.5, 102.0, 100.5, 100.6, 100.2, 100.2])
        low = np.array([99.8, 99.5, 98.5, 98.0, 99.5, 99.5, 99.5, 99.5])
        vol = np.full(8, 0.01)

        out = compute_triple_barrier_labels(close, high, low, vol, horizon=3, pt_mult=1.5, sl_mult=1.0)
        assert np.allclose(out["stop_return"], -0.01, atol=1e-12)
        assert np.allclose(out["target_return"], 0.015, atol=1e-12)

        assert out["upside_hit"][:5].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
        assert out["downside_breach"][:5].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
        assert out["barrier_direction"][:5].tolist() == [1.0, 0.0, 1.0, 0.0, 0.5]
        # Last h=3 unmatured origins must be NaN
        assert np.all(np.isnan(out["downside_breach"][5:]))
        assert np.all(np.isnan(out["upside_hit"][5:]))
        assert np.all(np.isnan(out["barrier_direction"][5:]))

        # 1. Strict fit_idx gating: at fit_idx=4, only origins t<=1 have t+3<=4;
        #    even though bar 3 already hit both barriers for t=2, t=2 MUST stay NaN!
        out_fit = compute_triple_barrier_labels(
            close, high, low, vol, horizon=3, pt_mult=1.5, sl_mult=1.0, fit_idx=4
        )
        assert np.all(np.isfinite(out_fit["barrier_direction"][:2]))
        assert np.all(np.isnan(out_fit["barrier_direction"][2:]))
        assert np.all(np.isnan(out_fit["downside_breach"][2:]))
        assert np.all(np.isnan(out_fit["upside_hit"][2:]))
        # stop_return / target_return depend only on known vol_scale[t]
        assert np.all(np.isfinite(out_fit["stop_return"]))

        # 2. Intermediate delayed avail_ns prevents look-ahead even when endpoints t and t+h are <= cutoff
        #    avail[2]=999 > avail[7]=700 -> windows covering bar 2 (t=0,1,2) must be masked to NaN, while t=3,4 stay valid
        avail = np.array([100, 200, 999, 400, 500, 600, 650, 700], dtype=np.int64)
        out_delay = compute_triple_barrier_labels(
            close, high, low, vol, horizon=3, pt_mult=1.5, sl_mult=1.0, avail_ns=avail, fit_idx=7
        )
        assert np.all(np.isnan(out_delay["barrier_direction"][:3]))
        assert np.all(np.isnan(out_delay["downside_breach"][:3]))
        assert np.all(np.isnan(out_delay["upside_hit"][:3]))
        assert out_delay["barrier_direction"][3:5].tolist() == [0.0, 0.5]

        # 3. Segment boundary gating: change at bar 4 masks t=1,2,3 (windows spanning 3->4), keeps t=0 and t=4
        segments = np.array(["s1", "s1", "s1", "s1", "s2", "s2", "s2", "s2"])
        out_seg = compute_triple_barrier_labels(
            close, high, low, vol, horizon=3, pt_mult=1.5, sl_mult=1.0, segments=segments
        )
        assert out_seg["barrier_direction"][0] == pytest.approx(1.0)
        assert np.all(np.isnan(out_seg["barrier_direction"][1:4]))
        assert out_seg["barrier_direction"][4] == pytest.approx(0.5)

        # 4. Invalid/non-positive price in window masks affected origins
        bad_low = low.copy()
        bad_low[5] = np.nan
        out_bad = compute_triple_barrier_labels(
            close, high, bad_low, vol, horizon=3, pt_mult=1.5, sl_mult=1.0
        )
        assert out_bad["barrier_direction"][0] == pytest.approx(1.0)
        assert out_bad["barrier_direction"][1] == pytest.approx(0.0)
        assert np.all(np.isnan(out_bad["barrier_direction"][2:]))

        with pytest.raises(ValueError):
            compute_triple_barrier_labels(close, high, low, vol, horizon=0)
        with pytest.raises(ValueError):
            compute_triple_barrier_labels(close, high, low, vol, horizon=1, pt_mult=0.0)
        with pytest.raises(ValueError):
            compute_triple_barrier_labels(close, high, low, vol, horizon=1, sl_mult=-1.0)
        with pytest.raises(ValueError):
            compute_triple_barrier_labels(close[:-1], high, low, vol, horizon=1)


class TestSelectiveClassificationDiagnostics:
    def test_empty_and_informative_confidence_ranking_yields_negative_eaurc_and_positive_gain(
        self,
    ) -> None:
        empty = selective_classification_diagnostics([], [])
        assert empty == {"n": 0, "aurc": None, "full_risk": None, "e_aurc": None, "buckets": {}}

        rng = np.random.default_rng(SEED + 60)
        n = 400
        # 120 high-confidence informative rows (both UP and DOWN accurately separated, ~92% accurate)
        # + 280 low-confidence noisy rows (~52% accurate).
        actual = np.zeros(n, dtype=bool)
        prob = np.full(n, 0.5, dtype=float)
        meta_conf = np.zeros(n, dtype=float)

        # Spread high-confidence events across time so temporal ordering matters
        hi_mask = (np.arange(n) % 3) == 0  # 134 samples
        n_hi = int(hi_mask.sum())
        actual_hi = (np.arange(n_hi) % 2) == 0  # 50% up / 50% down on high-conf dates
        # 92% accurate on high-conf dates -> huge +42pp paired gain vs always-up (50%)
        flip_hi = rng.random(n_hi) < 0.08
        pred_hi = np.where(flip_hi, ~actual_hi, actual_hi)
        prob_hi = np.where(pred_hi, 0.78, 0.22)
        conf_hi = 0.80 + 0.15 * rng.random(n_hi)

        lo_mask = ~hi_mask
        n_lo = int(lo_mask.sum())
        actual_lo = rng.random(n_lo) < 0.56
        prob_lo = np.where(rng.random(n_lo) < 0.55, 0.52, 0.48)
        conf_lo = 0.05 + 0.15 * rng.random(n_lo)

        actual[hi_mask], actual[lo_mask] = actual_hi, actual_lo
        prob[hi_mask], prob[lo_mask] = prob_hi, prob_lo
        meta_conf[hi_mask], meta_conf[lo_mask] = conf_hi, conf_lo

        diag = selective_classification_diagnostics(
            actual,
            prob,
            confidence_score=meta_conf,
            coverages=(1.0, 0.70, 0.50, 0.30, 0.20),
            block=10,
            seed=SEED,
        )
        assert diag["n"] == n
        assert diag["e_aurc"] < 0.0
        assert diag["aurc"] < diag["full_risk"]
        assert set(diag["buckets"].keys()) == {"100%", "70%", "50%", "30%", "20%"}

        b30 = diag["buckets"]["30%"]
        b100 = diag["buckets"]["100%"]
        assert b30["n"] == int(math.ceil(0.30 * n))
        assert b30["accuracy"] > b100["accuracy"] + 0.15
        # Paired always_up_accuracy matches the selected high-conf dates (~0.50), giving strong positive gain
        assert b30["gain_vs_always_up"] > 0.25
        assert b30["gain_vs_always_up"] == pytest.approx(
            b30["accuracy"] - b30["always_up_accuracy"], abs=1e-12
        )
        assert b30["gain_vs_always_up_ci95"][0] > 0.15
        assert b30["down_recall"] is not None and b30["down_recall"] > 0.80
        assert b30["actual_down"] > 0 and b30["predicted_down"] > 0

        # Default confidence_score=None uses |prob - 0.5| and still achieves e_aurc < 0
        diag_default = selective_classification_diagnostics(actual, prob, block=10, seed=SEED)
        assert diag_default["e_aurc"] < 0.0
        assert diag_default["buckets"]["30%"]["gain_vs_always_up"] > 0.25

    def test_evaluation_score_includes_selective_diagnostics(self) -> None:
        n = 120
        dates = pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d")
        rng = np.random.default_rng(SEED + 61)
        rets = rng.normal(0.001, 0.012, size=n)
        close = 10000.0 * np.exp(np.cumsum(rets))
        market = pd.DataFrame(
            {
                "date": dates,
                "index_close": close,
                "roll": np.zeros(n, dtype=bool),
                "segment": np.zeros(n, dtype=int),
            }
        )
        future_up = np.r_[close[1:] > close[:-1], True]
        p_up = np.where(future_up, 0.65, 0.35)
        preds = pd.DataFrame(
            {
                "date": dates,
                "p_up": p_up,
                "meta_confidence": np.linspace(0.1, 0.9, n),
            }
        )
        scored, _ = evaluate_score(preds, market, horizon=1)
        assert scored["status"] == "scored"
        assert "selective_diagnostics" in scored
        sel = scored["selective_diagnostics"]
        assert sel["n"] == scored["n"]
        assert "100%" in sel["buckets"] and "20%" in sel["buckets"]
        assert sel["buckets"]["100%"]["accuracy"] == pytest.approx(scored["accuracy"], abs=1e-12)


class TestV3Wave1BIntervalsPathLowAndMetaFilter:
    def test_holding_period_low_returns_export_causality_and_segment_isolation(self) -> None:
        assert "compute_holding_period_low_returns" in cal_mod.__all__

        # Exact manual check on deterministic OHLC path (h=3)
        close = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0])
        low = np.array([99.0, 98.0, 97.0, 99.5, 95.0, 102.0, 101.0, 103.0])
        res = compute_holding_period_low_returns(close, low, horizon=3)
        # t=0: min(98, 97, 99.5) / 100 - 1 = -0.03
        # t=1: min(97, 99.5, 95) / 101 - 1 = 95/101 - 1
        # t=2: min(99.5, 95, 102) / 102 - 1 = 95/102 - 1
        # t=3: min(95, 102, 101) / 103 - 1 = 95/103 - 1
        # t=4: min(102, 101, 103) / 104 - 1 = 101/104 - 1
        assert res[0] == pytest.approx(97.0 / 100.0 - 1.0, abs=1e-12)
        assert res[1] == pytest.approx(95.0 / 101.0 - 1.0, abs=1e-12)
        assert res[2] == pytest.approx(95.0 / 102.0 - 1.0, abs=1e-12)
        assert res[3] == pytest.approx(95.0 / 103.0 - 1.0, abs=1e-12)
        assert res[4] == pytest.approx(101.0 / 104.0 - 1.0, abs=1e-12)
        assert np.all(np.isnan(res[5:]))

        # Segment boundary isolation: change at index 4 masks t=1,2,3 (paths spanning 3->4)
        segments = np.array(["s0", "s0", "s0", "s0", "s1", "s1", "s1", "s1"])
        res_seg = compute_holding_period_low_returns(close, low, horizon=3, segments=segments)
        assert res_seg[0] == pytest.approx(97.0 / 100.0 - 1.0, abs=1e-12)
        assert np.all(np.isnan(res_seg[1:4]))
        assert res_seg[4] == pytest.approx(101.0 / 104.0 - 1.0, abs=1e-12)
        assert np.all(np.isnan(res_seg[5:]))

        # 0-ULP future perturbation invariance beyond t + h and strict fit_idx gating
        t0, h = 2, 3
        close_mut = close.copy()
        low_mut = low.copy()
        close_mut[t0 + h + 1 :] *= 9.0
        low_mut[t0 + h + 1 :] *= 0.1
        res_mut = compute_holding_period_low_returns(close_mut, low_mut, horizon=h)
        assert np.array_equal(res[: t0 + 1], res_mut[: t0 + 1], equal_nan=True)

        res_fit = compute_holding_period_low_returns(close, low, horizon=h, fit_idx=t0 + h)
        assert np.array_equal(res[: t0 + 1], res_fit[: t0 + 1], equal_nan=True)
        assert np.all(np.isnan(res_fit[t0 + 1 :]))

        # Delayed intermediate bar in avail_ns masks any origin whose path covers that bar
        avail = np.array([10, 20, 999, 40, 50, 60, 70, 80], dtype=np.int64)
        res_av = compute_holding_period_low_returns(close, low, horizon=h, avail_ns=avail, fit_idx=7)
        assert np.all(np.isnan(res_av[:3]))
        assert res_av[3] == pytest.approx(95.0 / 103.0 - 1.0, abs=1e-12)
        assert res_av[4] == pytest.approx(101.0 / 104.0 - 1.0, abs=1e-12)

    def test_v3_04_and_v3_08_conditional_median_coherence_and_path_low_coverage(self) -> None:
        from violet_nas_preview_gen.wave.nq_arms import (
            NqIntervalModel,
            compute_nq_vol_scale,
            fit_nq_wave_components,
        )

        rng = np.random.default_rng(SEED + 304)
        n_total = 1350
        horizon = 5
        fit_end = 800

        # Synthetic OHLC with strong positive secular drift (+0.18%/bar so unconditional q50_norm > 0)
        # plus predictable latent signal so directional model has real discrimination.
        vol_daily = np.where((np.arange(n_total) % 180) < 120, 0.010, 0.018)
        sig = rng.normal(0.0, 1.0, size=n_total)
        # Forward daily return has secular bull drift + modest signal loading
        r1 = 0.0018 + 0.0025 * np.roll(sig, 1) + rng.normal(0.0, vol_daily)
        r1[0] = 0.0
        close = 10_000.0 * np.exp(np.cumsum(r1))
        up_wick = np.abs(rng.normal(0.0, vol_daily * 0.55)) + 0.0008
        dn_wick = np.abs(rng.normal(0.0, vol_daily * 0.65)) + 0.0008
        high = close * np.exp(up_wick)
        low = close * np.exp(-dn_wick)
        segments = np.zeros(n_total, dtype=np.int64)

        y_ret = np.full(n_total, np.nan, dtype=float)
        y_ret[:-horizon] = close[horizon:] / close[:-horizon] - 1.0

        cols = (
            "ret_1",
            "ret_5",
            "ret_20",
            "vol_ratio_5_20",
            "downside_vol_20",
            "p_stress",
            "degree_alignment",
            "gk_vol_20",
            "atr_frac",
        )
        x_mat = np.column_stack(
            [
                sig,
                sig * 0.6 + rng.normal(0.0, 0.4, n_total),
                rng.normal(0.0, 1.0, n_total),
                np.clip(1.0 + rng.normal(0.0, 0.2, n_total), 0.6, 1.8),
                vol_daily,
                np.where(vol_daily > 0.014, 0.75, 0.15),
                rng.normal(0.0, 0.5, n_total),
                vol_daily,
                vol_daily * 1.1,
            ]
        )
        atr_frac = x_mat[:, 8]
        gk_vol = x_mat[:, 7]
        vol_ratio = x_mat[:, 3]
        eligible = np.arange(n_total) >= 20

        clf, cal, _, iv_model = fit_nq_wave_components(
            arm="nq_pure_wave",
            horizon=horizon,
            columns=cols,
            x_arm=x_mat[:fit_end],
            atr_frac=atr_frac[:fit_end],
            gk_vol_20=gk_vol[:fit_end],
            vol_ratio_5_20=vol_ratio[:fit_end],
            vxn_daily_vol_l1=None,
            y=y_ret[:fit_end],
            eligible=eligible[:fit_end],
            training_roll=np.arange(20, 560),
            calibration=np.arange(575, fit_end - horizon),
            fit_intervals=True,
            seed=SEED,
            market_close=close[:fit_end],
            market_high=high[:fit_end],
            market_low=low[:fit_end],
            market_segments=segments[:fit_end],
        )
        assert isinstance(iv_model, NqIntervalModel)
        # Unconditional median is strictly positive due to bull drift
        assert iv_model.q50_norm > 0.0
        assert iv_model.q20_low_norm is not None
        assert iv_model.cal_scores_path_low is not None and len(iv_model.cal_scores_path_low) >= 20

        # 1. Direction coherence across random p_up in [0.25, 0.75] + exact 0.50 and bearish 0.429
        p_rand = rng.uniform(0.25, 0.75, size=200)
        p_test = np.concatenate([[0.429, 0.50], p_rand])
        scale_fixed = np.full_like(p_test, 0.025)
        q10_r, q50_r, q90_r = iv_model.predict_interval_returns(scale_fixed, p_up=p_test)

        assert float(q50_r[0]) < 0.0  # bearish p_up=0.429 MUST give negative q50_ret!
        assert float(q50_r[1]) == 0.0  # neutral p_up=0.50 MUST give exact 0.0!
        assert np.all(q50_r[p_test < 0.5] < 0.0)
        assert np.all(q50_r[p_test > 0.5] > 0.0)
        assert np.all(q10_r <= q50_r)
        assert np.all(q50_r <= q90_r)

        # Monotonicity holds even with strongly negative conformal pad
        q10_neg, q50_neg, q90_neg = iv_model.predict_interval_returns(scale_fixed, p_up=p_test, pad_norm=-5.0)
        assert np.all(q10_neg <= q50_neg)
        assert np.all(q50_neg <= q90_neg)

        # Legacy fallback when p_up is None uses unconditional q50_norm
        _, q50_uncond, _ = iv_model.predict_interval_returns(0.025, p_up=None)
        assert float(q50_uncond) == pytest.approx(iv_model.q50_norm * 0.025, abs=1e-12)

        # 2. Out-of-sample ~80% terminal coverage AND ~80% holding-period path-low coverage
        oos_idx = np.arange(fit_end + horizon, n_total - horizon)
        scale_full = compute_nq_vol_scale(atr_frac, gk_vol, vol_ratio, None, horizon, use_implied_vol=False)
        scale_oos = scale_full[oos_idx]
        p_raw_oos = clf.predict_proba(x_mat[oos_idx])[:, 1]
        p_cal_oos = cal.predict_proba(p_raw_oos)

        q10_oos, q50_oos, q90_oos = iv_model.predict_interval_returns(scale_oos, p_up=p_cal_oos)
        y_oos = y_ret[oos_idx]
        term_cov = float(np.mean((y_oos >= q10_oos) & (y_oos <= q90_oos)))
        assert 0.72 <= term_cov <= 0.88, f"Expected ~80% terminal coverage, got {term_cov:.3f}"

        y_low_all = compute_holding_period_low_returns(close, low, horizon, segments=segments)
        y_low_oos = y_low_all[oos_idx]
        raw_path_low_oos = iv_model.predict_path_low_return(scale_oos, q10_terminal_return=None, alpha=0.20)
        path_low_oos = iv_model.predict_path_low_return(scale_oos, q10_terminal_return=q10_oos, alpha=0.20)

        # 100% strict inequality: intraday worst path-low bound < terminal q10 bound (zero clamping) and >= -0.95
        assert np.all(path_low_oos < q10_oos)
        assert np.all(path_low_oos >= -0.95)

        raw_low_cov = float(np.mean(y_low_oos >= raw_path_low_oos))
        low_cov = float(np.mean(y_low_oos >= path_low_oos))
        assert 0.72 <= raw_low_cov <= 0.88, f"Expected ~80% raw path-low coverage, got {raw_low_cov:.3f}"
        assert 0.74 <= low_cov <= 0.92, f"Expected >=74% monotonic path-low coverage, got {low_cov:.3f}"

    def test_v3_05_meta_filter_zero_collapse_on_coin_flip_noise(self) -> None:
        from violet_nas_preview_gen.wave.nq_arms import NqMetaFilterModel, fit_nq_wave_components

        rng = np.random.default_rng(SEED + 305)
        n_total = 620
        horizon = 1

        # Pure 50/50 independent coin-flip noise labels where Stage-2 meta calibrator collapses (slope == 0)
        y_noise = np.where(rng.random(n_total) < 0.5, 0.01, -0.01)
        cols = (
            "ret_1",
            "ret_5",
            "vol_ratio_5_20",
            "downside_vol_20",
            "p_stress",
            "degree_alignment",
            "gk_vol_20",
            "atr_frac",
        )
        x_mat = rng.normal(0.0, 1.0, size=(n_total, len(cols)))
        x_mat[:, 2] = np.clip(1.0 + 0.2 * x_mat[:, 2], 0.5, 1.8)
        x_mat[:, 3] = 0.012
        x_mat[:, 4] = np.clip(0.2 + 0.1 * x_mat[:, 4], 0.0, 1.0)
        x_mat[:, 6] = 0.012
        x_mat[:, 7] = 0.012
        eligible = np.arange(n_total) >= 20

        clf, _, _, _ = fit_nq_wave_components(
            arm="nq_pure_wave",
            horizon=horizon,
            columns=cols,
            x_arm=x_mat,
            atr_frac=x_mat[:, 7],
            gk_vol_20=x_mat[:, 6],
            vol_ratio_5_20=x_mat[:, 2],
            vxn_daily_vol_l1=None,
            y=y_noise,
            eligible=eligible,
            training_roll=np.arange(20, 420),
            calibration=np.arange(430, n_total - horizon),
            fit_intervals=False,
            seed=SEED,
        )
        mm = clf.meta_model
        assert isinstance(mm, NqMetaFilterModel)
        assert mm.q70_conf > mm.q50_conf

        probs_q = np.array([0.462, 0.500, 0.515, 0.538, 0.590])
        z_std_q = np.zeros_like(probs_q)
        x_q = np.zeros((len(probs_q), len(cols)), dtype=float)
        mc, actions, tiers, rank_tiers = mm.predict_meta_with_tiers(probs_q, z_std_q, x_q)
        mc3, actions3, tiers3 = mm.predict_meta(probs_q, z_std_q, x_q)
        assert np.array_equal(mc, mc3)
        assert actions == actions3
        assert tiers == tiers3
        # Mild p_up=0.462 signal is NEVER falsely labeled top30
        assert rank_tiers[0] != "top30"
        assert rank_tiers[1] == "bottom50" and actions[1] == "abstain"
        assert rank_tiers[2] == "bottom50" and actions[2] == "abstain"

        # Explicitly construct a worst-case collapsed calibrator (slope == 0.0, q50 == q70 == 0.39803)
        collapsed_cal = MonotonicShrinkageCalibrator(inputs_are_logits=True)
        collapsed_cal.fit(np.zeros(40), np.tile([0.0, 1.0], 20), prior_prob=0.39803, effective_n=20.0)
        assert collapsed_cal.slope == 0.0
        mm_collapsed = NqMetaFilterModel(
            calibrator=collapsed_cal,
            q50_conf=0.39803,
            q70_conf=0.39803,
            barrier_hedge_threshold=0.35,
        )
        mc_c, act_c, _, rt_c = mm_collapsed.predict_meta_with_tiers(
            np.array([0.4615, 0.50, 0.55, 0.585]),
            np.zeros(4),
            np.zeros((4, 2)),
            barrier_probs=np.array([0.10, 0.45, 0.10, 0.10]),
        )
        assert mc_c[0] == pytest.approx(0.5385, abs=1e-12)
        assert rt_c[0] == "top50"  # edge=0.0385 >= 0.03, < 0.05 -> NEVER top30!
        assert act_c[1] == "hedge_downside_risk" and rt_c[1] == "bottom50"
        assert rt_c[2] == "top50"  # tie at mc == 0.55 does NOT earn top30 (strict >)
        assert rt_c[3] == "top30" and act_c[3] == "act_long"

    def test_one_sided_path_low_aci_delayed_feedback_and_90pct_convergence(self) -> None:
        rng = np.random.default_rng(SEED + 308)
        horizon = 5
        n = 500
        scale = 0.01

        # 1. Strict delayed-feedback causality + NAT/poisoned unmatured low invariance
        avail = np.arange(n, dtype=np.int64) * 10
        y_low_base = -np.abs(rng.standard_t(df=5, size=n)) * scale
        y_low_poison = y_low_base.copy()
        t_check = 20
        y_low_poison[t_check - horizon + 1 :] = -999.0

        aci_a = AdaptiveConformalInterval(alpha=0.20, gamma=0.03, mode="symmetric")
        aci_b = AdaptiveConformalInterval(alpha=0.20, gamma=0.03, mode="symmetric")
        for t in range(t_check + 1):
            ua = aci_a.update_matured_path_low(t, y_low_base, horizon, avail_ns=avail)
            ub = aci_b.update_matured_path_low(t, y_low_poison, horizon, avail_ns=avail)
            assert ua == ub
            assert aci_a.alpha_path_low == aci_b.alpha_path_low
            aci_a.record_path_low_prediction(t, -0.02)
            aci_b.record_path_low_prediction(t, -0.02)
        assert aci_a.pending_path_low_count == horizon
        assert aci_a.path_low_alpha_target == pytest.approx(0.10, abs=1e-12)

        # Drops permanently NaN matured span (e.g., contract-roll break) cleanly without stalling
        y_low_nan = y_low_base.copy()
        y_low_nan[0] = np.nan
        aci_nan = AdaptiveConformalInterval(alpha=0.20, gamma=0.03, mode="symmetric")
        aci_nan.record_path_low_prediction(0, -0.02)
        assert aci_nan.update_matured_path_low(horizon, y_low_nan, horizon, avail_ns=avail) == 0
        assert aci_nan.pending_path_low_count == 0

        # 2. Delayed intermediate bar blocks update until full path matures
        avail_delay = np.array([10, 20, 999, 40, 50, 60, 70, 80], dtype=np.int64)
        aci_d = AdaptiveConformalInterval(alpha=0.20, gamma=0.03, mode="symmetric")
        aci_d.record_path_low_prediction(0, -0.01)
        assert aci_d.update_matured_path_low(5, np.full(8, -0.02), horizon=3, avail_ns=avail_delay) == 0
        assert aci_d.pending_path_low_count == 1

        # 3. Online one-sided ACI converges near 90% survival under volatility shift
        cal_deficits = np.abs(rng.standard_t(df=5, size=400)) * 0.6
        shifted_deficits = np.abs(rng.standard_t(df=5, size=n)) * 1.15
        y_low_test = -shifted_deficits * scale
        aci_conv = AdaptiveConformalInterval(alpha=0.20, gamma=0.025, mode="symmetric", alpha_min=0.04, alpha_max=0.38)
        survived = np.zeros(n, dtype=bool)
        for t in range(n):
            aci_conv.update_matured_path_low(t, y_low_test, horizon)
            delta = max(0.08, conformal_quantile(cal_deficits, aci_conv.alpha_path_low))
            pred_low = -delta * scale
            survived[t] = y_low_test[t] >= pred_low
            aci_conv.record_path_low_prediction(t, pred_low)
        settled_surv = float(np.mean(survived[80:]))
        assert 0.85 <= settled_surv <= 0.95, f"Expected ~90% path-low survival, got {settled_surv:.3f}"
