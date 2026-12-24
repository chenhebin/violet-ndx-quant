"""Comprehensive unit tests for Wave 1B quantitative regime & math library."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.regime import (
    JUMP_MODEL_FEATURE_COLUMNS,
    LEFT_TAIL_FEATURE_COLUMNS,
    OnlineOrthogonalizer,
    StatisticalJumpModel,
    _forward_dp_costs,
    _viterbi_dp_general,
    _viterbi_dp_k3,
    build_jump_model_features,
    compute_gjr_ewma_vol,
    compute_rolling_left_tail_stats,
)


def _make_bull_bear_bull_market(
    n_bull1: int = 320,
    n_bear: int = 220,
    n_bull2: int = 320,
    seed: int = 2025,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate a synthetic bull -> bear -> bull daily market DataFrame."""
    rng = np.random.default_rng(seed)
    n_total = n_bull1 + n_bear + n_bull2
    true_regime = np.zeros(n_total, dtype=np.int64)
    true_regime[n_bull1 : n_bull1 + n_bear] = 2

    drifts = np.where(true_regime == 0, 0.0010, -0.0028)
    vols = np.where(true_regime == 0, 0.0085, 0.0280)
    log_rets = drifts + vols * rng.standard_normal(n_total)
    close = 1000.0 * np.exp(np.cumsum(log_rets))

    dates = pd.bdate_range("2018-01-02", periods=n_total)
    market_df = pd.DataFrame(
        {
            "date": dates,
            "index_close": close,
            "close": close,
            "segment": 0,
        },
        index=pd.RangeIndex(n_total),
    )
    return market_df, true_regime


def _make_context_df(market_df: pd.DataFrame, true_regime: np.ndarray, seed: int = 99) -> pd.DataFrame:
    """Create strictly lagged synthetic stress context aligned to market_df."""
    rng = np.random.default_rng(seed)
    n = len(market_df)
    vxn = np.where(true_regime == 2, 34.0, 16.0) + rng.normal(0.0, 1.5, size=n)
    hy_z = np.where(true_regime == 2, 2.2, -0.4) + rng.normal(0.0, 0.25, size=n)
    inv = np.where(true_regime == 2, 0.12, -0.06) + rng.normal(0.0, 0.02, size=n)
    ctx = pd.DataFrame(
        {
            "vxn_level_l1": pd.Series(vxn, index=market_df.index).shift(1),
            "hy_oas_z60_l1": pd.Series(hy_z, index=market_df.index).shift(1),
            "short_term_inversion_l1": pd.Series(inv, index=market_df.index).shift(1),
        },
        index=market_df.index,
    )
    return ctx


# ---------------------------------------------------------------------------
# 1. StatisticalJumpModel: Regime recovery, penalty anti-chattering, DP checks
# ---------------------------------------------------------------------------


def test_jump_model_bull_bear_bull_recovery_and_chattering_reduction() -> None:
    rng = np.random.default_rng(42)
    # 3-regime synthetic feature matrix: [return, vol_stress, drawdown]
    bull1 = np.column_stack(
        [
            rng.normal(0.03, 0.025, 220),
            rng.normal(0.008, 0.003, 220),
            rng.normal(0.01, 0.01, 220),
        ]
    )
    bear = np.column_stack(
        [
            rng.normal(-0.05, 0.035, 180),
            rng.normal(0.028, 0.006, 180),
            rng.normal(0.14, 0.03, 180),
        ]
    )
    bull2 = np.column_stack(
        [
            rng.normal(0.03, 0.025, 220),
            rng.normal(0.008, 0.003, 220),
            rng.normal(0.01, 0.01, 220),
        ]
    )
    x = np.vstack([bull1, bear, bull2])

    jm_no_pen = StatisticalJumpModel(n_states=3, jump_penalty=0.0, seed=73142).fit(x, return_col=0)
    jm_pen = StatisticalJumpModel(n_states=3, jump_penalty=15.0, seed=73142).fit(x, return_col=0)

    switches_no_pen = int(np.sum(np.diff(jm_no_pen.states_) != 0))
    switches_pen = int(np.sum(np.diff(jm_pen.states_) != 0))

    assert switches_no_pen > 20
    assert switches_pen < switches_no_pen * 0.25

    # Canonical ordering: state 0 highest return_col, state 2 lowest return_col
    assert jm_pen.centroids_[0, 0] >= jm_pen.centroids_[1, 0] >= jm_pen.centroids_[2, 0]

    proba = jm_pen.predict_online_proba(x)
    assert proba.shape == (len(x), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    assert np.all((proba > 0.0) & (proba <= 1.0))

    # Bear block [240:395] (after brief causal transition lag) has high p_bear
    assert float(np.mean(proba[240:395, 2])) > 0.75
    # Bull blocks have low p_bear
    assert float(np.mean(proba[20:215, 2])) < 0.20
    assert float(np.mean(proba[430:, 2])) < 0.20


def test_jump_model_k3_fast_path_matches_general_dp_bit_for_bit() -> None:
    rng = np.random.default_rng(7)
    dist = rng.uniform(0.0, 6.0, size=(250, 3))
    lam = 12.5

    st_k3, obj_k3, v_k3 = _viterbi_dp_k3(dist, lam)

    # Compare against explicit general K=3 Bellman DP reference
    t_len, k_states = dist.shape
    v = dist[0].copy()
    mi = int(np.argmin(v))
    m = float(v[mi])
    v -= m
    total = m
    bp = np.zeros((t_len, k_states), dtype=np.int64)
    state_ids = np.arange(k_states, dtype=np.int64)
    for t in range(1, t_len):
        stay = v <= lam
        bp[t] = np.where(stay, state_ids, mi)
        nv = dist[t] + np.where(stay, v, lam)
        mi = int(np.argmin(nv))
        m = float(nv[mi])
        v = nv - m
        total += m
    st_ref = np.empty(t_len, dtype=np.int64)
    cur = mi
    st_ref[-1] = cur
    for t in range(t_len - 1, 0, -1):
        cur = int(bp[t, cur])
        st_ref[t - 1] = cur

    np.testing.assert_array_equal(st_k3, st_ref)
    assert obj_k3 == pytest.approx(total, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(v_k3, v, rtol=0.0, atol=1e-14)

    # Forward DP continuation matches full forward pass bit-for-bit
    full_costs = _forward_dp_costs(dist, lam)
    split = 137
    cont_costs = _forward_dp_costs(dist[split:], lam, init_v=full_costs[split - 1])
    np.testing.assert_array_equal(full_costs[split:], cont_costs)


def test_jump_model_general_k_and_edge_cases() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((120, 4))
    # Inject NaNs, infs, a constant column, and an all-NaN column
    x[5, 0] = np.nan
    x[10, 1] = np.inf
    x[:, 2] = 3.14
    x[:, 3] = np.nan

    for k in (1, 2, 4):
        jm = StatisticalJumpModel(n_states=k, jump_penalty=8.0).fit(x, return_col=0)
        p = jm.predict_online_proba(x)
        assert p.shape == (120, k)
        assert np.all(np.isfinite(p))
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)

    # Empty-state re-seeding: huge penalty forces collapse unless handled cleanly
    x_tiny = np.vstack([np.zeros((30, 2)), np.ones((30, 2)) * 5.0])
    jm_reseed = StatisticalJumpModel(n_states=3, jump_penalty=500.0).fit(x_tiny, return_col=0)
    p_reseed = jm_reseed.predict_online_proba(x_tiny)
    assert np.all(np.isfinite(p_reseed))
    np.testing.assert_allclose(p_reseed.sum(axis=1), 1.0, atol=1e-12)

    # Unseen finite value in a column that was all-NaN during training must not explode
    x_test = x[:10].copy()
    x_test[:, 3] = 99999.0
    p_before = StatisticalJumpModel(n_states=3, jump_penalty=8.0).fit(x, return_col=0).predict_online_proba(x[:10])
    p_after = StatisticalJumpModel(n_states=3, jump_penalty=8.0).fit(x, return_col=0).predict_online_proba(x_test)
    np.testing.assert_array_equal(p_before, p_after)


def test_build_jump_model_features_regime_recovery_and_chattering() -> None:
    market_df, true_regime = _make_bull_bear_bull_market(n_bull1=300, n_bear=220, n_bull2=300)
    ctx_df = _make_context_df(market_df, true_regime)

    feat_pen = build_jump_model_features(
        market_df,
        context_df=ctx_df,
        retrain_cadence=21,
        min_train=180,
        jump_penalty=15.0,
    )
    feat_zero = build_jump_model_features(
        market_df,
        context_df=ctx_df,
        retrain_cadence=21,
        min_train=180,
        jump_penalty=0.0,
    )

    assert list(feat_pen.columns) == list(JUMP_MODEL_FEATURE_COLUMNS)
    assert feat_pen.index.equals(market_df.index)

    valid = feat_pen["jm_p_bear"].notna().to_numpy()
    assert np.all(~valid[:179])
    assert np.all(valid[179:])

    prob_sum = (
        feat_pen.loc[valid, "jm_p_bull"]
        + feat_pen.loc[valid, "jm_p_fragile"]
        + feat_pen.loc[valid, "jm_p_bear"]
    )
    np.testing.assert_allclose(prob_sum.to_numpy(), 1.0, atol=1e-12)

    # Verify jm_bear_accel5 definition
    expected_accel = feat_pen["jm_p_bear"] - feat_pen["jm_p_bear"].shift(5)
    pd.testing.assert_series_equal(
        feat_pen["jm_bear_accel5"],
        expected_accel,
        check_names=False,
        check_exact=True,
    )

    # Verify jm_state_duration >= log1p(1) whenever valid
    assert float(feat_pen.loc[valid, "jm_state_duration"].min()) >= math.log1p(1.0) - 1e-12

    # Bear period clearly distinguished from bull periods
    bear_mean = float(feat_pen["jm_p_bear"].iloc[335:515].mean())
    bull1_mean = float(feat_pen["jm_p_bear"].iloc[185:295].mean())
    bull2_mean = float(feat_pen["jm_p_bear"].iloc[560:].mean())
    assert bear_mean > 0.65
    assert bear_mean > bull1_mean + 0.35
    assert bear_mean > bull2_mean + 0.35

    # jump_penalty=15 drastically reduces state chattering vs jump_penalty=0
    arg_pen = np.argmax(
        feat_pen.loc[valid, ["jm_p_bull", "jm_p_fragile", "jm_p_bear"]].to_numpy(),
        axis=1,
    )
    arg_zero = np.argmax(
        feat_zero.loc[valid, ["jm_p_bull", "jm_p_fragile", "jm_p_bear"]].to_numpy(),
        axis=1,
    )
    assert int(np.sum(np.diff(arg_pen) != 0)) < int(np.sum(np.diff(arg_zero) != 0)) * 0.4


# ---------------------------------------------------------------------------
# 2. Strict bit-for-bit future-mutation & truncation causality invariants
# ---------------------------------------------------------------------------


def test_predict_online_proba_bit_for_bit_future_invariance() -> None:
    rng = np.random.default_rng(101)
    x_train = rng.standard_normal((250, 5))
    jm = StatisticalJumpModel(n_states=3, jump_penalty=15.0).fit(x_train, return_col=0)

    x_eval = rng.standard_normal((300, 5))
    p_full = jm.predict_online_proba(x_eval)

    for cut in (0, 1, 7, 42, 150, 298):
        x_mut = x_eval.copy()
        x_mut[cut + 1 :] = -999.0 + rng.standard_normal((len(x_eval) - cut - 1, 5)) * 50.0
        p_mut = jm.predict_online_proba(x_mut)
        p_trunc = jm.predict_online_proba(x_eval[: cut + 1])

        np.testing.assert_array_equal(p_full[: cut + 1], p_mut[: cut + 1])
        np.testing.assert_array_equal(p_full[: cut + 1], p_trunc)


def test_build_jump_model_features_bit_for_bit_causality_and_segments() -> None:
    market_df, true_regime = _make_bull_bear_bull_market(n_bull1=220, n_bear=140, n_bull2=180, seed=55)
    # Split into two segments to verify segment-boundary isolation too
    market_df = market_df.copy()
    market_df.loc[310:, "segment"] = 1
    ctx_df = _make_context_df(market_df, true_regime, seed=77)

    full = build_jump_model_features(
        market_df,
        context_df=ctx_df,
        retrain_cadence=21,
        min_train=120,
        jump_penalty=15.0,
    )

    # Check truncation and wild future mutation at exact refit boundary, mid-cadence, and segment 1
    for cut in (119, 130, 140, 250, 309, 445):
        m_mut = market_df.copy()
        c_mut = ctx_df.copy()
        m_mut.loc[cut + 1 :, "index_close"] = m_mut.loc[cut + 1 :, "index_close"] * 3.7 + 500.0
        c_mut.loc[cut + 1 :, "vxn_level_l1"] = 99.0

        res_mut = build_jump_model_features(
            m_mut,
            context_df=c_mut,
            retrain_cadence=21,
            min_train=120,
            jump_penalty=15.0,
        )
        res_trunc = build_jump_model_features(
            market_df.iloc[: cut + 1].copy(),
            context_df=ctx_df.iloc[: cut + 1].copy(),
            retrain_cadence=21,
            min_train=120,
            jump_penalty=15.0,
        )

        pd.testing.assert_frame_equal(
            full.iloc[: cut + 1],
            res_mut.iloc[: cut + 1],
            check_exact=True,
        )
        pd.testing.assert_frame_equal(
            full.iloc[: cut + 1],
            res_trunc,
            check_exact=True,
        )

    # Mutating segment 0 must not affect segment 1 at all
    m_seg0_mut = market_df.copy()
    m_seg0_mut.loc[:309, "index_close"] = m_seg0_mut.loc[:309, "index_close"] * 0.5
    res_seg0_mut = build_jump_model_features(
        m_seg0_mut,
        context_df=ctx_df,
        retrain_cadence=21,
        min_train=120,
        jump_penalty=15.0,
    )
    pd.testing.assert_frame_equal(
        full.iloc[310:],
        res_seg0_mut.iloc[310:],
        check_exact=True,
    )


def test_gjr_ewma_vol_asymmetry_nan_handling_and_bit_for_bit_causality() -> None:
    rng = np.random.default_rng(314)
    base = rng.normal(0.0, 0.01, size=80)

    # Strict asymmetry: negative shock produces strictly higher vol than identical positive shock
    for shock_idx in (0, 5, 19, 20, 55):
        r_pos = base.copy()
        r_neg = base.copy()
        r_pos[shock_idx] = 0.04
        r_neg[shock_idx] = -0.04
        v_pos = compute_gjr_ewma_vol(r_pos)
        v_neg = compute_gjr_ewma_vol(r_neg)
        assert v_neg[shock_idx] > v_pos[shock_idx]

    # Exact post-warmup recursion verification (t >= 20)
    alpha, gamma, beta, min_vol = 0.05, 0.09, 0.86, 0.002
    v_base = compute_gjr_ewma_vol(base, alpha=alpha, gamma=gamma, beta=beta, min_vol=min_vol)
    for t in range(20, len(base)):
        coeff = alpha + (gamma if base[t] < 0.0 else 0.0)
        expected_var = max(min_vol**2, beta * (v_base[t - 1] ** 2) + coeff * (base[t] ** 2))
        assert v_base[t] == pytest.approx(math.sqrt(expected_var), rel=1e-14, abs=1e-16)

    # NaN / inf gap handling: never propagates NaN forever and floors at min_vol
    r_gap = np.concatenate([[np.nan], base[:25], [np.nan, np.inf], base[25:], np.zeros(30)])
    v_gap = compute_gjr_ewma_vol(r_gap, min_vol=min_vol)
    assert np.isnan(v_gap[0])
    assert np.all(np.isfinite(v_gap[1:26]))
    assert np.isnan(v_gap[26]) and np.isnan(v_gap[27])
    assert np.all(np.isfinite(v_gap[28:]))
    assert float(np.nanmin(v_gap)) >= min_vol - 1e-15

    # Bit-for-bit future-mutation & truncation invariance across warmup, gap, and steady state
    for cut in (0, 1, 5, 19, 20, 26, 28, 60):
        r_mut = r_gap.copy()
        r_mut[cut + 1 :] = -0.50
        v_mut = compute_gjr_ewma_vol(r_mut, min_vol=min_vol)
        v_trunc = compute_gjr_ewma_vol(r_gap[: cut + 1], min_vol=min_vol)
        np.testing.assert_array_equal(v_gap[: cut + 1], v_mut[: cut + 1])
        np.testing.assert_array_equal(v_gap[: cut + 1], v_trunc)


def test_rolling_left_tail_stats_properties_and_bit_for_bit_causality() -> None:
    rng = np.random.default_rng(2026)
    sym = rng.normal(0.0, 0.01, size=200)
    # Build strongly left-skewed fat-tailed series (mild gains + occasional sharp crashes)
    crash = rng.normal(0.004, 0.005, size=200)
    crash[::10] = -0.08

    df_sym = compute_rolling_left_tail_stats(sym, window=60)
    df_crash = compute_rolling_left_tail_stats(crash, window=60)

    assert list(df_sym.columns) == list(LEFT_TAIL_FEATURE_COLUMNS)
    assert df_sym.iloc[:59].isna().all().all()
    assert df_sym.iloc[59:].notna().all().all()

    # Bounds
    assert float(df_crash["tail_kurt_60"].dropna().min()) >= -2.0
    assert float(df_crash["tail_kurt_60"].dropna().max()) <= 12.0
    assert float(df_crash["downside_var_share_60"].dropna().min()) >= 0.0
    assert float(df_crash["downside_var_share_60"].dropna().max()) <= 1.0
    assert float(df_crash["cf_left10_mult"].dropna().min()) >= -4.0
    assert float(df_crash["cf_left10_mult"].dropna().max()) <= -0.5

    # Left-skewed crash distribution has negative skew, high downside share, and deeper left CF mult
    assert float(df_crash["tail_skew_60"].iloc[-1]) < -1.5
    assert float(df_crash["downside_var_share_60"].iloc[-1]) > 0.75
    assert float(df_crash["cf_left10_mult"].iloc[-1]) < float(df_sym["cf_left10_mult"].iloc[-1])

    # Constant / zero series handled safely without infs
    df_zero = compute_rolling_left_tail_stats(np.zeros(80), window=60)
    assert not np.any(np.isinf(df_zero.to_numpy(dtype=np.float64)))

    # Bit-for-bit future-mutation & truncation invariance
    for cut in (0, 58, 59, 100, 180):
        mut = crash.copy()
        mut[cut + 1 :] = 0.99
        df_mut = compute_rolling_left_tail_stats(mut, window=60)
        df_trunc = compute_rolling_left_tail_stats(crash[: cut + 1], window=60)
        pd.testing.assert_frame_equal(df_crash.iloc[: cut + 1], df_mut.iloc[: cut + 1], check_exact=True)
        pd.testing.assert_frame_equal(df_crash.iloc[: cut + 1], df_trunc, check_exact=True)


# ---------------------------------------------------------------------------
# 3. OnlineOrthogonalizer: Decorrelation, NaN/degenerate safety, causality
# ---------------------------------------------------------------------------


def test_online_orthogonalizer_removes_correlation_and_handles_degenerate_inputs() -> None:
    rng = np.random.default_rng(73142)
    n_train = 1200
    x_base = rng.standard_normal((n_train, 4))
    proj = np.array(
        [
            [0.8, -0.5, 0.2],
            [-0.4, 0.9, 0.1],
            [0.3, 0.2, -0.7],
            [0.5, -0.3, 0.6],
        ]
    )
    noise = rng.standard_normal((n_train, 3)) * 0.5
    x_extra_clean = x_base @ proj + noise

    # Append degenerate columns: exact collinear (under ridge_lam=0), constant, all-NaN
    x_extra = np.column_stack(
        [
            x_extra_clean,
            np.full(n_train, 7.0),
            np.full(n_train, np.nan),
        ]
    )
    # Inject NaNs and infs into valid columns
    x_base_noisy = x_base.copy()
    x_base_noisy[10:20, 0] = np.nan
    x_base_noisy[25, 2] = np.inf
    x_extra[5:12, 1] = np.nan
    x_extra[30, 0] = -np.inf

    orth = OnlineOrthogonalizer().fit(x_base_noisy, x_extra, ridge_lam=25.0)
    z_perp = orth.transform(x_base_noisy, x_extra)

    assert z_perp.shape == (n_train, 5)
    assert np.all(np.isfinite(z_perp))
    assert float(np.min(z_perp)) >= -4.0
    assert float(np.max(z_perp)) <= 4.0

    # Constant and all-NaN extra columns are cleanly zeroed
    np.testing.assert_array_equal(z_perp[:, 3], 0.0)
    np.testing.assert_array_equal(z_perp[:, 4], 0.0)

    # Exact collinear column with ridge_lam=0 has residual std < 1e-6 -> zeroed
    collinear = (x_base @ np.array([[1.5], [-0.8], [0.2], [0.4]]))
    orth_zero = OnlineOrthogonalizer().fit(x_base, collinear, ridge_lam=0.0)
    z_collinear = orth_zero.transform(x_base, collinear)
    np.testing.assert_array_equal(z_collinear, 0.0)

    # Training linear correlation between x_base and orthogonalized non-degenerate residuals < 0.05
    orth_clean = OnlineOrthogonalizer().fit(x_base, x_extra_clean, ridge_lam=25.0)
    z_clean = orth_clean.transform(x_base, x_extra_clean)
    for i in range(x_base.shape[1]):
        for j in range(x_extra_clean.shape[1]):
            corr = float(np.corrcoef(x_base[:, i], z_clean[:, j])[0, 1])
            assert abs(corr) < 0.05, f"Residual col {j} still correlated ({corr:.4f}) with base col {i}"

    # Sample-weight rescaling invariance
    w = rng.uniform(0.2, 3.0, size=n_train)
    z_w1 = OnlineOrthogonalizer().fit_transform(x_base, x_extra_clean, sample_weight=w, ridge_lam=25.0)
    z_w2 = OnlineOrthogonalizer().fit_transform(
        x_base, x_extra_clean, sample_weight=w / np.sum(w), ridge_lam=25.0
    )
    np.testing.assert_allclose(z_w1, z_w2, rtol=1e-12, atol=1e-12)

    # Bit-for-bit future-mutation & truncation invariance (including cut=7 for BLAS safety)
    x_base_te = rng.standard_normal((200, 4))
    x_extra_te = x_base_te @ proj + rng.standard_normal((200, 3)) * 0.5
    z_te_full = orth_clean.transform(x_base_te, x_extra_te)
    for cut in (0, 6, 7, 31, 128, 198):
        xb_mut = x_base_te.copy()
        xe_mut = x_extra_te.copy()
        xb_mut[cut + 1 :] = 1e5
        xe_mut[cut + 1 :] = -1e5
        z_te_mut = orth_clean.transform(xb_mut, xe_mut)
        z_te_trunc = orth_clean.transform(x_base_te[: cut + 1], x_extra_te[: cut + 1])
        np.testing.assert_array_equal(z_te_full[: cut + 1], z_te_mut[: cut + 1])
        np.testing.assert_array_equal(z_te_full[: cut + 1], z_te_trunc)


# ---------------------------------------------------------------------------
# 4. Performance benchmark
# ---------------------------------------------------------------------------


def test_build_jump_model_features_performance_3000_rows() -> None:
    rng = np.random.default_rng(73142)
    n = 3000
    regimes = np.zeros(n, dtype=np.int64)
    for start in range(400, n, 900):
        regimes[start : min(n, start + 220)] = 2
        regimes[min(n, start + 220) : min(n, start + 380)] = 1
    drifts = np.where(regimes == 0, 0.0008, np.where(regimes == 1, 0.0, -0.0022))
    vols = np.where(regimes == 0, 0.009, np.where(regimes == 1, 0.015, 0.028))
    close = 1000.0 * np.exp(np.cumsum(drifts + vols * rng.standard_normal(n)))
    market_df = pd.DataFrame({"index_close": close, "segment": 0})

    t0 = time.perf_counter()
    out = build_jump_model_features(
        market_df,
        retrain_cadence=21,
        min_train=252,
        jump_penalty=15.0,
    )
    elapsed = time.perf_counter() - t0

    assert len(out) == n
    assert out["jm_p_bear"].iloc[251:].notna().all()
    assert elapsed < 2.0, f"build_jump_model_features took {elapsed:.3f}s on 3,000 rows (limit 2.0s)"


def test_review_l1_non_contiguous_segments_isolated() -> None:
    """Regression test for L1: repeated segment IDs (0 -> 1 -> 0) and NaN gaps do not merge across breaks."""
    rng = np.random.default_rng(771)
    n = 360
    close = 10000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    seg = np.array([0] * 140 + [1] * 80 + [0] * 140, dtype=object)
    df = pd.DataFrame({"index_close": close, "segment": seg})

    out = build_jump_model_features(df, min_train=90, retrain_cadence=21)
    # The second segment-0 block starts at index 220; since min_train=90, indices 220..308 must be NaN (never merged with 0..139!).
    assert out["jm_p_bear"].iloc[220:309].isna().all()
    assert out["jm_p_bear"].iloc[309:].notna().all()
