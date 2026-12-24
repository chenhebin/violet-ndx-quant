"""Comprehensive unit tests for violet_nas_preview_gen.barrier_risk (Wave 2B M2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from violet_nas_preview_gen.barrier_risk import (
    AsymmetricBarrierRiskModel,
    BARRIER_CORE_FEATURES,
    BARRIER_EXTRA_FEATURES,
    BARRIER_OPTIONAL_FEATURES,
    build_barrier_risk_features,
    compute_support_breach_labels,
    fit_asymmetric_barrier_model,
)
from violet_nas_preview_gen.calibration import parse_avail_ns


def _make_synthetic_market(
    n: int = 900,
    *,
    seed: int = 42,
    regime_shocks: bool = False,
    split_segment_at: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate deterministic synthetic OHLC market + optional context/macro/JM/intraday frames."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n)
    date_str = dates.strftime("%Y-%m-%d")
    avail_str = dates.strftime("%Y-%m-%dT21:00:00Z")

    close = np.empty(n, dtype=np.float64)
    high = np.empty(n, dtype=np.float64)
    low = np.empty(n, dtype=np.float64)
    bear_flag = np.zeros(n, dtype=np.float64)

    price = 10_000.0
    for t in range(n):
        if regime_shocks:
            # Alternating 90-day calm bull and 45-day bear shock episodes
            cycle = t % 135
            in_bear = 90 <= cycle < 135
            bear_flag[t] = 1.0 if in_bear else 0.0
            drift = -0.0045 if in_bear else 0.0012
            vol = 0.022 if in_bear else 0.007
        else:
            drift = 0.0004
            vol = 0.012

        ret = float(rng.normal(drift, vol))
        if split_segment_at is not None and t == split_segment_at:
            # Large roll jump at segment boundary
            price *= 1.35
        else:
            price = max(100.0, price * (1.0 + ret))

        spread = abs(float(rng.normal(0.0, vol * 0.7))) + 0.002
        down_wick = abs(float(rng.normal(0.0, vol * (1.4 if bear_flag[t] > 0.5 else 0.5)))) + 0.001
        close[t] = price
        high[t] = price * (1.0 + spread)
        low[t] = max(10.0, price * (1.0 - down_wick))

    segments = np.zeros(n, dtype=np.int64)
    if split_segment_at is not None:
        segments[split_segment_at:] = 1

    market_df = pd.DataFrame(
        {
            "date": date_str,
            "available_at": avail_str,
            "segment": segments,
            "open": close * (1.0 + rng.normal(0.0, 0.002, size=n)),
            "high": high,
            "low": low,
            "close": close,
            "index_high": high,
            "index_low": low,
            "index_close": close,
        }
    )

    context_df = pd.DataFrame(
        {
            "short_term_inversion_l1": 0.08 * bear_flag + rng.normal(0.0, 0.02, size=n),
            "vrp_vxn_var_l1": -0.02 * bear_flag + rng.normal(0.01, 0.01, size=n),
            "hy_oas_chg20_l1": 0.60 * bear_flag + rng.normal(0.0, 0.15, size=n),
        },
        index=market_df.index,
    )
    macro_df = pd.DataFrame(
        {
            "net_liq_chg20_l1": -0.04 * bear_flag + rng.normal(0.005, 0.01, size=n),
            "breadth_eq_cap_ret20_l1": -0.03 * bear_flag + rng.normal(0.0, 0.01, size=n),
        },
        index=market_df.index,
    )
    jm_df = pd.DataFrame(
        {
            "jm_p_bear": np.clip(0.10 + 0.75 * bear_flag + rng.normal(0.0, 0.05, size=n), 0.0, 1.0),
            "jm_bear_accel5": np.concatenate([[np.nan] * 5, np.diff(bear_flag, n=1)[4:] * 0.5])
            + rng.normal(0.0, 0.05, size=n),
        },
        index=market_df.index,
    )
    intraday_df = pd.DataFrame(
        {
            "overnight_var_share_20": np.clip(0.35 + 0.20 * bear_flag + rng.normal(0.0, 0.05, size=n), 0.0, 1.0),
            "gap_fade_5": -0.35 * bear_flag + rng.normal(0.0, 0.10, size=n),
        },
        index=market_df.index,
    )
    return market_df, context_df, macro_df, jm_df, intraday_df


def test_build_barrier_risk_features_schema_and_future_mutation_invariance() -> None:
    market, ctx, macro, jm, intra = _make_synthetic_market(n=400, seed=101)
    f_orig = build_barrier_risk_features(
        market,
        context_df=ctx,
        macro_breadth_df=macro,
        jm_df=jm,
        intraday_df=intra,
    )
    assert tuple(f_orig.columns) == BARRIER_EXTRA_FEATURES
    assert len(f_orig) == len(market)
    assert not np.isinf(f_orig.to_numpy(dtype=np.float64)).any()

    t_cut = 250

    # 1. Future mutation test: radically alter all rows > t_cut
    m_mut = market.copy()
    m_mut.loc[t_cut + 1 :, ["index_close", "index_high", "index_low", "close", "high", "low"]] *= 7.5
    ctx_mut = ctx.copy()
    ctx_mut.iloc[t_cut + 1 :] = -999.0
    macro_mut = macro.copy()
    macro_mut.iloc[t_cut + 1 :] = 888.0
    jm_mut = jm.copy()
    jm_mut.iloc[t_cut + 1 :] = 1.0
    intra_mut = intra.copy()
    intra_mut.iloc[t_cut + 1 :] = -5.0

    f_mut = build_barrier_risk_features(
        m_mut,
        context_df=ctx_mut,
        macro_breadth_df=macro_mut,
        jm_df=jm_mut,
        intraday_df=intra_mut,
    )

    # 2. Truncation test: pass only prefix [:t_cut + 1]
    f_trunc = build_barrier_risk_features(
        market.iloc[: t_cut + 1].copy(),
        context_df=ctx.iloc[: t_cut + 1].copy(),
        macro_breadth_df=macro.iloc[: t_cut + 1].copy(),
        jm_df=jm.iloc[: t_cut + 1].copy(),
        intraday_df=intra.iloc[: t_cut + 1].copy(),
    )

    for col in BARRIER_EXTRA_FEATURES:
        a = f_orig[col].to_numpy(dtype=np.float64)[: t_cut + 1]
        b = f_mut[col].to_numpy(dtype=np.float64)[: t_cut + 1]
        c = f_trunc[col].to_numpy(dtype=np.float64)
        assert np.array_equal(a, b, equal_nan=True), f"Future mutation drifted column {col}"
        assert np.array_equal(a, c, equal_nan=True), f"Truncation drifted column {col}"


def test_segment_boundary_isolation_features_and_support_labels() -> None:
    split_at = 180
    market, _, _, _, _ = _make_synthetic_market(n=360, seed=202, split_segment_at=split_at)

    f_full = build_barrier_risk_features(market)
    seg1_only = market.iloc[split_at:].reset_index(drop=True)
    f_seg1_standalone = build_barrier_risk_features(seg1_only)

    # Segment 1 features computed inside full frame must match standalone Segment 1 bit-for-bit.
    for col in BARRIER_CORE_FEATURES:
        got = f_full[col].to_numpy(dtype=np.float64)[split_at:]
        exp = f_seg1_standalone[col].to_numpy(dtype=np.float64)
        assert np.array_equal(got, exp, equal_nan=True), f"Cross-segment leak in {col}"

    # Verify early bars of Segment 1 reset rolling warmups cleanly
    assert np.isnan(f_full["dist_low5_gjr"].iloc[split_at])
    assert np.isnan(f_full["dist_low20_gjr"].iloc[split_at + 10])
    assert np.isnan(f_full["ret_5_gjr"].iloc[split_at + 4])
    assert np.isfinite(f_full["ret_5_gjr"].iloc[split_at + 5])

    # Support breach labels must strictly be NaN across the segment boundary
    h = 5
    lbl = compute_support_breach_labels(
        market["index_close"].to_numpy(),
        market["index_low"].to_numpy(),
        horizon=h,
        segments=market["segment"].to_numpy(),
    )
    sb = lbl["support_breach"]
    assert np.all(np.isnan(sb[split_at - h : split_at]))
    # Origins strictly before boundary (after med_vol min_periods=60) are finite
    assert np.all(np.isfinite(sb[65 : split_at - h]))


@pytest.mark.parametrize("target_mode", ["triple_barrier", "support_breach"])
@pytest.mark.parametrize("use_ortho", [False, True])
def test_fit_asymmetric_barrier_model_future_mutation_invariance(
    target_mode: str,
    use_ortho: bool,
) -> None:
    market, ctx, macro, jm, intra = _make_synthetic_market(n=520, seed=303, regime_shocks=True)
    f_orig = build_barrier_risk_features(
        market, context_df=ctx, macro_breadth_df=macro, jm_df=jm, intraday_df=intra
    )
    avail_ns = parse_avail_ns(market["available_at"])
    eligible = np.arange(len(market)) >= 70
    scale_full = np.full(len(market), 0.012 * np.sqrt(5.0), dtype=np.float64)

    fit_idx = 420
    m1 = fit_asymmetric_barrier_model(
        horizon=5,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=f_orig.to_numpy(dtype=np.float64),
        market_close=market["index_close"].to_numpy(dtype=np.float64),
        market_high=market["index_high"].to_numpy(dtype=np.float64),
        market_low=market["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        scale_full=scale_full if target_mode == "triple_barrier" else None,
        market_segments=market["segment"].to_numpy(),
        avail_prefix=avail_ns,
        fit_idx=fit_idx,
        target_mode=target_mode,
        use_orthogonalizer=use_ortho,
    )
    assert isinstance(m1, AsymmetricBarrierRiskModel)

    # Mutate all future prices, features, and availability strictly after fit_idx
    m_mut = market.copy()
    m_mut.loc[fit_idx + 1 :, ["index_close", "index_high", "index_low"]] *= 0.25
    f_mut = build_barrier_risk_features(
        m_mut, context_df=ctx, macro_breadth_df=macro, jm_df=jm, intraday_df=intra
    )
    scale_mut = scale_full.copy()
    scale_mut[fit_idx + 1 :] = 0.99

    m2 = fit_asymmetric_barrier_model(
        horizon=5,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=f_mut.to_numpy(dtype=np.float64),
        market_close=m_mut["index_close"].to_numpy(dtype=np.float64),
        market_high=m_mut["index_high"].to_numpy(dtype=np.float64),
        market_low=m_mut["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        scale_full=scale_mut if target_mode == "triple_barrier" else None,
        market_segments=m_mut["segment"].to_numpy(),
        avail_prefix=avail_ns,
        fit_idx=fit_idx,
        target_mode=target_mode,
        use_orthogonalizer=use_ortho,
    )
    assert m2 is not None
    assert np.array_equal(m1.coef, m2.coef)
    assert m1.intercept == m2.intercept
    assert m1.prior_breach == m2.prior_breach
    assert m1.calibrator.slope == m2.calibrator.slope
    assert m1.calibrator.intercept == m2.calibrator.intercept

    x_query = f_orig.iloc[fit_idx : fit_idx + 15].to_numpy(dtype=np.float64)
    p1 = m1.predict_proba(x_query)
    p2 = m2.predict_proba(x_query)
    assert np.array_equal(p1, p2)

    # Single-row vs batch prediction must be bit-for-bit identical
    p_single = np.array([m1.predict_proba(x_query[i])[0] for i in range(len(x_query))], dtype=np.float64)
    assert np.array_equal(p1, p_single)


def test_probability_bounds_nan_degradation_and_interface_compatibility() -> None:
    market, _, _, _, _ = _make_synthetic_market(n=450, seed=404, regime_shocks=True)
    # Call with all optional DataFrames omitted -> optional columns gracefully NaN
    f_no_opt = build_barrier_risk_features(market)
    for col in BARRIER_OPTIONAL_FEATURES:
        assert f_no_opt[col].isna().all()

    # Inject scattered NaNs and infinities into core columns
    x_dirty = f_no_opt.to_numpy(dtype=np.float64).copy()
    x_dirty[100:130, 0] = np.nan
    x_dirty[140:150, 2] = np.inf
    x_dirty[150:160, 3] = -np.inf

    avail_ns = parse_avail_ns(market["available_at"])
    eligible = np.arange(len(market)) >= 70
    scale_full = np.full(len(market), 0.015 * np.sqrt(5.0), dtype=np.float64)

    model = fit_asymmetric_barrier_model(
        horizon=5,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=x_dirty,
        market_close=market["index_close"].to_numpy(dtype=np.float64),
        market_high=market["index_high"].to_numpy(dtype=np.float64),
        market_low=market["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        scale_full=scale_full,
        market_segments=market["segment"].to_numpy(),
        avail_prefix=avail_ns,
        fit_idx=400,
        target_mode="triple_barrier",
        use_orthogonalizer=True,
    )
    assert model is not None
    # Verify drop-in NqBarrierRiskModel interface attributes
    assert model.horizon == 5
    assert model.sl_mult == pytest.approx(1.10)
    assert model.pt_mult == pytest.approx(1.35)
    assert 0.0 < model.prior_breach < 1.0
    assert 0.18 <= model.elevated_threshold <= 0.48
    assert 0.08 <= model.moderate_threshold <= model.elevated_threshold - 0.03
    assert model.cal_elevated_precision is not None
    assert 0.0 < model.cal_elevated_precision < 1.0

    # Query with all-NaN rows, partial NaNs, and normal rows
    q_mat = np.vstack([
        np.full((3, len(BARRIER_EXTRA_FEATURES)), np.nan),
        x_dirty[400:420],
    ])
    probs = model.predict_proba(q_mat)
    assert probs.shape == (23,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs > 0.0) & (probs < 1.0))

    # Empty query array
    empty_p = model.predict_proba(np.empty((0, len(BARRIER_EXTRA_FEATURES)), dtype=np.float64))
    assert empty_p.shape == (0,)

    # Empty market DataFrame
    empty_feats = build_barrier_risk_features(market.iloc[:0])
    assert empty_feats.empty
    assert tuple(empty_feats.columns) == BARRIER_EXTRA_FEATURES


def test_single_class_degenerate_target_and_avail_purging() -> None:
    market, _, _, _, _ = _make_synthetic_market(n=350, seed=505)
    feats = build_barrier_risk_features(market)
    avail_ns = parse_avail_ns(market["available_at"])
    eligible = np.arange(len(market)) >= 70
    # Zero-event override target -> model degrades cleanly to constant prior_breach in (0, 1)
    y_zeros = np.zeros(len(market), dtype=np.float64)
    model = fit_asymmetric_barrier_model(
        horizon=5,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=feats.to_numpy(dtype=np.float64),
        market_close=market["index_close"].to_numpy(dtype=np.float64),
        market_high=market["index_high"].to_numpy(dtype=np.float64),
        market_low=market["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        avail_prefix=avail_ns,
        fit_idx=340,
        y_breach_override=y_zeros,
    )
    assert model is not None
    p = model.predict_proba(feats.iloc[340:345].to_numpy(dtype=np.float64))
    assert np.all(np.isfinite(p))
    assert np.all((p > 0.0) & (p < 1.0))
    assert np.allclose(p, p[0], atol=1e-9)

    # Late availability timestamp on recent bars must block immature rows from entering fit
    avail_late = avail_ns.copy()
    avail_late[335:] = avail_ns[340] + 10**12  # future availability relative to cutoff
    model_late = fit_asymmetric_barrier_model(
        horizon=5,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=feats.to_numpy(dtype=np.float64),
        market_close=market["index_close"].to_numpy(dtype=np.float64),
        market_high=market["index_high"].to_numpy(dtype=np.float64),
        market_low=market["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        avail_prefix=avail_late,
        fit_idx=330,
        y_breach_override=y_zeros,
    )
    assert model_late is not None


@pytest.mark.parametrize("horizon", [5, 21])
def test_strong_synthetic_separation_on_bear_shock_regimes(horizon: int) -> None:
    """Verify strong out-of-sample AUC and Brier gain on synthetic bear-shock regimes."""
    market, ctx, macro, jm, intra = _make_synthetic_market(n=1600, seed=707, regime_shocks=True)
    feats = build_barrier_risk_features(
        market, context_df=ctx, macro_breadth_df=macro, jm_df=jm, intraday_df=intra
    )
    x_mat = feats.to_numpy(dtype=np.float64)
    c = market["index_close"].to_numpy(dtype=np.float64)
    hi = market["index_high"].to_numpy(dtype=np.float64)
    lo = market["index_low"].to_numpy(dtype=np.float64)
    seg = market["segment"].to_numpy()
    avail_ns = parse_avail_ns(market["available_at"])
    eligible = np.arange(len(market)) >= 70

    fit_idx = 1100
    model = fit_asymmetric_barrier_model(
        horizon=horizon,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=x_mat[: fit_idx + 1],
        market_close=c[: fit_idx + 1],
        market_high=hi[: fit_idx + 1],
        market_low=lo[: fit_idx + 1],
        eligible=eligible[: fit_idx + 1],
        market_segments=seg[: fit_idx + 1],
        avail_prefix=avail_ns[: fit_idx + 1],
        fit_idx=fit_idx,
        target_mode="support_breach",
        use_orthogonalizer=False,
    )
    assert model is not None

    # Out-of-sample test strictly after fit_idx
    sb_all = compute_support_breach_labels(c, lo, horizon=horizon, segments=seg, avail_ns=avail_ns)["support_breach"]
    oos_idx = np.arange(fit_idx + horizon + 1, len(market) - horizon)
    y_oos = sb_all[oos_idx]
    ok = np.isfinite(y_oos)
    p_oos = model.predict_proba(x_mat[oos_idx[ok]])
    yv = y_oos[ok]

    auc = float(roc_auc_score(yv > 0.5, p_oos))
    brier = float(np.mean((p_oos - yv) ** 2))
    base_brier = float(np.mean((np.mean(yv) - yv) ** 2))

    assert auc >= 0.72, f"Expected strong synthetic separation for h={horizon}, got AUC={auc:.4f}"
    assert brier < base_brier - 0.02, f"Expected substantial Brier gain for h={horizon}: {brier:.4f} vs {base_brier:.4f}"

    # Bear-regime predicted probabilities must significantly exceed calm-regime probabilities
    bear_mask = (jm["jm_p_bear"].to_numpy()[oos_idx[ok]] >= 0.6)
    calm_mask = (jm["jm_p_bear"].to_numpy()[oos_idx[ok]] <= 0.3)
    assert float(np.mean(p_oos[bear_mask])) > float(np.mean(p_oos[calm_mask])) + 0.10


@pytest.mark.parametrize("model_type", ["l2_logistic", "ridge", "blend"])
def test_model_types_produce_valid_bounded_probabilities(model_type: str) -> None:
    market, ctx, macro, jm, intra = _make_synthetic_market(n=450, seed=808, regime_shocks=True)
    feats = build_barrier_risk_features(
        market, context_df=ctx, macro_breadth_df=macro, jm_df=jm, intraday_df=intra
    )
    avail_ns = parse_avail_ns(market["available_at"])
    eligible = np.arange(len(market)) >= 70

    model = fit_asymmetric_barrier_model(
        horizon=5,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=feats.to_numpy(dtype=np.float64),
        market_close=market["index_close"].to_numpy(dtype=np.float64),
        market_high=market["index_high"].to_numpy(dtype=np.float64),
        market_low=market["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        market_segments=market["segment"].to_numpy(),
        avail_prefix=avail_ns,
        fit_idx=400,
        target_mode="support_breach",
        model_type=model_type,
        use_orthogonalizer=True,
    )
    assert model is not None
    probs = model.predict_proba(feats.iloc[400:425].to_numpy(dtype=np.float64))
    assert probs.shape == (25,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs > 0.0) & (probs < 1.0))


def test_review_m4_l5_ortho_nan_masking_and_vol_stop_floor() -> None:
    """Regression test for M4 (NaN optional features map to exact 0.0) and L5 (positive vol_stop floor & override len)."""
    market, ctx, macro, jm, intra = _make_synthetic_market(n=420, seed=812, regime_shocks=True)
    feats = build_barrier_risk_features(
        market, context_df=ctx, macro_breadth_df=macro, jm_df=jm, intraday_df=intra
    )
    avail_ns = parse_avail_ns(market["available_at"])
    eligible = np.arange(len(market)) >= 70
    x_mat = feats.to_numpy(dtype=np.float64)

    model = fit_asymmetric_barrier_model(
        horizon=5,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=x_mat,
        market_close=market["index_close"].to_numpy(dtype=np.float64),
        market_high=market["index_high"].to_numpy(dtype=np.float64),
        market_low=market["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        market_segments=market["segment"].to_numpy(),
        avail_prefix=avail_ns,
        fit_idx=390,
        target_mode="support_breach",
        use_orthogonalizer=True,
    )
    assert model is not None and model.orthogonalizer is not None
    # M4: Setting optional columns to NaN on a row must produce exact 0.0 in the orthogonalized tail, not -(zb @ coef_).
    x_nan = x_mat[395:397].copy()
    opt_start = len(model.base_local_cols)
    for loc_j in model.extra_local_cols:
        x_nan[:, model.risk_cols[loc_j]] = np.nan
    z_out = model._transform_features(x_nan)
    np.testing.assert_array_equal(z_out[:, opt_start:], np.zeros((2, len(model.extra_local_cols))))

    # L5: Extreme volatility cannot yield stop_price <= 0; short y_breach_override raises ValueError
    c_ext = np.full(120, 100.0)
    c_ext[1::2] = 400.0  # wild 300% daily swings -> huge med_gjr_vol
    l_ext = c_ext * 0.9
    sb_ext = compute_support_breach_labels(c_ext, l_ext, horizon=21, sl_mult=5.0)
    fin_sp = sb_ext["stop_price"][np.isfinite(sb_ext["stop_price"])]
    assert len(fin_sp) > 0 and np.all(fin_sp > 0.0)

    with pytest.raises(ValueError, match="y_breach_override length"):
        fit_asymmetric_barrier_model(
            horizon=5,
            columns=BARRIER_EXTRA_FEATURES,
            x_matrix=x_mat,
            market_close=market["index_close"].to_numpy(dtype=np.float64),
            market_high=market["index_high"].to_numpy(dtype=np.float64),
            market_low=market["index_low"].to_numpy(dtype=np.float64),
            eligible=eligible,
            fit_idx=390,
            y_breach_override=np.zeros(100),
        )


@pytest.mark.parametrize("horizon", [1, 5, 21])
@pytest.mark.parametrize("target_mode", ["triple_barrier", "support_breach"])
def test_v3_03_causal_barrier_thresholds_precision_and_classify_tier(
    horizon: int, target_mode: str
) -> None:
    """Verify V3-03 causal moderate/elevated thresholds, Laplace precision, tiering, and duck-typing."""
    from violet_nas_preview_gen.wave.nq_arms import NqBarrierRiskModel, _fit_barrier_risk_model

    market, ctx, macro, jm, intra = _make_synthetic_market(n=620, seed=903 + horizon, regime_shocks=True)
    feats = build_barrier_risk_features(
        market, context_df=ctx, macro_breadth_df=macro, jm_df=jm, intraday_df=intra
    )
    x_mat = feats.to_numpy(dtype=np.float64)
    avail_ns = parse_avail_ns(market["available_at"])
    eligible = np.arange(len(market)) >= 70
    scale_full = np.full(len(market), 0.012 * np.sqrt(float(horizon)), dtype=np.float64)
    fit_idx = 520

    model = fit_asymmetric_barrier_model(
        horizon=horizon,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=x_mat,
        market_close=market["index_close"].to_numpy(dtype=np.float64),
        market_high=market["index_high"].to_numpy(dtype=np.float64),
        market_low=market["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        scale_full=scale_full if target_mode == "triple_barrier" else None,
        market_segments=market["segment"].to_numpy(),
        avail_prefix=avail_ns,
        fit_idx=fit_idx,
        target_mode=target_mode,
        use_orthogonalizer=True,
    )
    assert isinstance(model, AsymmetricBarrierRiskModel)
    assert 0.18 <= model.elevated_threshold <= 0.48
    assert 0.08 <= model.moderate_threshold <= model.elevated_threshold - 0.03
    assert model.moderate_threshold < model.elevated_threshold
    assert model.cal_elevated_precision is not None
    assert np.isfinite(model.cal_elevated_precision)
    assert 0.0 < model.cal_elevated_precision < 1.0
    assert model.cal_elevated_recall is not None
    assert 0.0 <= model.cal_elevated_recall <= 1.0
    assert model.cal_alert_rate is not None
    assert 0.0 <= model.cal_alert_rate <= 1.0

    # Boundary classification tests
    assert model.classify_risk_tier(model.moderate_threshold - 1e-4) == "low"
    assert model.classify_risk_tier(model.moderate_threshold) == "moderate"
    assert model.classify_risk_tier(0.5 * (model.moderate_threshold + model.elevated_threshold)) == "moderate"
    assert model.classify_risk_tier(model.elevated_threshold) == "high"
    assert model.classify_risk_tier(model.elevated_threshold + 0.05) == "high"
    assert model.classify_risk_tier(float("nan")) == "low"

    # Strict causality: mutating future prices after fit_idx cannot alter thresholds or precision
    m_mut = market.copy()
    m_mut.loc[fit_idx + 1 :, ["index_close", "index_high", "index_low"]] *= 0.2
    f_mut = build_barrier_risk_features(
        m_mut, context_df=ctx, macro_breadth_df=macro, jm_df=jm, intraday_df=intra
    )
    model_mut = fit_asymmetric_barrier_model(
        horizon=horizon,
        columns=BARRIER_EXTRA_FEATURES,
        x_matrix=f_mut.to_numpy(dtype=np.float64),
        market_close=m_mut["index_close"].to_numpy(dtype=np.float64),
        market_high=m_mut["index_high"].to_numpy(dtype=np.float64),
        market_low=m_mut["index_low"].to_numpy(dtype=np.float64),
        eligible=eligible,
        scale_full=scale_full if target_mode == "triple_barrier" else None,
        market_segments=m_mut["segment"].to_numpy(),
        avail_prefix=avail_ns,
        fit_idx=fit_idx,
        target_mode=target_mode,
        use_orthogonalizer=True,
    )
    assert model_mut is not None
    assert model.moderate_threshold == model_mut.moderate_threshold
    assert model.elevated_threshold == model_mut.elevated_threshold
    assert model.cal_elevated_precision == model_mut.cal_elevated_precision
    assert model.cal_elevated_recall == model_mut.cal_elevated_recall
    assert model.cal_alert_rate == model_mut.cal_alert_rate

    # Verify legacy NqBarrierRiskModel exposes the exact same duck-typed interface
    if horizon == 5 and target_mode == "triple_barrier":
        legacy_cols = ("p_stress", "gk_vol_20", "vol_ratio_5_20", "downside_vol_20")
        rng = np.random.default_rng(909)
        x_leg = rng.normal(0.0, 1.0, size=(len(market), len(legacy_cols)))
        cal_idx = np.arange(380, 500)
        legacy = _fit_barrier_risk_model(
            horizon=5,
            columns=legacy_cols,
            x_arm=x_leg,
            scale_full=scale_full,
            market_close=market["index_close"].to_numpy(dtype=np.float64),
            market_high=market["index_high"].to_numpy(dtype=np.float64),
            market_low=market["index_low"].to_numpy(dtype=np.float64),
            market_segments=market["segment"].to_numpy(),
            eligible=eligible,
            calibration=cal_idx,
            avail_prefix=avail_ns,
            fit_idx=fit_idx,
            hl=1260.0,
            lam_r=180.0,
            use_asymmetric=False,
        )
        assert isinstance(legacy, NqBarrierRiskModel)
        assert legacy.moderate_threshold < legacy.elevated_threshold
        assert legacy.cal_elevated_precision is not None and 0.0 < legacy.cal_elevated_precision < 1.0
        assert legacy.classify_risk_tier(legacy.elevated_threshold + 0.01) == "high"
        assert legacy.classify_risk_tier(legacy.moderate_threshold) == "moderate"
        assert legacy.classify_risk_tier(0.0) == "low"
