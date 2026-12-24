"""Unit tests for strictly causal, roll-safe Overnight vs RTH behavioral decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.intraday_proxy import (
    INTRADAY_PROXY_BASE_FEATURES,
    INTRADAY_PROXY_FEATURES,
    INTRADAY_PROXY_PEER_FEATURES,
    build_intraday_proxy_features,
)


def _make_ohlc_frame(
    n: int = 80,
    *,
    start: str = "2022-01-03",
    seed: int = 42,
    use_index_cols: bool = True,
    with_available_at: bool = True,
    avail_offset_hours: int = 22,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    ov_rets = rng.normal(0.0003, 0.007, n)
    rth_rets = rng.normal(0.0002, 0.009, n)

    o = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    prev_c = 15_000.0
    for i in range(n):
        o[i] = prev_c * np.exp(ov_rets[i])
        c[i] = o[i] * np.exp(rth_rets[i])
        prev_c = c[i]

    h = np.maximum(o, c) * (1.0 + rng.uniform(0.001, 0.008, n))
    l = np.minimum(o, c) * (1.0 - rng.uniform(0.001, 0.008, n))

    data: dict[str, object] = {
        "date": dates.strftime("%Y-%m-%d"),
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "segment": np.zeros(n, dtype=np.int64),
    }
    if use_index_cols:
        scale = 100.0 / c[0]
        data["index_open"] = o * scale
        data["index_high"] = h * scale
        data["index_low"] = l * scale
        data["index_close"] = c * scale
    if with_available_at:
        data["available_at"] = [
            f"{d}T{avail_offset_hours:02d}:00:00Z" for d in dates.strftime("%Y-%m-%d")
        ]
    return pd.DataFrame(data)


def _assert_bit_identical(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Assert exact bit-for-bit equality (including NaN positions and column order)."""
    assert list(a.columns) == list(b.columns)
    assert a.index.equals(b.index)
    for col in a.columns:
        va = a[col].to_numpy(dtype=np.float64)
        vb = b[col].to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(np.isnan(va), np.isnan(vb), err_msg=f"NaN mismatch in {col}")
        valid = ~np.isnan(va)
        np.testing.assert_array_equal(va[valid], vb[valid], err_msg=f"Bit mismatch in {col}")


def test_exports_schema_empty_and_ohlc_fallback() -> None:
    assert INTRADAY_PROXY_BASE_FEATURES == (
        "overnight_ret_1",
        "rth_ret_1",
        "ov_rth_tug_5",
        "ov_rth_tug_20",
        "gap_fade_quadrant",
        "gap_fade_5",
        "rth_body_efficiency",
        "overnight_var_share_20",
    )
    assert INTRADAY_PROXY_PEER_FEATURES == (
        "nq_es_ov_spread_5",
        "nq_rty_ov_spread_5",
    )
    assert INTRADAY_PROXY_FEATURES == INTRADAY_PROXY_BASE_FEATURES + INTRADAY_PROXY_PEER_FEATURES

    # Empty input preserves index and columns
    empty = pd.DataFrame(
        columns=["date", "index_open", "index_high", "index_low", "index_close"],
        index=pd.Index([], name="row_id"),
    )
    empty_out = build_intraday_proxy_features(empty)
    assert empty_out.empty
    assert list(empty_out.columns) == list(INTRADAY_PROXY_FEATURES)
    assert empty_out.index.equals(empty.index)

    # Custom index preserved + fallback from index_* to open/high/low/close
    df_with_idx = _make_ohlc_frame(40, seed=11, use_index_cols=True)
    df_with_idx.index = pd.Index([f"bar_{i}" for i in range(len(df_with_idx))], name="custom")
    # Make index_* identical to open/high/low/close so fallback is directly comparable
    for k in ("open", "high", "low", "close"):
        df_with_idx[f"index_{k}"] = df_with_idx[k]
    df_plain = df_with_idx.drop(columns=["index_open", "index_high", "index_low", "index_close"])

    out_idx = build_intraday_proxy_features(df_with_idx)
    out_plain = build_intraday_proxy_features(df_plain)
    assert out_idx.index.equals(df_with_idx.index)
    assert out_idx.index.name == "custom"
    _assert_bit_identical(out_idx, out_plain)


def test_gap_fade_quadrant_exact_regimes_and_rolling_mean() -> None:
    """Verify exact numerical scores for all 4 quadrants (+1, -1, +0.5, -0.5), neutral (0.0), and gap_fade_5."""
    # Build 25 warmup bars with deterministic alternating ~1% close-to-close returns
    # so vol_20 is well-defined (~0.01) on bar 25+.
    n_warm = 25
    scenarios = [
        # (ov_ret, rth_ret, expected_quadrant)
        (-0.020, +0.020, +1.0),  # gap-down + intraday reversal up -> +1.0 ("低开高走承接")
        (+0.020, -0.020, -1.0),  # gap-up + intraday selloff -> -1.0 ("高开低走派发")
        (+0.020, +0.020, +0.5),  # gap-up + intraday continuation up -> +0.5
        (-0.020, -0.020, -0.5),  # gap-down + intraday continuation down -> -0.5
        (+0.0005, +0.020, 0.0),  # tiny gap (< 0.25 * vol_20) -> 0.0 (neutral)
        (+0.020, +0.0005, 0.0),  # large gap but tiny RTH (< 0.25 * vol_20) -> 0.0 (neutral)
    ]
    n = n_warm + len(scenarios)
    dates = pd.bdate_range("2023-01-02", periods=n)

    o = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    prev_c = 100.0
    for i in range(n_warm):
        # Alternating +/-1% close-to-close returns split evenly between ov and rth
        step = 0.01 if (i % 2 == 0) else -0.01
        o[i] = prev_c * np.exp(0.5 * step)
        c[i] = o[i] * np.exp(0.5 * step)
        prev_c = c[i]

    for j, (ov_r, rth_r, _expected) in enumerate(scenarios):
        idx = n_warm + j
        o[idx] = prev_c * np.exp(ov_r)
        c[idx] = o[idx] * np.exp(rth_r)
        prev_c = c[idx]

    h = np.maximum(o, c) * 1.002
    l = np.minimum(o, c) * 0.998
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "index_open": o,
            "index_high": h,
            "index_low": l,
            "index_close": c,
            "segment": 0,
        }
    )

    out = build_intraday_proxy_features(df)

    # First 20 rows (0..19) lack 20d vol_20 -> quadrant must be NaN
    assert out["gap_fade_quadrant"].iloc[:20].isna().all()
    assert out["gap_fade_5"].iloc[:24].isna().all()

    for j, (ov_r, rth_r, expected) in enumerate(scenarios):
        idx = n_warm + j
        assert out["overnight_ret_1"].iloc[idx] == pytest.approx(ov_r, abs=1e-12)
        assert out["rth_ret_1"].iloc[idx] == pytest.approx(rth_r, abs=1e-12)
        assert out["gap_fade_quadrant"].iloc[idx] == pytest.approx(expected, abs=1e-12)

    # Check exact 5-day rolling mean on the 5th scenario bar (indices n_warm .. n_warm + 4):
    # values = [+1.0, -1.0, +0.5, -0.5, 0.0] -> mean = 0.0
    assert out["gap_fade_5"].iloc[n_warm + 4] == pytest.approx(0.0, abs=1e-12)
    # Next bar (indices n_warm + 1 .. n_warm + 5):
    # values = [-1.0, +0.5, -0.5, 0.0, 0.0] -> mean = -0.2
    assert out["gap_fade_5"].iloc[n_warm + 5] == pytest.approx(-0.2, abs=1e-12)


def test_exact_formulas_tug_body_efficiency_var_share_and_peer_spreads() -> None:
    """Verify exact numerical calculations and clipping bounds for all remaining features."""
    n = 45
    dates = pd.bdate_range("2023-03-01", periods=n)

    # Construct deterministic series with known overnight/RTH returns
    o = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    l = np.empty(n, dtype=np.float64)

    prev_c = 100.0
    for i in range(n):
        ov_r = 0.006 if (i % 3 != 0) else -0.002
        rth_r = -0.004 if (i % 2 == 0) else 0.001
        o[i] = prev_c * np.exp(ov_r)
        c[i] = o[i] * np.exp(rth_r)
        h[i] = max(o[i], c[i]) * 1.005
        l[i] = min(o[i], c[i]) * 0.995
        prev_c = c[i]

    # Explicit candle shapes for rth_body_efficiency checks:
    # bar 2: bullish marubozu (+1.0)
    h[2], l[2] = max(o[2], c[2]), min(o[2], c[2])
    if c[2] <= o[2]:
        c[2] = o[2] * 1.01
        h[2] = c[2]
        l[2] = o[2]
    # bar 3: bearish marubozu (-1.0)
    c[3] = o[3] * 0.99
    h[3] = o[3]
    l[3] = c[3]
    # bar 4: doji with non-zero range (0.0)
    c[4] = o[4]
    h[4] = o[4] * 1.01
    l[4] = o[4] * 0.99
    # bar 5: zero-range flat bar (0.0, no div-by-zero)
    c[5] = o[5]
    h[5] = o[5]
    l[5] = o[5]

    market_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "index_open": o,
            "index_high": h,
            "index_low": l,
            "index_close": c,
            "segment": 0,
        }
    )

    # Peer frames: ES with fixed 0.001 overnight return, RTY with extreme -0.06 overnight return (tests clipping)
    es_o = np.empty(n, dtype=np.float64)
    es_c = np.empty(n, dtype=np.float64)
    rty_o = np.empty(n, dtype=np.float64)
    rty_c = np.empty(n, dtype=np.float64)
    ep, rp = 4000.0, 2000.0
    for i in range(n):
        es_o[i] = ep * np.exp(0.001)
        es_c[i] = es_o[i] * 1.0005
        ep = es_c[i]

        rty_o[i] = rp * np.exp(-0.06)
        rty_c[i] = rty_o[i] * np.exp(0.06)
        rp = rty_c[i]

    es_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": es_o,
            "high": np.maximum(es_o, es_c) * 1.002,
            "low": np.minimum(es_o, es_c) * 0.998,
            "close": es_c,
            "segment": 0,
        }
    )
    rty_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": rty_o,
            "high": np.maximum(rty_o, rty_c) * 1.002,
            "low": np.minimum(rty_o, rty_c) * 0.998,
            "close": rty_c,
            "segment": 0,
        }
    )

    out = build_intraday_proxy_features(market_df, peer_frames={"ES": es_df, "RTY": rty_df})

    # Body efficiency checks
    assert out["rth_body_efficiency"].iloc[2] == pytest.approx(1.0, abs=1e-12)
    assert out["rth_body_efficiency"].iloc[3] == pytest.approx(-1.0, abs=1e-12)
    assert out["rth_body_efficiency"].iloc[4] == pytest.approx(0.0, abs=1e-12)
    assert out["rth_body_efficiency"].iloc[5] == pytest.approx(0.0, abs=1e-12)

    # Manual check of ov_rth_tug_5, ov_rth_tug_20, overnight_var_share_20 at bar 30
    t = 30
    ov_manual = np.log(o[1:] / c[:-1])
    rth_manual = np.log(c / o)
    cc_manual = np.log(c[1:] / c[:-1])
    vol20_t = float(pd.Series(cc_manual[t - 20 : t]).std(ddof=1))
    tug_slice_5 = ov_manual[t - 5 : t] - rth_manual[t - 4 : t + 1]
    tug_slice_20 = ov_manual[t - 20 : t] - rth_manual[t - 19 : t + 1]
    expected_tug_5 = float(np.clip(np.sum(tug_slice_5) / vol20_t, -6.0, 6.0))
    expected_tug_20 = float(np.clip(np.sum(tug_slice_20) / (np.sqrt(20.0) * vol20_t), -6.0, 6.0))
    ov_sq_20 = float(np.sum(ov_manual[t - 20 : t] ** 2))
    rth_sq_20 = float(np.sum(rth_manual[t - 19 : t + 1] ** 2))
    expected_var_share = ov_sq_20 / (ov_sq_20 + rth_sq_20 + 1e-12)

    assert out["ov_rth_tug_5"].iloc[t] == pytest.approx(expected_tug_5, abs=1e-12)
    assert out["ov_rth_tug_20"].iloc[t] == pytest.approx(expected_tug_20, abs=1e-12)
    assert out["overnight_var_share_20"].iloc[t] == pytest.approx(expected_var_share, abs=1e-12)
    assert 0.0 <= out["overnight_var_share_20"].iloc[t] <= 1.0

    # Manual check of nq_es_ov_spread_5 at bar 30
    expected_es_spread = float(np.clip(np.sum(ov_manual[t - 5 : t] - 0.001), -0.15, 0.15))
    assert out["nq_es_ov_spread_5"].iloc[t] == pytest.approx(expected_es_spread, abs=1e-12)

    # RTY has -0.06 overnight return per day -> 5d NQ-RTY spread > 0.30 -> clipped to +0.20
    assert out["nq_rty_ov_spread_5"].iloc[t] == pytest.approx(0.20, abs=1e-12)


def test_segment_boundary_isolation_with_50pct_discontinuity() -> None:
    """Jumping segment 0 -> 1 with a 50% price jump yields NaN on break bar and never corrupts rolling windows."""
    df = _make_ohlc_frame(90, seed=99, use_index_cols=True)
    es_df = _make_ohlc_frame(90, seed=100, use_index_cols=True)

    break_idx = 40
    # Introduce a massive 50% contract roll discontinuity on segment 1 in market_df
    df.loc[break_idx:, "segment"] = 1
    for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
        df.loc[break_idx:, col] = df.loc[break_idx:, col] * 1.50

    out_full = build_intraday_proxy_features(df, peer_frames={"ES": es_df})

    # On the break bar, overnight_ret_1 and all cross-bar/rolling features MUST be NaN
    assert np.isnan(out_full["overnight_ret_1"].iloc[break_idx])
    assert np.isnan(out_full["ov_rth_tug_5"].iloc[break_idx])
    assert np.isnan(out_full["ov_rth_tug_20"].iloc[break_idx])
    assert np.isnan(out_full["gap_fade_quadrant"].iloc[break_idx])
    assert np.isnan(out_full["gap_fade_5"].iloc[break_idx])
    assert np.isnan(out_full["overnight_var_share_20"].iloc[break_idx])
    assert np.isnan(out_full["nq_es_ov_spread_5"].iloc[break_idx])

    # Purely intraday features on the break bar remain valid and unaffected by the 50% gap
    assert np.isfinite(out_full["rth_ret_1"].iloc[break_idx])
    assert np.isfinite(out_full["rth_body_efficiency"].iloc[break_idx])

    # Rolling windows must stay NaN through their full warmup inside segment 1
    assert out_full["nq_es_ov_spread_5"].iloc[break_idx : break_idx + 5].isna().all()
    assert out_full["ov_rth_tug_20"].iloc[break_idx : break_idx + 20].isna().all()
    assert out_full["overnight_var_share_20"].iloc[break_idx : break_idx + 20].isna().all()
    assert out_full["gap_fade_5"].iloc[break_idx : break_idx + 24].isna().all()

    # Segment 1 slice must be bit-for-bit identical to running standalone on segment 1 alone
    df_seg1 = df.iloc[break_idx:].copy()
    es_seg1 = es_df.iloc[break_idx:].copy()
    out_seg1 = build_intraday_proxy_features(df_seg1, peer_frames={"ES": es_seg1})
    _assert_bit_identical(out_full.iloc[break_idx:], out_seg1)


def test_peer_segment_boundary_and_pit_available_at_gating() -> None:
    """Peer segment breaks and late available_at timestamps must never leak or bridge gaps."""
    df = _make_ohlc_frame(70, seed=123, use_index_cols=True, avail_offset_hours=22)
    es_df = _make_ohlc_frame(70, seed=124, use_index_cols=True, avail_offset_hours=22)

    # 1. Peer segment jump at bar 25 with 50% price jump
    peer_break = 25
    es_df.loc[peer_break:, "segment"] = 1
    for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
        es_df.loc[peer_break:, col] = es_df.loc[peer_break:, col] * 1.50

    out = build_intraday_proxy_features(df, peer_frames={"ES": es_df})
    # ES overnight_ret_1 is NaN at bar 25 -> 5-day rolling spread is NaN for bars 25..29, valid at 30
    assert out["nq_es_ov_spread_5"].iloc[peer_break : peer_break + 5].isna().all()
    assert np.isfinite(out["nq_es_ov_spread_5"].iloc[peer_break + 5])

    # 2. Late available_at on ES at bar 45 (23:00Z > market 22:00Z) must be gated out
    es_late = es_df.copy()
    late_bar = 45
    es_late.loc[late_bar, "available_at"] = f"{es_late.loc[late_bar, 'date']}T23:00:00Z"
    out_late = build_intraday_proxy_features(df, peer_frames={"ES": es_late})

    # Bars before late_bar are bit-for-bit unaffected
    _assert_bit_identical(out.iloc[:late_bar], out_late.iloc[:late_bar])
    # Bar 45 is unavailable and bar 46 cannot bridge across bar 45 -> NaN through bar 50, recovers at 51
    assert out_late["nq_es_ov_spread_5"].iloc[late_bar : late_bar + 6].isna().all()
    assert np.isfinite(out_late["nq_es_ov_spread_5"].iloc[late_bar + 6])

    # 3. Duplicate peer date with a late revision: strictly selects the revision <= market available_at
    rev_bar = 55
    late_revision = es_df.iloc[[rev_bar]].copy()
    late_revision["index_open"] = late_revision["index_open"] * 1.40
    late_revision["open"] = late_revision["open"] * 1.40
    late_revision["available_at"] = f"{late_revision['date'].iloc[0]}T23:30:00Z"
    es_with_rev = pd.concat([es_df, late_revision], ignore_index=True)

    out_with_rev = build_intraday_proxy_features(df, peer_frames={"ES": es_with_rev})
    _assert_bit_identical(out, out_with_rev)


def test_bit_for_bit_future_mutation_invariance() -> None:
    """Mutating rows > t in both market_df and peer_frames produces bit-for-bit identical values at <= t."""
    df = _make_ohlc_frame(80, seed=777, use_index_cols=True, avail_offset_hours=22)
    es_df = _make_ohlc_frame(80, seed=778, use_index_cols=True, avail_offset_hours=22)
    rty_df = _make_ohlc_frame(80, seed=779, use_index_cols=True, avail_offset_hours=22)

    baseline = build_intraday_proxy_features(df, peer_frames={"ES": es_df, "RTY": rty_df})

    cutoff = 49  # check invariance for rows 0..49 inclusive (50 rows)
    df_mut = df.copy()
    es_mut = es_df.copy()
    rty_mut = rty_df.copy()

    # Aggressively mutate all rows > cutoff in market_df and both peer_frames
    rng = np.random.default_rng(2026)
    tail_len = len(df) - (cutoff + 1)
    for frame in (df_mut, es_mut, rty_mut):
        mult = rng.uniform(0.5, 2.5, tail_len)
        for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
            frame.loc[cutoff + 1 :, col] = frame.loc[cutoff + 1 :, col].to_numpy() * mult
        frame.loc[cutoff + 1 :, "segment"] = 99

    mutated = build_intraday_proxy_features(df_mut, peer_frames={"ES": es_mut, "RTY": rty_mut})
    _assert_bit_identical(baseline.iloc[: cutoff + 1], mutated.iloc[: cutoff + 1])

    # Also verify truncation at cutoff produces bit-for-bit identical output
    truncated = build_intraday_proxy_features(
        df.iloc[: cutoff + 1],
        peer_frames={"ES": es_df.iloc[: cutoff + 1], "RTY": rty_df.iloc[: cutoff + 1]},
    )
    _assert_bit_identical(baseline.iloc[: cutoff + 1], truncated)


def test_graceful_degradation_missing_peers_and_degenerate_prices() -> None:
    """Missing peer_frames, partial peers (ES only), or flat/non-positive prices never raise or emit inf."""
    df = _make_ohlc_frame(50, seed=314, use_index_cols=True)
    es_df = _make_ohlc_frame(50, seed=315, use_index_cols=True)

    # peer_frames=None
    out_none = build_intraday_proxy_features(df, peer_frames=None)
    assert out_none["nq_es_ov_spread_5"].isna().all()
    assert out_none["nq_rty_ov_spread_5"].isna().all()
    assert out_none["overnight_ret_1"].iloc[1:].notna().all()
    assert out_none["ov_rth_tug_20"].iloc[20:].notna().all()

    # Only ES provided
    out_es_only = build_intraday_proxy_features(df, peer_frames={"ES": es_df})
    assert out_es_only["nq_es_ov_spread_5"].iloc[5:].notna().all()
    assert out_es_only["nq_rty_ov_spread_5"].isna().all()
    _assert_bit_identical(
        out_none[list(INTRADAY_PROXY_BASE_FEATURES)],
        out_es_only[list(INTRADAY_PROXY_BASE_FEATURES)],
    )

    # Degenerate constant prices (zero vol) + non-positive price -> zero +/-inf values
    flat_df = df.copy()
    for col in ("index_open", "index_high", "index_low", "index_close"):
        flat_df[col] = 100.0
    flat_df.loc[10, "index_open"] = 0.0
    flat_df.loc[11, "index_close"] = -5.0
    out_flat = build_intraday_proxy_features(flat_df, peer_frames={"ES": pd.DataFrame()})
    arr = out_flat.to_numpy(dtype=np.float64)
    assert not np.isinf(arr).any()
    assert out_flat["ov_rth_tug_5"].isna().all()
    assert out_flat["ov_rth_tug_20"].isna().all()
    assert out_flat["gap_fade_quadrant"].isna().all()
