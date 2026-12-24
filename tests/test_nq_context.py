from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import violet_nas_preview_gen.market as market_mod
import violet_nas_preview_gen.nq_context as nq_context_mod
from violet_nas_preview_gen.nq_context import (
    CONTEXT_SERIES_COLUMNS,
    DEFAULT_CONTEXT_DIR,
    FRED_URLS,
    NQ_CONTEXT_FEATURES,
    NQ_MACRO_BREADTH_FEATURES,
    OPTIONAL_MICRO_DEALER_FEATURES,
    PANEL_FEATURES,
    PURE_NQ_EXTRA_FEATURES,
    REQUIRED_CONTEXT_FILES,
    TV_SYMBOLS,
    build_nq_context_features,
    build_nq_macro_breadth_features,
    build_panel_feature_matrix,
    build_peer_panel_frames,
    build_pure_nq_extra_features,
    check_context_freshness,
    get_lagged_implied_daily_vol,
    load_aligned_nq_context,
    load_optional_micro_dealer_features,
    sync_nq_context,
)


def _synthetic_market(n: int = 320, start: str = "2020-01-02", seed: int = 73142) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    rets = rng.normal(0.0005, 0.012, n)
    close = 10_000.0 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.003, n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.012, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.012, n))
    scale = 100.0 / close[0]
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(100_000, 500_000, n).astype(float),
            "index_open": open_ * scale,
            "index_high": high * scale,
            "index_low": low * scale,
            "index_close": close * scale,
            "segment": 0,
            "valid_contract": True,
        }
    )


def _write_synthetic_context(ctx_dir: Path, dates: pd.Series, seed: int = 73142) -> None:
    """Populate a complete synthetic context directory matching real CBOE/FRED/TV schemas."""
    ctx_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    n = len(dates)
    dt = pd.to_datetime(dates)
    cboe_dates = dt.dt.strftime("%m/%d/%Y")
    iso_dates = dt.dt.strftime("%Y-%m-%d")

    vix = 18.0 + np.cumsum(rng.normal(0.0, 0.35, n))
    vix = np.clip(vix, 10.0, 65.0)
    tv_vxn = vix * 1.25 + rng.normal(0.0, 0.2, n)
    vxn_cboe = tv_vxn + 0.15  # Distinct from tv_vxn so splice preference is verifiable
    vix3m = vix * 1.08 + rng.normal(0.0, 0.15, n)
    vix9d = vix * 0.92 + rng.normal(0.0, 0.25, n)
    skew = 135.0 + np.cumsum(rng.normal(0.0, 0.6, n))
    vvix = 95.0 + np.cumsum(rng.normal(0.0, 0.8, n))
    cor1m = np.clip(25.0 + np.cumsum(rng.normal(0.0, 0.5, n)), 8.0, 80.0)
    hy_oas = np.clip(3.8 + np.cumsum(rng.normal(0.0, 0.04, n)), 2.0, 12.0)

    for fname, vals in (
        ("vix.csv", vix),
        ("vxn_cboe.csv", vxn_cboe),
        ("vix3m.csv", vix3m),
        ("vix9d.csv", vix9d),
        ("cor1m.csv", cor1m),
    ):
        pd.DataFrame(
            {"DATE": cboe_dates, "OPEN": vals, "HIGH": vals * 1.02, "LOW": vals * 0.98, "CLOSE": vals}
        ).to_csv(ctx_dir / fname, index=False)

    pd.DataFrame({"DATE": cboe_dates, "SKEW": skew}).to_csv(ctx_dir / "skew.csv", index=False)
    pd.DataFrame({"DATE": cboe_dates, "VVIX": vvix}).to_csv(ctx_dir / "vvix.csv", index=False)
    pd.DataFrame({"observation_date": iso_dates, "BAMLH0A0HYM2": hy_oas}).to_csv(
        ctx_dir / "hy_oas.csv", index=False
    )

    def _tv_df(symbol: str, close_vals: np.ndarray) -> pd.DataFrame:
        o = close_vals * (1.0 + rng.normal(0.0, 0.002, n))
        h = np.maximum(o, close_vals) * 1.006
        l = np.minimum(o, close_vals) * 0.994
        return pd.DataFrame(
            {
                "date": iso_dates,
                "symbol": symbol,
                "open": o,
                "high": h,
                "low": l,
                "close": close_vals,
                "volume": rng.integers(50_000, 200_000, n).astype(float),
                "complete": True,
            }
        )

    es_close = 3_500.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.009, n)))
    ym_close = 30_000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n)))
    rty_close = 1_800.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, n)))
    us10y = np.clip(3.5 + np.cumsum(rng.normal(0.0, 0.03, n)), 0.5, 8.0)
    us02y = np.clip(3.0 + np.cumsum(rng.normal(0.0, 0.03, n)), 0.2, 8.0)

    _tv_df("CBOE:VXN", tv_vxn).to_parquet(ctx_dir / "tv_vxn.parquet", index=False)
    _tv_df("CME_MINI:ES1!", es_close).to_parquet(ctx_dir / "tv_es.parquet", index=False)
    _tv_df("CBOT_MINI:YM1!", ym_close).to_parquet(ctx_dir / "tv_ym.parquet", index=False)
    _tv_df("CME_MINI:RTY1!", rty_close).to_parquet(ctx_dir / "tv_rty.parquet", index=False)
    _tv_df("TVC:US10Y", us10y).to_parquet(ctx_dir / "tv_us10y.parquet", index=False)
    _tv_df("TVC:US02Y", us02y).to_parquet(ctx_dir / "tv_us02y.parquet", index=False)


def test_strict_pit_causality_market_and_external_future_mutation(tmp_path: Path) -> None:
    market = _synthetic_market(n=320)
    _write_synthetic_context(tmp_path, market["date"])
    t = 275  # cutoff index (inclusive): rows 0..t must be invariant to mutations at t+1..N

    base_aligned = load_aligned_nq_context(market, context_dir=tmp_path)
    base_ctx = build_nq_context_features(market, context_dir=tmp_path)
    base_pure = build_pure_nq_extra_features(market)
    base_panel = build_panel_feature_matrix(market)
    base_vol = get_lagged_implied_daily_vol(market, context_dir=tmp_path)
    base_peers = build_peer_panel_frames(market, context_dir=tmp_path)

    # 1) Prefix invariance (truncating market_df at t+1)
    prefix = market.iloc[: t + 1].copy()
    pd.testing.assert_frame_equal(base_aligned.iloc[: t + 1], load_aligned_nq_context(prefix, context_dir=tmp_path))
    pd.testing.assert_frame_equal(base_ctx.iloc[: t + 1], build_nq_context_features(prefix, context_dir=tmp_path))
    pd.testing.assert_frame_equal(base_pure.iloc[: t + 1], build_pure_nq_extra_features(prefix))
    pd.testing.assert_frame_equal(base_panel.iloc[: t + 1], build_panel_feature_matrix(prefix))
    np.testing.assert_allclose(base_vol[: t + 1], get_lagged_implied_daily_vol(prefix, context_dir=tmp_path), equal_nan=True)
    prefix_peers = build_peer_panel_frames(prefix, context_dir=tmp_path)
    for key in ("ES", "YM", "RTY"):
        pd.testing.assert_frame_equal(base_peers[key].iloc[: t + 1], prefix_peers[key], check_exact=True)

    # 2) Mutating future market_df rows (t+1..N)
    mut_market = market.copy()
    for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
        mut_market.loc[t + 1 :, col] *= 9.5
    mut_market.loc[t + 1 :, "volume"] *= 25.0

    pd.testing.assert_frame_equal(base_ctx.iloc[: t + 1], build_nq_context_features(mut_market, context_dir=tmp_path).iloc[: t + 1])
    pd.testing.assert_frame_equal(base_pure.iloc[: t + 1], build_pure_nq_extra_features(mut_market).iloc[: t + 1])
    pd.testing.assert_frame_equal(base_panel.iloc[: t + 1], build_panel_feature_matrix(mut_market).iloc[: t + 1])
    np.testing.assert_allclose(base_vol[: t + 1], get_lagged_implied_daily_vol(mut_market, context_dir=tmp_path)[: t + 1], equal_nan=True)

    # 3) Mutating ALL external context files strictly AFTER date t (rows t+1..N)
    mut_dir = tmp_path / "mutated_future"
    _write_synthetic_context(mut_dir, market["date"])
    for csv_name in ("vix.csv", "vxn_cboe.csv", "vix3m.csv", "vix9d.csv", "skew.csv", "vvix.csv", "cor1m.csv", "hy_oas.csv"):
        df = pd.read_csv(mut_dir / csv_name)
        for col in df.columns[1:]:
            df.loc[t + 1 :, col] = df.loc[t + 1 :, col] * 4.0 + 15.0
        df.to_csv(mut_dir / csv_name, index=False)
    for pq_name in (
        "tv_vxn.parquet",
        "tv_es.parquet",
        "tv_ym.parquet",
        "tv_rty.parquet",
        "tv_us10y.parquet",
        "tv_us02y.parquet",
    ):
        df = pd.read_parquet(mut_dir / pq_name)
        for col in ("open", "high", "low", "close"):
            df.loc[t + 1 :, col] = df.loc[t + 1 :, col] * 4.0 + 15.0
        df.to_parquet(mut_dir / pq_name, index=False)

    pd.testing.assert_frame_equal(
        base_aligned.iloc[: t + 1],
        load_aligned_nq_context(market, context_dir=mut_dir).iloc[: t + 1],
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        base_ctx.iloc[: t + 1],
        build_nq_context_features(market, context_dir=mut_dir).iloc[: t + 1],
        check_exact=True,
    )
    np.testing.assert_allclose(base_vol[: t + 1], get_lagged_implied_daily_vol(market, context_dir=mut_dir)[: t + 1], equal_nan=True)
    mut_peers = build_peer_panel_frames(market, context_dir=mut_dir)
    for key in ("ES", "YM", "RTY"):
        pd.testing.assert_frame_equal(base_peers[key].iloc[: t + 1], mut_peers[key].iloc[: t + 1], check_exact=True)


def test_explicit_lag1_invariance_on_same_date_mutation(tmp_path: Path) -> None:
    """Mutating CBOE/US10Y/US02Y/COR1M/HY_OAS on date t MUST NOT alter *_l1 on date t, ONLY t+1 onward."""
    market = _synthetic_market(n=180)
    _write_synthetic_context(tmp_path, market["date"])
    t = 120

    base_ctx = build_nq_context_features(market, context_dir=tmp_path)
    base_vol = get_lagged_implied_daily_vol(market, context_dir=tmp_path)

    mut_dir = tmp_path / "mutated_at_t"
    _write_synthetic_context(mut_dir, market["date"])

    # Shock date t itself across every Lag-1 source (CBOE, US Treasury yields, FRED HY OAS, TV VXN)
    for csv_name in ("vix.csv", "vxn_cboe.csv", "vix3m.csv", "vix9d.csv", "skew.csv", "vvix.csv", "cor1m.csv", "hy_oas.csv"):
        df = pd.read_csv(mut_dir / csv_name)
        for col in df.columns[1:]:
            df.loc[t, col] = df.loc[t, col] * 3.0 + 25.0
        df.to_csv(mut_dir / csv_name, index=False)
    for pq_name in ("tv_vxn.parquet", "tv_us10y.parquet", "tv_us02y.parquet"):
        df = pd.read_parquet(mut_dir / pq_name)
        for col in ("open", "high", "low", "close"):
            df.loc[t, col] = df.loc[t, col] * 3.0 + 25.0
        df.to_parquet(mut_dir / pq_name, index=False)

    mut_ctx = build_nq_context_features(market, context_dir=mut_dir)
    mut_vol = get_lagged_implied_daily_vol(market, context_dir=mut_dir)

    l1_cols = [c for c in NQ_CONTEXT_FEATURES if c.endswith("_l1")]
    assert len(l1_cols) == 25

    # Rows 0..t (INCLUDING date t itself!) MUST be completely unchanged
    pd.testing.assert_frame_equal(base_ctx.loc[:t, l1_cols], mut_ctx.loc[:t, l1_cols])
    np.testing.assert_allclose(base_vol[: t + 1], mut_vol[: t + 1], equal_nan=True)

    # Row t+1 MUST reflect the date-t shock (non-vacuous check)
    for col in (
        "vxn_level_l1",
        "vix_level_l1",
        "cor1m_l1",
        "us10y_z60_l1",
        "us10y_chg20_l1",
        "us02y_chg20_l1",
        "yc_10_2_l1",
        "hy_oas_chg20_l1",
        "vrp_vxn_l1",
        "vrp_vxn_var_l1",
        "vix_term_l1",
        "short_term_inversion_l1",
        "skew_z60_l1",
        "hy_oas_z60_l1",
    ):
        assert not np.isclose(base_ctx.loc[t + 1, col], mut_ctx.loc[t + 1, col]), (
            f"Expected {col} to change at t+1 after mutating date t"
        )
    assert not np.isclose(base_vol[t + 1], mut_vol[t + 1])


def test_vxn_splice_ffill_limit_and_incomplete_bar_filtering(tmp_path: Path) -> None:
    market = _synthetic_market(n=20, start="2020-01-02")
    iso_dates = market["date"]
    dt = pd.to_datetime(iso_dates)

    # tv_vxn covers days 0..19, with day 19 marked incomplete=False
    tv_vxn = pd.DataFrame(
        {
            "date": iso_dates,
            "symbol": "CBOE:VXN",
            "open": 20.0,
            "high": 21.0,
            "low": 19.0,
            "close": np.linspace(20.0, 39.0, len(market)),
            "complete": [True] * 19 + [False],
        }
    )
    tv_vxn.to_parquet(tmp_path / "tv_vxn.parquet", index=False)

    # vxn_cboe starts on day 10 with distinct values (100.0+) -> must be preferred from day 10 onward
    vxn_cboe = pd.DataFrame(
        {
            "DATE": dt.iloc[10:].dt.strftime("%m/%d/%Y"),
            "CLOSE": np.linspace(100.0, 109.0, 10),
        }
    )
    vxn_cboe.to_csv(tmp_path / "vxn_cboe.csv", index=False)

    # vix only published on day 2 -> days 0..1 NaN (no backfill), days 2..7 carried (ffill limit=5), day 8+ NaN
    pd.DataFrame(
        {"DATE": [dt.iloc[2].strftime("%m/%d/%Y")], "CLOSE": [15.5]}
    ).to_csv(tmp_path / "vix.csv", index=False)

    aligned = load_aligned_nq_context(market, context_dir=tmp_path)

    # VXN splice check
    assert aligned.loc[5, "vxn"] == pytest.approx(25.0)
    assert aligned.loc[9, "vxn"] == pytest.approx(29.0)
    assert aligned.loc[10, "vxn"] == pytest.approx(100.0)
    assert aligned.loc[15, "vxn"] == pytest.approx(105.0)
    # Day 19 incomplete bar in tv_vxn excluded -> tv_vxn carries day 18 (38.0), while vxn uses vxn_cboe (109.0)
    assert aligned.loc[19, "tv_vxn"] == pytest.approx(38.0)
    assert aligned.loc[19, "vxn"] == pytest.approx(109.0)

    # No backfill + bounded ffill(limit=5)
    assert aligned.loc[0:1, "vix"].isna().all()
    assert np.allclose(aligned.loc[2:7, "vix"].to_numpy(), 15.5)
    assert aligned.loc[8:, "vix"].isna().all()

    # Lagged implied daily vol uses spliced VXN shifted by +1
    imp_vol = get_lagged_implied_daily_vol(market, context_dir=tmp_path)
    assert np.isnan(imp_vol[0])
    assert imp_vol[10] == pytest.approx(29.0 / (np.sqrt(252.0) * 100.0))
    assert imp_vol[11] == pytest.approx(100.0 / (np.sqrt(252.0) * 100.0))


def test_graceful_offline_degradation(tmp_path: Path) -> None:
    market = _synthetic_market(n=100)

    # Empty existing directory & non-existent directory
    for missing_dir in (tmp_path / "empty_dir", tmp_path / "does_not_exist"):
        if missing_dir.name == "empty_dir":
            missing_dir.mkdir()
        aligned = load_aligned_nq_context(market, context_dir=missing_dir)
        assert list(aligned.columns) == ["date", *CONTEXT_SERIES_COLUMNS]
        assert len(aligned) == len(market)
        assert aligned[list(CONTEXT_SERIES_COLUMNS)].isna().all().all()

        ctx_feat = build_nq_context_features(market, context_dir=missing_dir)
        assert list(ctx_feat.columns) == list(NQ_CONTEXT_FEATURES)
        assert len(ctx_feat) == len(market)
        assert ctx_feat.isna().all().all()

        imp_vol = get_lagged_implied_daily_vol(market, context_dir=missing_dir)
        assert imp_vol.shape == (len(market),)
        assert np.isnan(imp_vol).all()

        peers = build_peer_panel_frames(market, context_dir=missing_dir)
        assert peers == {}

    # Partial directory: only vix.csv present -> VIX features populated, missing series NaN
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    pd.DataFrame(
        {
            "DATE": pd.to_datetime(market["date"]).dt.strftime("%m/%d/%Y"),
            "CLOSE": np.linspace(15.0, 25.0, len(market)),
        }
    ).to_csv(partial_dir / "vix.csv", index=False)

    partial_feat = build_nq_context_features(market, context_dir=partial_dir)
    assert list(partial_feat.columns) == list(NQ_CONTEXT_FEATURES)
    assert partial_feat["vix_level_l1"].iloc[1:].notna().all()
    assert partial_feat["vrp_vix_l1"].iloc[25:].notna().all()
    assert partial_feat["vxn_level_l1"].isna().all()
    assert partial_feat["cor1m_l1"].isna().all()
    assert partial_feat["nq_es_ret5"].isna().all()

    # Empty market_df never crashes
    empty_market = market.iloc[0:0].copy()
    assert build_nq_context_features(empty_market, context_dir=partial_dir).empty
    assert build_pure_nq_extra_features(empty_market).empty
    assert build_panel_feature_matrix(empty_market).empty
    assert get_lagged_implied_daily_vol(empty_market, context_dir=partial_dir).shape == (0,)
    assert build_peer_panel_frames(empty_market, context_dir=partial_dir) == {}


def test_panel_and_pure_nq_scale_invariance_and_segments() -> None:
    market = _synthetic_market(n=300)
    pure = build_pure_nq_extra_features(market)
    panel = build_panel_feature_matrix(market)

    assert list(pure.columns) == list(PURE_NQ_EXTRA_FEATURES)
    assert list(panel.columns) == list(PANEL_FEATURES)
    pd.testing.assert_frame_equal(pure, panel[list(PURE_NQ_EXTRA_FEATURES)])

    # Scale invariance across price levels (crucial for NQ / ES / YM panel pooling)
    rescaled = market[["date", "open", "high", "low", "close", "volume"]].copy()
    for col in ("open", "high", "low", "close"):
        rescaled[col] = rescaled[col] * 13.7
    panel_plain = build_panel_feature_matrix(market[["date", "open", "high", "low", "close", "volume"]])
    panel_rescaled = build_panel_feature_matrix(rescaled)
    pd.testing.assert_frame_equal(panel_plain, panel_rescaled, rtol=1e-10, atol=1e-10)

    # Segment break resets rolling windows cleanly
    segmented = market.copy()
    segmented.loc[150:, "segment"] = 1
    seg_pure = build_pure_nq_extra_features(segmented)
    assert np.isnan(seg_pure.loc[150, "ret_1"])
    assert seg_pure.loc[150:168, "vol_20"].isna().all()
    assert np.isfinite(seg_pure.loc[170, "vol_20"])


def test_legacy_aligned_cache_ignored_for_prefix_invariance(tmp_path: Path) -> None:
    import os

    market = _synthetic_market(n=100)
    _write_synthetic_context(tmp_path, market["date"])
    k = 75
    pd.DataFrame({"DATE": market["date"].iloc[[60]], "CLOSE": 17.0}).to_csv(tmp_path / "vix.csv", index=False)
    expected = load_aligned_nq_context(market, tmp_path)
    cache_path = tmp_path / "aligned_ctx.parquet"
    for size in (k, len(market)):
        expected.iloc[:size].assign(vix=99.0, hy_oas=-42.0).to_parquet(cache_path, index=False)
        future = max(p.stat().st_mtime_ns for p in tmp_path.iterdir()) + 5_000_000_000
        os.utime(cache_path, ns=(future, future))
        prefix = market.iloc[:k]
        aligned = load_aligned_nq_context(prefix, tmp_path)
        pd.testing.assert_frame_equal(aligned, expected.iloc[:k], check_exact=True)
        assert aligned.loc[65, "vix"] == 17.0 and np.isnan(aligned.loc[66, "vix"])
        pd.testing.assert_frame_equal(
            build_nq_context_features(prefix, tmp_path),
            build_nq_context_features(market, tmp_path).iloc[:k],
            check_exact=True,
        )


@pytest.mark.parametrize("reader", [
    load_aligned_nq_context, build_nq_context_features, get_lagged_implied_daily_vol, build_peer_panel_frames,
])
@pytest.mark.parametrize("bad_date", ["2019-12-31", "2020-01-02", pd.NaT, "bad-date"])
def test_market_dates_must_be_valid_unique_and_increasing(tmp_path, reader, bad_date) -> None:
    market = _synthetic_market(n=4)
    market["date"] = market["date"].astype(object)
    market.loc[1, "date"] = bad_date
    with pytest.raises(ValueError, match="date"):
        reader(market, tmp_path)


@pytest.mark.parametrize("fn", [build_panel_feature_matrix, build_pure_nq_extra_features])
@pytest.mark.parametrize("bad_date", ["2019-12-31", "2020-01-02", pd.NaT, "bad-date"])
def test_panel_and_pure_nq_reject_invalid_unsorted_or_duplicate_dates(fn, bad_date) -> None:
    market = _synthetic_market(n=4)
    market["date"] = market["date"].astype(object)
    market.loc[1, "date"] = bad_date
    with pytest.raises(ValueError, match="date"):
        fn(market)


@pytest.mark.parametrize("peer", ["ES", "YM"])
def test_late_same_session_peer_revision_preserves_earlier_revision(tmp_path, peer) -> None:
    market = _synthetic_market(n=40)
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)
    base_peer = market[["date", "open", "high", "low", "close", "volume", "available_at"]].copy()
    t_rev = 25
    t_only_late = 30

    # Date t_only_late has ONLY a late revision (> market_avail[t_only_late]).
    base_peer.loc[t_only_late, "available_at"] += pd.Timedelta(hours=2)

    # Date t_rev has an early valid revision (at market_avail[t_rev]), a late revision (+3h),
    # and a NaT revision. Both _read_tv_close_series and build_peer_panel_frames must pick the
    # early revision at t_rev rather than letting the late or NaT revision shadow it.
    early_row = base_peer.loc[[t_rev]].copy()
    late_row = base_peer.loc[[t_rev]].copy()
    late_row["available_at"] = late_row["available_at"] + pd.Timedelta(hours=3)
    for col in ("open", "high", "low", "close"):
        late_row[col] = late_row[col] * 7.0
    nat_row = base_peer.loc[[t_rev]].copy()
    nat_row["available_at"] = pd.NaT
    for col in ("open", "high", "low", "close"):
        nat_row[col] = nat_row[col] * 11.0

    peer_with_rev = pd.concat([base_peer, late_row, nat_row], ignore_index=True)
    path = tmp_path / f"tv_{peer.lower()}.parquet"
    peer_with_rev.to_parquet(path, index=False)

    col = f"tv_{peer.lower()}"
    aligned = load_aligned_nq_context(market, tmp_path)[col]
    assert aligned.iloc[t_rev] == pytest.approx(float(early_row["close"].iloc[0]))
    assert aligned.iloc[t_only_late] == pytest.approx(float(base_peer.loc[t_only_late - 1, "close"]))

    panel = build_peer_panel_frames(market, tmp_path)[peer]
    assert panel.loc[t_rev, "close"] == pytest.approx(float(early_row["close"].iloc[0]))
    assert panel.loc[t_rev, "open"] == pytest.approx(float(early_row["open"].iloc[0]))
    assert panel.loc[t_rev, "available_at"] == early_row["available_at"].iloc[0]
    assert panel.loc[t_only_late, ["open", "high", "low", "close", "volume"]].isna().all()

    # Mutating the late revision value must leave aligned context, context features, and panel
    # through row t_rev completely invariant.
    ctx_before = build_nq_context_features(market, tmp_path)
    late_row_mut = late_row.copy()
    for col_name in ("open", "high", "low", "close"):
        late_row_mut[col_name] = late_row_mut[col_name] * 3.0
    pd.concat([base_peer, late_row_mut, nat_row], ignore_index=True).to_parquet(path, index=False)

    ctx_after = build_nq_context_features(market, tmp_path)
    panel_after = build_peer_panel_frames(market, tmp_path)[peer]
    pd.testing.assert_frame_equal(ctx_before.iloc[: t_rev + 1], ctx_after.iloc[: t_rev + 1], check_exact=True)
    pd.testing.assert_frame_equal(panel.iloc[: t_rev + 1], panel_after.iloc[: t_rev + 1], check_exact=True)

    # Without available_at on market_df, build_peer_panel_frames keeps drop_duplicates("_date_iso", keep="last").
    no_avail_market = market.drop(columns=["available_at"])
    panel_no_avail = build_peer_panel_frames(no_avail_market, tmp_path)[peer]
    assert panel_no_avail.loc[t_rev, "close"] == pytest.approx(float(nat_row["close"].iloc[0]))


@pytest.mark.parametrize("peer", ["ES", "YM"])
def test_peer_availability_controls_spreads_and_exact_panel(tmp_path, peer) -> None:
    market = _synthetic_market(n=50)
    market["available_at"] = pd.to_datetime(market.date, utc=True) + pd.Timedelta(hours=22)
    raw = market[["date", "open", "high", "low", "close", "volume", "available_at"]].copy()
    raw.loc[30, "available_at"] += pd.Timedelta(hours=1)
    raw.loc[31, "available_at"] = pd.NaT
    market.loc[32, "available_at"] = pd.NaT
    path = tmp_path / f"tv_{peer.lower()}.parquet"
    raw.to_parquet(path)
    col = f"tv_{peer.lower()}"
    aligned = load_aligned_nq_context(market, tmp_path)[col]
    assert aligned.iloc[30] == raw.loc[29, "close"]
    # The late bar becomes eligible at the next cutoff, whose own bar has NaT.
    assert aligned.iloc[31] == raw.loc[30, "close"]
    assert np.isnan(aligned.iloc[32])
    assert aligned.iloc[33] == raw.loc[33, "close"]
    panel = build_peer_panel_frames(market, tmp_path)[peer]
    assert panel.loc[30, "available_at"] == raw.loc[30, "available_at"]
    assert panel.loc[30:32, ["open", "high", "low", "close", "volume"]].isna().all().all()
    before = build_nq_context_features(market, tmp_path)
    spread = f"nq_{peer.lower()}_ret20"
    assert np.isfinite(before.loc[30, spread])
    raw.loc[30:31, "close"] *= 100
    raw.to_parquet(path)
    after = build_nq_context_features(market, tmp_path)
    pd.testing.assert_frame_equal(before.iloc[:31], after.iloc[:31], check_exact=True)
    assert before.loc[31, spread] != after.loc[31, spread]


def test_delayed_publication_never_resets_carry_age(tmp_path) -> None:
    market = _synthetic_market(n=10)
    market["available_at"] = pd.to_datetime(market.date, utc=True)
    raw = market.loc[[0], ["date", "close", "available_at"]].copy()
    raw.loc[0, "available_at"] = market.loc[4, "available_at"]
    raw.to_parquet(tmp_path / "tv_es.parquet")
    es = load_aligned_nq_context(market, tmp_path)["tv_es"]
    assert es.dropna().index.tolist() == [4, 5]
    sparse = market.iloc[[0, 9]]
    assert load_aligned_nq_context(sparse, tmp_path)["tv_es"].isna().all()


def _has_default_context_data() -> bool:
    for base in (DEFAULT_CONTEXT_DIR / "latest", DEFAULT_CONTEXT_DIR):
        if (base / "vix.csv").is_file() and (base / "tv_es.parquet").is_file():
            return True
    return False


@pytest.mark.skipif(
    not _has_default_context_data(),
    reason="data/context not present locally",
)
def test_real_local_context_smoke() -> None:
    active_dir = DEFAULT_CONTEXT_DIR / "latest" if (DEFAULT_CONTEXT_DIR / "latest" / "tv_es.parquet").is_file() else DEFAULT_CONTEXT_DIR
    peer_path = active_dir / "tv_es.parquet"
    if peer_path.is_file():
        ref_dates = pd.read_parquet(peer_path, columns=["date"]).tail(400).reset_index(drop=True)
    else:
        dates = pd.read_csv(active_dir / "vix.csv")["DATE"]
        ref_dates = pd.DataFrame({"date": pd.to_datetime(dates).dt.strftime("%Y-%m-%d").tail(400)})
    rng = np.random.default_rng(73142)
    n = len(ref_dates)
    close = 20_000.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    market = pd.DataFrame(
        {
            "date": ref_dates["date"].astype(str),
            "open": close * 0.999,
            "high": close * 1.008,
            "low": close * 0.992,
            "close": close,
            "volume": 250_000.0,
        }
    )

    # Default context_dir=None reads exclusively from DEFAULT_CONTEXT_DIR (/latest or flat)
    ctx_feat = build_nq_context_features(market, context_dir=None)
    assert list(ctx_feat.columns) == list(NQ_CONTEXT_FEATURES)

    tail = ctx_feat.tail(100)
    for col in (
        "vxn_level_l1",
        "vix_level_l1",
        "vxn_vix_ratio_l1",
        "vxn_vix_z60_l1",
        "vrp_vxn_l1",
        "vrp_vxn_var_l1",
        "vix_term_l1",
        "vix_short_term_l1",
        "short_term_inversion_l1",
        "vvix_vix_ratio_l1",
        "skew_z60_l1",
        "cor1m_l1",
        "cor1m_z60_l1",
        "us10y_z60_l1",
        "us10y_chg20_l1",
        "yc_10_2_l1",
        "hy_oas_chg20_l1",
        "hy_oas_z60_l1",
        "nq_es_ret5",
        "nq_es_ret20",
        "nq_ym_ret20",
        "es_vol20",
        "nq_es_vol_ratio",
    ):
        coverage = float(tail[col].notna().mean())
        assert coverage >= 0.90, f"Low coverage ({coverage:.2%}) on recent NQ dates for {col}"

    imp_vol = get_lagged_implied_daily_vol(market, context_dir=None)
    recent_vol = imp_vol[-100:]
    assert np.isfinite(recent_vol).all()
    assert (recent_vol > 0.002).all() and (recent_vol < 0.15).all()

    peers = build_peer_panel_frames(market, context_dir=None)
    assert {"ES", "YM"}.issubset(peers.keys())
    for key in peers:
        peer_panel = build_panel_feature_matrix(peers[key])
        assert list(peer_panel.columns) == list(PANEL_FEATURES)
        assert peer_panel["vol_20"].tail(100).notna().mean() >= 0.95


def test_csv_series_multi_revision_and_available_at_gating(tmp_path: Path) -> None:
    market = _synthetic_market(n=45)
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)

    # Create hy_oas.csv with same-day early (visible at t=25) and late (visible only at t=28) revisions
    rows = []
    for i, d in enumerate(market["date"]):
        ts = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=20)
        rows.append({"DATE": d, "BAMLH0A0HYM2": 3.0 + 0.01 * i, "available_at": ts.isoformat()})
    rows.append(
        {
            "DATE": market["date"].iloc[25],
            "BAMLH0A0HYM2": 19.5,
            "available_at": (pd.Timestamp(market["date"].iloc[28], tz="UTC") + pd.Timedelta(hours=21)).isoformat(),
        }
    )
    rows.append({"DATE": market["date"].iloc[25], "BAMLH0A0HYM2": 99.0, "available_at": ""})
    pd.DataFrame(rows).to_csv(tmp_path / "hy_oas.csv", index=False)

    aligned = load_aligned_nq_context(market, tmp_path)["hy_oas"]
    assert aligned.iloc[25] == pytest.approx(3.25)
    assert aligned.iloc[27] == pytest.approx(3.27)

    # Also test a date that ONLY has a late revision on t=30 (visible at t=32)
    rows_late = [r for r in rows if r["DATE"] != market["date"].iloc[30]]
    rows_late.append(
        {
            "DATE": market["date"].iloc[30],
            "BAMLH0A0HYM2": 8.88,
            "available_at": (pd.Timestamp(market["date"].iloc[32], tz="UTC") + pd.Timedelta(hours=21)).isoformat(),
        }
    )
    pd.DataFrame(rows_late).to_csv(tmp_path / "hy_oas.csv", index=False)
    aligned_late = load_aligned_nq_context(market, tmp_path)["hy_oas"]
    assert aligned_late.iloc[30] == pytest.approx(3.29)


def test_context_rejects_decreasing_pre_date_numeric_epoch_and_cross_day_tz_dates(tmp_path: Path) -> None:
    market = _synthetic_market(n=35)
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=20)

    # 1) Decreasing available_at (e.g. row 29 delayed past row 30) rejected in context & feature builders
    m_back = market.copy()
    m_back.loc[29, "available_at"] = pd.Timestamp(market["date"].iloc[30], tz="UTC") + pd.Timedelta(hours=22)
    with pytest.raises(ValueError, match="available_at must be valid and non-decreasing"):
        build_nq_context_features(m_back, tmp_path)

    # 2) available_at < session date rejected
    m_pre = market.copy()
    m_pre.loc[10, "available_at"] = pd.Timestamp(market["date"].iloc[10], tz="UTC") - pd.Timedelta(hours=2)
    with pytest.raises(ValueError, match="available_at cannot precede session date"):
        load_aligned_nq_context(m_pre, tmp_path)

    # 3) Raw numeric epoch in available_at coerced to NaT (never 1970-01-01)
    from violet_nas_preview_gen.calibration import NAT_NS, parse_avail_ns

    parsed_mixed = parse_avail_ns([1577923200, "2020-01-03T00:00:00Z"])
    assert parsed_mixed[0] == NAT_NS and parsed_mixed[1] != NAT_NS

    # 4) Cross-day / mixed-timezone timestamps in market['date'] rejected cleanly,
    #    including pandas 3.x StringDtype strings landing on UTC midnight and stdlib datetime.datetime
    import datetime as dt

    for bad_dates in (
        pd.Series(["2020-01-02T19:00:00-05:00", "2020-01-04", "2020-01-06", "2020-01-07"], dtype="string"),
        pd.Series(["2020-01-02T02:00:00+02:00", "2020-01-03", "2020-01-06", "2020-01-07"], dtype="string"),
        pd.Series(
            [
                dt.datetime(2020, 1, 2, 19, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5))),
                dt.datetime(2020, 1, 4, 0, 0, tzinfo=dt.timezone.utc),
                dt.datetime(2020, 1, 6, 0, 0, tzinfo=dt.timezone.utc),
                dt.datetime(2020, 1, 7, 0, 0, tzinfo=dt.timezone.utc),
            ],
            dtype="object",
        ),
    ):
        m_tz = market.iloc[:4].copy().reset_index(drop=True)
        m_tz["date"] = bad_dates
        m_tz["available_at"] = "2020-01-10T22:00:00+00:00"
        with pytest.raises(ValueError, match="dates must be valid, unique and strictly increasing"):
            load_aligned_nq_context(m_tz, tmp_path)

    # 5) get_lagged_implied_daily_vol and load_aligned_nq_context mask NaT available_at rows to NaN
    _write_synthetic_context(tmp_path, market["date"])
    m_nat = market.copy()
    m_nat["available_at"] = m_nat["available_at"].astype("object")
    m_nat.loc[15, "available_at"] = pd.NaT
    iv = get_lagged_implied_daily_vol(m_nat, tmp_path)
    assert np.isnan(iv[15]) and np.isfinite(iv[16])
    aligned_nat = load_aligned_nq_context(m_nat, tmp_path)
    assert aligned_nat.loc[15, "vxn"] != aligned_nat.loc[15, "vxn"]


def test_no_implicit_cache_fallback_and_latest_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not hasattr(nq_context_mod, "FALLBACK_CONTEXT_DIR")
    assert "FALLBACK_CONTEXT_DIR" not in nq_context_mod.__all__

    market = _synthetic_market(n=30)
    empty_default = tmp_path / "default_ctx"
    empty_default.mkdir()
    legacy_cache = tmp_path / "legacy_cache"
    _write_synthetic_context(legacy_cache, market["date"])

    monkeypatch.setattr(nq_context_mod, "DEFAULT_CONTEXT_DIR", empty_default)
    monkeypatch.setattr(nq_context_mod, "_LEGACY_CACHE_DIR", legacy_cache)

    # Default context_dir=None must NEVER fall back to legacy .cache
    aligned_empty = load_aligned_nq_context(market, context_dir=None)
    assert aligned_empty[list(CONTEXT_SERIES_COLUMNS)].isna().all().all()
    assert build_peer_panel_frames(market, context_dir=None) == {}

    # Explicit context_dir with empty dir is 100% isolated
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    assert load_aligned_nq_context(market, context_dir=isolated)[list(CONTEXT_SERIES_COLUMNS)].isna().all().all()

    # latest/ takes precedence over flat directory, while flat files still act as fallback
    cboe_dates = pd.to_datetime(market["date"]).dt.strftime("%m/%d/%Y")
    pd.DataFrame({"DATE": cboe_dates, "CLOSE": 18.0}).to_csv(empty_default / "vix.csv", index=False)
    pd.DataFrame({"DATE": cboe_dates, "SKEW": 130.0}).to_csv(empty_default / "skew.csv", index=False)
    latest_dir = empty_default / "latest"
    latest_dir.mkdir()
    pd.DataFrame({"DATE": cboe_dates, "CLOSE": 31.5}).to_csv(latest_dir / "vix.csv", index=False)

    aligned_default = load_aligned_nq_context(market, context_dir=None)
    assert np.allclose(aligned_default["vix"].to_numpy(), 31.5)
    assert np.allclose(aligned_default["skew"].to_numpy(), 130.0)

    aligned_explicit = load_aligned_nq_context(market, context_dir=empty_default)
    assert np.allclose(aligned_explicit["vix"].to_numpy(), 31.5)
    assert np.allclose(aligned_explicit["skew"].to_numpy(), 130.0)


def test_wave1a_five_features_and_rty_panel_zero_ulp_prefix_invariance(tmp_path: Path) -> None:
    assert len(NQ_CONTEXT_FEATURES) == 31
    assert NQ_CONTEXT_FEATURES[-5:] == (
        "vrp_vxn_var_l1",
        "skew_x_inversion_l1",
        "short_term_inversion_l1",
        "hy_oas_z60_l1",
        "nq_rty_ret20",
    )
    assert TV_SYMBOLS["tv_rty.parquet"] == "CME_MINI:RTY1!"
    assert FRED_URLS["hy_oas.csv"] == "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2&cosd=1996-12-31"
    assert CONTEXT_SERIES_COLUMNS.index("tv_rty") == CONTEXT_SERIES_COLUMNS.index("tv_ym") + 1

    market = _synthetic_market(n=180, seed=4242)
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)
    _write_synthetic_context(tmp_path, market["date"], seed=4242)

    # Create term-structure inversion (vix3m < vix) and rising skew around t=120 so skew_x_inversion_l1 > 0
    vix_df = pd.read_csv(tmp_path / "vix.csv")
    vix3m_df = pd.read_csv(tmp_path / "vix3m.csv")
    skew_df = pd.read_csv(tmp_path / "skew.csv")
    vix3m_df["CLOSE"] = vix_df["CLOSE"] * 0.88
    skew_df["SKEW"] = np.linspace(120.0, 165.0, len(skew_df))
    vix3m_df.to_csv(tmp_path / "vix3m.csv", index=False)
    skew_df.to_csv(tmp_path / "skew.csv", index=False)

    t = 120
    full_ctx = build_nq_context_features(market, context_dir=tmp_path)
    full_peers = build_peer_panel_frames(market, context_dir=tmp_path)
    assert "RTY" in full_peers

    # All 5 new features must be finite and non-zero at t
    for col in ("vrp_vxn_var_l1", "skew_x_inversion_l1", "short_term_inversion_l1", "hy_oas_z60_l1", "nq_rty_ret20"):
        val = float(full_ctx.loc[t, col])
        assert np.isfinite(val) and val != 0.0, f"Expected finite non-zero value for {col} at t={t}"
    assert full_ctx.loc[t, "skew_x_inversion_l1"] > 0.0

    # Exact formula checks at row t
    aligned = load_aligned_nq_context(market, context_dir=tmp_path)
    nq_c = market["index_close"]
    nq_vol20 = nq_c.pct_change(1, fill_method=None).rolling(20, min_periods=20).std()
    rv20_ann_l1 = (nq_vol20 * np.sqrt(252.0) * 100.0).shift(1)
    vxn_l1 = aligned["vxn"].shift(1)
    vix_l1 = aligned["vix"].shift(1)
    vix3m_l1 = aligned["vix3m"].shift(1)
    vix9d_l1 = aligned["vix9d"].shift(1)
    assert full_ctx.loc[t, "vrp_vxn_var_l1"] == pytest.approx(
        (vxn_l1.loc[t] / 100.0) ** 2 - (rv20_ann_l1.loc[t] / 100.0) ** 2
    )
    assert full_ctx.loc[t, "short_term_inversion_l1"] == pytest.approx(
        (vix9d_l1.loc[t] / vix_l1.loc[t] - 1.0) - (vix3m_l1.loc[t] / vix_l1.loc[t] - 1.0)
    )
    rty_ret20 = aligned["tv_rty"].pct_change(20, fill_method=None)
    assert full_ctx.loc[t, "nq_rty_ret20"] == pytest.approx(nq_c.pct_change(20, fill_method=None).loc[t] - rty_ret20.loc[t])

    # 0.0-ULP prefix invariance for all 31 features and RTY panel
    prefix = market.iloc[: t + 1].copy()
    prefix_ctx = build_nq_context_features(prefix, context_dir=tmp_path)
    prefix_peers = build_peer_panel_frames(prefix, context_dir=tmp_path)
    pd.testing.assert_frame_equal(full_ctx.iloc[: t + 1], prefix_ctx, check_exact=True)
    pd.testing.assert_frame_equal(full_peers["RTY"].iloc[: t + 1], prefix_peers["RTY"], check_exact=True)

    # NaT available_at row masks all 31 features including the 5 new ones to NaN
    m_nat = market.copy()
    m_nat["available_at"] = m_nat["available_at"].astype("object")
    m_nat.loc[t, "available_at"] = pd.NaT
    nat_ctx = build_nq_context_features(m_nat, context_dir=tmp_path)
    assert nat_ctx.loc[t].isna().all()


def test_peer_roll_gap_and_segment_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    n = 160
    market = _synthetic_market(n=n, seed=101)
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)
    iso_dates = market["date"]

    # Construct ES/YM/RTY parquets with:
    # - Day 60: +50% raw close roll jump, while index_close continues smoothly (+0.2%/day) inside segment=0
    # - Day 90: segment break 0 -> 1 where index_close resets to 100.0 from ~120
    # - Day 120: missing date gap in RTY
    daily_ret = np.full(n, 0.002, dtype=np.float64)
    idx_close = np.empty(n, dtype=np.float64)
    seg = np.zeros(n, dtype=np.int64)
    idx_close[0] = 100.0
    for i in range(1, n):
        if i == 90:
            seg[i:] = 1
            idx_close[i] = 100.0
        else:
            idx_close[i] = idx_close[i - 1] * (1.0 + daily_ret[i])
    raw_close = 4000.0 * (idx_close / 100.0)
    raw_close[60:] *= 1.50  # Huge raw roll jump on day 60

    def _build_peer_parquet(symbol: str, drop_idx: int | None = None) -> pd.DataFrame:
        scale = idx_close / raw_close
        df = pd.DataFrame(
            {
                "date": iso_dates,
                "symbol": symbol,
                "open": raw_close * 0.999,
                "high": raw_close * 1.005,
                "low": raw_close * 0.995,
                "close": raw_close,
                "volume": 100_000.0,
                "available_at": market["available_at"],
                "complete": True,
                "index_open": raw_close * 0.999 * scale,
                "index_high": raw_close * 1.005 * scale,
                "index_low": raw_close * 0.995 * scale,
                "index_close": idx_close,
                "segment": seg,
                "valid_contract": True,
            }
        )
        if drop_idx is not None:
            df = df.drop(index=[drop_idx]).reset_index(drop=True)
        return df

    _build_peer_parquet("CME_MINI:ES1!").to_parquet(tmp_path / "tv_es.parquet", index=False)
    _build_peer_parquet("CBOT_MINI:YM1!").to_parquet(tmp_path / "tv_ym.parquet", index=False)
    _build_peer_parquet("CME_MINI:RTY1!", drop_idx=120).to_parquet(tmp_path / "tv_rty.parquet", index=False)

    feat = build_nq_context_features(market, context_dir=tmp_path)
    # 1) Day 60 raw +50% roll jump must NOT leak into es_vol20 or nq_es_ret5 because index_close is preferred
    assert np.isfinite(feat.loc[60, "es_vol20"]) and feat.loc[60, "es_vol20"] < 1e-6
    nq_r5_60 = market["index_close"].pct_change(5, fill_method=None).loc[60]
    expected_es_r5_60 = (1.002 ** 5) - 1.0
    assert feat.loc[60, "nq_es_ret5"] == pytest.approx(nq_r5_60 - expected_es_r5_60, abs=1e-9)

    # 2) Day 90 segment break (0 -> 1, index_close resets ~119.5 -> 100.0) must reset returns/vol cleanly
    assert feat.loc[90:94, "nq_es_ret5"].isna().all()
    assert feat.loc[90:109, "nq_es_ret20"].isna().all()
    assert feat.loc[90:109, "nq_ym_ret20"].isna().all()
    assert feat.loc[90:109, "nq_rty_ret20"].isna().all()
    assert feat.loc[90:109, "es_vol20"].isna().all()
    assert np.isfinite(feat.loc[95, "nq_es_ret5"])
    assert np.isfinite(feat.loc[110, "nq_es_ret20"])
    assert feat.loc[110, "es_vol20"] < 1e-6

    # 3) build_peer_panel_frames propagates index_* / valid_contract and increments segment on breaks & gaps
    peers = build_peer_panel_frames(market, context_dir=tmp_path)
    rty = peers["RTY"]
    assert {"index_open", "index_high", "index_low", "index_close", "segment", "valid_contract"}.issubset(rty.columns)
    assert rty.loc[89, "segment"] < rty.loc[90, "segment"]
    assert np.isnan(rty.loc[120, "index_close"])
    assert rty.loc[119, "segment"] < rty.loc[120, "segment"] < rty.loc[121, "segment"]

    # Downstream panel feature matrix must never bridge day 90 break or day 120 gap
    rty_panel = build_panel_feature_matrix(rty)
    assert np.isnan(rty_panel.loc[90, "ret_1"])
    assert np.isnan(rty_panel.loc[120, "ret_1"])
    assert np.isnan(rty_panel.loc[121, "ret_1"])
    assert rty_panel["ret_1"].dropna().abs().max() < 0.01

    # 4) _sync_peer_continuous: unvalidated span compounds safely and breaks on >12% gap;
    #    validated contract span preserves exact same-contract return and caches contract files
    syn_dates = pd.bdate_range("2020-01-02", periods=10).strftime("%Y-%m-%d").tolist()
    avail_ts = [f"{d}T22:00:00+00:00" for d in syn_dates]
    # Days 0..4 unvalidated with a +20% jump on day 3; days 5..9 covered by dated contract RTYH2020
    closes = [100.0, 102.0, 104.04, 124.848, 126.09648, 128.0, 129.28, 130.5728, 131.878528, 133.19731328]
    main_bars = pd.DataFrame(
        {
            "date": syn_dates,
            "symbol": "CME_MINI:RTY1!",
            "open": closes,
            "high": [c * 1.005 for c in closes],
            "low": [c * 0.995 for c in closes],
            "close": closes,
            "volume": 1000.0,
            "available_at": avail_ts,
            "complete": True,
        }
    )
    h2020_bars = main_bars.iloc[5:].copy().reset_index(drop=True)
    h2020_bars["symbol"] = "CME_MINI:RTYH2020"

    fetch_calls: list[str] = []

    def _fake_fetch_retry(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        fetch_calls.append(symbol)
        if symbol == "CME_MINI:RTY1!":
            return main_bars.copy(), {"symbol": symbol}, {"request": {"settlement-as-close": settlement_as_close}}
        if symbol == "CME_MINI:RTYH2020":
            return h2020_bars.copy(), {"symbol": symbol}, {"request": {"settlement-as-close": settlement_as_close}, "requested_end": str(end)}
        raise RuntimeError(f"No contract {symbol}")

    monkeypatch.setattr(market_mod, "fetch_retry", _fake_fetch_retry)
    cache_dir = tmp_path / "peer_contracts"
    cont = nq_context_mod._sync_peer_continuous(
        "RTY",
        "CME_MINI:RTY1!",
        "CME_MINI:RTY",
        syn_dates[0],
        syn_dates[-1],
        tmp_path / "raw",
        cache_dir,
    )
    # Unvalidated days 0..2 compound +2%/day (NOT stuck at 100.0!)
    assert cont.loc[0, "index_close"] == pytest.approx(100.0)
    assert cont.loc[1, "index_close"] == pytest.approx(102.0)
    assert cont.loc[2, "index_close"] == pytest.approx(104.04)
    assert cont.loc[0, "segment"] == cont.loc[2, "segment"]
    # Day 3 has +20% jump (>12%) -> increments segment and resets index_close to 100.0
    assert cont.loc[3, "segment"] > cont.loc[2, "segment"]
    assert cont.loc[3, "index_close"] == pytest.approx(100.0)
    assert np.isnan(cont.loc[3, "return"])
    assert cont.loc[4, "index_close"] == pytest.approx(101.0)
    # Validated contract starts on day 6 (first bar with prior-day match in RTYH2020) -> new segment, compounds +1%/day
    assert bool(cont.loc[6, "valid_contract"]) and bool(cont.loc[9, "valid_contract"])
    assert cont.loc[6, "segment"] > cont.loc[5, "segment"]
    assert cont.loc[6, "index_close"] == pytest.approx(100.0)
    assert cont.loc[7, "index_close"] == pytest.approx(101.0)
    assert (cache_dir / "RTYH2020" / "latest.json").is_file()

    # Second run reuses cached RTYH2020 without re-fetching it
    fetch_calls.clear()
    nq_context_mod._sync_peer_continuous(
        "RTY",
        "CME_MINI:RTY1!",
        "CME_MINI:RTY",
        syn_dates[0],
        syn_dates[-1],
        tmp_path / "raw2",
        cache_dir,
    )
    assert "CME_MINI:RTYH2020" not in fetch_calls

    # 5) _sync_peer_continuous across a validated dated-contract roll removes raw roll gap
    roll_dates = pd.bdate_range("2020-03-10", periods=6).strftime("%Y-%m-%d").tolist()
    roll_avail = [f"{d}T22:00:00+00:00" for d in roll_dates]
    h_closes = [3000.0, 3030.0, 3060.3, 3090.903, 3121.81203, 3153.0301503]  # +1%/day
    m_closes = [c * 1.08 for c in h_closes]  # +8% roll basis above H contract, also +1%/day
    # Main continuous rolls from ESH2020 -> ESM2020 on day 3 (raw close jumps ~9.08%)
    main_roll_closes = h_closes[:3] + m_closes[3:]

    def _mk_bars(sym: str, px_list: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": roll_dates,
                "symbol": sym,
                "open": px_list,
                "high": [p * 1.005 for p in px_list],
                "low": [p * 0.995 for p in px_list],
                "close": px_list,
                "volume": 5000.0,
                "available_at": roll_avail,
                "complete": True,
            }
        )

    def _fake_roll_fetch(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        if symbol == "CME_MINI:ES1!":
            return _mk_bars(symbol, main_roll_closes), {"symbol": symbol}, {"request": {"settlement-as-close": settlement_as_close}}
        if symbol == "CME_MINI:ESH2020":
            return _mk_bars(symbol, h_closes), {"symbol": symbol}, {"request": {"settlement-as-close": settlement_as_close}, "requested_end": str(end)}
        if symbol == "CME_MINI:ESM2020":
            return _mk_bars(symbol, m_closes), {"symbol": symbol}, {"request": {"settlement-as-close": settlement_as_close}, "requested_end": str(end)}
        raise RuntimeError(f"No contract {symbol}")

    monkeypatch.setattr(market_mod, "fetch_retry", _fake_roll_fetch)
    roll_cont = nq_context_mod._sync_peer_continuous(
        "ES",
        "CME_MINI:ES1!",
        "CME_MINI:ES",
        roll_dates[0],
        roll_dates[-1],
        tmp_path / "raw_roll",
        tmp_path / "peer_contracts_roll",
    )
    assert roll_cont["valid_contract"].all()
    assert bool(roll_cont.loc[3, "roll"]) is True
    assert (roll_cont["segment"] == 0).all()
    assert roll_cont.loc[3, "return"] == pytest.approx(0.01, abs=1e-9)
    assert roll_cont.loc[5, "index_close"] == pytest.approx(100.0 * (1.01 ** 5), abs=1e-7)


def test_sync_nq_context_versioned_carry_forward_and_required_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import json

    market = _synthetic_market(n=25, seed=99)
    avail_ts = (pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    cboe_dates = pd.to_datetime(market["date"]).dt.strftime("%m/%d/%Y")

    csv_payloads: dict[str, bytes] = {}
    for col, fname, pref_cols in (*nq_context_mod._CSV_SERIES_SPECS, *nq_context_mod._AUX_CSV_SERIES_SPECS):
        is_fred = fname in nq_context_mod.FRED_URLS
        date_col = "observation_date" if is_fred else "DATE"
        d_vals = market["date"] if is_fred else cboe_dates
        val_col = pref_cols[0]
        df = pd.DataFrame({date_col: d_vals, val_col: np.linspace(15.0, 25.0, len(market))})
        csv_payloads[fname] = df.to_csv(index=False).encode("utf-8")

    url_to_fname = {url: fname for fname, url in {**nq_context_mod.CBOE_URLS, **nq_context_mod.FRED_URLS}.items()}

    def _make_tv_frame(symbol: str, base_px: float = 100.0) -> pd.DataFrame:
        px = np.linspace(base_px, base_px * 1.1, len(market))
        return pd.DataFrame(
            {
                "date": market["date"],
                "symbol": symbol,
                "open": px * 0.999,
                "high": px * 1.005,
                "low": px * 0.995,
                "close": px,
                "volume": 10_000.0,
                "available_at": avail_ts,
                "complete": True,
            }
        )

    failing_sources: set[str] = set()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=15.0):
        fname = url_to_fname[req.full_url]
        if fname in failing_sources:
            raise OSError(f"simulated outage for {fname}")
        return _FakeResp(csv_payloads[fname])

    def _fake_fetch_retry(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        fname = next(f for f, s in TV_SYMBOLS.items() if s == symbol)
        if fname in failing_sources:
            raise RuntimeError(f"simulated tv outage for {fname}")
        return _make_tv_frame(symbol), {"symbol": symbol}, {"request": {"settlement-as-close": settlement_as_close}}

    class _FakeProject:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.data = root / "data"
            self.registered: list[tuple] = []

        def register_experiment(self, run_id, kind, status, summary, directory) -> None:
            self.registered.append((run_id, kind, status, summary, Path(directory)))

    monkeypatch.setattr(nq_context_mod, "urlopen", _fake_urlopen)
    monkeypatch.setattr(market_mod, "fetch_retry", _fake_fetch_retry)
    empty_legacy = tmp_path / "empty_legacy"
    empty_legacy.mkdir()
    monkeypatch.setattr(nq_context_mod, "_LEGACY_CACHE_DIR", empty_legacy)

    proj = _FakeProject(tmp_path / "proj1")
    ctx_base = proj.data / "context"

    # 1) Full healthy sync creates immutable snapshot + latest/ + latest.json + experiment registration
    res1 = sync_nq_context(proj, start="2020-01-01", end="2020-02-05", use_peer_contracts=False)
    snap1_dir = ctx_base / "snapshots" / res1["snapshot_id"]
    assert snap1_dir.is_dir()
    assert (snap1_dir / "manifest.json").is_file()
    assert (ctx_base / "latest" / "manifest.json").is_file()
    latest_ptr1 = json.loads((ctx_base / "latest.json").read_text())
    assert latest_ptr1["snapshot_id"] == res1["snapshot_id"]
    assert set(REQUIRED_CONTEXT_FILES).issubset(latest_ptr1["files"].keys())
    assert len(proj.registered) == 1 and proj.registered[0][1] == "context_sync"

    snap1_manifest_bytes = (snap1_dir / "manifest.json").read_bytes()

    # 2) Single-source outage carries forward from latest/ and promotes new immutable snapshot
    failing_sources.add("tv_ym.parquet")
    res2 = sync_nq_context(proj, start="2020-01-01", end="2020-02-05", use_peer_contracts=False)
    assert res2["snapshot_id"] != res1["snapshot_id"]
    assert "tv_ym.parquet" in res2["failed"]
    assert "tv_ym.parquet" in res2["carried_forward_sources"]
    assert (ctx_base / "snapshots" / res2["snapshot_id"] / "tv_ym.parquet").is_file()
    assert json.loads((ctx_base / "latest.json").read_text())["snapshot_id"] == res2["snapshot_id"]
    # Previous snapshot remains completely immutable
    assert (snap1_dir / "manifest.json").read_bytes() == snap1_manifest_bytes

    # 3) Missing required source with no fallback raises RuntimeError and NEVER pollutes latest
    proj2 = _FakeProject(tmp_path / "proj2")
    ctx_base2 = proj2.data / "context"
    sentinel_latest = ctx_base2 / "latest"
    sentinel_latest.mkdir(parents=True)
    (sentinel_latest / "sentinel.txt").write_text("keep-me")
    sentinel_ptr = {"snapshot_id": "previous-good"}
    (ctx_base2 / "latest.json").write_text(json.dumps(sentinel_ptr))

    failing_sources.clear()
    failing_sources.add("tv_es.parquet")
    with pytest.raises(RuntimeError, match="Required NQ context sources unavailable"):
        sync_nq_context(proj2, start="2020-01-01", end="2020-02-05", use_peer_contracts=False)

    # Failed snapshot wrote manifest.json, but latest/ and latest.json remain untouched
    failed_snaps = list((ctx_base2 / "snapshots").iterdir())
    assert len(failed_snaps) == 1
    failed_manifest = json.loads((failed_snaps[0] / "manifest.json").read_text())
    assert "tv_es.parquet" in failed_manifest["missing_required"]
    assert (sentinel_latest / "sentinel.txt").read_text() == "keep-me"
    assert json.loads((ctx_base2 / "latest.json").read_text()) == sentinel_ptr
    assert proj2.registered == []

    # 4) First-migration legacy .cache seeding works when latest/ lacks a failing source
    seeded_legacy = tmp_path / "seeded_legacy"
    seeded_legacy.mkdir()
    _make_tv_frame("CME_MINI:ES1!").to_parquet(seeded_legacy / "tv_es.parquet", index=False)
    monkeypatch.setattr(nq_context_mod, "_LEGACY_CACHE_DIR", seeded_legacy)
    proj3 = _FakeProject(tmp_path / "proj3")
    res3 = sync_nq_context(proj3, start="2020-01-01", end="2020-02-05", use_peer_contracts=False)
    assert "tv_es.parquet" in res3["seeded_from_legacy_cache"]
    assert (proj3.data / "context" / "latest" / "tv_es.parquet").is_file()

    # 5) Explicit context_dir writes directly + manifest.json and still enforces REQUIRED_CONTEXT_FILES
    explicit_dir = tmp_path / "explicit_ctx"
    failing_sources.clear()
    res_exp = sync_nq_context(context_dir=explicit_dir, start="2020-01-01", end="2020-02-05", use_peer_contracts=False)
    assert (explicit_dir / "manifest.json").is_file()
    assert not (explicit_dir / "latest.json").exists()
    assert set(REQUIRED_CONTEXT_FILES).issubset(res_exp["files"].keys())

    explicit_fail_dir = tmp_path / "explicit_fail"
    failing_sources.add("vix.csv")
    with pytest.raises(RuntimeError, match="Required NQ context sources unavailable"):
        sync_nq_context(context_dir=explicit_fail_dir, start="2020-01-01", end="2020-02-05", use_peer_contracts=False)
    assert (explicit_fail_dir / "manifest.json").is_file()


def test_check_context_freshness(tmp_path: Path) -> None:
    market = _synthetic_market(n=30, start="2020-01-02")
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)

    # 1) Empty market_df returns fresh=True empty summary
    empty_res = check_context_freshness(market.iloc[0:0], context_dir=tmp_path)
    assert empty_res == {"fresh": True, "effective_date": None, "missing_sources": [], "stale_sources": {}}

    # 2) All 8 core sources fresh (vxn uses newer of vxn_cboe vs tv_vxn)
    fresh_dir = tmp_path / "fresh"
    _write_synthetic_context(fresh_dir, market["date"])
    # Make tv_vxn stale by 15 rows while vxn_cboe remains current -> vxn must still be fresh
    tv_vxn = pd.read_parquet(fresh_dir / "tv_vxn.parquet").iloc[:-15]
    tv_vxn.to_parquet(fresh_dir / "tv_vxn.parquet", index=False)
    res_fresh = check_context_freshness(market, context_dir=fresh_dir)
    assert res_fresh["fresh"] is True
    assert res_fresh["effective_date"] == str(market["date"].iloc[-1])
    assert res_fresh["missing_sources"] == []
    assert res_fresh["stale_sources"] == {}

    # 3) Lag > 5 trading sessions (vix ends 6 trading days before effective_date)
    lag_sess_dir = tmp_path / "lag_sessions"
    _write_synthetic_context(lag_sess_dir, market["date"])
    vix_df = pd.read_csv(lag_sess_dir / "vix.csv").iloc[:-6]
    vix_df.to_csv(lag_sess_dir / "vix.csv", index=False)
    res_sess = check_context_freshness(market, context_dir=lag_sess_dir, max_lag_sessions=5, max_calendar_days=20)
    assert res_sess["fresh"] is False
    assert res_sess["missing_sources"] == []
    assert set(res_sess["stale_sources"].keys()) == {"vix"}
    assert res_sess["stale_sources"]["vix"]["lag_sessions"] == 6
    assert res_sess["stale_sources"]["vix"]["last_date"] == str(market["date"].iloc[-7])

    # 4) Lag > 10 calendar days with <= 5 trading sessions (e.g. long market halt)
    gap_dates = list(pd.bdate_range("2020-01-02", periods=10).strftime("%Y-%m-%d")) + ["2020-01-29", "2020-01-30"]
    gap_market = _synthetic_market(n=len(gap_dates))
    gap_market["date"] = gap_dates
    lag_cal_dir = tmp_path / "lag_calendar"
    _write_synthetic_context(lag_cal_dir, gap_market["date"])
    # Truncate hy_oas by 2 sessions: last_date = 2020-01-15, effective_date = 2020-01-30 -> 2 sessions, 15 calendar days
    hy_df = pd.read_csv(lag_cal_dir / "hy_oas.csv").iloc[:-2]
    hy_df.to_csv(lag_cal_dir / "hy_oas.csv", index=False)
    res_cal = check_context_freshness(gap_market, context_dir=lag_cal_dir, max_lag_sessions=5, max_calendar_days=10)
    assert res_cal["fresh"] is False
    assert set(res_cal["stale_sources"].keys()) == {"hy_oas"}
    assert res_cal["stale_sources"]["hy_oas"]["lag_sessions"] == 2
    assert res_cal["stale_sources"]["hy_oas"]["lag_calendar_days"] == 15

    # 5) Missing sources & available_at cutoff gating
    miss_dir = tmp_path / "missing_and_gated"
    _write_synthetic_context(miss_dir, market["date"])
    (miss_dir / "tv_us02y.parquet").unlink()
    # vix3m only has dates strictly AFTER effective_date -> treated as missing
    pd.DataFrame({"DATE": ["12/31/2099"], "CLOSE": [20.0]}).to_csv(miss_dir / "vix3m.csv", index=False)
    # tv_es has last 7 rows published AFTER market_df's final available_at cutoff -> stale by 7 sessions
    es_df = pd.read_parquet(miss_dir / "tv_es.parquet")
    es_avail = pd.to_datetime(es_df["date"], utc=True) + pd.Timedelta(hours=20)
    es_avail.iloc[-7:] = market["available_at"].iloc[-1] + pd.Timedelta(hours=2)
    es_df["available_at"] = es_avail.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    es_df.to_parquet(miss_dir / "tv_es.parquet", index=False)

    res_miss = check_context_freshness(market, context_dir=miss_dir)
    assert res_miss["fresh"] is False
    assert set(res_miss["missing_sources"]) == {"vix3m", "tv_us02y"}
    assert set(res_miss["stale_sources"].keys()) == {"tv_es"}
    assert res_miss["stale_sources"]["tv_es"]["lag_sessions"] == 7


def test_update_market_sync_context_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from violet_nas_preview_gen.project import Project

    proj = Project(tmp_path)
    snap_dir = proj.data / "snapshots" / "snap1"
    snap_dir.mkdir(parents=True)
    bars = _synthetic_market(n=10)
    bars["available_at"] = (pd.to_datetime(bars["date"], utc=True) + pd.Timedelta(hours=22)).dt.strftime(
        "%Y-%m-%dT%H:%M:%S+00:00"
    )
    bars["complete"] = True
    bars.to_parquet(snap_dir / "bars.parquet", index=False)
    cont_path = proj.data / "derived" / "v1" / "continuous.parquet"
    cont_path.parent.mkdir(parents=True)
    bars.to_parquet(cont_path, index=False)

    monkeypatch.setattr(
        market_mod,
        "sync",
        lambda *a, **kw: {
            "id": "snap1",
            "price_basis": "last_trade",
            "first_date": bars["date"].iloc[0],
            "last_date": bars["date"].iloc[-1],
            "rows": len(bars),
            "revised_dates": [],
            "removed_dates": [],
        },
    )
    monkeypatch.setattr(market_mod, "download_contracts", lambda *a, **kw: {"paths": [], "failures": []})
    monkeypatch.setattr(
        market_mod,
        "prepare_market",
        lambda *a, **kw: (cont_path, {"matched_rows": len(bars), "unmatched_dates": [], "rolls": 0}),
    )

    sync_calls: list[dict] = []

    def _fake_sync_nq_context(project=None, **kwargs):
        sync_calls.append({"project": project, **kwargs})
        return {"snapshot_id": "ctx1", "ok_count": 14}

    monkeypatch.setattr(nq_context_mod, "sync_nq_context", _fake_sync_nq_context)

    res_disabled = market_mod.update_market(proj, start="2020-01-01", end="2020-01-20", sync_context=False)
    assert res_disabled["context_sync"] is None
    assert sync_calls == []

    res_enabled = market_mod.update_market(
        proj,
        start="2020-01-01",
        end="2020-01-20",
        full=True,
        settlement_as_close=True,
        sync_context=True,
    )
    assert res_enabled["context_sync"] == {"snapshot_id": "ctx1", "ok_count": 14}
    assert len(sync_calls) == 1
    assert sync_calls[0]["project"] is proj
    assert sync_calls[0]["refresh_peer_contracts"] is True
    assert sync_calls[0]["settlement_as_close"] is True


def test_sync_nq_context_rejects_corrupt_html_or_incomplete_bars_and_baa10y_splice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import json
    from violet_nas_preview_gen.project import Project

    market = _synthetic_market(n=90, seed=314)
    avail_ts = (pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    cboe_dates = pd.to_datetime(market["date"]).dt.strftime("%m/%d/%Y")

    csv_payloads: dict[str, bytes] = {}
    for _col, fname, pref_cols in (*nq_context_mod._CSV_SERIES_SPECS, *nq_context_mod._AUX_CSV_SERIES_SPECS):
        is_fred = fname in nq_context_mod.FRED_URLS
        df = pd.DataFrame(
            {
                "observation_date" if is_fred else "DATE": market["date"] if is_fred else cboe_dates,
                pref_cols[0]: np.linspace(2.0, 5.0, len(market)),
            }
        )
        csv_payloads[fname] = df.to_csv(index=False).encode("utf-8")

    url_to_fname = {url: fname for fname, url in {**nq_context_mod.CBOE_URLS, **nq_context_mod.FRED_URLS}.items()}
    corrupt_csv: set[str] = set()
    incomplete_tv: set[str] = set()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=15.0):
        fname = url_to_fname[req.full_url]
        if fname in corrupt_csv:
            return _FakeResp(b"<html><body>Rate limit maintenance page</body></html>")
        return _FakeResp(csv_payloads[fname])

    def _fake_fetch_retry(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        fname = next(f for f, s in TV_SYMBOLS.items() if s == symbol)
        px = np.linspace(100.0, 120.0, len(market))
        df = pd.DataFrame(
            {
                "date": market["date"],
                "symbol": symbol,
                "open": px,
                "high": px * 1.01,
                "low": px * 0.99,
                "close": px,
                "volume": 1000.0,
                "available_at": avail_ts,
                "complete": fname not in incomplete_tv,
            }
        )
        return df, {"symbol": symbol}, {"request": {}}

    monkeypatch.setattr(nq_context_mod, "urlopen", _fake_urlopen)
    monkeypatch.setattr(market_mod, "fetch_retry", _fake_fetch_retry)

    proj = Project(tmp_path / "hermetic_proj")
    res_good = sync_nq_context(proj, start="2020-01-01", end="2020-05-10", use_peer_contracts=False)
    assert (proj.data / "context" / "latest").is_symlink()
    good_vix_sha = res_good["files"]["vix.csv"]["sha256"]
    good_vxn_sha = res_good["files"]["tv_vxn.parquet"]["sha256"]

    # Corrupt HTTP-200 HTML for vix.csv and all-incomplete bars for tv_vxn.parquet MUST carry forward
    corrupt_csv.add("vix.csv")
    incomplete_tv.add("tv_vxn.parquet")
    res_rescued = sync_nq_context(proj, start="2020-01-01", end="2020-05-10", use_peer_contracts=False)
    assert "vix.csv" in res_rescued["failed"] and "vix.csv" in res_rescued["carried_forward_sources"]
    assert "tv_vxn.parquet" in res_rescued["failed"] and "tv_vxn.parquet" in res_rescued["carried_forward_sources"]
    assert res_rescued["files"]["vix.csv"]["sha256"] == good_vix_sha
    assert res_rescued["files"]["tv_vxn.parquet"]["sha256"] == good_vxn_sha
    latest_ptr = json.loads((proj.data / "context" / "latest.json").read_text())
    assert latest_ptr["snapshot_id"] == res_rescued["snapshot_id"]

    # Verify baa10y seamlessly back-fills pre-2024 hy_oas_chg20_l1 and hy_oas_z60_l1 without splice jump
    splice_dir = tmp_path / "splice_ctx"
    _write_synthetic_context(splice_dir, market["date"], seed=314)
    # Truncate hy_oas.csv to only the last 10 rows while baa10y.csv covers all 90 rows
    hy_full = pd.read_csv(splice_dir / "hy_oas.csv")
    hy_full.iloc[-10:].to_csv(splice_dir / "hy_oas.csv", index=False)
    pd.DataFrame({"observation_date": market["date"], "BAA10Y": np.linspace(1.5, 2.4, len(market))}).to_csv(
        splice_dir / "baa10y.csv", index=False
    )
    feats = build_nq_context_features(market, context_dir=splice_dir)
    assert feats["hy_oas_chg20_l1"].iloc[25:80].notna().all()
    assert feats["hy_oas_z60_l1"].iloc[65:].notna().all()


def test_sync_nq_context_incremental_tv_fetch_and_snapshot_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import json
    import violet_nas_preview_gen.market as market_mod

    market = _synthetic_market(n=45, seed=411)
    avail_ts = (pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)).dt.strftime(
        "%Y-%m-%dT%H:%M:%S+00:00"
    )
    cboe_dates = pd.to_datetime(market["date"]).dt.strftime("%m/%d/%Y")

    csv_payloads: dict[str, bytes] = {}
    for _col, fname, pref_cols in (*nq_context_mod._CSV_SERIES_SPECS, *nq_context_mod._AUX_CSV_SERIES_SPECS):
        is_fred = fname in nq_context_mod.FRED_URLS
        date_col = "observation_date" if is_fred else "DATE"
        d_vals = market["date"] if is_fred else cboe_dates
        df = pd.DataFrame({date_col: d_vals, pref_cols[0]: np.linspace(12.0, 22.0, len(market))})
        csv_payloads[fname] = df.to_csv(index=False).encode("utf-8")

    url_to_fname = {url: fname for fname, url in {**nq_context_mod.CBOE_URLS, **nq_context_mod.FRED_URLS}.items()}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        nq_context_mod,
        "urlopen",
        lambda req, timeout=15.0: _FakeResp(csv_payloads[url_to_fname[req.full_url]]),
    )
    empty_legacy = tmp_path / "empty_legacy_inc"
    empty_legacy.mkdir()
    monkeypatch.setattr(nq_context_mod, "_LEGACY_CACHE_DIR", empty_legacy)

    tv_calls: list[tuple[str, str, str, int]] = []

    def _fake_fetch_retry(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        tv_calls.append((symbol, str(start), str(end), int(initial_bars)))
        sub = market.loc[(market["date"] >= str(start)) & (market["date"] <= str(end))].reset_index(drop=True)
        px = np.linspace(100.0, 110.0, len(sub))
        frame = pd.DataFrame(
            {
                "date": sub["date"],
                "symbol": symbol,
                "open": px,
                "high": px * 1.005,
                "low": px * 0.995,
                "close": px,
                "volume": 5000.0,
                "available_at": avail_ts.loc[sub.index].reset_index(drop=True),
                "complete": True,
            }
        )
        return frame, {"symbol": symbol}, {"request": {"settlement-as-close": settlement_as_close}}

    monkeypatch.setattr(market_mod, "fetch_retry", _fake_fetch_retry)

    class _FakeProject:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.data = root / "data"

    proj = _FakeProject(tmp_path / "proj_inc")
    end_1 = str(market["date"].iloc[35])
    end_2 = str(market["date"].iloc[40])
    end_3 = str(market["date"].iloc[44])

    # Run 1: initial full sync uses initial_bars=8000
    r1 = sync_nq_context(proj, start="2020-01-01", end=end_1, use_peer_contracts=False, retain_snapshots=2)
    assert all(ib == 8000 for _s, _st, _en, ib in tv_calls)

    # Run 2: incremental sync uses initial_bars=120 overlap window and preserves full 41-row history
    tv_calls.clear()
    r2 = sync_nq_context(proj, start="2020-01-01", end=end_2, use_peer_contracts=False, retain_snapshots=2)
    assert all(ib == 120 for _s, _st, _en, ib in tv_calls)
    assert r2["sources"]["tv_vxn.parquet"]["rows"] == 41

    # Run 3: retain_snapshots=2 prunes r1 while keeping r2 and r3 (and latest symlink valid)
    r3 = sync_nq_context(proj, start="2020-01-01", end=end_3, use_peer_contracts=False, retain_snapshots=2)
    assert r1["snapshot_id"] in r3["pruned_snapshots"]
    remaining = sorted(p.name for p in (proj.data / "context" / "snapshots").iterdir() if p.is_dir())
    assert remaining == sorted([r2["snapshot_id"], r3["snapshot_id"]])
    assert (proj.data / "context" / "latest").resolve().name == r3["snapshot_id"]


def _write_synthetic_macro_breadth(ctx_dir: Path, dates: pd.Series, seed: int = 8801) -> None:
    """Write weekly Wednesday FRED WALCL/WTREGEN (Millions USD), daily RRP (Billions USD), and NDXE/NDX/SOX."""
    ctx_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(dates)
    dt = pd.to_datetime(dates)
    iso_dates = dt.dt.strftime("%Y-%m-%d")

    # Weekly Wednesday observations for WALCL (Millions USD) and WTREGEN (Millions USD)
    wed_dates = pd.date_range(dt.iloc[0] - pd.Timedelta(days=14), dt.iloc[-1], freq="W-WED")
    n_wed = len(wed_dates)
    walcl_m = 7_000_000.0 + np.cumsum(rng.normal(2_500.0, 28_000.0, n_wed))  # ~7T in millions USD
    tga_m = np.clip(750_000.0 + np.cumsum(rng.normal(0.0, 22_000.0, n_wed)), 150_000.0, 1_500_000.0)
    pd.DataFrame({"observation_date": wed_dates.strftime("%Y-%m-%d"), "WALCL": walcl_m}).to_csv(
        ctx_dir / "fed_walcl.csv", index=False
    )
    pd.DataFrame({"observation_date": wed_dates.strftime("%Y-%m-%d"), "WTREGEN": tga_m}).to_csv(
        ctx_dir / "fed_tga.csv", index=False
    )

    # Daily RRPONTSYD in Billions USD
    rrp_bn = np.clip(350.0 + np.cumsum(rng.normal(0.0, 12.0, n)), 5.0, 2500.0)
    pd.DataFrame({"observation_date": iso_dates, "RRPONTSYD": rrp_bn}).to_csv(
        ctx_dir / "fed_rrp.csv", index=False
    )

    def _idx_parquet(symbol: str, closes: np.ndarray, fname: str) -> None:
        pd.DataFrame(
            {
                "date": iso_dates,
                "symbol": symbol,
                "open": closes * 0.999,
                "high": closes * 1.005,
                "low": closes * 0.995,
                "close": closes,
                "volume": 0.0,
                "available_at": (dt + pd.Timedelta(hours=22)).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                "complete": True,
            }
        ).to_parquet(ctx_dir / fname, index=False)

    ndx = 18_000.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, n)))
    ndxe = 7_500.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.010, n)))
    sox = 5_000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.016, n)))
    _idx_parquet("NASDAQ:NDXE", ndxe, "tv_ndxe.parquet")
    _idx_parquet("NASDAQ:NDX", ndx, "tv_ndx.parquet")
    _idx_parquet("NASDAQ:SOX", sox, "tv_sox.parquet")


def test_macro_breadth_fred_unit_normalization_and_exact_formulas(tmp_path: Path) -> None:
    """Verify exact FRED unit normalization (WALCL/1000 - WTREGEN/1000 - RRPONTSYD) and breadth/semi formulas."""
    market = _synthetic_market(n=340, start="2020-01-02", seed=8801)
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)
    _write_synthetic_macro_breadth(tmp_path, market["date"], seed=8801)

    feats = build_nq_macro_breadth_features(market, context_dir=tmp_path)
    assert tuple(feats.columns) == NQ_MACRO_BREADTH_FEATURES
    assert len(feats) == len(market)
    # After 252-day z-score warmup + 20-day diff + Lag-1, all 7 features must be finite on the tail
    tail = feats.tail(30)
    assert tail.notna().all().all(), tail.isna().sum().to_dict()

    # Exact unit-normalization check: constant WALCL=7,000,000M ($7000B), TGA=500,000M ($500B) -> WALCL-TGA=$6500B.
    # Step RRPONTSYD from 500B (net_liq = 6000B) to 1100B (net_liq = 5400B) -> log(5400/6000) = log(0.9).
    unit_dir = tmp_path / "unit_check"
    unit_dir.mkdir()
    dt = pd.to_datetime(market["date"])
    wed_dates = pd.date_range(dt.iloc[0] - pd.Timedelta(days=14), dt.iloc[-1], freq="W-WED")
    pd.DataFrame({"observation_date": wed_dates.strftime("%Y-%m-%d"), "WALCL": 7_000_000.0}).to_csv(
        unit_dir / "walcl.csv", index=False
    )
    pd.DataFrame({"observation_date": wed_dates.strftime("%Y-%m-%d"), "WTREGEN": 500_000.0}).to_csv(
        unit_dir / "wtregen.csv", index=False
    )
    rrp_vals = np.where(np.arange(len(market)) < 40, 500.0, 1100.0)
    pd.DataFrame({"observation_date": market["date"], "RRPONTSYD": rrp_vals}).to_csv(
        unit_dir / "rrpontsyd.csv", index=False
    )
    # Also verify vendor-neutral ETF aliases qqqe.csv / qqq.csv / smh.csv work seamlessly
    idx_n = len(market)
    pd.DataFrame({"Date": market["date"], "Close": 100.0 * (1.002 ** np.arange(idx_n))}).to_csv(
        unit_dir / "qqqe.csv", index=False
    )
    pd.DataFrame({"Date": market["date"], "Close": 100.0 * (1.001 ** np.arange(idx_n))}).to_csv(
        unit_dir / "qqq.csv", index=False
    )
    pd.DataFrame({"Date": market["date"], "Close": 100.0 * (1.003 ** np.arange(idx_n))}).to_csv(
        unit_dir / "smh.csv", index=False
    )

    u_feats = build_nq_macro_breadth_features(market, context_dir=unit_dir)
    # Row 40 still observes t-1=39 (RRP=500 -> net_liq=6000 -> chg20=0.0); row 41 observes t-1=40 (RRP=1100 -> 5400)
    assert u_feats.loc[40, "net_liq_chg20_l1"] == pytest.approx(0.0, abs=1e-12)
    assert u_feats.loc[41, "net_liq_chg20_l1"] == pytest.approx(np.log(5400.0 / 6000.0), rel=1e-10)
    # Acceleration on row 41: chg20(41) - chg20(21) = log(0.9) - 0.0
    assert u_feats.loc[41, "net_liq_accel20_l1"] == pytest.approx(np.log(5400.0 / 6000.0), rel=1e-10)
    # Breadth log return of constant geometric ratio (1.002/1.001)^20 -> accel is exactly 0.0
    expected_eq_cap_20 = 20.0 * np.log(1.002 / 1.001)
    assert u_feats.loc[45, "breadth_eq_cap_ret20_l1"] == pytest.approx(expected_eq_cap_20, rel=1e-10)
    assert u_feats.loc[45, "breadth_eq_cap_accel_l1"] == pytest.approx(0.0, abs=1e-12)
    expected_semi_20 = 20.0 * np.log(1.003 / 1.001)
    assert u_feats.loc[45, "semi_lead_ret20_l1"] == pytest.approx(expected_semi_20, rel=1e-10)


@pytest.mark.parametrize("with_avail_col", [True, False])
def test_weekly_macro_pit_release_lag_and_future_mutation_invariance(
    tmp_path: Path, with_avail_col: bool
) -> None:
    """Weekly H.4.1 WALCL/WTREGEN must never leak before Thursday-close/Friday release + Lag-1."""
    market = _synthetic_market(n=340, start="2020-01-02", seed=9901)
    if with_avail_col:
        market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)

    base_dir = tmp_path / f"base_{with_avail_col}"
    mut_dir = tmp_path / f"mut_{with_avail_col}"
    _write_synthetic_macro_breadth(base_dir, market["date"], seed=9901)
    _write_synthetic_macro_breadth(mut_dir, market["date"], seed=9901)

    # Pick a full Mon-Fri week around index 280 -> locate Wednesday, Thursday, Friday, next Monday
    dt = pd.to_datetime(market["date"])
    wed_candidates = [
        i for i in range(270, 310)
        if dt.iloc[i].weekday() == 2
        and dt.iloc[i + 1].weekday() == 3
        and dt.iloc[i + 2].weekday() == 4
        and dt.iloc[i + 3].weekday() == 0
    ]
    t_wed = wed_candidates[0]
    t_thu, t_fri, t_mon = t_wed + 1, t_wed + 2, t_wed + 3
    wed_iso = str(market["date"].iloc[t_wed])

    base_feats = build_nq_macro_breadth_features(market, context_dir=base_dir)
    # Thursday (6 sessions after prior Wednesday) must NOT drop to NaN
    assert np.isfinite(base_feats.loc[t_thu, "net_liq_chg20_l1"])
    assert np.isfinite(base_feats.loc[t_fri, "net_liq_chg20_l1"])

    # Shock Wednesday WALCL & WTREGEN (and all later weeks) by huge amounts
    walcl_df = pd.read_csv(mut_dir / "fed_walcl.csv")
    walcl_df.loc[walcl_df["observation_date"] >= wed_iso, "WALCL"] *= 1.35
    walcl_df.to_csv(mut_dir / "fed_walcl.csv", index=False)

    tga_df = pd.read_csv(mut_dir / "fed_tga.csv")
    tga_df.loc[tga_df["observation_date"] >= wed_iso, "WTREGEN"] *= 0.50
    tga_df.to_csv(mut_dir / "fed_tga.csv", index=False)

    mut_feats = build_nq_macro_breadth_features(market, context_dir=mut_dir)

    # Wed (t_wed), Thu (t_thu), AND Fri (t_fri, due to Lag-1 after Fri publication) MUST be 0-ULP invariant!
    pd.testing.assert_frame_equal(
        base_feats.iloc[: t_fri + 1],
        mut_feats.iloc[: t_fri + 1],
        check_exact=True,
    )
    # Monday (t_mon) MUST reflect the Wednesday release (non-vacuous check)
    assert not np.isclose(base_feats.loc[t_mon, "net_liq_chg20_l1"], mut_feats.loc[t_mon, "net_liq_chg20_l1"])

    # Prefix invariance through t_mon
    prefix_feats = build_nq_macro_breadth_features(market.iloc[: t_mon + 1], context_dir=base_dir)
    pd.testing.assert_frame_equal(base_feats.iloc[: t_mon + 1], prefix_feats, check_exact=True)

    # Same-day mutation of daily NDXE / NDX / SOX / RRP at t_wed leaves 0..t_wed invariant and changes t_thu
    daily_mut_dir = tmp_path / f"daily_mut_{with_avail_col}"
    _write_synthetic_macro_breadth(daily_mut_dir, market["date"], seed=9901)
    for pq in ("tv_ndxe.parquet", "tv_ndx.parquet", "tv_sox.parquet"):
        p_df = pd.read_parquet(daily_mut_dir / pq)
        p_df.loc[t_wed, "close"] *= 1.40 if pq != "tv_ndx.parquet" else 0.90
        p_df.to_parquet(daily_mut_dir / pq, index=False)
    rrp_df = pd.read_csv(daily_mut_dir / "fed_rrp.csv")
    rrp_df.loc[t_wed, "RRPONTSYD"] += 900.0
    rrp_df.to_csv(daily_mut_dir / "fed_rrp.csv", index=False)

    daily_mut_feats = build_nq_macro_breadth_features(market, context_dir=daily_mut_dir)
    pd.testing.assert_frame_equal(
        base_feats.iloc[: t_wed + 1],
        daily_mut_feats.iloc[: t_wed + 1],
        check_exact=True,
    )
    for col in ("net_liq_chg20_l1", "breadth_eq_cap_ret20_l1", "semi_lead_ret20_l1"):
        assert not np.isclose(base_feats.loc[t_thu, col], daily_mut_feats.loc[t_thu, col])


def test_optional_micro_dealer_features_pit_alignment_and_graceful_degradation(tmp_path: Path) -> None:
    """Optional macro/breadth and Phase-3 micro/dealer loaders degrade cleanly to NaN and enforce Lag-1 PIT."""
    market = _synthetic_market(n=60, start="2020-01-02", seed=5150)
    market["available_at"] = pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)

    # 1) Missing/empty directories gracefully return all-NaN columns
    for missing in (tmp_path / "does_not_exist", tmp_path / "empty"):
        if missing.name == "empty":
            missing.mkdir()
        mb = build_nq_macro_breadth_features(market, context_dir=missing)
        assert tuple(mb.columns) == NQ_MACRO_BREADTH_FEATURES
        assert mb.isna().all().all()

        md = load_optional_micro_dealer_features(market, context_dir=missing)
        assert tuple(md.columns) == OPTIONAL_MICRO_DEALER_FEATURES
        assert md.isna().all().all()

    # Empty market_df never crashes
    assert build_nq_macro_breadth_features(market.iloc[0:0], context_dir=tmp_path).empty
    assert load_optional_micro_dealer_features(market.iloc[0:0], context_dir=tmp_path).empty

    # 2) Present intraday_summary.csv & dealer_flow.parquet align causally with strict Lag-1 + available_at gating
    opt_dir = tmp_path / "with_optional"
    opt_dir.mkdir()
    avail_iso = market["available_at"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    intraday = pd.DataFrame(
        {
            "date": market["date"],
            "overnight_ret": np.linspace(-0.005, 0.005, len(market)),
            "rth_ret": np.linspace(-0.01, 0.01, len(market)),
            "first30m_ret": np.linspace(-0.003, 0.003, len(market)),
            "last60m_ret": np.linspace(-0.004, 0.008, len(market)),
            "ofi_ratio": np.linspace(-0.4, 0.6, len(market)),
            "volume_imbalance": np.linspace(-0.3, 0.5, len(market)),
            "available_at": avail_iso,
        }
    )
    dealer = pd.DataFrame(
        {
            "date": market["date"],
            "net_gex": np.linspace(-2.0e9, 3.0e9, len(market)),
            "zero_dte_skew": np.linspace(0.05, 0.45, len(market)),
            "dealer_vanna": np.linspace(-1.0, 1.0, len(market)),
            "available_at": avail_iso,
        }
    )
    intraday.to_csv(opt_dir / "intraday_summary.csv", index=False)
    dealer.to_parquet(opt_dir / "dealer_flow.parquet", index=False)

    base = load_optional_micro_dealer_features(market, context_dir=opt_dir)
    assert tuple(base.columns) == OPTIONAL_MICRO_DEALER_FEATURES
    assert base.iloc[0].isna().all()
    assert base.iloc[1:].notna().all().all()
    assert base.loc[10, "micro_ofi_l1"] == pytest.approx(intraday.loc[9, "ofi_ratio"])
    assert base.loc[10, "micro_last60m_l1"] == pytest.approx(intraday.loc[9, "last60m_ret"])
    assert base.loc[10, "dealer_net_gex_l1"] == pytest.approx(dealer.loc[9, "net_gex"])
    assert base.loc[10, "dealer_gex_sign_l1"] == pytest.approx(np.sign(dealer.loc[9, "net_gex"]))
    assert base.loc[10, "dealer_zero_dte_skew_l1"] == pytest.approx(dealer.loc[9, "zero_dte_skew"])

    # Mutating row t=30 must leave rows 0..30 completely unchanged and update row 31
    t = 30
    intraday_mut = intraday.copy()
    intraday_mut.loc[t, "ofi_ratio"] = -0.99
    intraday_mut.loc[t, "last60m_ret"] = 0.09
    intraday_mut.to_csv(opt_dir / "intraday_summary.csv", index=False)

    dealer_mut = dealer.copy()
    dealer_mut.loc[t, "net_gex"] = -9.9e9
    dealer_mut.loc[t, "zero_dte_skew"] = 0.99
    dealer_mut.to_parquet(opt_dir / "dealer_flow.parquet", index=False)

    mut = load_optional_micro_dealer_features(market, context_dir=opt_dir)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], mut.iloc[: t + 1], check_exact=True)
    for col in OPTIONAL_MICRO_DEALER_FEATURES:
        assert not np.isclose(base.loc[t + 1, col], mut.loc[t + 1, col])

    # NaT available_at row masks all columns to NaN
    m_nat = market.copy()
    m_nat["available_at"] = m_nat["available_at"].astype("object")
    m_nat.loc[20, "available_at"] = pd.NaT
    nat_md = load_optional_micro_dealer_features(m_nat, context_dir=opt_dir)
    assert nat_md.loc[20].isna().all()
