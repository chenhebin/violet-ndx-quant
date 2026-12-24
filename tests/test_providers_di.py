"""Contract tests for Ports & Adapters, Format Converters, and IoC Dependency Injection."""

from __future__ import annotations

from datetime import date, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen import cli, market, nq_context
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.providers import (
    BarColumnMapping,
    BarFrameConverter,
    CONTEXT_SPECS_BY_KEY,
    CallbackContextAdapter,
    CallbackDealerFlowAdapter,
    CallbackIntradayAdapter,
    CallbackMarketAdapter,
    ContextDataProvider,
    DEALER_FLOW_COLUMNS,
    DEFAULT_PUBLIC_CSV_URLS,
    DEFAULT_TV_INSTRUMENT_MAP,
    DealerFlowColumnMapping,
    DealerFlowConverter,
    INTRADAY_SUMMARY_COLUMNS,
    InstrumentSpec,
    IntradayMicrostructureProvider,
    IntradaySummaryColumnMapping,
    IntradaySummaryConverter,
    LocalDirectoryContextAdapter,
    LocalDirectoryDealerFlowAdapter,
    LocalDirectoryIntradayAdapter,
    LocalDirectoryMarketAdapter,
    MarketDataProvider,
    OptionsDealerFlowProvider,
    ProviderBundle,
    ProviderRegistry,
    RuleBasedCmeCalendar,
    SeriesColumnMapping,
    SeriesFrameConverter,
    TradingViewMarketAdapter,
    WeeklyMacroReleaseConverter,
    resolve_providers,
)
from violet_nas_preview_gen.wave.forecast import forecast_wave


def _make_synthetic_vendor_universe(n_days: int = 420) -> tuple[list[str], dict[str, pd.DataFrame]]:
    """Build deterministic multi-asset vendor tables with non-TradingView schemas."""
    rng = np.random.default_rng(20261223)
    cal = RuleBasedCmeCalendar()
    sessions = cal.sessions(date(2023, 1, 2), date(2026, 6, 30))
    trading_days = [d.isoformat() for d, _ in sorted(sessions.values(), key=lambda x: x[0])][:n_days]

    rets = rng.normal(0.0005, 0.011, size=n_days)
    nq_close = 17000.0 * np.exp(np.cumsum(rets))
    es_close = 5000.0 * np.exp(np.cumsum(0.85 * rets + rng.normal(0.0, 0.003, size=n_days)))
    ym_close = 38500.0 * np.exp(np.cumsum(0.70 * rets + rng.normal(0.0, 0.003, size=n_days)))
    rty_close = 2050.0 * np.exp(np.cumsum(0.95 * rets + rng.normal(0.0, 0.005, size=n_days)))

    def _ohlcv(closes: np.ndarray, slash_dates: bool = False) -> pd.DataFrame:
        spread = closes * 0.007
        opens = np.roll(closes, 1)
        opens[0] = closes[0] * 0.998
        highs = np.maximum(opens, closes) + spread
        lows = np.minimum(opens, closes) - spread
        vols = rng.integers(180_000, 650_000, size=n_days).astype(float)
        if slash_dates:
            dts = [f"{d[5:7]}/{d[8:10]}/{d[:4]}" for d in trading_days]
        else:
            dts = trading_days
        return pd.DataFrame(
            {
                "TradingDate": dts,
                "OpenPrice": opens,
                "HighPrice": highs,
                "LowPrice": lows,
                "Settle": closes,
                "Vol": vols,
            }
        )

    vix = 18.0 - 220.0 * pd.Series(rets).rolling(5, min_periods=1).mean().to_numpy()
    vix = np.clip(vix, 11.0, 48.0)
    vxn = np.clip(vix * 1.18 + 1.2, 13.0, 58.0)
    vix3m = np.clip(vix * 1.06 + 0.8, 12.0, 50.0)
    hy_oas = np.clip(3.4 + 0.06 * (vix - 18.0), 2.5, 8.5)
    us10y = np.clip(4.15 + np.cumsum(rng.normal(0.0, 0.02, size=n_days)), 2.5, 5.8)
    us02y = np.clip(us10y + 0.20 + rng.normal(0.0, 0.015, size=n_days), 2.0, 6.0)

    tables: dict[str, pd.DataFrame] = {
        "nq": _ohlcv(nq_close, slash_dates=True),
        "es": _ohlcv(es_close),
        "ym": _ohlcv(ym_close),
        "rty": _ohlcv(rty_close),
        "us10y": pd.DataFrame({"Date": trading_days, "YieldClose": us10y}),
        "us02y": pd.DataFrame({"Date": trading_days, "YieldClose": us02y}),
        "vix": pd.DataFrame({"DATE": trading_days, "VIX": vix}),
        "vxn": pd.DataFrame({"DATE": trading_days, "VXN": vxn}),
        "vix3m": pd.DataFrame({"DATE": trading_days, "VIX3M": vix3m}),
        "vix9d": pd.DataFrame({"DATE": trading_days, "VIX9D": vix * 0.97}),
        "skew": pd.DataFrame({"DATE": trading_days, "SKEW": np.full(n_days, 138.0)}),
        "vvix": pd.DataFrame({"DATE": trading_days, "VVIX": np.full(n_days, 92.0)}),
        "cor1m": pd.DataFrame({"DATE": trading_days, "COR1M": np.full(n_days, 31.0)}),
        "hy_oas": pd.DataFrame(
            {
                "observation_date": trading_days,
                # Inject FRED "." missing sentinel on one day to verify converter resilience
                "BAMLH0A0HYM2": ["." if i == 15 else f"{hy_oas[i]:.4f}" for i in range(n_days)],
            }
        ),
        "baa10y": pd.DataFrame({"observation_date": trading_days, "BAA10Y": hy_oas * 0.55}),
    }
    return trading_days, tables


def test_rule_based_cme_calendar_handles_future_holidays_and_dst() -> None:
    """RuleBasedCmeCalendar works across future decades without TradingView metadata."""
    cal = RuleBasedCmeCalendar()
    # Good Friday 2027 is March 26, 2027; Juneteenth 2027 (Sat Jun 19 -> Fri Jun 18 observed)
    assert not cal.is_trading_day(date(2027, 3, 26))
    assert not cal.is_trading_day(date(2027, 6, 18))
    assert not cal.is_trading_day(date(2030, 4, 19))  # Good Friday 2030
    assert cal.is_trading_day(date(2027, 3, 25))

    # Winter CST (UTC-6 -> 16:00 CT == 22:00 UTC) vs Summer CDT (UTC-5 -> 16:00 CT == 21:00 UTC)
    _, winter_close = cal.session_open_close_utc(date(2027, 1, 5))
    _, summer_close = cal.session_open_close_utc(date(2027, 7, 7))
    assert winter_close.tzinfo == timezone.utc and winter_close.hour == 22
    assert summer_close.tzinfo == timezone.utc and summer_close.hour == 21


def test_converters_normalize_custom_vendor_schemas_and_fred_sentinels() -> None:
    """BarFrameConverter and SeriesFrameConverter map custom columns, units, and sentinels cleanly."""
    vendor_bars = pd.DataFrame(
        {
            "trade_dt": ["2026/12/18", "2026/12/17", "2026/12/18"],  # Unordered + duplicate
            "px_o": [210.0, 208.0, 211.0],
            "px_h": [213.0, 210.5, 214.0],
            "px_l": [209.0, 207.0, 210.0],
            "px_settle": [212.0, 209.5, 213.5],
            "contracts_traded": [15000, 14000, 16500],
        }
    )
    converter = BarFrameConverter(
        BarColumnMapping(
            date="trade_dt",
            open="px_o",
            high="px_h",
            low="px_l",
            close="px_settle",
            volume="contracts_traded",
            price_multiplier=100.0,
        )
    )
    canonical = converter.convert(vendor_bars, symbol="NQ")
    assert list(canonical["date"]) == ["2026-12-17", "2026-12-18"]
    assert float(canonical["close"].iloc[-1]) == pytest.approx(21350.0)
    quality = market.validate_bars(canonical)
    assert quality["valid"] is True, quality["errors"]

    fred_raw = b"observation_date,DGS10\n2026-12-16,4.18\n2026-12-17,.\n2026-12-18,4.22\n"
    s_conv = SeriesFrameConverter(SeriesColumnMapping(value="DGS10"))
    s_df = s_conv.convert(fred_raw)
    assert list(s_df["DATE"]) == ["2026-12-16", "2026-12-18"]
    assert list(s_df["CLOSE"]) == [4.18, 4.22]


def test_local_directory_provider_end_to_end_sync_and_forecast_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swapping to --provider local ingests CSV files (no dated contracts or TradingView) and forecasts cleanly."""
    # Hard-block TradingView and HTTP network calls to prove zero vendor coupling!
    def _forbidden(*args, **kwargs):
        raise AssertionError(f"Network/TradingView transport must not be called! args={args}")

    monkeypatch.setattr(market, "fetch_retry", _forbidden)
    monkeypatch.setattr(nq_context, "urlopen", _forbidden)

    days, tables = _make_synthetic_vendor_universe(420)
    vendor_dir = tmp_path / "vendor_csv_feed"
    vendor_dir.mkdir(parents=True)
    for name, df in tables.items():
        df.to_csv(vendor_dir / f"{name}.csv", index=False)

    proj = Project(tmp_path / "proj_local_di")
    assert isinstance(LocalDirectoryMarketAdapter(vendor_dir), MarketDataProvider)
    assert isinstance(LocalDirectoryContextAdapter(vendor_dir), ContextDataProvider)
    assert isinstance(TradingViewMarketAdapter(), MarketDataProvider)

    # Full CLI update-data via --provider local --provider-dir <vendor_dir>
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "violet-nas",
            "--root",
            str(proj.root),
            "update-data",
            "--provider",
            "local",
            "--provider-dir",
            str(vendor_dir),
            "--start",
            days[0],
            "--end",
            days[-1],
        ],
    )
    cli.main()

    cont_path = cli.load_market(proj)
    cont_df = pd.read_parquet(cont_path)
    assert len(cont_df) == len(days)
    assert bool(cont_df["valid_contract"].all())
    assert (proj.data / "context" / "latest" / "manifest.json").is_file()
    ctx_man = json.loads((proj.data / "context" / "latest" / "manifest.json").read_text(encoding="utf-8"))
    assert ctx_man["provider"] == "local_directory"
    assert ctx_man["ok_count"] == 15
    assert ctx_man["missing_required"] == []

    # Run full wave_forecast (using nq_macro_wave + full cross-market context!) and core engine predict
    last_day = days[-1]
    wf_payload = forecast_wave(
        proj,
        as_of=last_day,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
        holdout_sessions=20,
    )
    assert wf_payload["effective_date"] == last_day
    assert wf_payload["calendar_source"] == "cme_rule_calendar"
    for h_key in ("1", "5", "21"):
        h_item = wf_payload["horizons"][h_key]
        assert h_item["model_arm"] == "nq_macro_wave"
        assert 0.0 < h_item["p_up"] < 1.0
        assert h_item["q10_price"] < h_item["q50_price"] < h_item["q90_price"]

    # Verify core ForecastEngine (nq_enhanced / nq_calibrated) runs cleanly on the converted data
    from violet_nas_preview_gen.engine import scheduled_forecast
    from violet_nas_preview_gen.features import build_features_for_config, resolve_project_context_dir
    from violet_nas_preview_gen.models import ModelConfig

    cfg = ModelConfig(
        group="nq_enhanced",
        estimator="nq_calibrated",
        training_sessions=80,
        calibration_sessions=30,
    )
    feats = build_features_for_config(cont_df, cfg, context_dir=resolve_project_context_dir(proj))
    _bundle, core_pred, _state = scheduled_forecast(proj, cont_df, feats, cfg, 5, start=370)
    assert 0.0 < core_pred["p_up"] < 1.0
    assert core_pred["q10_price"] < core_pred["q50_price"] < core_pred["q90_price"]


def test_custom_registered_sdk_callback_adapter_inversion_of_control(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registering a custom Python SDK adapter in ProviderRegistry runs forecast_wave with zero core edits."""
    monkeypatch.setattr(market, "fetch_retry", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no TV")))
    monkeypatch.setattr(nq_context, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no HTTP")))

    days, tables = _make_synthetic_vendor_universe(410)
    custom_registry = ProviderRegistry()

    def _sdk_bar_loader(spec: InstrumentSpec, _start: str, _end: str) -> pd.DataFrame:
        key = spec.normalized_key.lower()
        return tables[key]

    def _sdk_ctx_loader(spec, _start: str, _end: str) -> pd.DataFrame:
        lookup_key = (spec.peer_instrument or spec.key).lower()
        if lookup_key == "vxn_cboe":
            lookup_key = "vxn"
        return tables[lookup_key]

    custom_registry.register(
        "mock_ibkr_sdk",
        lambda **_opts: ProviderBundle(
            market=CallbackMarketAdapter(_sdk_bar_loader, name="mock_ibkr_sdk"),
            context=CallbackContextAdapter(_sdk_ctx_loader, name="mock_ibkr_sdk"),
        ),
    )
    bundle = custom_registry.create("mock_ibkr_sdk")

    proj = Project(tmp_path / "proj_custom_sdk")
    res = forecast_wave(
        proj,
        as_of=days[-1],
        sync_first=True,
        provider=bundle,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
        holdout_sessions=20,
    )
    assert res["sync_info"] is not None
    assert res["sync_info"]["context_sync"]["provider"] == "mock_ibkr_sdk"
    assert res["effective_date"] == days[-1]
    assert res["report_path"] is None and res["json_path"] is None
    assert [p.name for p in Path(res["output_dir"]).iterdir()] == ["chart.html"]
    assert Path(res["chart_path"]).is_file()


def test_vendor_neutral_domain_filenames_resolve_without_tv_prefixes(tmp_path: Path) -> None:
    """Context feature builders accept clean vendor-neutral filenames (es.csv, us10y.csv, vxn.csv) directly."""
    days, tables = _make_synthetic_vendor_universe(120)
    ctx_dir = tmp_path / "clean_domain_ctx"
    ctx_dir.mkdir(parents=True)

    # Write ONLY vendor-neutral filenames (zero 'tv_*.parquet' or 'vxn_cboe.csv' files!)
    for clean_name in ("es", "ym", "rty", "us10y", "us02y", "vix", "vxn", "vix3m", "hy_oas"):
        tables[clean_name].to_csv(ctx_dir / f"{clean_name}.csv", index=False)

    nq_bars = BarFrameConverter().convert(tables["nq"], symbol="NQ")
    mkt = market.continuous_from_direct_bars(nq_bars)

    freshness = nq_context.check_context_freshness(mkt, context_dir=ctx_dir)
    assert freshness["fresh"] is True, freshness

    ctx_feats = nq_context.build_nq_context_features(mkt, context_dir=ctx_dir)
    assert ctx_feats["vxn_level_l1"].notna().sum() > 100
    assert ctx_feats["nq_rty_ret20"].notna().sum() > 80
    assert ctx_feats["us10y_chg20_l1"].notna().sum() > 80

    peers = nq_context.build_peer_panel_frames(mkt, context_dir=ctx_dir)
    assert set(peers.keys()) == {"ES", "YM", "RTY"}
    assert all(len(df) == len(mkt) for df in peers.values())


def test_domain_context_specs_include_six_optional_macro_breadth_specs() -> None:
    """Phase-2 Wave 1A adds 6 optional vendor-neutral macro liquidity & breadth specs."""
    expected = {
        "fed_walcl": ("fed_walcl.csv", "macro_series", None),
        "fed_tga": ("fed_tga.csv", "macro_series", None),
        "fed_rrp": ("fed_rrp.csv", "macro_series", None),
        "ndx_equal": ("tv_ndxe.parquet", "ohlcv_bars", "NDXE"),
        "ndx_cap": ("tv_ndx.parquet", "ohlcv_bars", "NDX"),
        "semi_lead": ("tv_sox.parquet", "ohlcv_bars", "SOX"),
    }
    for key, (fname, kind, peer) in expected.items():
        spec = CONTEXT_SPECS_BY_KEY[key]
        assert spec.storage_filename == fname
        assert spec.kind == kind
        assert spec.required is False
        assert spec.peer_instrument == peer

    assert "id=WALCL" in DEFAULT_PUBLIC_CSV_URLS["fed_walcl"]
    assert "id=WTREGEN" in DEFAULT_PUBLIC_CSV_URLS["fed_tga"]
    assert "id=RRPONTSYD" in DEFAULT_PUBLIC_CSV_URLS["fed_rrp"]
    assert DEFAULT_TV_INSTRUMENT_MAP["NDXE"] == ("NASDAQ:NDXE", None)
    assert DEFAULT_TV_INSTRUMENT_MAP["NDX"] == ("NASDAQ:NDX", None)
    assert DEFAULT_TV_INSTRUMENT_MAP["SOX"] == ("NASDAQ:SOX", None)


def test_weekly_macro_release_converter_enforces_post_release_lag() -> None:
    """WeeklyMacroReleaseConverter maps Wednesday H.4.1 observations to strict post-release available_at."""
    raw = pd.DataFrame(
        {
            "observation_date": ["2026-12-02", "2026-12-09", "2026-12-16"],
            "WALCL": ["6737773", ".", "6749679"],
        }
    )
    conv = WeeklyMacroReleaseConverter(release_lag_calendar_days=2)
    out = conv.convert(raw, value_columns=("WALCL", "CLOSE", "VALUE"), output_value_name="WALCL")
    assert list(out["DATE"]) == ["2026-12-02", "2026-12-16"]
    assert list(out["WALCL"]) == [6737773.0, 6749679.0]
    assert list(out["AVAILABLE_AT"]) == ["2026-12-04T00:00:00Z", "2026-12-18T00:00:00Z"]

    # Explicit AVAILABLE_AT earlier than obs_date + lag is clamped up; later revision is preserved
    raw_with_avail = pd.DataFrame(
        {
            "DATE": ["2026-12-09", "2026-12-16"],
            "WTREGEN": [867519.0, 849676.0],
            "AVAILABLE_AT": ["2026-12-09T12:00:00Z", "2026-12-21T15:00:00Z"],
        }
    )
    out_avail = conv.convert(raw_with_avail, value_columns=("WTREGEN",), output_value_name="WTREGEN")
    assert list(out_avail["AVAILABLE_AT"]) == ["2026-12-11T00:00:00Z", "2026-12-21T15:00:00Z"]

    with pytest.raises(ValueError, match="non-negative"):
        WeeklyMacroReleaseConverter(release_lag_calendar_days=-1)


def test_intraday_and_dealer_flow_converters_and_local_callback_di_adapters(tmp_path: Path) -> None:
    """Converters and Local/Callback Phase-3 adapters normalize pre-aggregated & minute feeds cleanly."""
    # 1) Pre-aggregated intraday summary CSV + Dealer flow CSV with custom vendor headers
    preagg_intraday = pd.DataFrame(
        {
            "TradingDate": ["2026-12-16", "2026-12-17"],
            "ov_ret": [0.002, -0.001],
            "intraday_ret": [0.008, -0.004],
            "open_30m_ret": [0.003, -0.002],
            "close_60m_ret": [0.004, -0.003],
            "order_flow_imbalance": [0.35, -0.22],
            "vol_imb": [0.28, -0.18],
        }
    )
    i_df = IntradaySummaryConverter().convert(preagg_intraday)
    assert tuple(i_df.columns) == INTRADAY_SUMMARY_COLUMNS
    assert list(i_df["date"]) == ["2026-12-16", "2026-12-17"]
    assert i_df.loc[0, "ofi_ratio"] == pytest.approx(0.35)
    assert i_df["available_at"].notna().all()

    # 2) Raw minute OHLCV aggregation into canonical daily intraday summary
    minute_bars = pd.DataFrame(
        {
            "timestamp": [
                # Day 1 (2026-12-16 ET = EST = UTC-5)
                "2026-12-16T14:30:00Z",  # 09:30 ET
                "2026-12-16T14:55:00Z",  # 09:55 ET (end of first 30m)
                "2026-12-16T20:00:00Z",  # 15:00 ET (start of last 60m)
                "2026-12-16T20:59:00Z",  # 15:59 ET (close)
                # Day 2 (2026-12-17 ET)
                "2026-12-17T14:30:00Z",  # 09:30 ET (overnight gap from 104 -> 106)
                "2026-12-17T14:55:00Z",  # 09:55 ET
                "2026-12-17T20:00:00Z",  # 15:00 ET
                "2026-12-17T20:59:00Z",  # 15:59 ET
            ],
            "open": [100.0, 101.0, 102.0, 103.0, 106.0, 105.0, 104.0, 103.5],
            "high": [101.5, 102.0, 103.5, 104.5, 106.5, 105.5, 104.5, 104.0],
            "low": [99.5, 100.5, 101.5, 102.5, 104.5, 104.0, 103.0, 102.0],
            "close": [101.0, 102.0, 103.0, 104.0, 105.0, 104.5, 103.5, 102.5],
            "volume": [1000.0, 1000.0, 1000.0, 2000.0, 1500.0, 1000.0, 1000.0, 2500.0],
        }
    )
    m_df = IntradaySummaryConverter().convert(minute_bars)
    assert tuple(m_df.columns) == INTRADAY_SUMMARY_COLUMNS
    assert list(m_df["date"]) == ["2026-12-16", "2026-12-17"]
    assert np.isnan(m_df.loc[0, "overnight_ret"])
    assert m_df.loc[0, "rth_ret"] == pytest.approx(104.0 / 100.0 - 1.0)
    assert m_df.loc[0, "first30m_ret"] == pytest.approx(102.0 / 100.0 - 1.0)
    assert m_df.loc[0, "last60m_ret"] == pytest.approx(104.0 / 102.0 - 1.0)
    assert m_df.loc[0, "volume_imbalance"] == pytest.approx(1.0)
    assert m_df.loc[1, "overnight_ret"] == pytest.approx(106.0 / 104.0 - 1.0)
    assert m_df.loc[1, "rth_ret"] == pytest.approx(102.5 / 106.0 - 1.0)
    assert m_df.loc[1, "volume_imbalance"] == pytest.approx(-1.0)

    # 3) DealerFlowConverter auto-derives gex_sign when absent and honors gex_multiplier
    dealer_raw = pd.DataFrame(
        {
            "Date": ["2026-12-16", "2026-12-17"],
            "gamma_exposure": [2.5, -1.8],
            "0dte_skew": [0.14, 0.31],
            "vanna": [0.9, -0.6],
        }
    )
    d_df = DealerFlowConverter(DealerFlowColumnMapping(gex_multiplier=1e9)).convert(dealer_raw)
    assert tuple(d_df.columns) == DEALER_FLOW_COLUMNS
    assert list(d_df["net_gex"]) == [2.5e9, -1.8e9]
    assert list(d_df["gex_sign"]) == [1.0, -1.0]
    assert list(d_df["zero_dte_skew"]) == [0.14, 0.31]
    assert list(d_df["dealer_vanna"]) == [0.9, -0.6]

    # 4) Local directory registry auto-attaches optional Phase-3 adapters ONLY when files exist
    empty_dir = tmp_path / "local_without_phase3"
    empty_dir.mkdir()
    bundle_none = resolve_providers("local", provider_dir=empty_dir)
    assert bundle_none.intraday is None
    assert bundle_none.dealer_flow is None

    full_dir = tmp_path / "local_with_phase3"
    full_dir.mkdir()
    preagg_intraday.to_csv(full_dir / "intraday_summary.csv", index=False)
    dealer_raw.to_parquet(full_dir / "dealer_flow.parquet", index=False)

    bundle_attached = resolve_providers("local", provider_dir=full_dir)
    assert isinstance(bundle_attached.intraday, LocalDirectoryIntradayAdapter)
    assert isinstance(bundle_attached.intraday, IntradayMicrostructureProvider)
    assert isinstance(bundle_attached.dealer_flow, LocalDirectoryDealerFlowAdapter)
    assert isinstance(bundle_attached.dealer_flow, OptionsDealerFlowProvider)

    got_i = bundle_attached.intraday.fetch_intraday_summary(InstrumentSpec("NQ"), "2026-12-01", "2026-12-31", tmp_path)
    got_d = bundle_attached.dealer_flow.fetch_dealer_flow(InstrumentSpec("NQ"), "2026-12-01", "2026-12-31", tmp_path)
    assert tuple(got_i.columns) == INTRADAY_SUMMARY_COLUMNS
    assert tuple(got_d.columns) == DEALER_FLOW_COLUMNS
    assert len(got_i) == 2 and len(got_d) == 2

    # 5) Callback adapters satisfy Protocols and normalize custom payloads
    cb_i = CallbackIntradayAdapter(lambda _spec, _s, _e: preagg_intraday, name="cb_micro")
    cb_d = CallbackDealerFlowAdapter(lambda _spec, _s, _e: dealer_raw, name="cb_dealer")
    assert isinstance(cb_i, IntradayMicrostructureProvider)
    assert isinstance(cb_d, OptionsDealerFlowProvider)
    assert len(cb_i.fetch_intraday_summary(InstrumentSpec("NQ"), "2026-12-16", "2026-12-17", tmp_path)) == 2
    assert len(cb_d.fetch_dealer_flow(InstrumentSpec("NQ"), "2026-12-16", "2026-12-17", tmp_path)) == 2


def test_review_h1_h2_m1_m2_l5_phase3_converters_and_sync_persistence(tmp_path: Path) -> None:
    """Regression suite for Wave-3A findings H1, H2, M1, M2, and L5."""
    # H1: Mixed fractional-second available_at, unparseable available_at dropped (never backdated),
    # and PIT revision vintages preserved across identical dates.
    intraday_vintages = pd.DataFrame(
        {
            "date": ["2026-12-16", "2026-12-16", "2026-12-17", "2026-12-18"],
            "ofi_ratio": [0.10, 0.25, -0.15, 0.40],
            "available_at": [
                "2026-12-16T23:30:00Z",
                "2026-12-20T22:00:00Z",  # later revision vintage
                "2026-12-17T23:45:00.500Z",  # fractional seconds
                "CORRUPT_TS",  # must be dropped, never backdated to CME close
            ],
        }
    )
    conv_i = IntradaySummaryConverter().convert(intraday_vintages)
    assert len(conv_i) == 3  # 2 vintages for Dec 16 + 1 for Dec 17; Dec 18 dropped
    assert list(conv_i["date"]) == ["2026-12-16", "2026-12-16", "2026-12-17"]
    assert conv_i.loc[2, "available_at"] == "2026-12-17T23:45:00+00:00"

    dealer_vintages = pd.DataFrame(
        {
            "date": ["2026-12-16", "2026-12-16", "2026-12-17", "2026-12-18"],
            "net_gex": [1.0, 2.0, -3.0, 4.0],
            "available_at": [
                "2026-12-16T23:30:00Z",
                "2026-12-20T22:00:00Z",
                "2026-12-17T23:45:00.500Z",
                "BAD_TS",
            ],
        }
    )
    conv_d = DealerFlowConverter().convert(dealer_vintages)
    assert len(conv_d) == 3
    assert list(conv_d["date"]) == ["2026-12-16", "2026-12-16", "2026-12-17"]
    assert conv_d.loc[2, "available_at"] == "2026-12-17T23:45:00+00:00"

    # M1: Thanksgiving Thursday shifts Wednesday H.4.1 publication from Thursday to Friday 16:30 ET -> Sat 00:00Z
    wk_raw = pd.DataFrame(
        {
            "observation_date": ["2024-11-20", "2024-11-27"],
            "WALCL": [6900000.0, 6910000.0],
        }
    )
    wk_out = WeeklyMacroReleaseConverter(release_lag_calendar_days=2).convert(
        wk_raw, value_columns=("WALCL",), output_value_name="WALCL"
    )
    assert list(wk_out["AVAILABLE_AT"]) == ["2024-11-22T00:00:00Z", "2024-11-30T00:00:00Z"]

    # M2: Sunday Globex minute bars (18:00-23:59 ET) must NOT emit a Sunday row or corrupt Monday overnight_ret
    globex_bars = pd.DataFrame(
        {
            "timestamp": [
                "2026-12-11T14:30:00Z",  # Fri 09:30 ET
                "2026-12-11T20:59:00Z",  # Fri 15:59 ET (close = 100.0)
                "2026-12-13T23:00:00Z",  # Sun 18:00 ET (Globex reopen)
                "2026-12-14T04:59:00Z",  # Sun 23:59 ET (Globex midnight)
                "2026-12-14T14:30:00Z",  # Mon 09:30 ET (open = 103.0 -> true Fri-to-Mon +3%)
                "2026-12-14T20:59:00Z",  # Mon 15:59 ET (close = 104.0)
            ],
            "open": [99.0, 99.5, 101.0, 102.0, 103.0, 103.5],
            "high": [100.0, 100.5, 102.0, 102.5, 104.0, 104.5],
            "low": [98.5, 99.0, 100.5, 101.5, 102.5, 103.0],
            "close": [99.5, 100.0, 101.5, 102.0, 103.5, 104.0],
            "volume": [1000.0] * 6,
        }
    )
    m_globex = IntradaySummaryConverter().convert(globex_bars)
    assert list(m_globex["date"]) == ["2026-12-11", "2026-12-14"]
    assert m_globex.loc[1, "overnight_ret"] == pytest.approx(103.0 / 100.0 - 1.0)

    # L5: Mixed DST timezone offsets (-05:00 / -04:00) normalize cleanly without ValueError
    dst_raw = pd.DataFrame(
        {
            "date": ["2026-03-06T16:00:00-05:00", "2026-03-09T16:00:00-04:00"],
            "net_gex": [1.5, -1.2],
        }
    )
    dst_out = DealerFlowConverter().convert(dst_raw)
    assert list(dst_out["date"]) == ["2026-03-06", "2026-03-09"]

    # H2: Instrument-prefixed Phase-3 discovery + end-to-end sync_nq_context persistence into snapshot & manifest
    days, tables = _make_synthetic_vendor_universe(80)
    vendor_dir = tmp_path / "vendor_prefixed_p3"
    vendor_dir.mkdir()
    for name, df in tables.items():
        df.to_csv(vendor_dir / f"{name}.csv", index=False)
    pd.DataFrame({"date": days, "ofi_ratio": np.linspace(-0.2, 0.2, len(days))}).to_csv(
        vendor_dir / "nq_intraday_summary.csv", index=False
    )
    pd.DataFrame({"date": days, "net_gex": np.linspace(-1e9, 1e9, len(days))}).to_csv(
        vendor_dir / "nq_gex.csv", index=False
    )

    bundle = resolve_providers("local", provider_dir=vendor_dir)
    assert isinstance(bundle.intraday, LocalDirectoryIntradayAdapter)
    assert isinstance(bundle.dealer_flow, LocalDirectoryDealerFlowAdapter)

    proj = Project(tmp_path / "proj_p3_sync")
    sync_res = nq_context.sync_nq_context(proj, start=days[0], end=days[-1], provider=bundle)
    assert sync_res["sources"]["intraday_summary.parquet"]["ok"] is True
    assert sync_res["sources"]["dealer_flow.parquet"]["ok"] is True
    assert "intraday_summary.parquet" in sync_res["files"]
    assert "dealer_flow.parquet" in sync_res["files"]
    latest_dir = proj.data / "context" / "latest"
    assert (latest_dir / "intraday_summary.parquet").is_file()
    assert (latest_dir / "dealer_flow.parquet").is_file()


def test_sync_retry_hardening_websocket_http_and_dynamic_source_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify WebSocketException retries in fetch_retry & regular-session, HTTP 429/503/404 retry policy, and dynamic 21-source wording."""
    import io
    from urllib.error import HTTPError, URLError
    import websocket

    from violet_nas_preview_gen.providers import DOMAIN_CONTEXT_SPECS, PublicMacroContextAdapter
    from violet_nas_preview_gen.providers import adapters as adapters_mod

    # 1) market.fetch_retry MUST catch and retry websocket.WebSocketTimeoutException & WebSocketConnectionClosedException
    ws_calls: list[int] = []

    def _flaky_ws_fetch(symbol, start, end, raw_path, initial_bars=8000, settlement_as_close=False):
        ws_calls.append(len(ws_calls) + 1)
        if len(ws_calls) == 1:
            raise websocket.WebSocketTimeoutException("simulated recv timeout")
        if len(ws_calls) == 2:
            raise websocket.WebSocketConnectionClosedException("simulated remote close")
        return pd.DataFrame({"date": ["2026-12-23"]}), {"symbol": symbol}, {"ok": True}

    monkeypatch.setattr(market, "fetch", _flaky_ws_fetch)
    raw_dir = tmp_path / "ws_retry"
    df_ws, meta_ws, prov_ws = market.fetch_retry(
        "CME_MINI:NQ1!", "2026-12-01", "2026-12-23", raw_dir, backoff_base=0.0
    )
    assert len(ws_calls) == 3
    assert prov_ws["ok"] is True and meta_ws["symbol"] == "CME_MINI:NQ1!"
    assert (raw_dir / "attempt-1-error.json").is_file()
    assert (raw_dir / "attempt-2-error.json").is_file()

    # Deterministic date-range ValueError fails fast without retrying
    bad_range_calls = {"n": 0}

    def _bad_range_fetch(*args, **kwargs):
        bad_range_calls["n"] += 1
        raise ValueError("Start must not follow end")

    monkeypatch.setattr(market, "fetch", _bad_range_fetch)
    with pytest.raises(ValueError, match="Start must not follow end"):
        market.fetch_retry("CME_MINI:NQ1!", "2026-12-24", "2026-12-23", tmp_path / "bad_range", backoff_base=0.0)
    assert bad_range_calls["n"] == 1

    # 2) _fetch_tradingview_regular_session_retry retries WebSocketException / ConnectionError
    reg_calls: list[int] = []

    def _flaky_reg(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False, *, attempt=1):
        reg_calls.append(attempt)
        if attempt < 3:
            raise websocket.WebSocketTimeoutException(f"timeout #{attempt}")
        return pd.DataFrame({"date": ["2026-12-23"]}), {"symbol": symbol}, {"attempt": attempt}

    monkeypatch.setattr(adapters_mod, "_fetch_tradingview_regular_session", _flaky_reg)
    reg_dir = tmp_path / "reg_retry"
    _df_r, _meta_r, prov_r = adapters_mod._fetch_tradingview_regular_session_retry(
        "NASDAQ:NDXE", "2026-12-01", "2026-12-23", reg_dir, backoff_base=0.0
    )
    assert reg_calls == [1, 2, 3]
    assert prov_r["attempt"] == 3
    assert (reg_dir / "regular-attempt-1-error.json").is_file()
    assert (reg_dir / "regular-attempt-2-error.json").is_file()

    # 3) PublicMacroContextAdapter HTTP retry: retries URLError & 503, succeeds on 3rd attempt; fails fast on 404
    class _BytesResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    http_calls = {"n": 0}

    def _flaky_http(req, timeout=15.0):
        http_calls["n"] += 1
        if http_calls["n"] == 1:
            raise URLError("temporary DNS hiccup")
        if http_calls["n"] == 2:
            raise HTTPError(req.full_url, 503, "Service Unavailable", hdrs=None, fp=None)
        return _BytesResp(b"DATE,VIX\n2026-12-23,15.5\n")

    adapter_ok = PublicMacroContextAdapter(http_opener=_flaky_http, http_retries=3, http_backoff_base=0.0)
    res_http = adapter_ok.fetch_series(
        CONTEXT_SPECS_BY_KEY["vix"], "2026-12-01", "2026-12-23", tmp_path / "http_ok"
    )
    assert http_calls["n"] == 3
    assert res_http.raw_bytes == b"DATE,VIX\n2026-12-23,15.5\n"

    calls_404 = {"n": 0}

    def _http_404(req, timeout=15.0):
        calls_404["n"] += 1
        raise HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)

    adapter_404 = PublicMacroContextAdapter(http_opener=_http_404, http_retries=3, http_backoff_base=0.0)
    with pytest.raises(HTTPError):
        adapter_404.fetch_series(CONTEXT_SPECS_BY_KEY["vix"], "2026-12-01", "2026-12-23", tmp_path / "http_404")
    assert calls_404["n"] == 1

    # 4) Dynamic pre-sync note reflects exact DOMAIN_CONTEXT_SPECS count (21 sources)
    note = market._format_pre_sync_note_zh(
        previous_last_date="2026-12-22",
        synced_last_date="2026-12-23",
        rows_added=1,
        offline_context=False,
        session_status={"latest_completed_session": "2026-12-23"},
    )
    assert f"{len(DOMAIN_CONTEXT_SPECS)} 源" in note
    assert len(DOMAIN_CONTEXT_SPECS) == 21
    assert "15 源" not in note


def test_v3_06_bar_frame_converter_strict_boolean_parsing_and_ndx_regular_session() -> None:
    """V3-06 & V3-07: BarFrameConverter parses booleans strictly and NASDAQ:NDX uses regular sessions."""
    from violet_nas_preview_gen.providers.adapters import _TV_REGULAR_SESSION_SYMBOLS

    assert "NASDAQ:NDX" in _TV_REGULAR_SESSION_SYMBOLS

    cases: list[tuple[object, bool]] = [
        ("false", False),
        ("0", False),
        ("0.0", False),
        ("no", False),
        ("False", False),
        ("N", False),
        ("f", False),
        ("  no  ", False),
        ("", False),
        (0, False),
        (0.0, False),
        (False, False),
        (np.bool_(False), False),
        (None, False),
        (np.nan, False),
        ("true", True),
        ("1", True),
        ("1.0", True),
        ("yes", True),
        ("Y", True),
        ("t", True),
        ("  TRUE ", True),
        (1, True),
        (1.0, True),
        (True, True),
        (np.bool_(True), True),
    ]
    dates = pd.bdate_range("2026-01-02", periods=len(cases)).strftime("%Y-%m-%d")
    raw = pd.DataFrame(
        {
            "date": dates,
            "open": np.full(len(cases), 20000.0),
            "high": np.full(len(cases), 20100.0),
            "low": np.full(len(cases), 19900.0),
            "close": np.full(len(cases), 20050.0),
            "complete": [val for val, _ in cases],
            "roll": ["false" if i % 2 == 0 else "1" for i in range(len(cases))],
            "valid_contract": ["yes" if i % 3 != 0 else "0" for i in range(len(cases))],
        }
    )
    conv = BarFrameConverter()
    out = conv.convert(raw, symbol="NQ")
    assert out["complete"].dtype == bool
    assert out["roll"].dtype == bool
    assert out["valid_contract"].dtype == bool
    assert out["complete"].tolist() == [expected for _, expected in cases]
    assert out["roll"].tolist() == [i % 2 != 0 for i in range(len(cases))]
    assert out["valid_contract"].tolist() == [i % 3 != 0 for i in range(len(cases))]

    # Invalid boolean tokens or non-binary numbers must fail loudly with ValueError
    for bad_val in ("maybe", "pending_weird", 2, -1, 0.5, float("inf")):
        bad_df = pd.DataFrame(
            {
                "date": ["2026-12-17", "2026-12-18"],
                "open": [20000.0, 20100.0],
                "high": [20100.0, 20200.0],
                "low": [19900.0, 20000.0],
                "close": [20050.0, 20150.0],
                "complete": ["true", bad_val],
            }
        )
        with pytest.raises(ValueError, match="Invalid boolean value in column 'complete'"):
            conv.convert(bad_df, symbol="NQ")

    bad_roll_df = pd.DataFrame(
        {
            "date": ["2026-12-17"],
            "open": [20000.0],
            "high": [20100.0],
            "low": [19900.0],
            "close": [20050.0],
            "roll": ["maybe"],
        }
    )
    with pytest.raises(ValueError, match="Invalid boolean value in column 'roll'"):
        conv.convert(bad_roll_df, symbol="NQ")
