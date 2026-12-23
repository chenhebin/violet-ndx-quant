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
    CallbackContextAdapter,
    CallbackMarketAdapter,
    ContextDataProvider,
    InstrumentSpec,
    LocalDirectoryContextAdapter,
    LocalDirectoryMarketAdapter,
    MarketDataProvider,
    ProviderBundle,
    ProviderRegistry,
    RuleBasedCmeCalendar,
    SeriesColumnMapping,
    SeriesFrameConverter,
    TradingViewMarketAdapter,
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
    assert Path(res["report_path"]).is_file()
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
