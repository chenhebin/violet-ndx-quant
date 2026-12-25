"""Unit and integration tests for V3.2 workflow polish:
- Same-epoch backtest reuse, parity, epoch rollover refresh, prefix tamper rejection, CLI validation & pruning
- WebSocket / HTTP proxy auto-resolution, stale-system fallback, explicit fail-fast, SOCKS hint & mock safety
- Spot NASDAQ:NDX (tv_ndx.parquet) non-blocking freshness inspection & warning rendering
- Non-contradictory horizon execution discipline & anti-wick stop-loss strip in single-file HTML
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from typing import Any
from urllib.request import Request

import numpy as np
import pandas as pd
import pytest

from test_v3_forecast_render_ledger import _make_degree, _make_full_payload, _make_horizon
from test_wave_engine import synthetic_ohlcv
from violet_nas_preview_gen import cli as cli_mod
from violet_nas_preview_gen import nq_context
from violet_nas_preview_gen import tradingview as tv_mod
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.providers import transport as transport_mod
from violet_nas_preview_gen.providers.adapters import PublicMacroContextAdapter
from violet_nas_preview_gen.providers.ports import ContextSeriesSpec
from violet_nas_preview_gen.wave import backtest as bt_mod
from violet_nas_preview_gen.wave import forecast as forecast_mod
from violet_nas_preview_gen.wave.forecast import forecast_wave
from violet_nas_preview_gen.wave.render import (
    build_horizon_execution_guidance,
    render_html_chart,
    render_markdown,
    render_terminal_summary,
)
from violet_nas_preview_gen.wave.swings import run_swings


# ---------------------------------------------------------------------------
# 1. Proxy auto-resolution & fallback tests
# ---------------------------------------------------------------------------


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "VIOLET_NAS_PROXY",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        monkeypatch.delenv(key, raising=False)


def test_proxy_resolution_priority_and_macos_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_proxy_env(monkeypatch)
    # tradingview re-exports canonical helpers from providers.transport
    assert tv_mod.resolve_proxy_config is transport_mod.resolve_proxy_config
    assert tv_mod.websocket_proxy_kwargs is transport_mod.websocket_proxy_kwargs
    assert tv_mod.open_tradingview_websocket is transport_mod.open_tradingview_websocket
    assert tv_mod.urlopen_with_proxy is transport_mod.urlopen_with_proxy

    monkeypatch.setattr(transport_mod, "_has_pysocks", lambda: False)
    monkeypatch.setattr(transport_mod.urllib.request, "proxy_bypass", lambda _host: False)
    monkeypatch.setattr(
        transport_mod.urllib.request,
        "getproxies",
        lambda: {
            "http": "http://127.0.0.1:7890",
            "https": "http://127.0.0.1:7890",
            "socks": "http://127.0.0.1:7890",
        },
    )

    # macOS system proxy dict prefers https/http over misleading socks key
    url, src = transport_mod.resolve_proxy_config(tv_mod.ENDPOINT)
    assert (url, src) == ("http://127.0.0.1:7890", "system")
    kw = transport_mod.websocket_proxy_kwargs(url, src)
    assert kw == {
        "proxy_type": "http",
        "http_proxy_host": "127.0.0.1",
        "http_proxy_port": 7890,
    }

    # Explicit VIOLET_NAS_PROXY=direct overrides system proxy
    monkeypatch.setenv("VIOLET_NAS_PROXY", "direct")
    url, src = transport_mod.resolve_proxy_config(tv_mod.ENDPOINT)
    assert (url, src) == (None, "direct_override")
    assert transport_mod.websocket_proxy_kwargs(url, src) == {"no_proxy": ["*"]}

    # Explicit HTTP proxy without scheme gets normalized
    monkeypatch.setenv("VIOLET_NAS_PROXY", "127.0.0.1:8899")
    url, src = transport_mod.resolve_proxy_config(tv_mod.ENDPOINT)
    assert (url, src) == ("http://127.0.0.1:8899", "explicit")

    # HTTPS_PROXY in env takes precedence over OS system proxy
    monkeypatch.delenv("VIOLET_NAS_PROXY", raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pw@10.0.0.2:3128")
    url, src = transport_mod.resolve_proxy_config(tv_mod.ENDPOINT)
    assert (url, src) == ("http://user:pw@10.0.0.2:3128", "env")
    kw = transport_mod.websocket_proxy_kwargs(url, src)
    assert kw["http_proxy_auth"] == ("user", "pw")
    assert kw["http_proxy_host"] == "10.0.0.2"
    assert kw["http_proxy_port"] == 3128

    # SOCKS proxy without PySocks falls back to system HTTP proxy if present, else raises clear RuntimeError
    monkeypatch.setenv("HTTPS_PROXY", "socks5://127.0.0.1:1080")
    url, src = transport_mod.resolve_proxy_config(tv_mod.ENDPOINT)
    assert (url, src) == ("http://127.0.0.1:7890", "env")

    monkeypatch.setattr(transport_mod.urllib.request, "getproxies", lambda: {})
    url, src = transport_mod.resolve_proxy_config(tv_mod.ENDPOINT)
    assert (url, src) == ("socks5://127.0.0.1:1080", "env")
    with pytest.raises(RuntimeError, match="PySocks"):
        transport_mod.websocket_proxy_kwargs(url, src)


def test_open_websocket_system_fallback_vs_explicit_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setattr(transport_mod, "_has_pysocks", lambda: False)
    monkeypatch.setattr(transport_mod.urllib.request, "proxy_bypass", lambda _host: False)
    monkeypatch.setattr(
        transport_mod.urllib.request,
        "getproxies",
        lambda: {"https": "http://127.0.0.1:7890"},
    )

    calls: list[dict[str, Any]] = []

    def _fake_create_conn(_url: str, **kwargs: Any) -> str:
        calls.append(kwargs)
        if kwargs.get("http_proxy_host") == "127.0.0.1":
            raise ConnectionRefusedError("proxy closed")
        return "DIRECT_OK"

    monkeypatch.setattr(transport_mod.websocket, "create_connection", _fake_create_conn)
    assert transport_mod.open_tradingview_websocket() == "DIRECT_OK"
    assert len(calls) == 2
    assert calls[0]["http_proxy_port"] == 7890
    assert calls[1]["no_proxy"] == ["*"]

    # Explicit proxy must fail fast without silent direct fallback
    calls.clear()
    monkeypatch.setenv("VIOLET_NAS_PROXY", "http://127.0.0.1:7890")
    with pytest.raises(ConnectionRefusedError):
        transport_mod.open_tradingview_websocket()
    assert len(calls) == 1


def test_urlopen_with_proxy_and_adapter_mock_safety(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setattr(transport_mod, "_has_pysocks", lambda: False)
    monkeypatch.setattr(transport_mod.urllib.request, "proxy_bypass", lambda _host: False)
    monkeypatch.setattr(
        transport_mod.urllib.request,
        "getproxies",
        lambda: {"https": "http://127.0.0.1:7890"},
    )

    seen_handlers: list[dict[str, str]] = []

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

    class _FakeOpener:
        def __init__(self, handlers: dict[str, str]) -> None:
            self._handlers = handlers

        def open(self, _req: Any, timeout: float = 15.0) -> _FakeResp:
            seen_handlers.append(self._handlers)
            if self._handlers and timeout > 0:
                raise OSError("stale system proxy")
            return _FakeResp(b"DATE,CLOSE\n2026-12-23,20.0\n")

    def _fake_build_opener(handler: Any) -> _FakeOpener:
        return _FakeOpener(dict(getattr(handler, "proxies", {})))

    monkeypatch.setattr(transport_mod.urllib.request, "build_opener", _fake_build_opener)
    with transport_mod.urlopen_with_proxy(Request("https://example.com/data.csv"), timeout=5.0) as resp:
        assert b"20.0" in resp.read()
    assert seen_handlers == [{"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}, {}]

    # PublicMacroContextAdapter must respect monkeypatched nq_context.urlopen untouched
    mock_called: list[str] = []

    def _mock_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:
        mock_called.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _FakeResp(b"DATE,CLOSE\n2026-12-23,18.5\n")

    monkeypatch.setattr(nq_context, "urlopen", _mock_urlopen)
    monkeypatch.setattr(
        transport_mod,
        "urlopen_with_proxy",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not bypass mocked nq_context.urlopen")),
    )
    adapter = PublicMacroContextAdapter(market_provider=object(), csv_urls={"vix": "https://example.com/vix.csv"})  # type: ignore[arg-type]
    spec = ContextSeriesSpec("vix", "vix.csv", ("vix.csv",), "macro_series", required=True)
    res = adapter.fetch_series(spec, "2020-01-01", "2026-12-23", tmp_path)
    assert res.raw_bytes == b"DATE,CLOSE\n2026-12-23,18.5\n"
    assert mock_called == ["https://example.com/vix.csv"]


# ---------------------------------------------------------------------------
# 2. Spot NASDAQ:NDX freshness & non-blocking warning tests
# ---------------------------------------------------------------------------


def _write_spot_ndx(ctx_dir: Path, market: pd.DataFrame, *, drop_tail: int = 0) -> None:
    ctx_dir.mkdir(parents=True, exist_ok=True)
    rows = market.iloc[:-drop_tail] if drop_tail > 0 else market
    avail = (pd.to_datetime(rows["date"], utc=True) + pd.Timedelta(hours=22, minutes=31)).dt.strftime(
        "%Y-%m-%dT%H:%M:%S+00:00"
    )
    pd.DataFrame(
        {
            "date": rows["date"].to_numpy(),
            "open": rows["index_open"].to_numpy(dtype=float),
            "high": rows["index_high"].to_numpy(dtype=float),
            "low": rows["index_low"].to_numpy(dtype=float),
            "close": rows["index_close"].to_numpy(dtype=float),
            "volume": np.ones(len(rows)),
            "available_at": avail.to_numpy(),
            "complete": np.ones(len(rows), dtype=bool),
        }
    ).to_parquet(ctx_dir / "tv_ndx.parquet", index=False)


def test_check_spot_ndx_freshness_and_warning_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = synthetic_ohlcv(520, seed=311)
    market["available_at"] = (pd.to_datetime(market["date"], utc=True) + pd.Timedelta(hours=22)).dt.strftime(
        "%Y-%m-%dT%H:%M:%S+00:00"
    )

    # check_context_freshness empty return contract must remain untouched (4 keys)
    assert nq_context.check_context_freshness(market.iloc[0:0], context_dir=tmp_path) == {
        "fresh": True,
        "effective_date": None,
        "missing_sources": [],
        "stale_sources": {},
    }

    # 1) Fresh with 22:31:00+00:00 regular-session dissemination stamp
    fresh_dir = tmp_path / "fresh"
    _write_spot_ndx(fresh_dir, market, drop_tail=0)
    st_fresh = nq_context.check_spot_ndx_freshness(market, context_dir=fresh_dir)
    assert st_fresh["fresh"] is True
    assert st_fresh["active_on_latest"] is True
    assert st_fresh["status"] == "fresh"
    assert st_fresh["lag_sessions"] == 0
    assert st_fresh["warning_zh"] is None

    # 2) Stale by 1 session
    stale_dir = tmp_path / "stale"
    _write_spot_ndx(stale_dir, market, drop_tail=1)
    st_stale = nq_context.check_spot_ndx_freshness(market, context_dir=stale_dir)
    assert st_stale["fresh"] is False
    assert st_stale["status"] == "stale"
    assert st_stale["lag_sessions"] == 1
    assert st_stale["last_valid_date"] == str(market["date"].iloc[-2])
    assert "滞后 1 个交易日" in str(st_stale["warning_zh"])

    # 3) Missing file
    miss_dir = tmp_path / "miss"
    miss_dir.mkdir()
    st_miss = nq_context.check_spot_ndx_freshness(market, context_dir=miss_dir)
    assert st_miss["fresh"] is False
    assert st_miss["status"] == "missing"
    assert "缺失" in str(st_miss["warning_zh"])

    # 4) Live forecast_wave emits non-blocking spot_ndx_warning banner into chart.html
    mkt_path = tmp_path / "continuous.parquet"
    market.to_parquet(mkt_path, index=False)
    monkeypatch.setattr(cli_mod, "load_market", lambda _p: mkt_path)
    monkeypatch.setattr(forecast_mod, "exchange_today", lambda: str(market["date"].iloc[-1]))
    monkeypatch.setattr(forecast_mod, "check_market_staleness", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        nq_context,
        "check_context_freshness",
        lambda *_a, **_kw: {"fresh": True, "effective_date": str(market["date"].iloc[-1]), "missing_sources": [], "stale_sources": {}},
    )
    proj = Project(tmp_path / "proj_spot_warn")
    payload = forecast_wave(
        proj,
        as_of="latest",
        sync_first=False,
        run_backtest=False,
        context_dir=stale_dir,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=25,
    )
    assert payload["spot_ndx_warning"] == st_stale["warning_zh"]
    out_dir = Path(payload["output_dir"])
    assert sorted(p.name for p in out_dir.iterdir()) == ["chart.html"]
    html_text = Path(payload["chart_path"]).read_text(encoding="utf-8")
    assert 'data-role="spot-ndx-warning"' in html_text
    assert "滞后 1 个交易日" in html_text
    assert "现货隔夜源回退" in render_terminal_summary(payload)
    assert "现货隔夜源回退" in render_markdown(payload)


# ---------------------------------------------------------------------------
# 3. Same-epoch backtest reuse, parity, rollover, tamper detection & CLI tests
# ---------------------------------------------------------------------------


def test_epoch_backtest_reuse_parity_rollover_tamper_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full_market = synthetic_ohlcv(560, seed=409)
    tr, cal, ho, cad = 80, 30, 25, 21
    anchor = bt_mod.default_schedule_anchor(tr, cal, max_horizon=21)

    # Pick sealed_len so last index sits at offset 10 within its 21-day epoch
    rem = ((len(full_market) - 15) - anchor) % cad
    t_idx = (len(full_market) - 15) - rem + 10
    if t_idx + 12 >= len(full_market):
        t_idx -= cad
    assert (t_idx - anchor) % cad == 10
    assert ((t_idx + 2) - anchor) // cad == (t_idx - anchor) // cad
    assert ((t_idx + 11) - anchor) // cad == (t_idx - anchor) // cad + 1

    m_t = full_market.iloc[: t_idx + 1].reset_index(drop=True)
    m_t2 = full_market.iloc[: t_idx + 3].reset_index(drop=True)
    m_next = full_market.iloc[: t_idx + 12].reset_index(drop=True)

    proj = Project(tmp_path / "proj_epoch")
    off_ctx = proj.artifacts / ".offline-empty-context"

    bt_t = bt_mod.backtest_wave(
        proj,
        m_t,
        training_sessions=tr,
        calibration_sessions=cal,
        retrain_cadence=cad,
        holdout_sessions=ho,
        context_dir=off_ctx,
        promote_latest=True,
        retain_studies=2,
    )
    assert bt_t["cached"] is False
    assert bt_t["reused_epoch_study"] is False
    assert bt_t["study_lag_sessions"] == 0
    seal_t = json.loads((Path(bt_t["directory"]) / "seal.json").read_text(encoding="utf-8"))
    assert "prefix_frame_sha256" in seal_t

    # T+2 within same epoch reuses latest study cleanly without recomputation
    bt_t2_reuse = bt_mod.backtest_wave(
        proj,
        m_t2,
        training_sessions=tr,
        calibration_sessions=cal,
        retrain_cadence=cad,
        holdout_sessions=ho,
        context_dir=off_ctx,
        promote_latest=True,
        allow_epoch_reuse=True,
        retain_studies=2,
    )
    assert bt_t2_reuse["cached"] is True
    assert bt_t2_reuse["reused_epoch_study"] is True
    assert bt_t2_reuse["study_lag_sessions"] == 2
    assert bt_t2_reuse["study_id"] == bt_t["study_id"]

    # Predictions from forecast_wave reusing epoch study match refresh_backtest=True to < 1e-12
    mkt_path = tmp_path / "mkt_t2.parquet"
    m_t2.to_parquet(mkt_path, index=False)
    monkeypatch.setattr(cli_mod, "load_market", lambda _p: mkt_path)
    monkeypatch.setattr(forecast_mod, "exchange_today", lambda: str(m_t2["date"].iloc[-1]))
    monkeypatch.setattr(forecast_mod, "check_market_staleness", lambda *_a, **_kw: None)

    fc_reused = forecast_wave(
        proj,
        as_of="latest",
        sync_first=False,
        offline_context=True,
        run_backtest=True,
        refresh_backtest=False,
        training_sessions=tr,
        calibration_sessions=cal,
        holdout_sessions=ho,
        retain_studies=2,
    )
    assert fc_reused["backtest_reused_epoch"] is True
    assert fc_reused["backtest_study_lag_sessions"] == 2
    html_reused = Path(fc_reused["chart_path"]).read_text(encoding="utf-8")
    assert "同重训周期封存复用（距上次全量回测 +2 交易日" in html_reused

    fc_fresh = forecast_wave(
        proj,
        as_of="latest",
        sync_first=False,
        offline_context=True,
        run_backtest=True,
        refresh_backtest=True,
        training_sessions=tr,
        calibration_sessions=cal,
        holdout_sessions=ho,
        retain_studies=2,
    )
    assert fc_fresh["backtest_reused_epoch"] is False
    for h_s in ("1", "5", "21"):
        for fld in ("p_up", "q10_price", "q50_price", "q90_price", "path_low_q20_price", "p_downside_breach"):
            v_r = fc_reused["horizons"][h_s][fld]
            v_f = fc_fresh["horizons"][h_s][fld]
            assert v_r == pytest.approx(v_f, abs=1e-12), f"mismatch on h={h_s} {fld}"

    # Mutating a historical bar inside [:sealed_rows] must reject epoch reuse via prefix_frame_sha256
    # First re-promote T so latest points at T
    bt_mod._promote_wave_symlink(proj.artifacts / "wave-studies", bt_t["study_id"])
    m_t2_tampered = m_t2.copy()
    m_t2_tampered.loc[10, "index_close"] = float(m_t2_tampered.loc[10, "index_close"]) * 1.05
    monkeypatch.setattr(bt_mod, "ThreadPoolExecutor", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("recomputed!")))
    with pytest.raises(AssertionError, match="recomputed!"):
        bt_mod.backtest_wave(
            proj,
            m_t2_tampered,
            training_sessions=tr,
            calibration_sessions=cal,
            retrain_cadence=cad,
            holdout_sessions=ho,
            context_dir=off_ctx,
            allow_epoch_reuse=True,
            retain_studies=2,
        )

    # Crossing into the next 21-day retrain epoch automatically triggers recomputation
    with pytest.raises(AssertionError, match="recomputed!"):
        bt_mod.backtest_wave(
            proj,
            m_next,
            training_sessions=tr,
            calibration_sessions=cal,
            retrain_cadence=cad,
            holdout_sessions=ho,
            context_dir=off_ctx,
            allow_epoch_reuse=True,
            retain_studies=2,
        )

    # Mutually exclusive CLI flags: --skip-backtest and --refresh-backtest
    with pytest.raises(ValueError, match="refresh_backtest=True"):
        forecast_wave(proj, as_of="latest", sync_first=False, offline_context=True, run_backtest=False, refresh_backtest=True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["violet-nas", "--root", str(proj.root), "wave-forecast", "--no-sync", "--skip-backtest", "--refresh-backtest"],
    )
    with pytest.raises(SystemExit) as exc:
        cli_mod.main()
    assert exc.value.code == 1

    # retain_studies prunes excess folders while protecting latest symlink
    studies_root = proj.artifacts / "wave-studies"
    for idx in range(4):
        d = studies_root / f"dummy_old_{idx:02d}"
        d.mkdir(exist_ok=True)
        (d / "seal.json").write_text("{}", encoding="utf-8")
    pruned = bt_mod.prune_wave_studies(proj, keep=2)
    assert len(pruned) >= 2
    assert (studies_root / "latest").resolve().is_dir()


# ---------------------------------------------------------------------------
# 4. Execution discipline & anti-wick stop-loss card strip tests
# ---------------------------------------------------------------------------


def test_execution_guidance_all_branches_and_single_html() -> None:
    bt_ok = {"dev_qualified": True, "holdout_verified": True}
    bt_bad = {"dev_qualified": False, "holdout_verified": False}

    # 1) conflict_flat
    it_conf = _make_horizon(5, "2026-12-31", p_up=0.44, action="abstain", direction_median_conflict=True, backtest=bt_ok)
    eg_conf = build_horizon_execution_guidance(it_conf)
    assert eg_conf["stance_code"] == "conflict_flat"
    assert "防插针" in eg_conf["risk_rule_zh"]

    # 2) range_only (unqualified / month)
    it_unq = _make_horizon(5, "2026-12-31", p_up=0.63, action="act_long", dev_qualified=False, backtest=bt_bad)
    eg_unq = build_horizon_execution_guidance(it_unq)
    assert eg_unq["stance_code"] == "range_only"
    it_m = _make_horizon(21, "2027-01-25", p_up=0.61, action="act_long", backtest=bt_ok)
    assert build_horizon_execution_guidance(it_m, is_month=True)["stance_code"] == "range_only"

    # 3) risk_cap_delever (high breach alert + bullish prob must NOT suggest naked short)
    it_risk = _make_horizon(5, "2026-12-31", p_up=0.58, action="act_long", p_breach=0.42, barrier_elev_thr=0.30, backtest=bt_ok)
    eg_risk = build_horizon_execution_guidance(it_risk)
    assert eg_risk["stance_code"] == "risk_cap_delever"
    assert "非裸空信号" in eg_risk["risk_rule_zh"]
    assert eg_risk["stop_reference_price"] == pytest.approx(26950.0)

    # 3b) defensive_bear_high_risk (high breach + short signal)
    it_bhr = _make_horizon(5, "2026-12-31", p_up=0.41, action="act_short", p_breach=0.42, barrier_elev_thr=0.30, backtest=bt_ok)
    assert build_horizon_execution_guidance(it_bhr)["stance_code"] == "defensive_bear_high_risk"

    # 4) standard_long vs light_long tempered by h=1 high breach
    h1_calm = _make_horizon(1, "2026-12-24", p_up=0.55, p_breach=0.10, barrier_mod_thr=0.15, barrier_elev_thr=0.30, backtest=bt_ok)
    h1_hot = _make_horizon(1, "2026-12-24", p_up=0.55, p_breach=0.35, barrier_mod_thr=0.15, barrier_elev_thr=0.30, backtest=bt_ok)
    it_long = _make_horizon(5, "2026-12-31", p_up=0.61, action="act_long", rank_tier="top30", p_breach=0.10, barrier_mod_thr=0.15, barrier_elev_thr=0.30, backtest=bt_ok)
    eg_std = build_horizon_execution_guidance(it_long, h1_item=h1_calm, radar_stage=0)
    assert eg_std["stance_code"] == "standard_long"
    assert "26,950" in eg_std["risk_rule_zh"]
    eg_lgt = build_horizon_execution_guidance(it_long, h1_item=h1_hot, radar_stage=0)
    assert eg_lgt["stance_code"] == "light_long"

    # 5) defensive_short & light_defensive
    it_ds = _make_horizon(5, "2026-12-31", p_up=0.40, action="act_short", rank_tier="top30", p_breach=0.10, barrier_mod_thr=0.15, barrier_elev_thr=0.30, backtest=bt_ok)
    assert build_horizon_execution_guidance(it_ds)["stance_code"] == "defensive_short"
    it_ld = _make_horizon(5, "2026-12-31", p_up=0.46, action="act_short", rank_tier="top50", p_breach=0.10, barrier_mod_thr=0.15, barrier_elev_thr=0.30, backtest=bt_ok)
    assert build_horizon_execution_guidance(it_ld)["stance_code"] == "light_defensive"

    # 6) neutral_wait
    it_nw = _make_horizon(5, "2026-12-31", p_up=0.51, action="abstain", p_breach=0.10, barrier_mod_thr=0.15, barrier_elev_thr=0.30, backtest=bt_ok)
    assert build_horizon_execution_guidance(it_nw)["stance_code"] == "neutral_wait"

    # Render integration: .exec-strip inside all 3 Bento cards, audit attribute present, zero redundant top box
    market = synthetic_ohlcv(220, seed=101)
    engine, _ = run_swings(market)
    weekly = engine.weekly.completed_weeks_frame(include_live=True)
    degrees = {
        "daily_minor": _make_degree("daily_minor", []),
        "daily_intermediate": _make_degree("daily_intermediate", []),
        "daily_major": _make_degree("daily_major", []),
        "weekly_primary": _make_degree("weekly_primary", []),
    }
    payload = _make_full_payload(
        horizons={
            "1": h1_calm,
            "5": it_long,
            "21": it_m,
        },
        degrees=degrees,
    )
    html_text = render_html_chart(payload, market, weekly)
    assert html_text.count('data-role="execution-guidance"') == 3
    assert 'data-position-stance="standard_long"' in html_text
    assert 'data-position-stance="range_only"' in html_text
    assert "仓位与止损纪律" in html_text
    assert "仓位与风控纪律" in render_terminal_summary(payload)
    assert "执行纪律：" in render_markdown(payload)
