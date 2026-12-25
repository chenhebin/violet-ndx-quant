"""Unit and end-to-end tests for Wave 2B (V3-01-caller, V3-02, V3-03-ui, V3-04-ui, V3-05-ui, V3-06, V3-08-ui, V3-09-wire, V3-10)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest

from test_wave_engine import synthetic_ohlcv
from violet_nas_preview_gen import cli as cli_mod
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.wave import backtest as bt_mod
from violet_nas_preview_gen.wave import features as feat_mod
from violet_nas_preview_gen.wave import forecast as forecast_mod
from violet_nas_preview_gen.wave.forecast import _build_strategy_playbooks, forecast_wave
from violet_nas_preview_gen.wave.ledger import LEDGER_FILENAME, load_ledger_entries
from violet_nas_preview_gen.wave.render import (
    _breach_level_zh,
    _plain_action_badge,
    _selective_action_zh,
    render_html_chart,
    render_markdown,
    render_terminal_summary,
)
from violet_nas_preview_gen.wave.swings import run_swings


def _make_horizon(
    h: int,
    target_date: str,
    *,
    p_up: float = 0.60,
    action: str = "act_long",
    rank_tier: str = "top30",
    anchor_degree: str | None = None,
    q10: float = 27200.0,
    q50: float = 28200.0,
    q90: float = 29100.0,
    path_low_q20: float | None = 26950.0,
    p_breach: float | None = 0.22,
    stop_price: float | None = 26800.0,
    barrier_verified: bool | None = True,
    barrier_mod_thr: float | None = None,
    barrier_elev_thr: float | None = None,
    barrier_cal_prec: float | None = None,
    dev_qualified: bool | None = True,
    direction_median_conflict: bool = False,
    backtest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    deg = anchor_degree or ("daily_minor" if h == 1 else ("daily_intermediate" if h == 5 else "weekly_primary"))
    return {
        "horizon": h,
        "label": {1: "未来 1 天", 5: "未来 1 周", 21: "未来 1 个月"}[h],
        "target_date": target_date,
        "anchor_degree": deg,
        "anchor_degree_zh": deg,
        "model_arm": "nq_macro_wave",
        "model_arm_zh": "纳指宏观波浪版",
        "dev_qualified": dev_qualified,
        "direction_median_conflict": direction_median_conflict,
        "signal_zh": "方向与中轴分歧，先观望" if direction_median_conflict else "偏看涨（信号较明确）",
        "signal_tier": "neutral" if direction_median_conflict else "moderate",
        "p_up": p_up,
        "p_down": 1.0 - p_up,
        "frequency_p_up": 0.54,
        "meta_confidence": 0.62,
        "meta_q50": 0.50,
        "meta_q70": 0.58,
        "meta_rank_tier": rank_tier,
        "confidence_tier": "high" if abs(p_up - 0.5) >= 0.08 else "medium",
        "selective_action": action,
        "p_downside_breach": p_breach,
        "barrier_stop_return": -0.04,
        "barrier_stop_price": stop_price,
        "barrier_target_mode": "support_breach",
        "barrier_moderate_threshold": barrier_mod_thr,
        "barrier_elevated_threshold": barrier_elev_thr,
        "barrier_cal_precision": barrier_cal_prec,
        "barrier_verified": barrier_verified,
        "selective_verified": True,
        "q10_price": q10,
        "q50_price": q50,
        "q90_price": q90,
        "q10_return": (q10 / 28000.0) - 1.0,
        "q50_return": (q50 / 28000.0) - 1.0,
        "q90_return": (q90 / 28000.0) - 1.0,
        "path_low_q20_return": ((path_low_q20 / 28000.0) - 1.0) if path_low_q20 is not None else None,
        "path_low_q20_price": path_low_q20,
        "invalidation_raw_price": 25800.0,
        "invalidation_reason": "测试失效位",
        "target_zone_raw": [28800.0, 29400.0],
        "projected_path": {
            "primary": [
                {"offset": 0, "date": "2026-12-23", "price": 28000.0},
                {"offset": h, "date": target_date, "price": q50},
            ],
            "alternate": [
                {"offset": 0, "date": "2026-12-23", "price": 28000.0},
                {"offset": h, "date": target_date, "price": q10},
            ],
        },
        "historical_analogs": {"n_days": 12, "distinct_episodes": 6, "low_sample": True},
        "backtest": backtest,
        "honesty_note": "重点看它的到期收盘范围",
        "fit_date": "2026-12-23",
        "latest_label_date": "2026-12-23",
    }


def _make_degree(deg: str, wins: list[dict[str, Any]], *, direction: int = 1, phase: str = "in_w5") -> dict[str, Any]:
    return {
        "degree": deg,
        "degree_zh": deg,
        "timeframe": "1W" if deg == "weekly_primary" else "1D",
        "log_scale": deg == "weekly_primary",
        "live_direction": direction,
        "live_extreme_date": "2026-12-23",
        "live_extreme_raw_price": 28000.0,
        "live_pullback_atr": 0.4,
        "primary": {
            "phase": phase,
            "phase_zh": "第 5 浪（末段冲刺）",
            "pattern": "impulse",
            "pattern_zh": "五浪",
            "direction": direction,
            "active_leg_direction": direction,
            "invalidation_raw_price": 25800.0,
            "target_zone_raw": [28800.0, 29400.0],
            "channel": {"direction": direction, "channel_position": 0.5, "now_target_raw": 29200.0},
            "extension_alert": {"active": False, "stage": 0, "stage_zh": "安全", "volume_status_zh": "正常"},
            "upcoming_time_windows": wins,
            "pivots": [],
        },
        "alternate": None,
    }


def _make_full_payload(
    horizons: dict[str, Any],
    degrees: dict[str, Any],
    *,
    anchor_close: float = 28000.0,
    calendar_fallback_warning: str | None = None,
    upstream_lag_warning: str | None = None,
    forward_ledger_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    playbooks, checklist = _build_strategy_playbooks(anchor_close, horizons, degrees)
    return {
        "id": "v3test0001",
        "created_at": "2026-12-23T22:15:00+00:00",
        "effective_date": "2026-12-23",
        "contract": "CME_MINI:NQH2027",
        "anchor_close": anchor_close,
        "anchor_index_close": 140.0,
        "price_scale": 200.0,
        "wave_code_sha256": "a" * 64,
        "market_sha256": "b" * 64,
        "context_fingerprint": "ctx-v3",
        "context_mode": "standard",
        "context_warning": None,
        "volume_warning": None,
        "calendar_source": "business_day_fallback" if calendar_fallback_warning else "cme_rule_calendar",
        "calendar_fallback_warning": calendar_fallback_warning,
        "upstream_lag_warning": upstream_lag_warning,
        "sync_info": None,
        "fifth_extension_radar": {"active": False, "stage": 0, "stage_zh": "安全", "volume_status_zh": "正常"},
        "horizons": horizons,
        "degrees": degrees,
        "strategy_playbooks": playbooks,
        "turning_point_checklist": checklist,
        "backtest_summary": None,
        "backtest_event_stats": None,
        "backtest_report_path": None,
        "forward_ledger_summary": forward_ledger_summary,
    }


def _render_html(payload: dict[str, Any]) -> str:
    mkt = synthetic_ohlcv(90, seed=701)
    eng, _ = run_swings(mkt)
    return render_html_chart(payload, mkt, eng.weekly.completed_weeks_frame(include_live=True))


def test_v3_02_strict_date_interval_decoupling_in_playbooks_and_renders() -> None:
    """Settlement dates strictly equal target_date; Fib/Lucas windows stay chronologically isolated in wave_window_note."""
    horizons = {
        "1": _make_horizon(1, "2026-12-24"),
        "5": _make_horizon(5, "2026-12-31"),
        "21": _make_horizon(21, "2027-01-22"),
    }
    degrees = {
        "daily_minor": _make_degree(
            "daily_minor",
            [
                {"offset_bars": 2, "offset_trading_days": 2, "date": "2026-12-28", "tag": "Fib(3)", "plain_tag": "3日变盘"},
            ],
        ),
        "daily_intermediate": _make_degree(
            "daily_intermediate",
            # Deliberately unsorted + duplicate date to verify deduplication & chronological sorting
            [
                {"offset_bars": 4, "offset_trading_days": 4, "date": "2026-12-29", "tag": "Fib(8)", "plain_tag": "8日变盘"},
                {"offset_bars": 3, "offset_trading_days": 3, "date": "2026-12-28", "tag": "Lucas(7)", "plain_tag": "7日变盘"},
                {"offset_bars": 3, "offset_trading_days": 3, "date": "2026-12-28", "tag": "Fib(7)", "plain_tag": "7日变盘"},
                {"offset_bars": 6, "offset_trading_days": 6, "date": "2027-01-04", "tag": "Fib(13)", "plain_tag": "13日变盘"},
            ],
        ),
        "daily_major": _make_degree("daily_major", []),
        "weekly_primary": _make_degree(
            "weekly_primary",
            [
                {"offset_bars": 2, "offset_trading_days": 10, "date": "2027-01-08", "tag": "Fib(7)", "plain_tag": "7周变盘"},
                {"offset_bars": 1, "offset_trading_days": 5, "date": "2026-12-31", "tag": "Lucas(6)", "plain_tag": "6周变盘"},
            ],
        ),
    }

    payload = _make_full_payload(horizons, degrees)
    playbooks = payload["strategy_playbooks"]
    by_h = {r["horizon"]: r for r in payload["turning_point_checklist"]}

    # Row date NEVER replaced or merged with Fib/Lucas window dates
    assert by_h[1]["date"] == "2026-12-24"
    assert by_h[1]["sort_date"] == "2026-12-24"
    assert by_h[1]["tag"] == "次日收盘结算"
    assert by_h[1]["wave_window_note"] == "2026-12-28（3日变盘）"
    assert playbooks["1"]["target_date"] == "2026-12-24"
    assert playbooks["1"]["checkpoint_window"] == "2026-12-24"

    assert by_h[5]["date"] == "2026-12-31"
    assert by_h[5]["tag"] == "1周收盘结算"
    assert by_h[5]["wave_window_note"] == "2026-12-28～12-29（7/8日变盘）"
    assert [w["date"] for w in by_h[5]["wave_time_windows"]] == ["2026-12-28", "2026-12-29"]

    assert by_h[21]["date"] == "2027-01-22"
    assert by_h[21]["tag"] == "1个月收盘结算"
    assert by_h[21]["wave_window_note"] == "2026-12-31～2027-01-08（6/7周变盘）"

    html_text = _render_html(payload)
    assert "<th>到期结算日与周期</th>" in html_text
    assert "观察窗口与节点" not in html_text
    assert 'class="wave-win-hint">波浪变盘窗：2026-12-28～12-29（7/8日变盘）（仅观察节奏拐点）</div>' in html_text
    assert 'class="wave-win-hint">波浪变盘窗：2026-12-31～2027-01-08（6/7周变盘）（仅观察节奏拐点）</div>' in html_text

    term = render_terminal_summary(payload)
    md = render_markdown(payload)
    assert "到期结算 2026-12-31（1周收盘结算）" in term
    assert "到期收盘区间" in term
    assert "波浪变盘窗：2026-12-28～12-29（7/8日变盘）" in term
    assert "盘中防插针下沿" in term
    assert "到期结算 `2026-12-31`（1周收盘结算）" in md
    assert "波浪变盘窗：`2026-12-28～12-29（7/8日变盘）`" in md
    assert "到期收盘区间" in md
    assert "盘中防插针下沿" in md


def test_v3_03_causal_barrier_tiering_and_empirical_alert_precision() -> None:
    """_breach_level_zh respects per-horizon causal thresholds and cards render holdout/cal precision cleanly."""
    assert _breach_level_zh(0.22, {"barrier_elevated_threshold": 0.20}) == ("风险偏高", "bear")
    assert _breach_level_zh(0.22, {"barrier_elevated_threshold": 0.35}) == ("中等留意", "warn")
    assert _breach_level_zh(0.18, {"barrier_moderate_threshold": 0.20, "barrier_elevated_threshold": 0.35}) == (
        "风险较低",
        "bull",
    )
    assert _breach_level_zh(0.14) == ("风险较低", "bull")
    assert _breach_level_zh(0.22) == ("中等留意", "warn")
    assert _breach_level_zh(0.32) == ("风险偏高", "bear")
    assert _breach_level_zh(None) == ("—", "neutral")

    horizons = {
        "1": _make_horizon(
            1,
            "2026-12-24",
            p_breach=0.22,
            stop_price=27100.0,
            barrier_verified=True,
            barrier_elev_thr=0.20,
            barrier_cal_prec=0.51,
            backtest={"holdout_verified": True, "dev_qualified": True, "holdout_barrier_precision": 0.64},
        ),
        "5": _make_horizon(
            5,
            "2026-12-31",
            p_breach=0.22,
            stop_price=26600.0,
            barrier_verified=True,
            barrier_elev_thr=0.35,
            barrier_cal_prec=0.58,
            backtest={"holdout_verified": True, "dev_qualified": True, "holdout_barrier_precision": None},
        ),
        "21": _make_horizon(
            21,
            "2027-01-22",
            p_breach=0.22,
            stop_price=25900.0,
            barrier_verified=False,
            barrier_elev_thr=0.30,
            barrier_cal_prec=0.45,
            backtest={"holdout_verified": False, "dev_qualified": False, "holdout_barrier_precision": 0.40},
        ),
    }
    degrees = {d: _make_degree(d, []) for d in ("daily_minor", "daily_intermediate", "daily_major", "weekly_primary")}
    html_text = _render_html(_make_full_payload(horizons, degrees))

    # h=1: prob 0.22 >= 0.20 -> 风险偏高, prefers holdout_barrier_precision 64%
    assert "22.0% · 风险偏高" in html_text
    assert "支撑轨 27,100 · 发警报时真破率 64%" in html_text
    # h=5: prob 0.22 < 0.35 -> 中等留意, falls back to barrier_cal_precision 58%
    assert "22.0% · 中等留意" in html_text
    assert "支撑轨 26,600 · 发警报时真破率 58%" in html_text
    # h=21: barrier_verified=False -> preserves 近期区分度偏弱
    assert "支撑轨 25,900 · 近期区分度偏弱" in html_text
    # Audit DOM attributes preserved & extended
    assert 'data-barrier-elevated-threshold="0.200000"' in html_text
    assert 'data-barrier-cal-precision="0.580000"' in html_text

    # Also verify barrier_verified=None preserves 未启用回测核验
    horizons["1"]["barrier_verified"] = None
    html_none = _render_html(_make_full_payload(horizons, degrees))
    assert "支撑轨 27,100 · 未启用回测核验" in html_none


def test_v3_04_v3_05_v3_08_conflict_qualification_capping_legend_and_path_low() -> None:
    """Qualification capping applies across ALL horizons; conflicts downgrade to neutral; path-low & new legend render cleanly."""
    # Direct unit tests of _plain_action_badge
    unqual_1d = _make_horizon(
        1,
        "2026-12-24",
        p_up=0.68,
        action="act_long",
        rank_tier="top30",
        dev_qualified=False,
        backtest={"holdout_verified": False, "dev_qualified": False},
    )
    assert _plain_action_badge(unqual_1d, is_month=False) == ("侧重区间 · 方向参考", "neutral")

    conflict_5d = _make_horizon(
        5,
        "2026-12-31",
        p_up=0.65,
        action="act_long",
        rank_tier="top30",
        dev_qualified=True,
        direction_median_conflict=True,
        backtest={"holdout_verified": True, "dev_qualified": True},
        path_low_q20=26780.0,
    )
    assert _plain_action_badge(conflict_5d, is_month=False) == ("模型分歧 · 观望为主", "neutral")

    month_unver = _make_horizon(
        21,
        "2027-01-22",
        p_up=0.62,
        action="act_long",
        dev_qualified=True,
        backtest={"holdout_verified": False, "dev_qualified": True},
        path_low_q20=None,
    )
    assert _plain_action_badge(month_unver, is_month=True) == ("侧重区间 · 方向参考", "neutral")

    # Dev failure can NEVER be rescued by holdout_verified=True
    dev_fail_ho_pass = _make_horizon(
        1,
        "2026-12-24",
        p_up=0.68,
        action="act_long",
        rank_tier="top30",
        dev_qualified=False,
        backtest={"holdout_verified": True, "dev_qualified": False},
    )
    assert _plain_action_badge(dev_fail_ho_pass, is_month=False) == ("侧重区间 · 方向参考", "neutral")
    assert _selective_action_zh("act_long", meta_rank_tier="top30", p_up=0.68, item=dev_fail_ho_pass) == (
        "★☆☆ 侧重区间（方向仅供参考）"
    )

    qualified_5d = _make_horizon(
        5,
        "2026-12-31",
        p_up=0.62,
        action="act_long",
        rank_tier="top30",
        dev_qualified=True,
        direction_median_conflict=False,
        backtest={"holdout_verified": True, "dev_qualified": True},
    )
    assert _plain_action_badge(qualified_5d, is_month=False) == ("明确偏多 · 顺势参考", "bull")

    degrees = {d: _make_degree(d, []) for d in ("daily_minor", "daily_intermediate", "daily_major", "weekly_primary")}
    html_text = _render_html(_make_full_payload({"1": unqual_1d, "5": conflict_5d, "21": month_unver}, degrees))

    visible_html = html_text.split('<details class="audit-drawer"', 1)[0]
    assert "八成" not in visible_html
    assert "预计波动范围" not in visible_html
    assert "到期收盘范围" in visible_html
    assert "到期收盘范围与中轴" in visible_html
    assert "青/橙线：波浪情景示意线（非逐日预测）" in visible_html
    assert "侧重区间 · 方向参考" in visible_html
    assert "模型分歧 · 观望为主" in visible_html
    # V3-08 path-low shown on h=5, clean fallback on h=21
    assert "中轴 28,200 ｜ 盘中防插针 26,780" in visible_html
    assert "区间中轴 28,200" in visible_html
    assert '"path_low_q20": 26780.0' in html_text
    assert "盘中防插针下沿：" in html_text
    # Audit DOM attributes
    assert 'data-path-low-q20="26780.000000"' in html_text
    assert 'data-dev-qualified="False"' in html_text
    assert 'data-direction-median-conflict="True"' in html_text


def test_v3_06_warnings_and_v3_01_scheduled_caller_and_snapshot_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify calendar_fallback_warning, upstream_lag_warning, lock_wave_context_snapshot, and predict_scheduled_wave_horizon wiring."""
    project = Project(tmp_path / "proj_v3_06")
    market = synthetic_ohlcv(340, seed=424)
    market_path = tmp_path / "market.parquet"
    market.to_parquet(market_path, index=False)

    last_date = str(market["date"].iloc[-1])
    next_session = (pd.Timestamp(last_date) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")

    monkeypatch.setattr(cli_mod, "load_market", lambda _proj: market_path)
    monkeypatch.setattr(forecast_mod, "exchange_today", lambda: next_session)
    monkeypatch.setattr(forecast_mod, "check_market_staleness", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        forecast_mod,
        "pre_forecast_sync",
        lambda *_a, **_kw: {
            "status_note_zh": "前置同步宽限期内",
            "session_status": {"latest_completed_session": next_session},
        },
    )
    monkeypatch.setattr(
        forecast_mod,
        "_future_trading_dates",
        lambda _p, eff, count=25: (
            pd.bdate_range(eff, periods=count + 1)[1:].strftime("%Y-%m-%d").tolist(),
            "business_day_fallback",
        ),
    )

    lock_calls: list[tuple[Project, Any]] = []
    ctx_dir = tmp_path / "locked_ctx"
    ctx_dir.mkdir()

    def _fake_lock_snapshot(proj: Project, cdir: Any = None) -> Path:
        lock_calls.append((proj, cdir))
        return ctx_dir

    monkeypatch.setattr(feat_mod, "lock_wave_context_snapshot", _fake_lock_snapshot, raising=False)
    monkeypatch.setattr(
        "violet_nas_preview_gen.nq_context.check_context_freshness",
        lambda _m, _c: {"fresh": True, "missing_sources": [], "stale_sources": {}},
    )

    sched_calls: list[tuple[int, str, bool]] = []

    def _fake_scheduled(
        mkt: pd.DataFrame,
        feats: pd.DataFrame,
        h: int,
        arm: str,
        *,
        training_sessions: int,
        calibration_sessions: int,
        fit_intervals: bool = True,
        peer_cache: Any = None,
        context_dir: Any = None,
        aci_checkpoints: Any = None,
    ) -> dict[str, Any]:
        sched_calls.append((h, arm, fit_intervals))
        close = float(mkt["close"].iloc[-1])
        return {
            "p_up": 0.61 if arm != "frequency" else 0.54,
            "p_down": 0.39 if arm != "frequency" else 0.46,
            "direction_median_conflict": (h == 5 and arm != "frequency"),
            "q10_return": -0.02,
            "q50_return": 0.005,
            "q90_return": 0.025,
            "q10_price": close * 0.98,
            "q50_price": close * 1.005,
            "q90_price": close * 1.025,
            "path_low_q20_return": -0.015,
            "path_low_q20_price": close * 0.985,
            "p_downside_breach": 0.24,
            "barrier_stop_return": -0.025,
            "barrier_stop_price": close * 0.975,
            "barrier_target_mode": "support_breach",
            "barrier_moderate_threshold": 0.14,
            "barrier_elevated_threshold": 0.22,
            "barrier_cal_precision": 0.61,
            "meta_confidence": 0.60,
            "meta_q50": 0.50,
            "meta_q70": 0.58,
            "meta_rank_tier": "top30",
            "confidence_tier": "medium",
            "selective_action": "act_long",
            "fit_date": str(mkt["date"].iloc[-1]),
            "latest_label_date": str(mkt["date"].iloc[-1]),
        }

    monkeypatch.setattr(bt_mod, "predict_scheduled_wave_horizon", _fake_scheduled, raising=False)

    payload = forecast_wave(
        project,
        as_of="latest",
        offline_context=False,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
    )

    # Snapshot locking & scheduled caller invoked cleanly
    assert len(lock_calls) == 1
    assert any(h == 5 and arm != "frequency" and fi is True for h, arm, fi in sched_calls)
    assert any(h == 5 and arm == "frequency" and fi is False for h, arm, fi in sched_calls)

    # V3-04 conflict propagated into signal_zh / signal_tier
    assert payload["horizons"]["5"]["direction_median_conflict"] is True
    assert payload["horizons"]["5"]["signal_zh"] == "方向与中轴分歧，先观望"
    assert payload["horizons"]["5"]["signal_tier"] == "neutral"
    # V3-03 / V3-08 fields propagated into horizon payload
    assert payload["horizons"]["1"]["barrier_elevated_threshold"] == pytest.approx(0.22)
    assert payload["horizons"]["1"]["barrier_moderate_threshold"] == pytest.approx(0.14)
    assert payload["horizons"]["1"]["barrier_cal_precision"] == pytest.approx(0.61)
    assert payload["horizons"]["1"]["path_low_q20_price"] is not None

    # V3-06 warnings populated and rendered inside .alert-strip
    assert payload["calendar_fallback_warning"] is not None
    assert "CME 节假日日历元数据" in payload["calendar_fallback_warning"]
    assert payload["upstream_lag_warning"] is not None
    assert next_session in payload["upstream_lag_warning"]
    assert last_date in payload["upstream_lag_warning"]

    html_text = Path(payload["chart_path"]).read_text(encoding="utf-8")
    assert 'data-role="upstream-lag-warning"' in html_text
    assert 'data-role="calendar-fallback-warning"' in html_text
    assert payload["upstream_lag_warning"] in html_text
    assert payload["calendar_fallback_warning"] in html_text
    assert "模型分歧 · 观望为主" in html_text


def test_v3_backtest_compact_fields_and_dev_qualified_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dev_qualified, holdout_barrier_precision, and holdout_path_low_coverage_80 propagate from backtest_wave into payload and HTML."""
    project = Project(tmp_path / "proj_bt_compact")
    market = synthetic_ohlcv(460, seed=515)
    last_date = str(market["date"].iloc[-1])

    mock_bt = {
        "study_id": "study-v3-bt",
        "report_path": str(tmp_path / "bt_report.md"),
        "summary": {
            "study_id": "study-v3-bt",
            "horizons": {
                "1": {
                    "selected_wave_arm": "nq_pure_wave",
                    "dev_qualified": False,
                    "development": {"nq_pure_wave": {"accuracy": 0.51, "down_recall": 0.10}},
                    "holdout": {
                        "always_up": {"accuracy": 0.54},
                        "frequency": {"accuracy": 0.54, "brier": 0.248},
                        "nq_pure_wave": {
                            "accuracy": 0.52,
                            "brier": 0.251,
                            "down_recall": 0.12,
                            "interval": {"coverage": 0.81, "path_low_coverage": 0.79},
                            "downside_barrier": {
                                "roc_auc": 0.68,
                                "brier": 0.16,
                                "baseline_brier": 0.20,
                                "high_risk_precision": 0.63,
                            },
                        },
                    },
                },
                "5": {
                    "selected_wave_arm": "nq_pure_wave",
                    "dev_qualified": True,
                    "development": {"nq_pure_wave": {"accuracy": 0.58, "down_recall": 0.20}},
                    "holdout": {
                        "always_up": {"accuracy": 0.55},
                        "frequency": {"accuracy": 0.55, "brier": 0.246},
                        "nq_pure_wave": {
                            "accuracy": 0.60,
                            "brier": 0.238,
                            "down_recall": 0.25,
                            "interval": {"coverage": 0.82, "path_low_coverage": 0.83},
                            "downside_barrier": {
                                "roc_auc": 0.71,
                                "brier": 0.15,
                                "baseline_brier": 0.19,
                                "high_risk_precision": 0.72,
                            },
                        },
                    },
                },
                "21": {
                    "selected_wave_arm": "nq_pure_wave",
                    "dev_qualified": False,
                    "development": {"nq_pure_wave": {"accuracy": 0.53, "down_recall": 0.08}},
                    "holdout": {
                        "always_up": {"accuracy": 0.57},
                        "frequency": {"accuracy": 0.57, "brier": 0.245},
                        "nq_pure_wave": {
                            "accuracy": 0.55,
                            "brier": 0.249,
                            "down_recall": 0.05,
                            "interval": {"coverage": 0.78, "path_low_coverage": 0.76},
                            "downside_barrier": {
                                "roc_auc": 0.50,
                                "brier": 0.25,
                                "baseline_brier": 0.24,
                                "high_risk_precision": 0.30,
                            },
                        },
                    },
                },
            },
        },
        "event_stats": {},
    }
    monkeypatch.setattr(forecast_mod, "backtest_wave", lambda *_a, **_kw: mock_bt)

    payload = forecast_wave(
        project,
        as_of=last_date,
        market_override=market,
        offline_context=True,
        run_backtest=True,
        training_sessions=60,
        calibration_sessions=25,
        holdout_sessions=25,
    )

    h1 = payload["horizons"]["1"]
    h5 = payload["horizons"]["5"]
    assert h1["dev_qualified"] is False
    assert h1["backtest"]["dev_qualified"] is False
    assert h1["backtest"]["holdout_verified"] is False
    assert h1["backtest"]["holdout_barrier_precision"] == pytest.approx(0.63)
    assert h1["backtest"]["holdout_path_low_coverage_80"] == pytest.approx(0.79)
    assert "到期收盘范围" in h1["honesty_note"]
    assert "八成" not in h1["honesty_note"]

    assert h5["dev_qualified"] is True
    assert h5["backtest"]["dev_qualified"] is True
    assert h5["backtest"]["holdout_verified"] is True
    assert h5["backtest"]["holdout_barrier_precision"] == pytest.approx(0.72)
    assert h5["backtest"]["holdout_path_low_coverage_80"] == pytest.approx(0.83)

    html_text = Path(payload["chart_path"]).read_text(encoding="utf-8")
    assert "发警报时真破率 63%" in html_text
    assert "发警报时真破率 72%" in html_text
    assert "侧重区间 · 方向参考" in html_text


def test_v3_09_v3_10_live_ledger_sealing_progressive_reconciliation_and_single_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end live runs seal Day 1 once, reconcile Day 1 h=1 on Day 3, keep single chart.html, and skip overrides."""
    project = Project(tmp_path / "proj_live_ledger")
    full_market = synthetic_ohlcv(480, seed=808)
    day1_market = full_market.iloc[:-2].reset_index(drop=True)
    day1_date = str(day1_market["date"].iloc[-1])
    day3_date = str(full_market["date"].iloc[-1])

    state: dict[str, Any] = {"df": day1_market, "today": day1_date}
    market_path = tmp_path / "live_market.parquet"

    def _load_market(_proj: Project) -> Path:
        state["df"].to_parquet(market_path, index=False)
        return market_path

    monkeypatch.setattr(cli_mod, "load_market", _load_market)
    monkeypatch.setattr(forecast_mod, "exchange_today", lambda: state["today"])
    monkeypatch.setattr(forecast_mod, "check_market_staleness", lambda *_a, **_kw: None)
    monkeypatch.setattr(forecast_mod, "pre_forecast_sync", lambda *_a, **_kw: {"status_note_zh": "同步正常"})

    # --- Day 1 first live run ---
    res_d1 = forecast_wave(
        project,
        as_of="latest",
        offline_context=True,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
    )
    assert res_d1["effective_date"] == day1_date
    assert res_d1["ledger_record_status"]["recorded"] is True
    assert res_d1["ledger_record_status"]["reason"] == "sealed_first_issuance"
    assert (project.data / LEDGER_FILENAME).is_file()
    assert len(load_ledger_entries(project, verify_integrity=True)) == 1

    # Strictly 1 single output file (chart.html) in output_dir
    out_files = sorted(p.name for p in Path(res_d1["output_dir"]).iterdir())
    assert out_files == ["chart.html"]

    html_d1 = Path(res_d1["chart_path"]).read_text(encoding="utf-8")
    visible_d1 = html_d1.split('<details class="audit-drawer"', 1)[0]
    assert "八成" not in visible_d1
    assert 'data-role="ledger-pill"' in html_d1
    assert "实盘账本：已封存 1 期 · 到期 0 笔" in html_d1
    assert 'data-role="forward-ledger-panel"' in html_d1
    assert "待到期结算 · 已封存 1 笔" in html_d1
    assert 'data-ledger-origins="1"' in html_d1
    assert 'data-ledger-matured="0"' in html_d1

    # Lossless audit JSON parses cleanly with no NaN or cyclic errors
    audit_m = re.search(
        r'<script type="application/json" id="forecast-audit-json" data-role="audit-json">(.*?)</script>',
        html_d1,
        flags=re.S,
    )
    assert audit_m is not None
    audit_data = json.loads(audit_m.group(1).replace("<\\/", "</"))
    assert audit_data["forward_ledger_summary"]["total_origins"] == 1
    assert audit_data["ledger_record_status"]["recorded"] is True

    # --- Day 1 re-run must NOT duplicate or overwrite entry #1 ---
    res_d1_dup = forecast_wave(
        project,
        as_of="latest",
        offline_context=True,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
    )
    assert res_d1_dup["ledger_record_status"]["recorded"] is False
    assert res_d1_dup["ledger_record_status"]["reason"] == "already_sealed_for_effective_date"
    assert len(load_ledger_entries(project, verify_integrity=True)) == 1

    # --- Advance market to Day 3 (+2 trading sessions) ---
    state["df"] = full_market
    state["today"] = day3_date
    res_d3 = forecast_wave(
        project,
        as_of="latest",
        offline_context=True,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
    )
    assert res_d3["effective_date"] == day3_date
    assert res_d3["ledger_record_status"]["recorded"] is True
    assert len(load_ledger_entries(project, verify_integrity=True)) == 2
    assert sorted(p.name for p in Path(res_d3["output_dir"]).iterdir()) == ["chart.html"]

    lsum_d3 = res_d3["forward_ledger_summary"]
    assert lsum_d3["total_origins"] == 2
    assert lsum_d3["by_horizon"]["1"]["matured_n"] == 1
    assert lsum_d3["by_horizon"]["1"]["pending_n"] == 1
    assert lsum_d3["by_horizon"]["5"]["matured_n"] == 0
    assert lsum_d3["by_horizon"]["21"]["matured_n"] == 0
    assert lsum_d3["total_matured_predictions"] == 1

    html_d3 = Path(res_d3["chart_path"]).read_text(encoding="utf-8")
    assert "实盘账本：已封存 2 期 · 到期 1 笔" in html_d3
    assert "已到期 1 笔（待结算 1 笔）" in html_d3
    assert 'data-ledger-origins="2"' in html_d3
    assert 'data-ledger-matured="1"' in html_d3

    # --- Historical / override run does NOT append to ledger ---
    res_override = forecast_wave(
        project,
        as_of=day3_date,
        market_override=full_market,
        offline_context=True,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
    )
    assert res_override["ledger_record_status"] == {
        "recorded": False,
        "reason": "historical_or_override_run",
    }
    assert len(load_ledger_entries(project, verify_integrity=True)) == 2


def test_v3_01_end_to_end_forecast_wave_matches_backtest_scored_rows(tmp_path: Path) -> None:
    """Real unmocked forecast_wave(as_of=d) matches backtest_wave scored rows to < 1e-12."""
    from test_v3_engine_parity import _write_v3_context

    market = synthetic_ohlcv(540, seed=2026)
    ctx_dir = tmp_path / "ctx_e2e"
    _write_v3_context(ctx_dir, market["date"], seed=2026, include_spot_ndx=True)
    proj = Project(tmp_path / "proj_e2e")

    bt = bt_mod.backtest_wave(
        proj,
        market,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=35,
        retrain_cadence=21,
        context_dir=ctx_dir,
    )
    study_dir = Path(bt["directory"])

    # Pick a date that is present in Holdout across all 3 horizons (1, 5, 21)
    ho_sets = []
    scored_by_h: dict[int, pd.DataFrame] = {}
    for h in (1, 5, 21):
        df_h = pd.read_parquet(study_dir / f"h{h}-scored.parquet")
        ho_h = df_h[df_h["split"] == "holdout"].set_index("date")
        scored_by_h[h] = ho_h
        ho_sets.append(set(ho_h.index))
    common_dates = sorted(set.intersection(*ho_sets))
    assert len(common_dates) >= 10
    check_date = common_dates[-2]

    # Run real forecast_wave as of check_date
    res = forecast_wave(
        proj,
        as_of=check_date,
        market_override=market,
        sync_first=False,
        offline_context=False,
        run_backtest=False,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=35,
        context_dir=ctx_dir,
    )
    assert res["effective_date"] == check_date

    for h in (1, 5, 21):
        selected_arm = bt["summary"]["horizons"][str(h)]["selected_wave_arm"]
        item = res["horizons"][str(h)]
        if item["model_arm"] == selected_arm:
            bt_row = scored_by_h[h].loc[check_date]
            assert item["fit_date"] == bt_row["fit_date"]
            for key in (
                "p_up",
                "q10_return",
                "q50_return",
                "q90_return",
                "path_low_q20_return",
                "p_downside_breach",
                "barrier_elevated_threshold",
                "meta_confidence",
            ):
                if key in bt_row.index and pd.notna(bt_row[key]):
                    assert abs(float(item[key]) - float(bt_row[key])) < 1e-12, f"h={h} {key} mismatch"

