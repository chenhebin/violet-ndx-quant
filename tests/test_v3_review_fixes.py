"""Regression tests for all 11 Wave 3 adversarial audit findings (P0-1..4, P1-1..4, P2-1..3)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_intraday_proxy import _assert_bit_identical, _make_ohlc_frame
from test_v3_engine_parity import _write_v3_context
from test_v3_forecast_render_ledger import _make_degree, _make_full_payload, _make_horizon, _render_html
from test_wave_engine import synthetic_ohlcv
from violet_nas_preview_gen.intraday_proxy import build_intraday_proxy_features
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.wave.backtest import (
    backtest_wave,
    build_enriched_wave_features,
    default_schedule_anchor,
    predict_scheduled_wave_horizon,
)
from violet_nas_preview_gen.wave.features import lock_wave_context_snapshot
from violet_nas_preview_gen.wave.forecast import forecast_wave
from violet_nas_preview_gen.wave.ledger import record_live_forecast, reconcile_forward_ledger
from violet_nas_preview_gen.wave.render import render_markdown, render_terminal_summary


def test_p0_1_and_p1_2_spot_ndx_same_day_revision_blocked_and_us_half_days_preserved() -> None:
    """P0-1 + P1-2: Post-NQ-close same-ET-day revisions/23:30 ET bars are blocked; US 13:00 ET half-days are preserved."""
    # Construct dates spanning Christmas Eve half-day (2024-12-24, EST UTC-5)
    dates = ["2024-12-20", "2024-12-23", "2024-12-24", "2024-12-26"]
    # NQ closes at 22:00Z (17:00 EST) on normal days, and 18:15Z (13:15 EST) on 2024-12-24 half-day
    nq_avail = [
        "2024-12-20T22:00:00Z",
        "2024-12-23T22:00:00Z",
        "2024-12-24T18:15:00Z",
        "2024-12-26T22:00:00Z",
    ]
    mkt_df = pd.DataFrame(
        {
            "date": dates,
            "available_at": nq_avail,
            "index_open": [20000.0, 20100.0, 20150.0, 20200.0],
            "index_high": [20120.0, 20220.0, 20250.0, 20310.0],
            "index_low": [19950.0, 20050.0, 20120.0, 20150.0],
            "index_close": [20080.0, 20180.0, 20230.0, 20280.0],
            "open": [20000.0, 20100.0, 20150.0, 20200.0],
            "high": [20120.0, 20220.0, 20250.0, 20310.0],
            "low": [19950.0, 20050.0, 20120.0, 20150.0],
            "close": [20080.0, 20180.0, 20230.0, 20280.0],
            "segment": [1, 1, 1, 1],
        }
    )
    # Cash NDX stamped by TradingView at 22:31Z (17:31 EST) on all sessions including 2024-12-24
    spot_ndx = pd.DataFrame(
        {
            "date": dates,
            "available_at": [f"{d}T22:31:00Z" for d in dates],
            "open": [19500.0, 19650.0, 19820.0, 19910.0],
            "high": [19620.0, 19800.0, 19920.0, 20050.0],
            "low": [19450.0, 19600.0, 19790.0, 19880.0],
            "close": [19580.0, 19760.0, 19890.0, 20010.0],
            "complete": [True, True, True, True],
        }
    )

    out_clean = build_intraday_proxy_features(mkt_df, spot_ndx_df=spot_ndx, spot_session_verified_regular=True)

    # P1-2: 2024-12-24 half-day (13:00 EST cash close <= 13:15 EST NQ close) MUST NOT be dropped!
    exp_ov_dec24 = float(np.log(19820.0 / 19760.0))
    exp_rth_dec24 = float(np.log(19890.0 / 19820.0))
    exp_ov_dec26 = float(np.log(19910.0 / 19890.0))
    assert out_clean["overnight_ret_1"].iloc[2] == pytest.approx(exp_ov_dec24, abs=1e-12)
    assert out_clean["rth_ret_1"].iloc[2] == pytest.approx(exp_rth_dec24, abs=1e-12)
    assert out_clean["overnight_ret_1"].iloc[3] == pytest.approx(exp_ov_dec26, abs=1e-12)

    # P0-1a: Adding a same-ET-day restatement at 23:30 EST (04:30Z+1) or 18:30 EST (23:30Z) MUST be blocked!
    rev_rows = pd.DataFrame(
        {
            "date": ["2024-12-23", "2024-12-23"],
            "available_at": ["2024-12-23T23:30:00Z", "2024-12-24T04:30:00Z"],
            "open": [19650.0, 19650.0],
            "high": [21000.0, 21500.0],
            "low": [19000.0, 18500.0],
            "close": [20999.0, 21499.0],
            "complete": [True, True],
        }
    )
    spot_with_same_day_rev = pd.concat([spot_ndx, rev_rows], ignore_index=True)
    out_rev = build_intraday_proxy_features(
        mkt_df, spot_ndx_df=spot_with_same_day_rev, spot_session_verified_regular=True
    )
    # On 2024-12-23 (evaluated at 22:00Z), neither 23:30Z nor 04:30Z+1 existed yet!
    assert out_rev["rth_ret_1"].iloc[1] == pytest.approx(out_clean["rth_ret_1"].iloc[1], abs=1e-15)

    # P0-1b: Single spot row published at 23:30 EST (04:30Z+1 > 19:30 EST ceiling) must NOT be rewound to 16:00 EST!
    spot_late = spot_ndx.copy()
    spot_late.loc[3, "available_at"] = "2024-12-27T04:30:00Z"  # 23:30 EST on 2024-12-26
    fut_only = build_intraday_proxy_features(mkt_df)
    out_late = build_intraday_proxy_features(mkt_df, spot_ndx_df=spot_late, spot_session_verified_regular=True)
    assert out_late["rth_ret_1"].iloc[3] == pytest.approx(fut_only["rth_ret_1"].iloc[3], abs=1e-12)


def test_p0_2_future_backfilled_intermediate_spot_date_zero_ulp_prefix_invariance() -> None:
    """P0-2: An intermediate spot date missing from market_df and published 1 month later cannot break spot_seg early."""
    mkt_df = pd.DataFrame(
        {
            "date": ["2026-01-14", "2026-01-15", "2026-01-19", "2026-01-20"],
            "available_at": [
                "2026-01-14T22:00:00Z",
                "2026-01-15T22:00:00Z",
                "2026-01-19T22:00:00Z",
                "2026-01-20T22:00:00Z",
            ],
            "index_open": [21000.0, 21100.0, 21200.0, 21250.0],
            "index_high": [21150.0, 21250.0, 21350.0, 21400.0],
            "index_low": [20950.0, 21050.0, 21150.0, 21200.0],
            "index_close": [21080.0, 21180.0, 21280.0, 21330.0],
            "open": [21000.0, 21100.0, 21200.0, 21250.0],
            "high": [21150.0, 21250.0, 21350.0, 21400.0],
            "low": [20950.0, 21050.0, 21150.0, 21200.0],
            "close": [21080.0, 21180.0, 21280.0, 21330.0],
            "segment": [1, 1, 1, 1],
        }
    )
    spot_base = pd.DataFrame(
        {
            "date": ["2026-01-14", "2026-01-15", "2026-01-19", "2026-01-20"],
            "available_at": [
                "2026-01-14T22:31:00Z",
                "2026-01-15T22:31:00Z",
                "2026-01-19T22:31:00Z",
                "2026-01-20T22:31:00Z",
            ],
            "open": [20500.0, 20620.0, 20900.0, 20950.0],
            "high": [20650.0, 20750.0, 21020.0, 21100.0],
            "low": [20450.0, 20580.0, 20850.0, 20900.0],
            "close": [20600.0, 20710.0, 20940.0, 21050.0],
            "complete": [True, True, True, True],
        }
    )
    # Backfill intermediate 2026-01-16 ONE MONTH LATER (2026-02-20) -> causally unknown on 2026-01-19!
    backfilled = pd.DataFrame(
        {
            "date": ["2026-01-16"],
            "available_at": ["2026-02-20T12:00:00Z"],
            "open": [20720.0],
            "high": [20850.0],
            "low": [20700.0],
            "close": [20810.0],
            "complete": [True],
        }
    )
    out_base = build_intraday_proxy_features(mkt_df, spot_ndx_df=spot_base, spot_session_verified_regular=True)
    out_backfill = build_intraday_proxy_features(
        mkt_df,
        spot_ndx_df=pd.concat([spot_base, backfilled], ignore_index=True),
        spot_session_verified_regular=True,
    )
    _assert_bit_identical(out_base, out_backfill)


def test_p0_3_p1_1_and_p2_3_historical_as_of_ledger_causality_strict_bool_and_price_guard(
    tmp_path: Path,
) -> None:
    """P0-3 + P1-1 + P2-3: Historical as_of caps ledger reconciliation; complete='false' stays pending; ch<=0 unscored."""
    project = Project(tmp_path / "proj_ledger_pit")
    mkt = synthetic_ohlcv(420, seed=199)
    d_early = str(mkt["date"].iloc[-30])
    d_mid = str(mkt["date"].iloc[-28])  # +2 days after d_early: h=1 matured, h=5 & h=21 NOT matured!
    d_late = str(mkt["date"].iloc[-15])  # future origin relative to d_mid

    def _seal_entry(eff_date: str, close_val: float) -> None:
        horizons = {
            "1": _make_horizon(1, eff_date),
            "5": _make_horizon(5, eff_date),
            "21": _make_horizon(21, eff_date),
        }
        degrees = {d: _make_degree(d, []) for d in ("daily_minor", "daily_intermediate", "daily_major", "weekly_primary")}
        pl = _make_full_payload(horizons, degrees, anchor_close=close_val)
        pl["id"] = f"id-{eff_date}"
        pl["effective_date"] = eff_date
        pl["anchor_index_close"] = close_val
        res = record_live_forecast(project, pl)
        assert res["recorded"] is True

    _seal_entry(d_early, float(mkt["index_close"].iloc[-30]))
    _seal_entry(d_late, float(mkt["index_close"].iloc[-15]))

    # P0-3: Historical forecast_wave at d_mid must only see 1 origin (d_early) and only h=1 matured!
    payload_mid = forecast_wave(
        project,
        as_of=d_mid,
        market_override=mkt,
        sync_first=False,
        offline_context=True,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
    )
    lsum = payload_mid["forward_ledger_summary"]
    assert lsum["total_origins"] == 1
    assert lsum["by_horizon"]["1"]["matured_n"] == 1
    assert lsum["by_horizon"]["5"]["matured_n"] == 0
    assert lsum["by_horizon"]["21"]["matured_n"] == 0

    # P1-1: String complete="false" on endpoint bar must keep h=1 pending (never truthy True!)
    mkt_str_bool = mkt.iloc[:-28].copy().reset_index(drop=True)  # ends at d_mid (-29) or -30..
    mkt_two = mkt.iloc[-30:-28].copy().reset_index(drop=True)
    mkt_two["complete"] = ["true", "false"]
    rec_incomplete = reconcile_forward_ledger(project, mkt_two, as_of_date=str(mkt_two["date"].iloc[-1]))
    assert rec_incomplete["by_horizon"]["1"]["matured_n"] == 0
    assert rec_incomplete["by_horizon"]["1"]["pending_n"] == 1

    # P2-3: Non-positive endpoint close or low_slice <= 0 marks status="invalid_price_unscored"
    mkt_bad_price = mkt.iloc[-30:-28].copy().reset_index(drop=True)
    mkt_bad_price.loc[1, "index_low"] = 0.0
    rec_bad = reconcile_forward_ledger(project, mkt_bad_price, as_of_date=str(mkt_bad_price["date"].iloc[-1]))
    assert rec_bad["by_horizon"]["1"]["matured_n"] == 0
    assert rec_bad["by_horizon"]["1"]["unscored_n"] == 1


def test_p0_4_p1_3_p2_1_p2_2_schedule_anchor_checkpoint_validation_and_symlink_protection(
    tmp_path: Path,
) -> None:
    """P0-4 + P1-3 + P2-1 + P2-2: Subset horizons share global anchor; mismatched checkpoints never crash; historical backtest preserves latest symlink; direct symlink context resolves."""
    market = synthetic_ohlcv(540, seed=303)
    ctx_root = tmp_path / "ctx_root"
    snap_a = ctx_root / "snapshots" / "snap_a"
    snap_b = ctx_root / "snapshots" / "snap_b"
    _write_v3_context(snap_a, market["date"], seed=303)
    _write_v3_context(snap_b, market["date"], seed=304)
    latest_link = ctx_root / "latest"
    os.symlink("snapshots/snap_a", latest_link)

    # P2-1: Passing symlink `latest_link` directly resolves and pins `snap_a`
    pinned = lock_wave_context_snapshot(None, latest_link)
    assert pinned == snap_a.resolve()
    tmp_relink = ctx_root / ".latest.tmp"
    os.symlink("snapshots/snap_b", tmp_relink)
    os.replace(tmp_relink, latest_link)
    assert pinned == snap_a.resolve()

    proj = Project(tmp_path / "proj_sched")
    # Run full latest backtest -> promotes wave-studies/latest
    bt_full = backtest_wave(
        proj,
        market,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=35,
        retrain_cadence=21,
        horizons=(1, 5),
        context_dir=snap_a,
    )
    studies_latest = proj.artifacts / "wave-studies" / "latest"
    assert studies_latest.is_symlink()
    assert os.readlink(studies_latest) == bt_full["study_id"]

    # P2-2: Serialized ACI checkpoints contain full hyperparameters & _meta
    assert bt_full["aci_checkpoints"]["_meta"]["schedule_anchor"] == default_schedule_anchor(80, 30, max_horizon=21)
    any_ckpt = next(iter(bt_full["aci_checkpoints"]["5"]["nq_macro_wave"].values()))
    for k in ("alpha", "gamma", "mode", "alpha_min", "alpha_max", "damping"):
        assert k in any_ckpt

    # P0-4: Passing bt_full["aci_checkpoints"] from horizons=(1, 5) into predict_scheduled_wave_horizon matches no-ckpt < 1e-12
    feats = build_enriched_wave_features(market, context_dir=snap_a)
    pred_with = predict_scheduled_wave_horizon(
        market,
        feats,
        5,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        context_dir=snap_a,
        aci_checkpoints=bt_full["aci_checkpoints"],
    )
    pred_without = predict_scheduled_wave_horizon(
        market,
        feats,
        5,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        context_dir=snap_a,
        aci_checkpoints=None,
    )
    assert abs(pred_with["q10_return"] - pred_without["q10_return"]) < 1e-12
    assert abs(pred_with["q90_return"] - pred_without["q90_return"]) < 1e-12

    # P0-4 fallback: Tampered/mismatched checkpoint cadence or anchor falls back cleanly without crashing!
    bad_ckpts = dict(bt_full["aci_checkpoints"])
    bad_ckpts["_meta"] = dict(bt_full["aci_checkpoints"]["_meta"], retrain_cadence=7)
    pred_fallback = predict_scheduled_wave_horizon(
        market,
        feats,
        5,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        context_dir=snap_a,
        aci_checkpoints=bad_ckpts,
    )
    assert abs(pred_fallback["q10_return"] - pred_without["q10_return"]) < 1e-12

    # P1-3: Historical as_of backtest must NOT hijack wave-studies/latest!
    hist_date = str(market["date"].iloc[-25])
    bt_hist = backtest_wave(
        proj,
        market,
        as_of=hist_date,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=35,
        retrain_cadence=21,
        horizons=(1, 5),
        context_dir=snap_a,
    )
    assert bt_hist["study_id"] != bt_full["study_id"]
    assert os.readlink(studies_latest) == bt_full["study_id"]


def test_p1_4_consistent_honesty_capping_across_cli_markdown_html_and_tooltips() -> None:
    """P1-4: Unqualified or conflicting horizons never emit 3-star 强信号出手 in CLI, Markdown, or SVG hover tooltips."""
    unqual_1d = _make_horizon(
        1,
        "2026-12-24",
        p_up=0.68,
        action="act_long",
        rank_tier="top30",
        dev_qualified=False,
        backtest={"holdout_verified": False, "dev_qualified": False},
    )
    conflict_5d = _make_horizon(
        5,
        "2026-12-31",
        p_up=0.66,
        action="act_long",
        rank_tier="top30",
        dev_qualified=True,
        direction_median_conflict=True,
        backtest={"holdout_verified": True, "dev_qualified": True},
    )
    unver_21d = _make_horizon(
        21,
        "2027-01-22",
        p_up=0.64,
        action="act_long",
        rank_tier="top30",
        dev_qualified=True,
        backtest={"holdout_verified": False, "dev_qualified": True},
    )
    degrees = {d: _make_degree(d, []) for d in ("daily_minor", "daily_intermediate", "daily_major", "weekly_primary")}
    payload = _make_full_payload({"1": unqual_1d, "5": conflict_5d, "21": unver_21d}, degrees)

    term = render_terminal_summary(payload)
    md = render_markdown(payload)
    html_text = _render_html(payload)

    for text in (term, md, html_text):
        assert "强信号出手" not in text
        assert "精选试多" not in text
    assert "侧重区间（方向仅供参考）" in term
    assert "模型分歧（建议观望）" in term
    assert "侧重区间（方向仅供参考）" in md
    assert "模型分歧（建议观望）" in md
    assert "侧重区间（方向仅供参考）" in html_text
    assert "模型分歧（建议观望）" in html_text
