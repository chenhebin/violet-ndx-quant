"""Causality, Elliott rule faithfulness, 21-day purge, and end-to-end tests for violet_nas_preview_gen.wave."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.wave import (
    IncrementalWeeklyTracker,
    LiveLeg,
    WavePivot,
    analyze_snapshot,
    backtest_wave,
    build_wave_features,
    classify_corrective,
    detect_wave5_terminals,
    evaluate_fifth_extension,
    fit_progressive_channel,
    forecast_wave,
    parse_degree_state,
    render_terminal_summary,
    run_swings,
    sanitize_volume,
)
from violet_nas_preview_gen.wave.swings import DegreeSnapshot


def synthetic_ohlcv(size: int = 620, seed: int = 109) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.014, size)
    # Inject periodic trend waves so all degrees generate clean pivots
    t = np.arange(size, dtype=float)
    wave = 0.06 * np.sin(2 * np.pi * t / 45.0) + 0.03 * np.sin(2 * np.pi * t / 13.0)
    close = 100.0 * np.exp(np.cumsum(rets) + wave)
    open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.002, size))
    spread = np.abs(rng.normal(0.009, 0.004, size)) + 0.003
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    scale = 200.0
    dates = pd.bdate_range("2022-01-03", periods=size)
    vol = rng.integers(300_000, 900_000, size).astype(float)
    # Inject zero-volume sessions at the tail (like TradingView EOD backfill lag)
    vol[-2:] = 0.0
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": open_ * scale,
            "high": high * scale,
            "low": low * scale,
            "close": close * scale,
            "volume": vol,
            "index_open": open_,
            "index_high": high,
            "index_low": low,
            "index_close": close,
            "segment": 0,
            "valid_contract": True,
            "roll": False,
            "contract": "CME_MINI:NQH2027",
            "available_at": dates.tz_localize("UTC").strftime("%Y-%m-%dT22:00:00+00:00"),
            "complete": True,
        }
    )


def _mk_pivot(idx: int, price: float, kind: str, vol_mean: float = 500_000.0) -> WavePivot:
    day = (pd.Timestamp("2025-01-01") + pd.Timedelta(days=idx)).strftime("%Y-%m-%d")
    return WavePivot(
        index=idx,
        daily_index=idx,
        confirmed_at=idx + 1,
        confirmed_daily_index=idx + 1,
        date=day,
        confirmed_date=day,
        price=price,
        index_price=price,
        raw_price=price * 100.0,
        kind=kind,
        volume_peak=vol_mean * 1.2 if math.isfinite(vol_mean) else math.nan,
        volume_mean=vol_mean,
    )


def test_strict_causality_future_perturbation_and_weekly_cutoff():
    market = synthetic_ohlcv(420)
    cutoff = 360
    full_feat = build_wave_features(market)
    prefix_feat = build_wave_features(market.iloc[:cutoff])
    pd.testing.assert_frame_equal(full_feat.iloc[:cutoff], prefix_feat)

    mutated = market.copy()
    mutated.loc[cutoff:, ["open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"]] *= 15.0
    mutated.loc[cutoff:, "volume"] *= 50.0
    mut_feat = build_wave_features(mutated)
    pd.testing.assert_frame_equal(full_feat.iloc[:cutoff], mut_feat.iloc[:cutoff])

    # Weekly bar must NEVER be finalized mid-week before next week opens
    wk_tracker = IncrementalWeeklyTracker(multiplier=2.0)
    # Feed Monday..Friday of week 1
    for i, day in enumerate(("2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10")):
        wk_tracker.step_daily(i, day, 100.0, 102.0, 99.0, 101.0, 100.0, 102.0, 99.0, 101.0, 1000.0)
    assert len(wk_tracker._completed) == 0
    # Feed Monday of week 2 -> week 1 finalizes strictly on Monday of week 2
    wk_tracker.step_daily(5, "2025-01-13", 101.0, 103.0, 100.0, 102.0, 101.0, 103.0, 100.0, 102.0, 1000.0)
    assert len(wk_tracker._completed) == 1
    assert wk_tracker._completed[0]["end_date"] == "2025-01-10"


def test_zero_volume_sanitized_never_fake_shrinkage():
    assert math.isnan(sanitize_volume(0.0))
    assert math.isnan(sanitize_volume(-5.0))
    assert math.isnan(sanitize_volume(None))
    assert sanitize_volume(12345.0) == 12345.0


@pytest.mark.parametrize("direction", [1, -1])
def test_signed_realtime_fifth_extension_irregular_b_and_stage4_c(direction):
    # Build extended 5th wave: W1=10, W2=-5, W3=12, W4=-5, W5=24 (> max(10, 12))
    base_prices = [100.0, 110.0, 105.0, 117.0, 112.0, 136.0]
    prices = [200.0 + direction * p for p in base_prices]
    w6 = [
        _mk_pivot(i * 10, p, "low" if (i % 2 == 0) == (direction == 1) else "high", vol_mean=800_000.0)
        for i, p in enumerate(prices)
    ]
    # Finer-degree internal subwaves inside W5 (idx 40..50): sub1 at 43 (+8), sub2 at 45 (+4) -> ext_subwave2 = p4 + d*4
    finer = [
        _mk_pivot(43, prices[4] + direction * 8.0, "high" if direction == 1 else "low"),
        _mk_pivot(45, prices[4] + direction * 4.0, "low" if direction == 1 else "high"),
        _mk_pivot(48, prices[4] + direction * 18.0, "high" if direction == 1 else "low"),
    ]
    # Confirmed A pullback to subwave-2 area (retracement = 10/24 = 41.7%)
    a_price = prices[5] - direction * 10.0
    a_piv = _mk_pivot(56, a_price, "low" if direction == 1 else "high", vol_mean=600_000.0)

    # LIVE B bar immediately pierces W5 extreme (prices[5] + d*2) with shrinking volume (500k vs 800k)
    b_pierce = prices[5] + direction * 2.0
    b_close = prices[5] + direction * 1.0
    live = LiveLeg(
        direction=direction,
        extreme_index=60,
        extreme_daily_index=60,
        extreme_date="2025-03-02",
        extreme_price=b_pierce,
        extreme_index_price=b_pierce,
        extreme_raw_price=b_pierce * 100.0,
        frozen_atr=3.0,
        current_price=b_close,
        current_index_price=b_close,
        current_raw_price=b_close * 100.0,
        pullback_atr=0.2,
        leg_volume_mean=500_000.0,
    )
    alert = evaluate_fifth_extension(
        w6,
        (a_piv,),
        live,
        current_high_coord=b_pierce if direction == 1 else b_close,
        current_low_coord=b_close if direction == 1 else b_pierce,
        current_close_coord=b_close,
        current_atr=3.0,
        finer_pivots=finer,
    )
    assert alert.active is True
    assert alert.direction == direction
    assert alert.stage == 3
    assert alert.stage_name == "irregular_b_live"
    # Bullish irregular top -> negative signed risk; Bearish irregular bottom -> positive signed risk
    assert (alert.signed_risk < 0.0) if direction == 1 else (alert.signed_risk > 0.0)
    assert alert.subwave2_source == "finer_degree_subwave2"
    assert alert.ext_subwave2_coord == pytest.approx(prices[4] + direction * 4.0)
    assert alert.w4_origin_coord == pytest.approx(prices[4])
    assert alert.volume_status == "shrinking"
    assert alert.volume_divergence == 1.0

    # Zero/unavailable volume must NOT fake shrinking volume
    live_novol = LiveLeg(**{**live.__dict__, "leg_volume_mean": math.nan})
    alert_nv = evaluate_fifth_extension(
        w6,
        (a_piv,),
        live_novol,
        current_high_coord=b_pierce if direction == 1 else b_close,
        current_low_coord=b_close if direction == 1 else b_pierce,
        current_close_coord=b_close,
        current_atr=3.0,
        finer_pivots=finer,
    )
    assert alert_nv.stage == 3
    assert alert_nv.volume_status == "unavailable"
    assert math.isnan(alert_nv.volume_divergence)

    # Close falls back past W5 extreme after piercing -> immediate Stage 4 C breakdown
    c_close = prices[5] - direction * 2.0
    alert_c = evaluate_fifth_extension(
        w6,
        (a_piv,),
        live,
        current_high_coord=b_pierce if direction == 1 else c_close,
        current_low_coord=c_close if direction == 1 else b_pierce,
        current_close_coord=c_close,
        current_atr=3.0,
        finer_pivots=finer,
    )
    assert alert_c.stage == 4
    assert alert_c.stage_name == "post_ext_c"
    assert alert_c.signed_risk == pytest.approx(-direction * 1.0)


def test_progressive_parallel_channels_linear_and_log():
    # Uptrend: 0=(0,100), 1=(10,120), 2=(20,110), 3=(30,145), 4=(40,130)
    pts = [(0.0, 100.0), (10.0, 120.0), (20.0, 110.0), (30.0, 145.0), (40.0, 130.0)]
    ch02 = fit_progressive_channel("0-2||1", 1, pts[:3], current_t=20.0, current_p=110.0)
    assert ch02 is not None and ch02.valid
    assert ch02.slope == pytest.approx(0.5)
    assert ch02.channel_position == pytest.approx(0.0)
    b30, t30 = ch02.eval_coords(30.0)
    b40, t40 = ch02.eval_coords(40.0)
    # Strictly parallel rails: constant vertical width across time
    assert (t30 - b30) == pytest.approx(t40 - b40)

    # Stage 2-4||3 with throw-over above upper parallel rail
    ch24 = fit_progressive_channel("2-4||3", 1, pts, current_t=50.0, current_p=175.0, in_wave5=True, progress_ratio=1.0)
    assert ch24 is not None and ch24.valid
    assert ch24.slope == pytest.approx(1.0)  # (130 - 110) / (40 - 20)
    # At t=50: base=140, target=145 + 1*(50-30)=165 -> price=175 is pos=1.4, throw_over=0.4
    assert ch24.channel_position == pytest.approx(1.4)
    assert ch24.throw_over == pytest.approx(0.4)
    assert ch24.channel_breakdown == 0.0

    # Breakdown below base rail at t=50 (base=140, price=130 -> pos=-0.4, breakdown=0.4)
    ch24_brk = fit_progressive_channel("2-4||3", 1, pts, current_t=50.0, current_p=130.0)
    assert ch24_brk is not None and ch24_brk.channel_breakdown == pytest.approx(0.4)

    # Weekly log-scale channel: equal log-widths across time
    log_pts = [(t, math.log(p)) for t, p in pts]
    ch_log = fit_progressive_channel("2-4||3", 1, log_pts, current_t=50.0, current_p=math.log(165.0), log_scale=True)
    assert ch_log is not None and ch_log.valid
    b_lo, t_lo = ch_log.eval_index_prices(40.0)
    b_hi, t_hi = ch_log.eval_index_prices(50.0)
    assert (t_lo / b_lo) == pytest.approx(t_hi / b_hi)


def test_corrective_four_types_terminals_and_w2_w4_alternation():
    # Zigzag: A=-20, B=+10 (0.5), C=-22 (1.1)
    zz = classify_corrective([(0, 120), (5, 100), (10, 110), (15, 88)], current_atr=3.0)
    assert zz.kind == "zigzag"

    # Irregular flat: A=-20, B=+22 (1.1), C=-22 (1.1)
    fl = classify_corrective([(0, 120), (5, 100), (10, 122), (15, 100)], current_atr=3.0)
    assert fl.kind == "flat" and fl.subtype == "irregular_flat"

    # Contracting triangle: 6 alternating pivots converging highs and lows
    tri = classify_corrective([(0, 100), (4, 120), (8, 104), (12, 116), (16, 108), (20, 113)], current_atr=2.0)
    assert tri.kind == "triangle"

    # Combination: 8 pivots oscillating sideways with low net efficiency
    comb = classify_corrective(
        [(0, 100), (3, 110), (6, 101), (9, 109), (12, 100), (15, 110), (18, 102), (21, 103)],
        current_atr=2.0,
    )
    assert comb.kind == "combination"

    # Ending diagonal: overlapping 1/4, shrinking W5 < W3 < W1, converging trendlines
    ed = detect_wave5_terminals(
        [(0, 100), (5, 120), (10, 110), (15, 126), (20, 118), (25, 130)],
        direction=1,
        live_pullback_atr=0.2,
    )
    assert ed == "ending_diagonal"

    # Truncated fifth: W5 fails to pass W3 (135 vs 140) with >= 0.8x ATR pullback
    tf = detect_wave5_terminals(
        [(0, 100), (5, 115), (10, 108), (15, 140), (20, 125), (25, 138)],
        direction=1,
        live_pullback_atr=1.1,
    )
    assert tf == "truncated_fifth"

    # W2 deep (>=50%) -> W4 expects shallow [0.236, 0.382] alternation target
    p_deep = [
        _mk_pivot(0, 100.0, "low"),
        _mk_pivot(10, 120.0, "high"),
        _mk_pivot(18, 108.0, "low"),  # 60% retrace of W1
        _mk_pivot(30, 148.0, "high"),  # W3 = 40
    ]
    live_w4 = LiveLeg(
        direction=-1, extreme_index=36, extreme_daily_index=36, extreme_date="2025-02-06",
        extreme_price=136.0, extreme_index_price=136.0, extreme_raw_price=13600.0,
        frozen_atr=3.0, current_price=136.0, current_index_price=136.0, current_raw_price=13600.0,
        pullback_atr=0.0, leg_volume_mean=500_000.0,
    )
    snap = DegreeSnapshot(
        degree="daily_intermediate", timeframe="daily", log_scale=False,
        pivots=tuple(p_deep), live=live_w4, bar_index=36, daily_index=36,
        current_atr=3.0, current_high_coord=138.0, current_low_coord=136.0,
        current_close_coord=136.0, current_index_close=136.0, current_raw_close=13600.0,
    )
    ana = parse_degree_state(snap, ())
    w4_c = ana.primary if ana.primary.phase == "in_w4" else ana.alternate
    assert w4_c is not None and w4_c.phase == "in_w4"
    assert w4_c.alternation_expectation == "expect_shallow_sideways_w4"
    # 0.382 to 0.236 retrace of W3=40 from 148 -> [132.72, 138.56] (*100 raw)
    assert w4_c.target_zone_index == pytest.approx((148.0 - 0.382 * 40.0, 148.0 - 0.236 * 40.0))


def test_backtest_purge_cache_tamper_and_end_to_end_forecast_chart(tmp_path):
    project = Project(tmp_path)
    market = synthetic_ohlcv(600)

    # 1. Backtest across all 3 horizons (1, 5, 21) with smaller synthetic windows
    bt = backtest_wave(
        project,
        market,
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        holdout_sessions=40,
    )
    assert bt["cached"] is False
    for h_str in ("1", "5", "21"):
        hb = bt["summary"]["horizons"][h_str]
        assert hb["holdout"]["wave_faithful_logit"]["n"] > 0
        assert hb["holdout"]["wave_ordinary_control"]["n"] > 0
        assert hb["holdout"]["frequency"]["n"] > 0
        assert hb["holdout"]["always_up"]["n"] > 0
        assert "confidence_tiers" in bt["event_stats"][h_str]["development"]

    # 2. Cached reuse works cleanly
    bt2 = backtest_wave(
        project,
        market,
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        holdout_sessions=40,
    )
    assert bt2["cached"] is True
    assert bt2["study_id"] == bt["study_id"]

    # 3. Tampering with sealed artifact raises ValueError
    summary_file = Path(bt["directory"]) / "summary.json"
    original_text = summary_file.read_text(encoding="utf-8")
    summary_file.write_text(original_text + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="tampered"):
        backtest_wave(
            project,
            market,
            training_sessions=80,
            calibration_sessions=30,
            retrain_cadence=21,
            holdout_sessions=40,
        )
    summary_file.write_text(original_text, encoding="utf-8")

    # 4. End-to-end live forecast -> strictly single self-contained offline HTML with embedded DOM audit trail
    cutoff_date = str(market["date"].iloc[-1])
    res = forecast_wave(
        project,
        as_of=cutoff_date,
        market_override=market,
        run_backtest=True,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=40,
    )
    assert res["effective_date"] == cutoff_date
    assert res["volume_warning"] is not None  # tail has 0.0 volume
    assert set(res["horizons"]) == {"1", "5", "21"}
    for h_str in ("1", "5", "21"):
        item = res["horizons"][h_str]
        assert 0.0 <= item["p_up"] <= 1.0
        assert item["q10_price"] <= item["q50_price"] <= item["q90_price"]
        assert len(item["projected_path"]["primary"]) >= 2

    term = render_terminal_summary(res)
    assert "未来1天" in term and "未来1周" in term and "未来1月" in term

    assert set(res["strategy_playbooks"]) == {"1", "5", "21"}
    assert len(res["turning_point_checklist"]) >= 3

    # Strictly single-HTML output inside forecast directory (no stray .md / .json / seal.json sidecars)
    out_files = sorted(p.name for p in Path(res["output_dir"]).iterdir())
    assert out_files == ["chart.html"]
    assert res["report_path"] is None and res["json_path"] is None

    html_text = Path(res["chart_path"]).read_text(encoding="utf-8")
    assert "<svg" in html_text and "daily-svg" in html_text and "weekly-svg" in html_text
    assert "关键节点与应对方案" in html_text and "到期收盘范围" in html_text and "今日核心提要" not in html_text
    visible_html = html_text.split('<details class="audit-drawer"', 1)[0]
    assert "八成" not in visible_html
    # Embedded DOM audit trail for future programmatic back-tracking
    assert 'data-role="audit-trail"' in html_text
    assert html_text.count('data-role="horizon-record"') == 3
    audit_m = re.search(
        r'<script type="application/json" id="forecast-audit-json" data-role="audit-json">(.*?)</script>',
        html_text,
        flags=re.S,
    )
    assert audit_m is not None
    audit_parsed = json.loads(audit_m.group(1).replace("<\\/", "</"))
    assert audit_parsed["id"] == res["id"] and set(audit_parsed["horizons"]) == {"1", "5", "21"}
    # Strictly offline: zero external script/link URLs
    assert not re.search(r"<(script|link)[^>]+https?://", html_text, flags=re.IGNORECASE)

    # 5. Historical as-of forecast invariance against future mutation
    hist_date = str(market["date"].iloc[480])
    m_mut = market.copy()
    m_mut.loc[481:, ["open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"]] *= 9.0
    f1 = forecast_wave(
        project, as_of=hist_date, market_override=market, run_backtest=False,
        training_sessions=80, calibration_sessions=30, holdout_sessions=40,
    )
    f2 = forecast_wave(
        project, as_of=hist_date, market_override=m_mut, run_backtest=False,
        training_sessions=80, calibration_sessions=30, holdout_sessions=40,
    )
    for h_str in ("1", "5", "21"):
        assert f1["horizons"][h_str]["p_up"] == pytest.approx(f2["horizons"][h_str]["p_up"])
        assert f1["horizons"][h_str]["q50_price"] == pytest.approx(f2["horizons"][h_str]["q50_price"])
