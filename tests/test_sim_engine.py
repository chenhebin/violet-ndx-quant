"""Unit and property tests for offline simulation policies, execution venue, and metrics engine."""

from __future__ import annotations

import ast
from dataclasses import replace
from datetime import date, timedelta
import json
import math
from pathlib import Path

import pytest

from violet_nas_preview_gen.sim.execution import NextOpenBarSimVenue
from violet_nas_preview_gen.sim.metrics import (
    compute_yearly_attribution,
    downsample_strategy_curves,
    evaluate_simulation_grid,
    simulate_policy_series,
    summarize_fills,
)
from violet_nas_preview_gen.sim.policies import (
    BenchmarkBuyAndHoldPolicy,
    CardDisciplinePolicy,
    LongOnlyRiskManagedPolicy,
    VolTargetCtaPolicy,
    _long_anti_wick_stop,
    _short_stop,
    build_default_policies,
)
from violet_nas_preview_gen.sim.ports import (
    AccountState,
    BarObservation,
    DEFAULT_INITIAL_CAPITAL,
    ExecutionVenuePort,
    InstrumentProfile,
    MNQ_MICRO_FUTURES,
    PositionSizingPolicy,
    QQQ_NORMALIZED_1X,
    STRATEGY_A_LONG_SHIELD,
    STRATEGY_B_VOL_CTA,
    STRATEGY_BENCHMARK_BH,
    STRATEGY_C_CARD_DISCIPLINE,
    STRATEGY_ORDER,
    SignalSnapshot,
    TargetOrder,
)

SIM_DIR = Path(__file__).resolve().parent.parent / "violet_nas_preview_gen" / "sim"


def _make_signal(
    dt: str = "2025-01-02",
    *,
    split: str = "holdout",
    anchor_close: float = 20_000.0,
    anchor_index_close: float = 100.0,
    realized_vol_20d: float = 0.20,
    h5_p_up: float = 0.56,
    h5_selective_action: str | None = "act_long",
    h5_meta_rank_tier: str | None = "top30",
    h5_q10_price: float | None = None,
    h5_q50_price: float | None = None,
    h5_q90_price: float | None = None,
    h5_path_low_q20_price: float | None = None,
    h5_p_breach: float | None = 0.05,
    h5_conflict: bool = False,
    h1_p_breach: float | None = 0.05,
    card_stance_code: str = "standard_long",
    radar_stage: int = 0,
) -> SignalSnapshot:
    q10 = anchor_close * 0.975 if h5_q10_price is None else h5_q10_price
    q50 = anchor_close * 1.005 if h5_q50_price is None else h5_q50_price
    q90 = anchor_close * 1.030 if h5_q90_price is None else h5_q90_price
    path_low = anchor_close * 0.972 if h5_path_low_q20_price is None else h5_path_low_q20_price
    return SignalSnapshot(
        date=dt,
        split=split,
        anchor_close=anchor_close,
        anchor_index_close=anchor_index_close,
        realized_vol_20d=realized_vol_20d,
        h5_p_up=h5_p_up,
        h5_selective_action=h5_selective_action,
        h5_meta_rank_tier=h5_meta_rank_tier,
        h5_q10_price=q10,
        h5_q50_price=q50,
        h5_q90_price=q90,
        h5_path_low_q20_price=path_low,
        h5_p_breach=h5_p_breach,
        h5_conflict=h5_conflict,
        h1_p_breach=h1_p_breach,
        card_stance_code=card_stance_code,
        radar_stage=radar_stage,
    )


def _make_bar(
    dt: str,
    *,
    open_px: float,
    high_px: float,
    low_px: float,
    close_px: float,
    scale: float = 200.0,
    roll: bool = False,
    segment: int = 0,
) -> BarObservation:
    return BarObservation(
        date=dt,
        open=open_px,
        high=high_px,
        low=low_px,
        close=close_px,
        index_open=open_px / scale,
        index_high=high_px / scale,
        index_low=low_px / scale,
        index_close=close_px / scale,
        roll=roll,
        segment=segment,
    )


def _generate_synthetic_series(
    n_dev: int = 200,
    n_holdout: int = 180,
) -> tuple[list[SignalSnapshot], list[BarObservation]]:
    """Build multi-year deterministic signals & bars spanning 2020, 2022, 2025, 2026."""
    bars: list[BarObservation] = []
    signals: list[SignalSnapshot] = []

    def _weekdays(start: date, count: int) -> list[date]:
        out: list[date] = []
        cur = start
        while len(out) < count:
            if cur.weekday() < 5:
                out.append(cur)
            cur += timedelta(days=1)
        return out

    dev_dates = _weekdays(date(2020, 1, 2), n_dev // 2) + _weekdays(
        date(2022, 1, 3), n_dev - (n_dev // 2)
    )
    holdout_dates = _weekdays(date(2025, 1, 2), n_holdout // 2) + _weekdays(
        date(2026, 1, 2), n_holdout - (n_holdout // 2) + 1
    )
    all_dates = [(d, "development") for d in dev_dates] + [(d, "holdout") for d in holdout_dates]

    idx_close = 100.0
    scale = 200.0
    for i, (dt_obj, split) in enumerate(all_dates):
        dt_str = dt_obj.isoformat()
        rolled = i > 0 and (i % 63 == 0)
        if rolled:
            scale *= 1.012  # +1.2% quarterly carry basis jump

        # Deterministic regime swings with an embedded crash window in both splits
        if 40 <= i <= 52 or (n_dev + 45) <= i <= (n_dev + 58):
            ov_r = -0.006
            rth_r = -0.014
            low_extra = -0.018
            high_extra = 0.005
            p_up = 0.44 if (i % 2 == 0) else 0.49
            action = "act_short" if p_up <= 0.46 else None
            stance = "defensive_short" if p_up <= 0.46 else "risk_cap_delever"
            h1_br = 0.35
            rv = 0.34
        else:
            wave = math.sin(i * 0.27)
            ov_r = 0.001 + 0.002 * wave
            rth_r = 0.0015 + 0.005 * math.cos(i * 0.19)
            low_extra = -0.007
            high_extra = 0.008
            p_up = 0.50 + 0.08 * math.sin(i * 0.17)
            if p_up >= 0.55:
                action = "act_long"
                stance = "standard_long"
            elif p_up >= 0.52:
                action = None
                stance = "light_long"
            elif p_up <= 0.46:
                action = "act_short"
                stance = "light_defensive"
            else:
                action = None
                stance = "neutral_wait"
            h1_br = 0.10
            rv = 0.18 + 0.04 * abs(wave)

        idx_open = idx_close * (1.0 + ov_r)
        idx_close_new = idx_open * (1.0 + rth_r)
        idx_low = min(idx_open, idx_close_new) * (1.0 + low_extra)
        idx_high = max(idx_open, idx_close_new) * (1.0 + high_extra)

        bar = BarObservation(
            date=dt_str,
            open=idx_open * scale,
            high=idx_high * scale,
            low=idx_low * scale,
            close=idx_close_new * scale,
            index_open=idx_open,
            index_high=idx_high,
            index_low=idx_low,
            index_close=idx_close_new,
            roll=rolled,
            segment=0,
        )
        bars.append(bar)
        idx_close = idx_close_new

        if i < len(all_dates) - 1:
            signals.append(
                _make_signal(
                    dt=dt_str,
                    split=split,
                    anchor_close=bar.close,
                    anchor_index_close=bar.index_close,
                    realized_vol_20d=rv,
                    h5_p_up=p_up,
                    h5_selective_action=action,
                    h5_meta_rank_tier="top30" if p_up >= 0.55 else "mid",
                    h1_p_breach=h1_br,
                    h5_p_breach=0.32 if h1_br > 0.30 else 0.08,
                    h5_conflict=(i % 29 == 0),
                    card_stance_code=stance,
                    radar_stage=3 if (i % 37 == 0) else 0,
                )
            )

    return signals, bars


def test_sim_modules_have_zero_wave_or_cli_imports() -> None:
    forbidden = ("violet_nas_preview_gen.wave", "violet_nas_preview_gen.cli")
    for fname in ("policies.py", "execution.py", "metrics.py"):
        py_path = SIM_DIR / fname
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not (alias.name == bad or alias.name.startswith(f"{bad}."))
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not (node.module == bad or node.module.startswith(f"{bad}."))


def test_protocol_conformance_and_policy_ordering() -> None:
    policies = build_default_policies()
    assert tuple(policies.keys()) == STRATEGY_ORDER
    for sid, policy in policies.items():
        assert isinstance(policy, PositionSizingPolicy)
        assert policy.strategy_id == sid
        assert policy.label_zh

    venue = NextOpenBarSimVenue()
    assert isinstance(venue, ExecutionVenuePort)


def test_anti_wick_stops_and_policy_decision_rules() -> None:
    sig_tight = _make_signal(
        anchor_close=20_000.0,
        h5_q10_price=19_900.0,
        h5_path_low_q20_price=19_920.0,
        h5_q90_price=20_100.0,
    )
    stop_ret, stop_px = _long_anti_wick_stop(sig_tight)
    assert stop_ret == pytest.approx(-0.018)
    assert stop_px == pytest.approx(round(20_000.0 * (1.0 - 0.018), 2))

    s_ret, s_px = _short_stop(sig_tight)
    assert s_ret == pytest.approx(0.018)
    assert s_px == pytest.approx(round(20_000.0 * 1.018, 2))

    sig_wide = _make_signal(
        anchor_close=20_000.0,
        h5_q10_price=18_000.0,
        h5_path_low_q20_price=17_800.0,
        h5_q90_price=22_500.0,
    )
    assert _long_anti_wick_stop(sig_wide)[0] == pytest.approx(-0.075)
    assert _short_stop(sig_wide)[0] == pytest.approx(0.075)
    assert _long_anti_wick_stop(_make_signal(anchor_close=0.0)) == (None, None)

    venue = NextOpenBarSimVenue()
    flat_state = venue.initial_state("2025-01-01", QQQ_NORMALIZED_1X)
    p1 = LongOnlyRiskManagedPolicy()

    # Strong long
    o_strong = p1.decide(
        _make_signal(h5_p_up=0.56, h5_meta_rank_tier="top30", h5_selective_action="act_long"),
        flat_state,
        QQQ_NORMALIZED_1X,
    )
    assert o_strong.target_weight == pytest.approx(1.0)
    assert o_strong.stop_return_from_signal_close is not None

    # Dual breach damper caps to 0.35
    o_dual = p1.decide(
        _make_signal(h5_p_up=0.60, h1_p_breach=0.35, h5_p_breach=0.35),
        flat_state,
        QQQ_NORMALIZED_1X,
    )
    assert o_dual.target_weight == pytest.approx(0.35)
    assert o_dual.stance_label_zh == "双周期破位高危降仓"

    # Turnover deadband (< 0.12) keeps previous weight when no breach alert
    prev_held = replace(flat_state, weight=0.90)
    o_db = p1.decide(
        _make_signal(h5_p_up=0.54, h5_meta_rank_tier="mid", h5_selective_action="act_long"),
        prev_held,
        QQQ_NORMALIZED_1X,
    )
    assert o_db.target_weight == pytest.approx(0.90)

    # CTA short attaches short stop, h1_elev caps long, and 0.15 deadband holds same-sign weight
    p2 = VolTargetCtaPolicy()
    o_cta_short = p2.decide(
        _make_signal(h5_p_up=0.42, h5_selective_action="act_short", realized_vol_20d=0.15),
        flat_state,
        QQQ_NORMALIZED_1X,
    )
    assert o_cta_short.target_weight < 0.0
    assert o_cta_short.stop_return_from_signal_close is not None
    assert o_cta_short.stop_return_from_signal_close > 0.0

    o_cta_h1 = p2.decide(
        _make_signal(h5_p_up=0.60, realized_vol_20d=0.15, h1_p_breach=0.35),
        flat_state,
        QQQ_NORMALIZED_1X,
    )
    assert o_cta_h1.target_weight == pytest.approx(0.50)

    o_cta_db = p2.decide(
        _make_signal(h5_p_up=0.55, realized_vol_20d=0.15, h1_p_breach=0.05),
        replace(flat_state, weight=0.65),
        QQQ_NORMALIZED_1X,
    )
    # raw_dir = 0.45 + 5.5*0.05 = 0.725, vol_scale=1.0 -> |0.725 - 0.65| = 0.075 < 0.15
    assert o_cta_db.target_weight == pytest.approx(0.65)

    # Card discipline maps all stance codes + fallback
    p3 = CardDisciplinePolicy()
    assert p3.decide(_make_signal(card_stance_code="standard_long"), flat_state, QQQ_NORMALIZED_1X).target_weight == 1.0
    assert p3.decide(_make_signal(card_stance_code="defensive_short"), flat_state, QQQ_NORMALIZED_1X).target_weight == 0.0
    assert p3.decide(_make_signal(card_stance_code="unseen_code"), flat_state, QQQ_NORMALIZED_1X).target_weight == 0.35

    # Benchmark buy & hold has no stop
    p4 = BenchmarkBuyAndHoldPolicy()
    o_bh = p4.decide(_make_signal(), flat_state, QQQ_NORMALIZED_1X)
    assert o_bh.target_weight == 1.0
    assert o_bh.stop_return_from_signal_close is None
    assert o_bh.stop_price_raw is None


def test_quarterly_roll_immunity_normalized_and_mnq() -> None:
    venue = NextOpenBarSimVenue()
    prev_bar = BarObservation(
        date="2025-03-14",
        open=20_000.0,
        high=20_000.0,
        low=20_000.0,
        close=20_000.0,
        index_open=100.0,
        index_high=100.0,
        index_low=100.0,
        index_close=100.0,
        roll=False,
        segment=0,
    )
    # Raw price jumps +1.5% purely from carry basis while continuous index is completely flat.
    roll_bar = BarObservation(
        date="2025-03-17",
        open=20_300.0,
        high=20_300.0,
        low=20_300.0,
        close=20_300.0,
        index_open=100.0,
        index_high=100.0,
        index_low=100.0,
        index_close=100.0,
        roll=True,
        segment=0,
    )

    # 1. QQQ_NORMALIZED_1X
    st_norm = AccountState(
        date="2025-03-14",
        equity_usd=100_000.0,
        cash_usd=0.0,
        weight=1.0,
        contracts=0,
        notional_usd=100_000.0,
        margin_used_usd=0.0,
        peak_equity_usd=100_000.0,
        drawdown_pct=0.0,
    )
    order_norm = TargetOrder(
        signal_date="2025-03-14",
        strategy_id=STRATEGY_BENCHMARK_BH,
        target_weight=1.0,
    )
    fill_norm = venue.step(st_norm, prev_bar, roll_bar, order_norm, QQQ_NORMALIZED_1X)
    expected_roll_norm = 100_000.0 * (QQQ_NORMALIZED_1X.roll_cost_bps * 1e-4)
    assert fill_norm.rolled is True
    assert fill_norm.gross_pnl_usd == pytest.approx(0.0, abs=1e-9)
    assert fill_norm.commission_usd == pytest.approx(0.0, abs=1e-9)
    assert fill_norm.slippage_usd == pytest.approx(0.0, abs=1e-9)
    assert fill_norm.roll_cost_usd == pytest.approx(expected_roll_norm, abs=1e-9)
    assert fill_norm.net_pnl_usd == pytest.approx(-expected_roll_norm, abs=1e-9)

    # 2. MNQ_MICRO_FUTURES (2 contracts held across roll: 2 * 20300 * $2 = $81,200 ~ 0.812 weight)
    st_mnq = AccountState(
        date="2025-03-14",
        equity_usd=100_000.0,
        cash_usd=95_200.0,
        weight=0.80,
        contracts=2,
        notional_usd=80_000.0,
        margin_used_usd=4_800.0,
        peak_equity_usd=100_000.0,
        drawdown_pct=0.0,
    )
    order_mnq = TargetOrder(
        signal_date="2025-03-14",
        strategy_id=STRATEGY_BENCHMARK_BH,
        target_weight=0.80,
    )
    fill_mnq = venue.step(st_mnq, prev_bar, roll_bar, order_mnq, MNQ_MICRO_FUTURES)
    expected_roll_mnq = 2 * (
        MNQ_MICRO_FUTURES.roll_ticks_per_contract * MNQ_MICRO_FUTURES.tick_value_usd
        + 2.0 * MNQ_MICRO_FUTURES.commission_per_contract
    )
    assert fill_mnq.rolled is True
    assert fill_mnq.open_contracts == 2
    assert fill_mnq.end_contracts == 2
    assert fill_mnq.gross_pnl_usd == pytest.approx(0.0, abs=1e-9)
    assert fill_mnq.commission_usd == pytest.approx(0.0, abs=1e-9)
    assert fill_mnq.slippage_usd == pytest.approx(0.0, abs=1e-9)
    assert fill_mnq.roll_cost_usd == pytest.approx(expected_roll_mnq, abs=1e-9)
    assert fill_mnq.net_pnl_usd == pytest.approx(-expected_roll_mnq, abs=1e-9)


def test_causal_next_open_execution_zero_lookahead() -> None:
    signals, bars = _generate_synthetic_series(n_dev=20, n_holdout=15)
    venue = NextOpenBarSimVenue()
    policy = LongOnlyRiskManagedPolicy()

    bars_by_date_a = {b.date: b for b in bars}
    ordered_dates = [b.date for b in bars]
    fills_a = simulate_policy_series(
        signals, bars_by_date_a, ordered_dates, policy, venue, QQQ_NORMALIZED_1X
    )

    # Corrupt all bars from index 10 onward (i.e. t+2..T relative to signal index 8)
    cutoff_sig_idx = 8
    bars_mut = list(bars)
    for j in range(cutoff_sig_idx + 2, len(bars_mut)):
        b = bars_mut[j]
        bars_mut[j] = replace(
            b,
            open=b.open * 0.25,
            high=b.high * 0.30,
            low=b.low * 0.20,
            close=b.close * 0.22,
            index_open=b.index_open * 0.25,
            index_high=b.index_high * 0.30,
            index_low=b.index_low * 0.20,
            index_close=b.index_close * 0.22,
        )
    bars_by_date_b = {b.date: b for b in bars_mut}
    fills_b = simulate_policy_series(
        signals, bars_by_date_b, ordered_dates, policy, venue, QQQ_NORMALIZED_1X
    )

    assert len(fills_a) == len(signals)
    assert fills_a[: cutoff_sig_idx + 1] == fills_b[: cutoff_sig_idx + 1]
    assert fills_a[-1].state_after.equity_usd != fills_b[-1].state_after.equity_usd


def test_gap_through_stop_vs_intraday_stop() -> None:
    venue = NextOpenBarSimVenue()
    prev_bar = _make_bar("2025-04-01", open_px=20_000.0, high_px=20_100.0, low_px=19_900.0, close_px=20_000.0)
    prev_state = AccountState(
        date="2025-04-01",
        equity_usd=100_000.0,
        cash_usd=0.0,
        weight=1.0,
        contracts=0,
        notional_usd=100_000.0,
        margin_used_usd=0.0,
        peak_equity_usd=100_000.0,
        drawdown_pct=0.0,
    )
    order = TargetOrder(
        signal_date="2025-04-01",
        strategy_id=STRATEGY_A_LONG_SHIELD,
        target_weight=1.0,
        stop_return_from_signal_close=-0.02,
        stop_price_raw=19_600.0,
    )

    # Case 1: Gap-through-stop (open=19,200 is -4%, strictly below 19,600 stop)
    gap_bar = _make_bar("2025-04-02", open_px=19_200.0, high_px=19_900.0, low_px=19_100.0, close_px=19_850.0)
    gap_fill = venue.step(prev_state, prev_bar, gap_bar, order, QQQ_NORMALIZED_1X, realized_vol_20d=0.20)
    assert gap_fill.stop_triggered is True
    assert gap_fill.gap_stop is True
    assert gap_fill.stop_fill_price_raw == 19_200.0
    assert gap_fill.end_weight == 0.0
    # Full -4% overnight gap loss is realized at next_bar.open (no cheating at -2%)
    assert gap_fill.gross_pnl_usd == pytest.approx(-4_000.0, abs=1e-6)
    expected_gap_slip = 96_000.0 * (2.0 * QQQ_NORMALIZED_1X.base_slippage_bps * 1e-4)
    assert gap_fill.slippage_usd == pytest.approx(expected_gap_slip, abs=1e-6)

    # Case 2: Intraday stop (open=19,900 > 19,600 >= low=19,400, closes back at 19,950)
    intra_bar = _make_bar("2025-04-02", open_px=19_900.0, high_px=20_000.0, low_px=19_400.0, close_px=19_950.0)
    intra_fill = venue.step(prev_state, prev_bar, intra_bar, order, QQQ_NORMALIZED_1X, realized_vol_20d=0.20)
    assert intra_fill.stop_triggered is True
    assert intra_fill.gap_stop is False
    assert intra_fill.stop_fill_price_raw == 19_600.0
    assert intra_fill.end_weight == 0.0
    # Overnight (-0.5% = -$500) + RTH from 19,900 to 19,600 on eq_open_pre=$99,500 = -$1,500 => total -$2,000
    assert intra_fill.gross_pnl_usd == pytest.approx(-2_000.0, abs=1e-6)
    expected_intra_slip = 99_500.0 * (2.0 * QQQ_NORMALIZED_1X.base_slippage_bps * 1e-4)
    assert intra_fill.slippage_usd == pytest.approx(expected_intra_slip, abs=1e-6)

    # Case 3: Short gap-through-stop (open=+4% above +2% short stop)
    short_state = replace(prev_state, weight=-0.5, cash_usd=50_000.0, notional_usd=50_000.0)
    short_order = TargetOrder(
        signal_date="2025-04-01",
        strategy_id=STRATEGY_B_VOL_CTA,
        target_weight=-0.5,
        stop_return_from_signal_close=0.02,
        stop_price_raw=20_400.0,
    )
    short_gap_bar = _make_bar("2025-04-02", open_px=20_800.0, high_px=20_900.0, low_px=20_100.0, close_px=20_200.0)
    short_gap_fill = venue.step(short_state, prev_bar, short_gap_bar, short_order, QQQ_NORMALIZED_1X)
    assert short_gap_fill.stop_triggered is True
    assert short_gap_fill.gap_stop is True
    assert short_gap_fill.stop_fill_price_raw == 20_800.0
    assert short_gap_fill.end_weight == 0.0
    assert short_gap_fill.gross_pnl_usd == pytest.approx(-2_000.0, abs=1e-6)

    # Case 4: Short intraday stop (open=20,100 < 20,400 <= high=20,600)
    short_intra_bar = _make_bar("2025-04-02", open_px=20_100.0, high_px=20_600.0, low_px=20_000.0, close_px=20_050.0)
    short_intra_fill = venue.step(short_state, prev_bar, short_intra_bar, short_order, QQQ_NORMALIZED_1X)
    assert short_intra_fill.stop_triggered is True
    assert short_intra_fill.gap_stop is False
    assert short_intra_fill.stop_fill_price_raw == 20_400.0
    assert short_intra_fill.end_weight == 0.0

    # Case 5: Segment break flattens overnight carry across discontinuous segments
    seg_bar = _make_bar("2025-04-02", open_px=25_000.0, high_px=25_000.0, low_px=25_000.0, close_px=25_000.0, segment=1)
    seg_fill = venue.step(prev_state, prev_bar, seg_bar, TargetOrder("2025-04-01", STRATEGY_BENCHMARK_BH, 0.0), QQQ_NORMALIZED_1X)
    assert seg_fill.gross_pnl_usd == pytest.approx(0.0, abs=1e-9)
    assert seg_fill.roll_cost_usd == pytest.approx(0.0, abs=1e-9)
    assert seg_fill.end_weight == 0.0


def test_mnq_integer_sizing_initial_margin_cap_and_maintenance_reduction() -> None:
    venue = NextOpenBarSimVenue()

    # Initial margin cap (65%): with $10,000 equity and MNQ at 1,000 ($2,000 notional/contract),
    # 1.0x weight wants 5 contracts ($12,000 initial margin), but 65% cap allows floor(6500 / 2400) = 2.
    low_cap_profile = replace(MNQ_MICRO_FUTURES, initial_capital=10_000.0)
    init_st = venue.initial_state("2025-05-01", low_cap_profile)
    b0 = _make_bar("2025-05-01", open_px=1_000.0, high_px=1_000.0, low_px=1_000.0, close_px=1_000.0, scale=10.0)
    b1 = _make_bar("2025-05-02", open_px=1_000.0, high_px=1_010.0, low_px=990.0, close_px=1_000.0, scale=10.0)
    order_full = TargetOrder(
        signal_date="2025-05-01",
        strategy_id=STRATEGY_BENCHMARK_BH,
        target_weight=1.0,
        stop_return_from_signal_close=None,
    )
    fill_cap = venue.step(init_st, b0, b1, order_full, low_cap_profile)
    assert fill_cap.margin_capped is True
    assert fill_cap.open_contracts == 2
    assert fill_cap.end_contracts == 2
    assert fill_cap.state_after.margin_used_usd == pytest.approx(2 * 2_400.0)

    # Maintenance margin forced reduction under deep crash without a hard stop:
    # Start holding 3 contracts on $12,000 equity (open price 2,000 => $4,000/contract, initial cap=floor(12000*0.65/2400)=3).
    # Crash from 2,000 to 900 intraday => RTH PnL = 3 * (-1100) * $2 = -$6,600 => eq_tent ~ $5,400 < 3 * $2,180 ($6,540).
    # Safe contracts = floor(5400 * 0.65 / 2400) = 1 => forced reduction of 2 contracts!
    st_pre_crash = AccountState(
        date="2025-05-02",
        equity_usd=12_000.0,
        cash_usd=4_800.0,
        weight=1.0,
        contracts=3,
        notional_usd=12_000.0,
        margin_used_usd=7_200.0,
        peak_equity_usd=12_000.0,
        drawdown_pct=0.0,
    )
    b_pre = _make_bar("2025-05-02", open_px=2_000.0, high_px=2_000.0, low_px=2_000.0, close_px=2_000.0, scale=20.0)
    b_crash = _make_bar("2025-05-05", open_px=2_000.0, high_px=2_000.0, low_px=900.0, close_px=900.0, scale=20.0)
    fill_crash = venue.step(st_pre_crash, b_pre, b_crash, order_full, MNQ_MICRO_FUTURES)
    assert fill_crash.open_contracts == 3
    assert fill_crash.margin_capped is True
    assert fill_crash.end_contracts == 1
    assert fill_crash.action == "margin_reduce"
    assert fill_crash.traded_contracts == 2
    assert fill_crash.commission_usd > 0.0
    assert fill_crash.slippage_usd > 0.0


def test_cost_monotonicity_split_isolation_and_grid_json_schema() -> None:
    signals, bars = _generate_synthetic_series(n_dev=200, n_holdout=180)
    grid = evaluate_simulation_grid(signals, bars, study_id="test-study-v1")

    # Strict JSON serialization with allow_nan=False
    serialized = json.dumps(grid, allow_nan=False)
    assert isinstance(serialized, str) and len(serialized) > 1_000

    # Top-level schema keys
    assert grid["schema"] == "violet-nas-sim-v1"
    assert grid["study_id"] == "test-study-v1"
    assert grid["initial_capital_usd"] == DEFAULT_INITIAL_CAPITAL
    assert grid["featured_strategy_id"] == STRATEGY_A_LONG_SHIELD
    assert grid["strategy_order"] == list(STRATEGY_ORDER)
    assert set(grid["strategy_meta"].keys()) == set(STRATEGY_ORDER)
    assert grid["dev_sessions"] == 200
    assert grid["holdout_sessions"] == 180
    assert grid["data_start"] < grid["data_end"]

    for profile_key in ("qqq_1x", "mnq_futures"):
        prof_node = grid["profiles"][profile_key]
        assert prof_node["profile"]["key"] == profile_key
        by_cost = prof_node["by_cost"]
        assert list(by_cost.keys()) == ["1.0", "2.0", "3.0"]

        for split_name in ("holdout", "development", "full"):
            max_pts = 320 if split_name == "full" else 260
            s1 = by_cost["1.0"]["splits"][split_name]
            s2 = by_cost["2.0"]["splits"][split_name]
            s3 = by_cost["3.0"]["splits"][split_name]

            # Curve downsampling & exact MaxDD trough preservation
            curves = s1["curves"]
            assert len(curves["dates"]) <= max_pts
            assert curves["dates"][0] == s1["start_date"]
            assert curves["dates"][-1] == s1["end_date"]

            bh_cagr = s1["strategies"][STRATEGY_BENCHMARK_BH]["cagr"]
            for sid in STRATEGY_ORDER:
                m1 = s1["strategies"][sid]
                m2 = s2["strategies"][sid]
                m3 = s3["strategies"][sid]
                assert m1["max_drawdown"] <= 0.0
                assert m1["active_cagr_vs_bh"] == pytest.approx(m1["cagr"] - bh_cagr, abs=1e-5)

                # Curve anchor & exact MaxDD trough match
                c_strat = curves["strategies"][sid]
                assert len(c_strat["equity"]) == len(curves["dates"])
                assert c_strat["equity"][0] == round(DEFAULT_INITIAL_CAPITAL, 1)
                assert c_strat["drawdown"][0] == 0.0
                assert c_strat["exposure"][0] == 0.0
                assert min(c_strat["drawdown"]) == pytest.approx(
                    round(m1["max_drawdown"], 4), abs=1e-4
                )

                # Cost monotonicity when turnover or roll costs exist
                if m1["annual_turnover"] > 0.0 or m1["total_costs_usd"] > 0.0:
                    assert m1["ending_equity_usd"] >= m2["ending_equity_usd"] - 1e-6
                    assert m2["ending_equity_usd"] >= m3["ending_equity_usd"] - 1e-6

            # Yearly attribution focus years
            yearly_by_yr = {row["year"]: row for row in s1["yearly"]}
            if split_name == "full":
                for focus_yr in ("2020", "2022", "2025", "2026"):
                    assert focus_yr in yearly_by_yr
                    assert yearly_by_yr[focus_yr]["is_regime_focus"] is True

    # Verify strict split isolation: mutating development bars cannot alter holdout metrics!
    bars_mut_dev = []
    for b in bars:
        if b.date < "2025-01-01":
            bars_mut_dev.append(
                replace(
                    b,
                    open=b.open * 2.5,
                    high=b.high * 2.5,
                    low=b.low * 2.5,
                    close=b.close * 2.5,
                    index_open=b.index_open * 2.5,
                    index_high=b.index_high * 2.5,
                    index_low=b.index_low * 2.5,
                    index_close=b.index_close * 2.5,
                )
            )
        else:
            bars_mut_dev.append(b)
    grid_mut = evaluate_simulation_grid(signals, bars_mut_dev, study_id="test-study-v1")
    for profile_key in ("qqq_1x", "mnq_futures"):
        assert (
            grid["profiles"][profile_key]["by_cost"]["1.0"]["splits"]["holdout"]["strategies"]
            == grid_mut["profiles"][profile_key]["by_cost"]["1.0"]["splits"]["holdout"]["strategies"]
        )


def test_empty_fills_summary_and_helpers() -> None:
    empty = summarize_fills([], initial_capital=100_000.0, benchmark_cagr=0.10)
    assert empty["ending_equity_usd"] == 100_000.0
    assert empty["max_drawdown"] == 0.0
    assert empty["active_cagr_vs_bh"] == pytest.approx(-0.10)
    assert compute_yearly_attribution({STRATEGY_A_LONG_SHIELD: []}) == []
    empty_curves = downsample_strategy_curves({STRATEGY_A_LONG_SHIELD: []})
    assert empty_curves == {
        "dates": [],
        "strategies": {STRATEGY_A_LONG_SHIELD: {"equity": [], "drawdown": [], "exposure": []}},
    }


def test_custom_date_range_and_capital_profit_evaluation() -> None:
    from violet_nas_preview_gen.sim import evaluate_custom_range_from_summary

    signals, bars = _generate_synthetic_series(n_dev=60, n_holdout=60)
    grid = evaluate_simulation_grid(signals, bars, study_id="range-test")
    dates = grid["daily_dates"]
    assert len(dates) >= 20

    # 1. Exact range slice with custom $50,000 capital scales linearly to 0.5x of $100,000 capital
    s_dt, e_dt = dates[3], dates[-2]
    res_100k = evaluate_custom_range_from_summary(
        grid, s_dt, e_dt, profile_key="qqq_1x", cost_multiplier=1.0, initial_capital=100_000.0
    )
    res_50k = evaluate_custom_range_from_summary(
        grid, s_dt, e_dt, profile_key="qqq_1x", cost_multiplier=1.0, initial_capital=50_000.0
    )
    assert res_100k["start_date"] == s_dt and res_100k["end_date"] == e_dt
    assert res_100k["sessions"] == (len(dates) - 2) - 3
    for sid in STRATEGY_ORDER:
        m100 = res_100k["strategies"][sid]
        m50 = res_50k["strategies"][sid]
        assert m50["total_return"] == pytest.approx(m100["total_return"], abs=1e-6)
        assert m50["net_profit_usd"] == pytest.approx(m100["net_profit_usd"] * 0.5, abs=0.05)
        assert m50["ending_equity_usd"] == pytest.approx(m100["ending_equity_usd"] * 0.5, abs=0.05)
        assert m50["max_drawdown"] == pytest.approx(m100["max_drawdown"], abs=1e-6)

    # 2. Reversed date order raises clear plain-Chinese error
    with pytest.raises(ValueError, match="开始日期"):
        evaluate_custom_range_from_summary(grid, e_dt, s_dt)
