"""Permanent append-only SHA-256 hash-chained virtual paper-portfolio ledger.

Stores immutable event-sourced virtual portfolio records in
``<project.data>/wave_paper_portfolio.jsonl`` — outside ``artifacts/wave-forecasts/``
so pruning historical HTML/JSON forecast folders can never delete virtual portfolio history.

Architecture boundary:
- Zero imports from ``violet_nas_preview_gen.wave`` or ``violet_nas_preview_gen.cli``.
- Consumes ``SignalSnapshot``, ``BarObservation``, ``TargetOrder``, ``AccountState``,
  ``StepFillResult``, ``PositionSizingPolicy``, and ``ExecutionVenuePort`` from ``sim.ports``.
- Lazily resolves ``LongOnlyRiskManagedPolicy`` / ``NextOpenBarSimVenue`` when available,
  falling back cleanly to self-contained implementations built on ``compute_roll_free_bar_legs``.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd

from violet_nas_preview_gen.project import Project, content_digest, now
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
    STRATEGY_BENCHMARK_BH,
    STRATEGY_META,
    SignalSnapshot,
    StepFillResult,
    TargetOrder,
    compute_roll_free_bar_legs,
)

PAPER_PORTFOLIO_FILENAME = "wave_paper_portfolio.jsonl"
PAPER_PORTFOLIO_LEDGER_SCHEMA = "violet-nas-paper-ledger-v1"
PAPER_PORTFOLIO_SUMMARY_SCHEMA = "violet-nas-paper-portfolio-v1"
RECENT_FILLS_LIMIT = 10

_TRACK_KEYS: tuple[str, str] = ("qqq_1x", "mnq_futures")
_GENESIS_SHA256 = "0" * 64

__all__ = [
    "PAPER_PORTFOLIO_FILENAME",
    "PAPER_PORTFOLIO_LEDGER_SCHEMA",
    "PAPER_PORTFOLIO_SUMMARY_SCHEMA",
    "RECENT_FILLS_LIMIT",
    "load_paper_ledger_entries",
    "reconcile_and_stage_paper_portfolio",
]


def _resolve_ledger_path(project: Project, ledger_path: Path | None = None) -> Path:
    return Path(ledger_path) if ledger_path is not None else (project.data / PAPER_PORTFOLIO_FILENAME)


def _clean_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _sanitize_json_value(value: Any) -> Any:
    """Convert numpy scalars and guard non-finite floats so JSON serialization never fails."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return str(value)


def _atomic_write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
    """Write the complete JSONL ledger atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(
                    json.dumps(
                        entry,
                        ensure_ascii=False,
                        sort_keys=True,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _estimate_contracts(
    equity_usd: float,
    target_weight: float,
    reference_price: float,
    profile: InstrumentProfile,
) -> tuple[int, bool]:
    """Estimate integer futures contracts under notional and margin utilization limits."""
    if (
        profile.mode != "futures_contracts"
        or not math.isfinite(equity_usd)
        or equity_usd <= 0.0
        or not math.isfinite(reference_price)
        or reference_price <= 0.0
        or not math.isfinite(target_weight)
        or abs(target_weight) <= 1e-12
    ):
        return 0, False

    contract_notional = float(reference_price) * float(profile.point_value)
    if contract_notional <= 0.0:
        return 0, False

    raw_abs = int(math.floor(abs(float(equity_usd) * float(target_weight)) / contract_notional + 1e-9))
    margin_capped = False
    if profile.initial_margin_per_contract > 0.0:
        max_margin_contracts = int(
            math.floor(
                (float(equity_usd) * float(profile.max_margin_utilization))
                / float(profile.initial_margin_per_contract)
                + 1e-9
            )
        )
        max_margin_contracts = max(0, max_margin_contracts)
        if raw_abs > max_margin_contracts:
            raw_abs = max_margin_contracts
            margin_capped = True

    signed = raw_abs if target_weight > 0.0 else -raw_abs
    return int(signed), margin_capped


class _FallbackLongOnlyRiskManagedPolicy:
    """Self-contained Strategy A fallback when ``sim.policies`` is not yet present."""

    strategy_id: str = STRATEGY_A_LONG_SHIELD
    label_zh: str = str(STRATEGY_META[STRATEGY_A_LONG_SHIELD]["label_zh"])

    def decide(
        self,
        signal: SignalSnapshot,
        prev_state: AccountState,
        profile: InstrumentProfile,
    ) -> TargetOrder:
        del prev_state
        p_up = float(signal.h5_p_up) if math.isfinite(signal.h5_p_up) else 0.5
        h1_breach = _clean_float(signal.h1_p_breach)
        h5_breach = _clean_float(signal.h5_p_breach)
        h1_elevated = h1_breach is not None and h1_breach >= float(signal.h1_breach_elevated_thr)
        h1_moderate = h1_breach is not None and h1_breach >= float(signal.h1_breach_moderate_thr)
        h5_elevated = h5_breach is not None and h5_breach >= float(signal.h5_breach_elevated_thr)

        if p_up >= 0.58 and not signal.h5_conflict:
            weight = 1.0
            stance = "顺势主力多头"
            reason = "1周看涨概率偏高，维持主力顺势多仓"
        elif p_up >= 0.50:
            weight = 0.70
            stance = "顺势偏多持仓"
            reason = "1周偏多，保持核心顺势仓位"
        elif p_up >= 0.42:
            weight = 0.40
            stance = "轻仓观察"
            reason = "1周信号中性偏弱，缩减多头敞口"
        else:
            weight = 0.0
            stance = "空仓防守"
            reason = "1周偏空风险显著，空仓规避"

        if h1_elevated and h5_elevated:
            weight = min(weight, 0.25)
            stance = "高危防雷轻仓"
            reason = "1日与1周破位警报共振，大幅降仓防雷"
        elif h1_elevated:
            weight = min(weight, 0.50)
            stance = "半仓防雷"
            reason = "1日高危破位警报触发，降半仓防雷"
        elif h1_moderate or h5_elevated:
            weight = min(weight, 0.75)
            stance = "警惕降仓"
            reason = "短期破位风险抬升，适度收敛仓位"

        weight = max(0.0, min(float(profile.max_long_weight), float(weight)))
        anchor_close = float(signal.anchor_close)

        stop_ret: float | None = None
        stop_price_raw: float | None = None
        if weight > 0.0 and math.isfinite(anchor_close) and anchor_close > 0.0:
            h1_low = _clean_float(signal.h1_path_low_q20_price)
            h5_low = _clean_float(signal.h5_path_low_q20_price)
            if h1_low is not None and 0.0 < h1_low < anchor_close:
                raw_ret = h1_low / anchor_close - 1.0
                stop_ret = min(raw_ret * 1.15, -0.012)
            elif h5_low is not None and 0.0 < h5_low < anchor_close:
                raw_ret = h5_low / anchor_close - 1.0
                stop_ret = min(raw_ret * 1.10, -0.015)
            else:
                rv = _clean_float(signal.realized_vol_20d)
                daily_vol = max(rv if rv is not None else 0.18, 0.12) / math.sqrt(252.0)
                stop_ret = -max(0.015, 1.8 * daily_vol)
            stop_ret = max(-0.08, min(-0.01, float(stop_ret)))
            stop_price_raw = float(anchor_close * (1.0 + stop_ret))

        return TargetOrder(
            signal_date=str(signal.date),
            strategy_id=self.strategy_id,
            target_weight=round(weight, 6),
            stop_return_from_signal_close=stop_ret,
            stop_price_raw=stop_price_raw,
            stance_label_zh=stance,
            reason_zh=reason,
        )


class _FallbackNextOpenBarSimVenue:
    """Self-contained execution venue fallback built on ``compute_roll_free_bar_legs``."""

    def initial_state(self, date: str, profile: InstrumentProfile) -> AccountState:
        cap = float(profile.initial_capital)
        return AccountState(
            date=str(date),
            equity_usd=cap,
            cash_usd=cap,
            weight=0.0,
            contracts=0,
            notional_usd=0.0,
            margin_used_usd=0.0,
            peak_equity_usd=cap,
            drawdown_pct=0.0,
        )

    def step(
        self,
        prev_state: AccountState,
        prev_bar: BarObservation,
        next_bar: BarObservation,
        order: TargetOrder,
        profile: InstrumentProfile,
        *,
        realized_vol_20d: float = 0.20,
        cost_multiplier: float = 1.0,
        split: str = "holdout",
    ) -> StepFillResult:
        legs = compute_roll_free_bar_legs(prev_bar, next_bar)
        prev_eq = float(prev_state.equity_usd)
        prev_weight = float(prev_state.weight)
        prev_contracts = int(prev_state.contracts)
        prev_peak = max(float(prev_state.peak_equity_usd), prev_eq)

        rv = float(realized_vol_20d) if math.isfinite(realized_vol_20d) and realized_vol_20d > 0.0 else 0.20
        vol_scale = max(1.0, min(2.5, rv / 0.20))
        cm = max(0.0, float(cost_multiplier))

        if prev_eq <= 0.0:
            zero_state = AccountState(
                date=str(next_bar.date),
                equity_usd=0.0,
                cash_usd=0.0,
                weight=0.0,
                contracts=0,
                notional_usd=0.0,
                margin_used_usd=0.0,
                peak_equity_usd=prev_peak,
                drawdown_pct=-1.0 if prev_peak > 0.0 else 0.0,
            )
            return StepFillResult(
                exec_date=str(next_bar.date),
                signal_date=str(order.signal_date),
                split=str(split),
                strategy_id=str(order.strategy_id),
                profile_key=str(profile.key),
                action="stay_flat",
                exec_open_raw=float(next_bar.open),
                exec_close_raw=float(next_bar.close),
                prev_weight=prev_weight,
                open_target_weight=0.0,
                end_weight=0.0,
                prev_contracts=prev_contracts,
                open_contracts=0,
                end_contracts=0,
                turnover_weight=0.0,
                traded_contracts=0,
                gross_pnl_usd=0.0,
                commission_usd=0.0,
                slippage_usd=0.0,
                roll_cost_usd=0.0,
                total_cost_usd=0.0,
                net_pnl_usd=0.0,
                net_return=0.0,
                stop_triggered=False,
                gap_stop=False,
                stop_fill_price_raw=None,
                margin_capped=False,
                rolled=bool(legs.rolled),
                state_after=zero_state,
                note_zh="账户净值为零，保持空仓",
            )

        # 1. Roll-free overnight leg on carried position + roll friction if rolled
        if profile.mode == "normalized":
            ov_pnl = (prev_eq * prev_weight) * legs.overnight_ret
            roll_cost = (
                abs(prev_eq * prev_weight) * (float(profile.roll_cost_bps) / 1e4) * cm
                if (legs.rolled and abs(prev_weight) > 1e-12)
                else 0.0
            )
        else:
            ov_pnl = float(prev_contracts) * legs.overnight_points_raw * float(profile.point_value)
            roll_cost = (
                abs(prev_contracts) * float(profile.roll_ticks_per_contract) * profile.tick_value_usd * cm
                if (legs.rolled and prev_contracts != 0)
                else 0.0
            )

        eq_at_open = max(0.0, prev_eq + ov_pnl - roll_cost)
        desired_weight = max(
            -float(profile.max_short_weight),
            min(float(profile.max_long_weight), float(order.target_weight)),
        )

        # Effective stop price aligned to next_bar's contract scale on roll days
        eff_stop_price: float | None = None
        if not legs.rolled and order.stop_price_raw is not None and math.isfinite(order.stop_price_raw):
            eff_stop_price = float(order.stop_price_raw)
        elif order.stop_return_from_signal_close is not None and math.isfinite(order.stop_return_from_signal_close):
            eff_stop_price = float(legs.prev_close_in_next_contract) * (1.0 + float(order.stop_return_from_signal_close))
        elif order.stop_price_raw is not None and math.isfinite(order.stop_price_raw):
            eff_stop_price = float(order.stop_price_raw)

        # 2. Check gap-stop at next_bar Open
        gap_stop = False
        stop_triggered = False
        stop_fill_price_raw: float | None = None

        if eff_stop_price is not None:
            if (desired_weight > 0.0 or prev_weight > 0.0) and float(next_bar.open) <= eff_stop_price:
                gap_stop = True
                stop_triggered = True
                stop_fill_price_raw = float(next_bar.open)
            elif (desired_weight < 0.0 or prev_weight < 0.0) and float(next_bar.open) >= eff_stop_price:
                gap_stop = True
                stop_triggered = True
                stop_fill_price_raw = float(next_bar.open)

        margin_capped = False
        comm_open = 0.0
        slip_open = 0.0
        comm_stop = 0.0
        slip_stop = 0.0
        turnover_open = 0.0
        turnover_stop = 0.0
        traded_open_contracts = 0
        traded_stop_contracts = 0
        rth_pnl = 0.0

        if gap_stop:
            open_weight = 0.0
            open_contracts = 0
            end_weight = 0.0
            end_contracts = 0
            if profile.mode == "normalized":
                turnover_open = abs(prev_weight)
                notional_traded = eq_at_open * turnover_open
                comm_open = notional_traded * (float(profile.commission_bps) / 1e4) * cm
                slip_open = notional_traded * (float(profile.base_slippage_bps) / 1e4) * vol_scale * cm
            else:
                traded_open_contracts = abs(prev_contracts)
                turnover_open = abs(prev_weight)
                comm_open = traded_open_contracts * float(profile.commission_per_contract) * cm
                slip_open = traded_open_contracts * float(profile.base_slippage_ticks) * profile.tick_value_usd * vol_scale * cm
        else:
            if profile.mode == "normalized":
                open_weight = desired_weight
                open_contracts = 0
                turnover_open = abs(open_weight - prev_weight)
                notional_traded = eq_at_open * turnover_open
                comm_open = notional_traded * (float(profile.commission_bps) / 1e4) * cm
                slip_open = notional_traded * (float(profile.base_slippage_bps) / 1e4) * vol_scale * cm
            else:
                open_contracts, margin_capped = _estimate_contracts(
                    eq_at_open,
                    desired_weight,
                    float(next_bar.open),
                    profile,
                )
                contract_notional_open = float(next_bar.open) * float(profile.point_value)
                open_weight = (open_contracts * contract_notional_open / eq_at_open) if eq_at_open > 0.0 else 0.0
                traded_open_contracts = abs(open_contracts - prev_contracts)
                turnover_open = abs(open_weight - prev_weight)
                comm_open = traded_open_contracts * float(profile.commission_per_contract) * cm
                slip_open = traded_open_contracts * float(profile.base_slippage_ticks) * profile.tick_value_usd * vol_scale * cm

            # 3. Check intraday stop during regular session
            intraday_long_stop = (
                eff_stop_price is not None
                and (open_weight > 0.0 or open_contracts > 0)
                and float(next_bar.low) <= eff_stop_price
            )
            intraday_short_stop = (
                eff_stop_price is not None
                and (open_weight < 0.0 or open_contracts < 0)
                and float(next_bar.high) >= eff_stop_price
            )

            if intraday_long_stop or intraday_short_stop:
                assert eff_stop_price is not None
                stop_triggered = True
                stop_fill_price_raw = float(eff_stop_price)
                stop_ret_from_open = (eff_stop_price / float(next_bar.open)) - 1.0
                if profile.mode == "normalized":
                    rth_pnl = (eq_at_open * open_weight) * stop_ret_from_open
                    exit_notional = abs(eq_at_open * open_weight * (1.0 + stop_ret_from_open))
                    comm_stop = exit_notional * (float(profile.commission_bps) / 1e4) * cm
                    slip_stop = exit_notional * (float(profile.base_slippage_bps) / 1e4) * vol_scale * cm
                    turnover_stop = abs(open_weight)
                else:
                    rth_pnl = float(open_contracts) * (eff_stop_price - float(next_bar.open)) * float(profile.point_value)
                    traded_stop_contracts = abs(open_contracts)
                    turnover_stop = abs(open_weight)
                    comm_stop = traded_stop_contracts * float(profile.commission_per_contract) * cm
                    slip_stop = (
                        traded_stop_contracts
                        * float(profile.base_slippage_ticks)
                        * profile.tick_value_usd
                        * vol_scale
                        * cm
                    )
                end_weight = 0.0
                end_contracts = 0
            else:
                if profile.mode == "normalized":
                    rth_pnl = (eq_at_open * open_weight) * legs.rth_ret
                    end_weight = open_weight
                    end_contracts = 0
                else:
                    rth_pnl = float(open_contracts) * legs.rth_points_raw * float(profile.point_value)
                    end_contracts = open_contracts
                    end_weight = open_weight

        gross_pnl = float(ov_pnl + rth_pnl)
        commission = float(comm_open + comm_stop)
        slippage = float(slip_open + slip_stop)
        total_cost = float(commission + slippage + roll_cost)
        net_pnl = float(gross_pnl - total_cost)
        equity_after = max(0.0, float(prev_eq + net_pnl))
        net_return = float(equity_after / prev_eq - 1.0) if prev_eq > 0.0 else 0.0

        if profile.mode == "normalized":
            notional_after = float(equity_after * end_weight)
            margin_after = 0.0
            cash_after = float(equity_after - abs(notional_after))
        else:
            notional_after = float(end_contracts) * float(next_bar.close) * float(profile.point_value)
            end_weight = float(notional_after / equity_after) if equity_after > 0.0 else 0.0
            margin_after = float(abs(end_contracts)) * float(profile.initial_margin_per_contract)
            cash_after = float(equity_after - margin_after)

        peak_after = max(prev_peak, equity_after)
        drawdown_after = float(equity_after / peak_after - 1.0) if peak_after > 0.0 else 0.0

        if gap_stop:
            action = "gap_stop_flat"
            note_zh = f"开盘跳空跌破硬止损 ({stop_fill_price_raw:.2f})，开盘直接清仓防守"
        elif stop_triggered:
            action = "intraday_stop_flat"
            note_zh = f"盘中触发硬止损 ({stop_fill_price_raw:.2f})，平仓归零"
        elif abs(prev_weight) <= 1e-9 and end_weight > 1e-9:
            action = "open_long"
            note_zh = "开盘建仓做多"
        elif prev_weight > 1e-9 and abs(end_weight) <= 1e-9:
            action = "close_flat"
            note_zh = "开盘平仓转空仓防守"
        elif end_weight > prev_weight + 1e-4:
            action = "add_long"
            note_zh = "开盘顺势加仓"
        elif end_weight < prev_weight - 1e-4:
            action = "trim_long"
            note_zh = "开盘降仓防雷"
        elif abs(end_weight) <= 1e-9:
            action = "stay_flat"
            note_zh = "空仓观望"
        else:
            action = "hold"
            note_zh = "维持既有持仓"
        if legs.rolled:
            note_zh = f"{note_zh}（含展期换月摩擦）"

        state_after = AccountState(
            date=str(next_bar.date),
            equity_usd=equity_after,
            cash_usd=cash_after,
            weight=float(end_weight),
            contracts=int(end_contracts),
            notional_usd=notional_after,
            margin_used_usd=margin_after,
            peak_equity_usd=peak_after,
            drawdown_pct=drawdown_after,
        )

        return StepFillResult(
            exec_date=str(next_bar.date),
            signal_date=str(order.signal_date),
            split=str(split),
            strategy_id=str(order.strategy_id),
            profile_key=str(profile.key),
            action=action,
            exec_open_raw=float(next_bar.open),
            exec_close_raw=float(next_bar.close),
            prev_weight=prev_weight,
            open_target_weight=float(open_weight),
            end_weight=float(end_weight),
            prev_contracts=prev_contracts,
            open_contracts=int(open_contracts),
            end_contracts=int(end_contracts),
            turnover_weight=float(turnover_open + turnover_stop),
            traded_contracts=int(traded_open_contracts + traded_stop_contracts),
            gross_pnl_usd=gross_pnl,
            commission_usd=commission,
            slippage_usd=slippage,
            roll_cost_usd=float(roll_cost),
            total_cost_usd=total_cost,
            net_pnl_usd=net_pnl,
            net_return=net_return,
            stop_triggered=stop_triggered,
            gap_stop=gap_stop,
            stop_fill_price_raw=stop_fill_price_raw,
            margin_capped=margin_capped,
            rolled=bool(legs.rolled),
            state_after=state_after,
            note_zh=note_zh,
        )


def _resolve_policy(policy: PositionSizingPolicy | None) -> PositionSizingPolicy:
    if policy is not None:
        return policy
    try:
        from .policies import LongOnlyRiskManagedPolicy

        return LongOnlyRiskManagedPolicy()
    except ImportError:
        return _FallbackLongOnlyRiskManagedPolicy()


def _resolve_venue(venue: ExecutionVenuePort | None) -> ExecutionVenuePort:
    if venue is not None:
        return venue
    try:
        from .execution import NextOpenBarSimVenue

        return NextOpenBarSimVenue()
    except ImportError:
        return _FallbackNextOpenBarSimVenue()


def _parse_market_bars(market_df: pd.DataFrame) -> tuple[list[BarObservation], list[bool], dict[str, int]]:
    """Parse ``market_df`` into chronologically sorted ``BarObservation`` objects and completion flags."""
    if market_df is None or market_df.empty:
        return [], [], {}
    if "date" not in market_df.columns:
        raise ValueError("market_df must contain a 'date' column")

    df = market_df.copy()
    norm_dates = [pd.Timestamp(v).strftime("%Y-%m-%d") for v in df["date"].tolist()]
    df = df.assign(norm_date=norm_dates).sort_values("norm_date", kind="mergesort").reset_index(drop=True)

    has_idx = {"index_open", "index_high", "index_low", "index_close"}.issubset(df.columns)
    has_idx_partial = {"index_close", "index_low"}.issubset(df.columns)
    has_roll = "roll" in df.columns
    has_seg = "segment" in df.columns
    has_contract = "contract" in df.columns
    has_complete = "complete" in df.columns

    bars: list[BarObservation] = []
    completes: list[bool] = []
    date_to_idx: dict[str, int] = {}

    for idx, row_dict in enumerate(df.to_dict(orient="records")):
        d_str = str(row_dict["norm_date"])
        o = float(row_dict["open"])
        h = float(row_dict["high"])
        lo = float(row_dict["low"])
        c = float(row_dict["close"])

        if has_idx:
            io = float(row_dict["index_open"])
            ih = float(row_dict["index_high"])
            il = float(row_dict["index_low"])
            ic = float(row_dict["index_close"])
        elif has_idx_partial:
            ic = float(row_dict["index_close"])
            il = float(row_dict["index_low"])
            ih = float(row_dict["index_high"]) if "index_high" in df.columns else (ic * (h / c) if c > 0.0 else ic)
            io = float(row_dict["index_open"]) if "index_open" in df.columns else (ic * (o / c) if c > 0.0 else ic)
        else:
            io, ih, il, ic = o, h, lo, c

        roll_flag = bool(row_dict["roll"]) if has_roll and pd.notna(row_dict["roll"]) else False
        seg_val = int(row_dict["segment"]) if has_seg and pd.notna(row_dict["segment"]) else 0
        contract_val = (
            str(row_dict["contract"])
            if has_contract and row_dict["contract"] is not None and pd.notna(row_dict["contract"])
            else None
        )
        complete_val = bool(row_dict["complete"]) if has_complete and pd.notna(row_dict["complete"]) else True

        bars.append(
            BarObservation(
                date=d_str,
                open=o,
                high=h,
                low=lo,
                close=c,
                index_open=io,
                index_high=ih,
                index_low=il,
                index_close=ic,
                roll=roll_flag,
                segment=seg_val,
                contract=contract_val,
            )
        )
        completes.append(complete_val)
        date_to_idx[d_str] = idx

    return bars, completes, date_to_idx


def _account_state_from_dict(data: dict[str, Any]) -> AccountState:
    return AccountState(
        date=str(data["date"]),
        equity_usd=float(data["equity_usd"]),
        cash_usd=float(data["cash_usd"]),
        weight=float(data["weight"]),
        contracts=int(data["contracts"]),
        notional_usd=float(data["notional_usd"]),
        margin_used_usd=float(data["margin_used_usd"]),
        peak_equity_usd=float(data["peak_equity_usd"]),
        drawdown_pct=float(data["drawdown_pct"]),
    )


def _target_order_from_dict(data: dict[str, Any]) -> TargetOrder:
    return TargetOrder(
        signal_date=str(data["signal_date"]),
        strategy_id=str(data["strategy_id"]),
        target_weight=float(data["target_weight"]),
        stop_return_from_signal_close=_clean_float(data.get("stop_return_from_signal_close")),
        stop_price_raw=_clean_float(data.get("stop_price_raw")),
        stance_label_zh=str(data.get("stance_label_zh") or "观望"),
        reason_zh=str(data.get("reason_zh") or ""),
    )


def load_paper_ledger_entries(
    project: Project,
    *,
    ledger_path: Path | None = None,
    verify_integrity: bool = True,
) -> list[dict[str, Any]]:
    """Load all sealed entries from the append-only paper-portfolio ledger.

    When ``verify_integrity=True``, strictly validates schema, contiguous ``seq``
    numbering (1..N), ``prev_sha256`` chain links from genesis ``"0"*64``,
    ``entry_sha256 == content_digest(body)``, and uniqueness of ``signal_date``
    within each event type (``order_staged`` / ``order_settled``).
    """
    path = _resolve_ledger_path(project, ledger_path)
    if not path.exists():
        return []

    raw_text = path.read_text(encoding="utf-8")
    if not raw_text:
        return []

    lines = raw_text.splitlines()
    entries: list[dict[str, Any]] = []
    expected_prev = _GENESIS_SHA256
    seen_staged_dates: set[str] = set()
    seen_settled_dates: set[str] = set()

    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            if verify_integrity:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger: blank line at line {line_no}"
                )
            continue
        try:
            entry = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Corrupt or tampered paper portfolio ledger: invalid JSON at line {line_no}"
            ) from exc
        if not isinstance(entry, dict):
            raise ValueError(
                f"Corrupt or tampered paper portfolio ledger: non-object entry at line {line_no}"
            )

        if verify_integrity:
            expected_seq = len(entries) + 1
            if entry.get("schema") != PAPER_PORTFOLIO_LEDGER_SCHEMA:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at line {line_no}: "
                    f"unexpected schema {entry.get('schema')!r}"
                )
            seq = entry.get("seq")
            if isinstance(seq, bool) or not isinstance(seq, int) or seq != expected_seq:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at line {line_no}: "
                    f"expected seq={expected_seq}, got {seq!r}"
                )
            prev_sha = entry.get("prev_sha256")
            if prev_sha != expected_prev:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                    f"prev_sha256 mismatch (expected {expected_prev}, got {prev_sha!r})"
                )
            stored_sha = entry.get("entry_sha256")
            if not isinstance(stored_sha, str) or len(stored_sha) != 64:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                    "missing or malformed entry_sha256"
                )
            body = {k: v for k, v in entry.items() if k != "entry_sha256"}
            try:
                computed_sha = content_digest(body)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                    "unserializable entry body"
                ) from exc
            if stored_sha != computed_sha:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                    f"entry_sha256 mismatch (expected {computed_sha}, got {stored_sha})"
                )

            entry_type = entry.get("entry_type")
            signal_date = entry.get("signal_date")
            if not isinstance(signal_date, str) or not signal_date:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                    "missing signal_date"
                )

            if entry_type == "order_staged":
                if signal_date in seen_staged_dates:
                    raise ValueError(
                        f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                        f"duplicate order_staged for signal_date={signal_date!r}"
                    )
                orders = entry.get("orders")
                if not isinstance(orders, dict) or not all(k in orders for k in _TRACK_KEYS):
                    raise ValueError(
                        f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                        "order_staged missing required orders"
                    )
                seen_staged_dates.add(signal_date)
            elif entry_type == "order_settled":
                if signal_date in seen_settled_dates:
                    raise ValueError(
                        f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                        f"duplicate order_settled for signal_date={signal_date!r}"
                    )
                if signal_date not in seen_staged_dates:
                    raise ValueError(
                        f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                        f"order_settled without prior order_staged for signal_date={signal_date!r}"
                    )
                exec_date = entry.get("exec_date")
                if not isinstance(exec_date, str) or not exec_date or exec_date <= signal_date:
                    raise ValueError(
                        f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                        f"invalid exec_date={exec_date!r} for signal_date={signal_date!r}"
                    )
                fills = entry.get("fills")
                if not isinstance(fills, dict) or not all(k in fills for k in _TRACK_KEYS):
                    raise ValueError(
                        f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                        "order_settled missing required fills"
                    )
                bh_eq = entry.get("benchmark_equity_usd")
                if not isinstance(bh_eq, dict) or not all(_clean_float(bh_eq.get(k)) is not None for k in _TRACK_KEYS):
                    raise ValueError(
                        f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                        "order_settled missing required benchmark_equity_usd"
                    )
                seen_settled_dates.add(signal_date)
            else:
                raise ValueError(
                    f"Corrupt or tampered paper portfolio ledger at seq={expected_seq}: "
                    f"unknown entry_type {entry_type!r}"
                )

            expected_prev = stored_sha

        entries.append(entry)

    return entries


def _build_benchmark_order(signal_date: str) -> TargetOrder:
    return TargetOrder(
        signal_date=str(signal_date),
        strategy_id=STRATEGY_BENCHMARK_BH,
        target_weight=1.0,
        stop_return_from_signal_close=None,
        stop_price_raw=None,
        stance_label_zh="买入持有",
        reason_zh="基准 1x 买入持有",
    )


def _reconstruct_benchmark_states(
    settled_entries: list[dict[str, Any]],
    profiles: dict[str, InstrumentProfile],
    venue: ExecutionVenuePort,
    bars: list[BarObservation],
    date_to_idx: dict[str, int],
    init_date: str,
) -> dict[str, AccountState]:
    """Deterministically recover shadow ``benchmark_bh`` states across previously settled sessions."""
    bh_states: dict[str, AccountState] = {
        k: venue.initial_state(init_date, profiles[k]) for k in _TRACK_KEYS
    }
    for entry in settled_entries:
        sig_date = str(entry["signal_date"])
        exec_date = str(entry["exec_date"])
        stored_bh = entry.get("benchmark_equity_usd") or {}
        sig_idx = date_to_idx.get(sig_date)
        exec_idx = date_to_idx.get(exec_date)
        if sig_idx is not None and exec_idx is not None and exec_idx > sig_idx:
            prev_bar = bars[sig_idx]
            next_bar = bars[exec_idx]
            bh_order = _build_benchmark_order(sig_date)
            for k in _TRACK_KEYS:
                bh_fill = venue.step(
                    bh_states[k],
                    prev_bar,
                    next_bar,
                    bh_order,
                    profiles[k],
                    realized_vol_20d=0.20,
                    cost_multiplier=1.0,
                    split="live",
                )
                state = bh_fill.state_after
                persisted_eq = _clean_float(stored_bh.get(k))
                if persisted_eq is not None and abs(state.equity_usd - persisted_eq) > 1e-6:
                    peak = max(state.peak_equity_usd, persisted_eq)
                    dd = (persisted_eq / peak - 1.0) if peak > 0.0 else 0.0
                    state = replace(state, equity_usd=persisted_eq, peak_equity_usd=peak, drawdown_pct=dd)
                bh_states[k] = state
        else:
            ref_price = bars[exec_idx].close if exec_idx is not None else 0.0
            for k in _TRACK_KEYS:
                persisted_eq = _clean_float(stored_bh.get(k))
                if persisted_eq is None:
                    continue
                peak = max(bh_states[k].peak_equity_usd, persisted_eq)
                dd = (persisted_eq / peak - 1.0) if peak > 0.0 else 0.0
                if profiles[k].mode == "futures_contracts":
                    c_est, _ = _estimate_contracts(persisted_eq, 1.0, ref_price, profiles[k])
                    notional = float(c_est) * ref_price * float(profiles[k].point_value) if ref_price > 0.0 else persisted_eq
                    margin = float(abs(c_est)) * float(profiles[k].initial_margin_per_contract)
                    bh_states[k] = AccountState(
                        date=exec_date,
                        equity_usd=persisted_eq,
                        cash_usd=persisted_eq - margin,
                        weight=(notional / persisted_eq) if persisted_eq > 0.0 else 0.0,
                        contracts=c_est,
                        notional_usd=notional,
                        margin_used_usd=margin,
                        peak_equity_usd=peak,
                        drawdown_pct=dd,
                    )
                else:
                    bh_states[k] = AccountState(
                        date=exec_date,
                        equity_usd=persisted_eq,
                        cash_usd=0.0,
                        weight=1.0,
                        contracts=0,
                        notional_usd=persisted_eq,
                        margin_used_usd=0.0,
                        peak_equity_usd=peak,
                        drawdown_pct=dd,
                    )
    return bh_states


def _filter_entries_causal(entries: list[dict[str, Any]], cutoff_date: str | None) -> list[dict[str, Any]]:
    """Filter ledger entries strictly to events observable on or before ``cutoff_date``."""
    if cutoff_date is None:
        return list(entries)
    visible: list[dict[str, Any]] = []
    for entry in entries:
        etype = entry.get("entry_type")
        sig_date = str(entry.get("signal_date", ""))
        if etype == "order_staged":
            if sig_date <= cutoff_date:
                visible.append(entry)
        elif etype == "order_settled":
            exec_date = str(entry.get("exec_date", ""))
            if sig_date <= cutoff_date and exec_date <= cutoff_date:
                visible.append(entry)
    return visible


def _compute_max_drawdown(drawdowns: list[float]) -> float:
    if not drawdowns:
        return 0.0
    if any(d < 0.0 for d in drawdowns):
        return float(min(drawdowns))
    return float(max(drawdowns))


def _format_recent_fill(fill: dict[str, Any]) -> dict[str, Any]:
    state_after = fill.get("state_after") or {}
    return {
        "exec_date": str(fill["exec_date"]),
        "signal_date": str(fill["signal_date"]),
        "action": str(fill["action"]),
        "exec_open_raw": float(fill["exec_open_raw"]),
        "exec_close_raw": float(fill["exec_close_raw"]),
        "prev_weight": float(fill["prev_weight"]),
        "end_weight": float(fill["end_weight"]),
        "prev_contracts": int(fill["prev_contracts"]),
        "end_contracts": int(fill["end_contracts"]),
        "total_cost_usd": float(fill["total_cost_usd"]),
        "net_pnl_usd": float(fill["net_pnl_usd"]),
        "net_return": float(fill["net_return"]),
        "ending_equity_usd": float(state_after["equity_usd"]),
        "stop_triggered": bool(fill["stop_triggered"]),
        "gap_stop": bool(fill["gap_stop"]),
        "note_zh": str(fill.get("note_zh") or ""),
    }


def _format_pending_order(
    order: dict[str, Any],
    *,
    sealed: bool,
    target_contracts_est: int,
) -> dict[str, Any]:
    return {
        "signal_date": str(order["signal_date"]),
        "sealed": bool(sealed),
        "target_weight": float(order["target_weight"]),
        "target_contracts_est": int(target_contracts_est),
        "stop_price_raw": _clean_float(order.get("stop_price_raw")),
        "stop_return_from_signal_close": _clean_float(order.get("stop_return_from_signal_close")),
        "stance_label_zh": str(order.get("stance_label_zh") or "观望"),
        "reason_zh": str(order.get("reason_zh") or ""),
    }


def _append_sealed_entry(entries: list[dict[str, Any]], body: dict[str, Any]) -> dict[str, Any]:
    sanitized_body = _sanitize_json_value(
        {
            "schema": PAPER_PORTFOLIO_LEDGER_SCHEMA,
            "seq": len(entries) + 1,
            "created_at": now(),
            "prev_sha256": entries[-1]["entry_sha256"] if entries else _GENESIS_SHA256,
            **body,
        }
    )
    sanitized_body["entry_sha256"] = content_digest(sanitized_body)
    entries.append(sanitized_body)
    return sanitized_body


def _reconcile_and_stage_impl(
    project: Project,
    market_df: pd.DataFrame,
    current_signal: SignalSnapshot | None,
    *,
    allow_persist: bool,
    initial_capital: float,
    ledger_path: Path | None,
    policy: PositionSizingPolicy,
    venue: ExecutionVenuePort,
) -> dict[str, Any]:
    path = _resolve_ledger_path(project, ledger_path)
    bars, completes, date_to_idx = _parse_market_bars(market_df)
    cutoff_date: str | None = bars[-1].date if bars else None
    init_date = bars[0].date if bars else (str(current_signal.date) if current_signal is not None else "")

    profiles: dict[str, InstrumentProfile] = {
        "qqq_1x": replace(QQQ_NORMALIZED_1X, initial_capital=float(initial_capital)),
        "mnq_futures": replace(MNQ_MICRO_FUTURES, initial_capital=float(initial_capital)),
    }
    strategy_id = str(getattr(policy, "strategy_id", STRATEGY_A_LONG_SHIELD) or STRATEGY_A_LONG_SHIELD)
    strategy_label_zh = str(
        STRATEGY_META.get(strategy_id, {}).get("label_zh")
        or getattr(policy, "label_zh", strategy_id)
    )

    entries = load_paper_ledger_entries(project, ledger_path=path, verify_integrity=True)
    mutated = False

    if allow_persist:
        staged_by_date: dict[str, dict[str, Any]] = {}
        settled_entries: list[dict[str, Any]] = []
        settled_dates: set[str] = set()
        current_states: dict[str, AccountState] = {
            k: venue.initial_state(init_date, profiles[k]) for k in _TRACK_KEYS
        }

        for entry in entries:
            etype = entry["entry_type"]
            if etype == "order_staged":
                staged_by_date[str(entry["signal_date"])] = entry
            elif etype == "order_settled":
                settled_entries.append(entry)
                settled_dates.add(str(entry["signal_date"]))
                for k in _TRACK_KEYS:
                    current_states[k] = _account_state_from_dict(entry["fills"][k]["state_after"])

        # 1. Settle any unsettled staged orders that now have a subsequent completed trading bar
        unsettled_staged = sorted(
            (e for d, e in staged_by_date.items() if d not in settled_dates),
            key=lambda e: str(e["signal_date"]),
        )
        bh_states: dict[str, AccountState] | None = None

        for staged in unsettled_staged:
            sig_date = str(staged["signal_date"])
            sig_idx = date_to_idx.get(sig_date)
            if sig_idx is None:
                continue
            next_idx = sig_idx + 1
            if next_idx >= len(bars) or not completes[next_idx]:
                continue

            prev_bar = bars[sig_idx]
            next_bar = bars[next_idx]
            if next_bar.date <= sig_date:
                continue

            if bh_states is None:
                bh_states = _reconstruct_benchmark_states(
                    settled_entries,
                    profiles,
                    venue,
                    bars,
                    date_to_idx,
                    init_date,
                )

            sig_payload = staged.get("signal") or {}
            rv20 = _clean_float(sig_payload.get("realized_vol_20d"))
            realized_vol = rv20 if rv20 is not None and rv20 > 0.0 else 0.20
            split_label = str(sig_payload.get("split") or "live")

            fills_dict: dict[str, dict[str, Any]] = {}
            bh_equity_dict: dict[str, float] = {}
            bh_order = _build_benchmark_order(sig_date)

            for k in _TRACK_KEYS:
                target_order = _target_order_from_dict(staged["orders"][k])
                fill_res = venue.step(
                    current_states[k],
                    prev_bar,
                    next_bar,
                    target_order,
                    profiles[k],
                    realized_vol_20d=realized_vol,
                    cost_multiplier=1.0,
                    split=split_label,
                )
                current_states[k] = fill_res.state_after
                fills_dict[k] = fill_res.to_dict()

                bh_fill = venue.step(
                    bh_states[k],
                    prev_bar,
                    next_bar,
                    bh_order,
                    profiles[k],
                    realized_vol_20d=realized_vol,
                    cost_multiplier=1.0,
                    split=split_label,
                )
                bh_states[k] = bh_fill.state_after
                bh_equity_dict[k] = float(bh_fill.state_after.equity_usd)

            settled_entry = _append_sealed_entry(
                entries,
                {
                    "entry_type": "order_settled",
                    "signal_date": sig_date,
                    "exec_date": str(next_bar.date),
                    "strategy_id": str(staged.get("strategy_id") or strategy_id),
                    "fills": fills_dict,
                    "benchmark_equity_usd": bh_equity_dict,
                },
            )
            settled_entries.append(settled_entry)
            settled_dates.add(sig_date)
            mutated = True

        # 2. Stage current_signal at most once per unique signal_date (idempotent same-day re-run)
        if current_signal is not None:
            sig_date = str(current_signal.date)
            if sig_date not in staged_by_date:
                orders_dict: dict[str, dict[str, Any]] = {}
                mnq_target_weight = 0.0
                for k in _TRACK_KEYS:
                    order = policy.decide(current_signal, current_states[k], profiles[k])
                    orders_dict[k] = order.to_dict()
                    if k == "mnq_futures":
                        mnq_target_weight = float(order.target_weight)

                est_mnq_contracts, _ = _estimate_contracts(
                    current_states["mnq_futures"].equity_usd,
                    mnq_target_weight,
                    float(current_signal.anchor_close),
                    profiles["mnq_futures"],
                )
                staged_entry = _append_sealed_entry(
                    entries,
                    {
                        "entry_type": "order_staged",
                        "signal_date": sig_date,
                        "strategy_id": strategy_id,
                        "signal": current_signal.to_dict(),
                        "orders": orders_dict,
                        "estimated_mnq_contracts": int(est_mnq_contracts),
                    },
                )
                staged_by_date[sig_date] = staged_entry
                mutated = True

        if mutated:
            _atomic_write_jsonl(path, entries)

    # 3. Build causal read-only summary view (filtered strictly to <= cutoff_date when allow_persist=False)
    visible_entries = entries if allow_persist else _filter_entries_causal(entries, cutoff_date)

    vis_staged_by_date: dict[str, dict[str, Any]] = {}
    vis_settled: list[dict[str, Any]] = []
    vis_settled_dates: set[str] = set()

    for entry in visible_entries:
        etype = entry["entry_type"]
        if etype == "order_staged":
            vis_staged_by_date[str(entry["signal_date"])] = entry
        elif etype == "order_settled":
            vis_settled.append(entry)
            vis_settled_dates.add(str(entry["signal_date"]))

    vis_settled.sort(key=lambda e: (str(e["exec_date"]), int(e["seq"])))

    # Reconstruct current track states and curves from visible settled entries
    vis_states: dict[str, AccountState] = {
        k: venue.initial_state(init_date, profiles[k]) for k in _TRACK_KEYS
    }
    track_curves: dict[str, dict[str, list[Any]]] = {
        k: {"dates": [], "equity": [], "drawdown": [], "benchmark_equity": []} for k in _TRACK_KEYS
    }
    track_fills: dict[str, list[dict[str, Any]]] = {k: [] for k in _TRACK_KEYS}

    if vis_settled:
        anchor_date = str(vis_settled[0]["signal_date"])
        for k in _TRACK_KEYS:
            track_curves[k]["dates"].append(anchor_date)
            track_curves[k]["equity"].append(float(initial_capital))
            track_curves[k]["drawdown"].append(0.0)
            track_curves[k]["benchmark_equity"].append(float(initial_capital))

    for settled in vis_settled:
        exec_date = str(settled["exec_date"])
        bh_map = settled["benchmark_equity_usd"]
        for k in _TRACK_KEYS:
            fill = settled["fills"][k]
            state_after = _account_state_from_dict(fill["state_after"])
            vis_states[k] = state_after
            track_fills[k].append(fill)
            track_curves[k]["dates"].append(exec_date)
            track_curves[k]["equity"].append(float(state_after.equity_usd))
            track_curves[k]["drawdown"].append(float(state_after.drawdown_pct))
            track_curves[k]["benchmark_equity"].append(float(bh_map[k]))

    # Resolve pending_order (either sealed from visible ledger or unsealed in-memory preview)
    pending_by_track: dict[str, dict[str, Any] | None] = {k: None for k in _TRACK_KEYS}
    pending_is_sealed = False

    unsettled_visible = sorted(
        (e for d, e in vis_staged_by_date.items() if d not in vis_settled_dates),
        key=lambda e: (str(e["signal_date"]), int(e["seq"])),
    )

    if current_signal is not None:
        cur_sig_date = str(current_signal.date)
        sealed_match = vis_staged_by_date.get(cur_sig_date)
        if sealed_match is not None and cur_sig_date not in vis_settled_dates:
            pending_is_sealed = True
            est_mnq = int(sealed_match.get("estimated_mnq_contracts") or 0)
            for k in _TRACK_KEYS:
                pending_by_track[k] = _format_pending_order(
                    sealed_match["orders"][k],
                    sealed=True,
                    target_contracts_est=est_mnq if k == "mnq_futures" else 0,
                )
        elif sealed_match is None:
            # In-memory preview for allow_persist=False (or unpersisted signal)
            pending_is_sealed = False
            for k in _TRACK_KEYS:
                preview_order = policy.decide(current_signal, vis_states[k], profiles[k])
                est_c = 0
                if k == "mnq_futures":
                    est_c, _ = _estimate_contracts(
                        vis_states[k].equity_usd,
                        float(preview_order.target_weight),
                        float(current_signal.anchor_close),
                        profiles[k],
                    )
                pending_by_track[k] = _format_pending_order(
                    preview_order.to_dict(),
                    sealed=False,
                    target_contracts_est=est_c,
                )
    elif unsettled_visible:
        latest_unsettled = unsettled_visible[-1]
        pending_is_sealed = True
        est_mnq = int(latest_unsettled.get("estimated_mnq_contracts") or 0)
        for k in _TRACK_KEYS:
            pending_by_track[k] = _format_pending_order(
                latest_unsettled["orders"][k],
                sealed=True,
                target_contracts_est=est_mnq if k == "mnq_futures" else 0,
            )

    has_pending = any(pending_by_track[k] is not None for k in _TRACK_KEYS)

    # Also compute preview next-open orders for all 4 comparison schemes so UI scheme-switching updates dynamically
    all_policies: dict[str, PositionSizingPolicy] = {}
    try:
        from .policies import build_default_policies

        all_policies = build_default_policies()
    except Exception:
        all_policies = {policy.strategy_id: policy}

    ref_sig_for_all: SignalSnapshot | None = current_signal
    if ref_sig_for_all is None and unsettled_visible:
        raw_sig = unsettled_visible[-1].get("signal")
        if isinstance(raw_sig, dict):
            try:
                ref_sig_for_all = SignalSnapshot(**raw_sig)
            except Exception:
                ref_sig_for_all = None

    pending_by_strategy: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in _TRACK_KEYS}
    if ref_sig_for_all is not None:
        for sid, pol in all_policies.items():
            for k in _TRACK_KEYS:
                if sid == policy.strategy_id and pending_by_track[k] is not None:
                    pending_by_strategy[k][sid] = dict(pending_by_track[k])
                    continue
                p_ord = pol.decide(ref_sig_for_all, vis_states[k], profiles[k])
                est_c = 0
                if k == "mnq_futures":
                    est_c, _ = _estimate_contracts(
                        vis_states[k].equity_usd,
                        float(p_ord.target_weight),
                        float(ref_sig_for_all.anchor_close),
                        profiles[k],
                    )
                pending_by_strategy[k][sid] = _format_pending_order(
                    p_ord.to_dict(),
                    sealed=bool(pending_is_sealed and sid == policy.strategy_id),
                    target_contracts_est=est_c,
                )

    tracks_summary: dict[str, dict[str, Any]] = {}
    for k in _TRACK_KEYS:
        prof = profiles[k]
        st = vis_states[k]
        fills = track_fills[k]
        total_costs = float(sum(float(f["total_cost_usd"]) for f in fills))
        active_fills = [
            f
            for f in fills
            if abs(float(f["prev_weight"])) > 1e-12
            or abs(float(f["open_target_weight"])) > 1e-12
            or abs(float(f["net_pnl_usd"])) > 1e-12
        ]
        win_rate: float | None = (
            float(sum(1 for f in active_fills if float(f["net_pnl_usd"]) > 0.0) / len(active_fills))
            if active_fills
            else None
        )
        net_profit = float(st.equity_usd - float(initial_capital))
        total_ret = float(st.equity_usd / float(initial_capital) - 1.0) if initial_capital > 0.0 else 0.0
        max_dd = _compute_max_drawdown(track_curves[k]["drawdown"])
        recent_fills = [_format_recent_fill(f) for f in reversed(fills[-RECENT_FILLS_LIMIT:])]

        tracks_summary[k] = {
            "profile_key": prof.key,
            "label_zh": prof.label_zh,
            "equity_usd": float(st.equity_usd),
            "cash_usd": float(st.cash_usd),
            "net_profit_usd": net_profit,
            "total_return": total_ret,
            "drawdown_pct": float(st.drawdown_pct),
            "max_drawdown": float(max_dd),
            "current_weight": float(st.weight),
            "current_contracts": int(st.contracts) if prof.mode == "futures_contracts" else 0,
            "margin_used_usd": float(st.margin_used_usd) if prof.mode == "futures_contracts" else 0.0,
            "total_costs_usd": total_costs,
            "win_rate": win_rate,
            "curves": track_curves[k],
            "pending_order": pending_by_track[k],
            "pending_orders_by_strategy": pending_by_strategy[k],
            "recent_fills": recent_fills,
        }

    settled_count = len(vis_settled)
    summary: dict[str, Any] = {
        "schema": PAPER_PORTFOLIO_SUMMARY_SCHEMA,
        "strategy_id": strategy_id,
        "strategy_label_zh": strategy_label_zh,
        "initial_capital_usd": float(initial_capital),
        "ledger_entries_count": int(len(visible_entries)),
        "settled_fills_count": int(settled_count),
        "has_settled_fills": bool(settled_count > 0),
        "has_pending_order": bool(has_pending),
        "pending_order_sealed": bool(pending_is_sealed),
        "tracks": tracks_summary,
    }
    return _sanitize_json_value(summary)


def reconcile_and_stage_paper_portfolio(
    project: Project,
    market_df: pd.DataFrame,
    current_signal: SignalSnapshot | None = None,
    *,
    allow_persist: bool = False,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    ledger_path: Path | None = None,
    policy: PositionSizingPolicy | None = None,
    venue: ExecutionVenuePort | None = None,
) -> dict[str, Any]:
    """Reconcile settled sessions and stage today's next-open virtual paper order.

    When ``allow_persist=False``, strictly guarantees zero writes or directory/lock
    creation on disk, filters any existing ledger entries causally to
    ``<= market_df["date"].iloc[-1]``, and still renders an unsealed in-memory
    ``pending_order`` preview for ``current_signal`` across both tracks.
    """
    resolved_policy = _resolve_policy(policy)
    resolved_venue = _resolve_venue(venue)

    if allow_persist:
        with project.lock("wave-paper-portfolio"):
            return _reconcile_and_stage_impl(
                project,
                market_df,
                current_signal,
                allow_persist=True,
                initial_capital=initial_capital,
                ledger_path=ledger_path,
                policy=resolved_policy,
                venue=resolved_venue,
            )

    return _reconcile_and_stage_impl(
        project,
        market_df,
        current_signal,
        allow_persist=False,
        initial_capital=initial_capital,
        ledger_path=ledger_path,
        policy=resolved_policy,
        venue=resolved_venue,
    )
