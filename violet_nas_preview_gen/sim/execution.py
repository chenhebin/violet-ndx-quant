"""Next-open bar execution venue with roll-free PnL, gap/intraday stops, and futures margin guards.

Architectural boundary:
- Imports ONLY standard library and ``violet_nas_preview_gen.sim.ports``.
- Zero imports from ``violet_nas_preview_gen.wave`` or ``violet_nas_preview_gen.cli``.
"""

from __future__ import annotations

import math

from violet_nas_preview_gen.sim.ports import (
    AccountState,
    BarObservation,
    InstrumentProfile,
    StepFillResult,
    TargetOrder,
    compute_roll_free_bar_legs,
)


class NextOpenBarSimVenue:
    """Causal offline execution venue filling signal-close orders at ``next_bar.open``."""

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
        rv = (
            float(realized_vol_20d)
            if (realized_vol_20d and math.isfinite(realized_vol_20d))
            else 0.20
        )
        vol_mult = max(1.0, min(3.0, rv / 0.20))
        cm = max(0.0, float(cost_multiplier))

        # Step A — Overnight leg (prev_bar Close -> next_bar Open)
        if legs.segment_break:
            prev_eff_w = 0.0
            prev_eff_c = 0
            ov_gross = 0.0
            roll_cost = 0.0
        else:
            prev_eff_w = float(prev_state.weight)
            prev_eff_c = int(prev_state.contracts)
            if profile.mode == "normalized":
                ov_gross = float(prev_state.equity_usd) * prev_eff_w * legs.overnight_ret
                roll_cost = (
                    float(prev_state.equity_usd)
                    * abs(prev_eff_w)
                    * (float(profile.roll_cost_bps) * 1e-4)
                    * cm
                    if (legs.rolled and abs(prev_eff_w) > 1e-9)
                    else 0.0
                )
            else:
                ov_gross = prev_eff_c * legs.overnight_points_raw * float(profile.point_value)
                roll_cost = (
                    abs(prev_eff_c)
                    * (
                        float(profile.roll_ticks_per_contract) * profile.tick_value_usd
                        + 2.0 * float(profile.commission_per_contract)
                    )
                    * cm
                    if (legs.rolled and prev_eff_c != 0)
                    else 0.0
                )

        eq_open_pre = max(0.0, float(prev_state.equity_usd) + ov_gross - roll_cost)

        # Step B — Rebalance at next_bar Open & Futures Margin Guard
        desired_w = max(
            -float(profile.max_short_weight),
            min(float(profile.max_long_weight), float(order.target_weight)),
        )
        margin_capped = False
        open_comm = 0.0
        open_slip = 0.0
        delta_open_w = 0.0
        delta_open_c = 0

        if eq_open_pre <= 0.0:
            open_w = 0.0
            open_c = 0
            margin_capped = False
        elif profile.mode == "normalized":
            open_w = desired_w
            open_c = 0
            margin_capped = False
            delta_open_w = abs(open_w - prev_eff_w)
            open_comm = eq_open_pre * delta_open_w * (float(profile.commission_bps) * 1e-4) * cm
            open_slip = (
                eq_open_pre
                * delta_open_w
                * (float(profile.base_slippage_bps) * 1e-4)
                * vol_mult
                * cm
            )
        else:
            contract_notional_open = float(next_bar.open) * float(profile.point_value)
            if abs(desired_w) < 1e-6 or contract_notional_open <= 0.0:
                raw_c = 0
            else:
                mag = int(math.floor(abs(eq_open_pre * desired_w) / contract_notional_open + 0.5))
                max_lev = max(float(profile.max_long_weight), float(profile.max_short_weight)) + 0.25
                max_notional_c = max(
                    0,
                    int(math.floor((eq_open_pre * max_lev) / contract_notional_open)),
                )
                capped_mag = min(mag, max_notional_c)
                raw_c = int(math.copysign(capped_mag, desired_w)) if capped_mag > 0 else 0

            if float(profile.initial_margin_per_contract) > 0.0:
                max_margin_c = max(
                    0,
                    int(
                        math.floor(
                            (eq_open_pre * float(profile.max_margin_utilization))
                            / float(profile.initial_margin_per_contract)
                        )
                    ),
                )
                if abs(raw_c) > max_margin_c:
                    open_c = int(math.copysign(max_margin_c, raw_c)) if max_margin_c > 0 else 0
                    margin_capped = True
                else:
                    open_c = raw_c
                    margin_capped = False
            else:
                open_c = raw_c
                margin_capped = False

            open_w = (open_c * contract_notional_open / eq_open_pre) if eq_open_pre > 0.0 else 0.0
            delta_open_c = abs(open_c - prev_eff_c)
            delta_open_w = (
                (delta_open_c * contract_notional_open / eq_open_pre) if eq_open_pre > 0.0 else 0.0
            )
            open_comm = delta_open_c * float(profile.commission_per_contract) * cm
            open_slip = (
                delta_open_c
                * (float(profile.base_slippage_ticks) * profile.tick_value_usd)
                * vol_mult
                * cm
            )

        # Step C — Gap-Through-Stop & Intraday Hard Stop on next_bar
        stop_triggered = False
        gap_stop = False
        stop_fill_price_raw: float | None = None
        rth_gross = 0.0
        extra_comm = 0.0
        extra_slip = 0.0
        extra_turnover_w = 0.0
        extra_traded_c = 0
        end_w = open_w
        end_c = open_c

        has_open_pos = abs(open_w) > 1e-9 or open_c != 0
        if (
            has_open_pos
            and order.stop_return_from_signal_close is not None
            and math.isfinite(order.stop_return_from_signal_close)
        ):
            stop_ret = float(order.stop_return_from_signal_close)
            stop_raw_next = legs.prev_close_in_next_contract * (1.0 + stop_ret)
            full_low_ret = (1.0 + legs.overnight_ret) * (1.0 + legs.low_ret_from_open) - 1.0
            full_high_ret = (1.0 + legs.overnight_ret) * (1.0 + legs.high_ret_from_open) - 1.0
            is_long = open_w > 0.0 if profile.mode == "normalized" else open_c > 0

            if is_long:
                if legs.overnight_ret <= stop_ret:
                    rth_gross = 0.0
                    gap_stop = True
                    stop_triggered = True
                    stop_fill_price_raw = round(float(next_bar.open), 2)
                elif full_low_ret <= stop_ret:
                    denom = max(1e-12, 1.0 + legs.overnight_ret)
                    rth_stop_ret = (1.0 + stop_ret) / denom - 1.0
                    rth_stop_pts = stop_raw_next - float(next_bar.open)
                    if profile.mode == "normalized":
                        rth_gross = eq_open_pre * open_w * rth_stop_ret
                    else:
                        rth_gross = open_c * rth_stop_pts * float(profile.point_value)
                    stop_triggered = True
                    gap_stop = False
                    stop_fill_price_raw = round(float(stop_raw_next), 2)
            else:
                if legs.overnight_ret >= stop_ret:
                    rth_gross = 0.0
                    gap_stop = True
                    stop_triggered = True
                    stop_fill_price_raw = round(float(next_bar.open), 2)
                elif full_high_ret >= stop_ret:
                    denom = max(1e-12, 1.0 + legs.overnight_ret)
                    rth_stop_ret = (1.0 + stop_ret) / denom - 1.0
                    rth_stop_pts = stop_raw_next - float(next_bar.open)
                    if profile.mode == "normalized":
                        rth_gross = eq_open_pre * open_w * rth_stop_ret
                    else:
                        rth_gross = open_c * rth_stop_pts * float(profile.point_value)
                    stop_triggered = True
                    gap_stop = False
                    stop_fill_price_raw = round(float(stop_raw_next), 2)

        if stop_triggered:
            if profile.mode == "normalized":
                extra_comm = (
                    eq_open_pre * abs(open_w) * (float(profile.commission_bps) * 1e-4) * cm
                )
                extra_slip = (
                    eq_open_pre
                    * abs(open_w)
                    * (2.0 * float(profile.base_slippage_bps) * 1e-4)
                    * vol_mult
                    * cm
                )
                extra_turnover_w = abs(open_w)
            else:
                extra_traded_c = abs(open_c)
                extra_comm = extra_traded_c * float(profile.commission_per_contract) * cm
                extra_slip = (
                    extra_traded_c
                    * (2.0 * float(profile.base_slippage_ticks) * profile.tick_value_usd)
                    * vol_mult
                    * cm
                )
                extra_turnover_w = (
                    (extra_traded_c * float(next_bar.open) * float(profile.point_value) / eq_open_pre)
                    if eq_open_pre > 0.0
                    else 0.0
                )
            end_w = 0.0
            end_c = 0
        else:
            if profile.mode == "normalized":
                rth_gross = eq_open_pre * open_w * legs.rth_ret
                end_w = open_w
                end_c = 0
            else:
                rth_gross = open_c * legs.rth_points_raw * float(profile.point_value)
                end_c = open_c
                if end_c != 0 and float(profile.maintenance_margin_per_contract) > 0.0:
                    eq_tent = eq_open_pre + rth_gross - open_comm - open_slip
                    if eq_tent < abs(end_c) * float(profile.maintenance_margin_per_contract):
                        if float(profile.initial_margin_per_contract) > 0.0:
                            safe_mag = max(
                                0,
                                int(
                                    math.floor(
                                        max(0.0, eq_tent * float(profile.max_margin_utilization))
                                        / float(profile.initial_margin_per_contract)
                                    )
                                ),
                            )
                        else:
                            safe_mag = 0
                        new_c = int(math.copysign(safe_mag, end_c)) if safe_mag > 0 else 0
                        forced_c = abs(end_c - new_c)
                        if forced_c > 0:
                            extra_traded_c += forced_c
                            extra_comm += forced_c * float(profile.commission_per_contract) * cm
                            extra_slip += (
                                forced_c
                                * (2.0 * float(profile.base_slippage_ticks) * profile.tick_value_usd)
                                * vol_mult
                                * cm
                            )
                            if eq_open_pre > 0.0:
                                extra_turnover_w += (
                                    forced_c
                                    * float(next_bar.close)
                                    * float(profile.point_value)
                                    / eq_open_pre
                                )
                        end_c = new_c
                        margin_capped = True

        # Step D — Final EOD Mark-to-Market (AccountState)
        gross_pnl = ov_gross + rth_gross
        commission_usd = open_comm + extra_comm
        slippage_usd = open_slip + extra_slip
        total_cost_usd = commission_usd + slippage_usd + roll_cost
        prev_eq = float(prev_state.equity_usd)
        net_pnl_usd = max(-prev_eq, gross_pnl - total_cost_usd)
        end_equity = max(0.0, prev_eq + net_pnl_usd)
        net_return = (net_pnl_usd / prev_eq) if prev_eq > 0.0 else 0.0

        if profile.mode == "normalized":
            if end_equity <= 0.0:
                end_w = 0.0
            end_notional = abs(end_w) * end_equity
            margin_used = 0.0
            cash_usd = end_equity * (1.0 - abs(end_w))
        else:
            if end_equity <= 0.0:
                end_c = 0
            end_notional = abs(end_c) * float(next_bar.close) * float(profile.point_value)
            end_w = (
                (end_c * float(next_bar.close) * float(profile.point_value) / end_equity)
                if (end_equity > 0.0 and end_c != 0)
                else 0.0
            )
            margin_used = abs(end_c) * float(profile.initial_margin_per_contract)
            cash_usd = max(0.0, end_equity - margin_used)

        peak = max(float(prev_state.peak_equity_usd), end_equity)
        dd = (end_equity / peak - 1.0) if peak > 0.0 else 0.0

        state_after = AccountState(
            date=str(next_bar.date),
            equity_usd=float(end_equity),
            cash_usd=float(cash_usd),
            weight=float(end_w),
            contracts=int(end_c),
            notional_usd=float(end_notional),
            margin_used_usd=float(margin_used),
            peak_equity_usd=float(peak),
            drawdown_pct=float(dd),
        )

        turnover_weight = float(delta_open_w + extra_turnover_w)
        traded_contracts = int(delta_open_c + extra_traded_c)
        action = _classify_action(
            prev_eff_w=prev_eff_w,
            open_w=open_w,
            delta_open_c=delta_open_c,
            stop_triggered=stop_triggered,
            gap_stop=gap_stop,
            margin_forced=(margin_capped and extra_traded_c > 0),
        )
        note_parts = [order.stance_label_zh]
        if legs.segment_break:
            note_parts.append("换段重置")
        if legs.rolled:
            note_parts.append("展期换月")
        if gap_stop:
            note_parts.append(f"跳空破止损@{stop_fill_price_raw:.2f}")
        elif stop_triggered:
            note_parts.append(f"盘中硬止损@{stop_fill_price_raw:.2f}")
        if margin_capped:
            note_parts.append("保证金限仓")

        return StepFillResult(
            exec_date=str(next_bar.date),
            signal_date=str(order.signal_date),
            split=str(split),
            strategy_id=str(order.strategy_id),
            profile_key=str(profile.key),
            action=action,
            exec_open_raw=float(next_bar.open),
            exec_close_raw=float(next_bar.close),
            prev_weight=float(prev_state.weight),
            open_target_weight=float(open_w),
            end_weight=float(end_w),
            prev_contracts=int(prev_state.contracts),
            open_contracts=int(open_c),
            end_contracts=int(end_c),
            turnover_weight=turnover_weight,
            traded_contracts=traded_contracts,
            gross_pnl_usd=float(gross_pnl),
            commission_usd=float(commission_usd),
            slippage_usd=float(slippage_usd),
            roll_cost_usd=float(roll_cost),
            total_cost_usd=float(total_cost_usd),
            net_pnl_usd=float(net_pnl_usd),
            net_return=float(net_return),
            stop_triggered=bool(stop_triggered),
            gap_stop=bool(gap_stop),
            stop_fill_price_raw=stop_fill_price_raw,
            margin_capped=bool(margin_capped),
            rolled=bool(legs.rolled),
            state_after=state_after,
            note_zh=" · ".join(note_parts),
        )


def _classify_action(
    *,
    prev_eff_w: float,
    open_w: float,
    delta_open_c: int,
    stop_triggered: bool,
    gap_stop: bool,
    margin_forced: bool,
) -> str:
    if gap_stop:
        return "gap_stop"
    if stop_triggered:
        return "stop_exit"
    if margin_forced:
        return "margin_reduce"
    if abs(prev_eff_w) <= 1e-9 and abs(open_w) > 1e-9:
        return "open_long" if open_w > 0.0 else "open_short"
    if abs(prev_eff_w) > 1e-9 and abs(open_w) <= 1e-9:
        return "close_flat"
    if prev_eff_w * open_w < 0.0:
        return "reverse_long" if open_w > 0.0 else "reverse_short"
    if abs(open_w - prev_eff_w) > 1e-6 or delta_open_c > 0:
        return "rebalance"
    if abs(open_w) <= 1e-9:
        return "flat"
    return "hold"


__all__ = ["NextOpenBarSimVenue"]
