"""Deterministic causal position-sizing policies for offline & live simulation.

Architectural boundary:
- Imports ONLY standard library and ``violet_nas_preview_gen.sim.ports``.
- Zero imports from ``violet_nas_preview_gen.wave`` or ``violet_nas_preview_gen.cli``.
"""

from __future__ import annotations

import math

from violet_nas_preview_gen.sim.ports import (
    AccountState,
    InstrumentProfile,
    PositionSizingPolicy,
    STRATEGY_A_LONG_SHIELD,
    STRATEGY_B_VOL_CTA,
    STRATEGY_BENCHMARK_BH,
    STRATEGY_C_CARD_DISCIPLINE,
    STRATEGY_META,
    STRATEGY_ORDER,
    SignalSnapshot,
    TargetOrder,
)

_CARD_STANCE_MAP: dict[str, tuple[float, str]] = {
    "standard_long": (1.00, "标准顺势多头档"),
    "light_long": (0.65, "轻仓顺势试多档"),
    "risk_cap_delever": (0.45, "防雷降杠杆档"),
    "range_only": (0.40, "区间边界档"),
    "neutral_wait": (0.35, "低把握观望档"),
    "conflict_flat": (0.25, "分歧观望档"),
    "light_defensive": (0.00, "防守空仓档"),
    "defensive_short": (0.00, "防守空仓档"),
    "defensive_bear_high_risk": (0.00, "防守空仓档"),
}


def _long_anti_wick_stop(signal: SignalSnapshot) -> tuple[float | None, float | None]:
    """Compute anti-wick long hard stop strictly outside the 5-day lower envelope.

    Returns ``(stop_return_from_signal_close, stop_price_raw)``.
    """
    anchor = float(signal.anchor_close)
    if not math.isfinite(anchor) or anchor <= 0.0:
        return (None, None)

    candidates = [
        float(p)
        for p in (signal.h5_path_low_q20_price, signal.h5_q10_price)
        if p is not None and math.isfinite(p) and float(p) > 0.0
    ]
    if not candidates:
        return (None, None)

    base_stop_price = min(candidates)
    raw_ret = base_stop_price / anchor - 1.0 - 0.0020
    stop_ret = max(-0.075, min(-0.018, raw_ret))
    stop_price_raw = round(anchor * (1.0 + stop_ret), 2)
    return (float(stop_ret), float(stop_price_raw))


def _short_stop(signal: SignalSnapshot) -> tuple[float | None, float | None]:
    """Compute protective short hard stop strictly outside the 5-day upper quantile.

    Returns ``(stop_return_from_signal_close, stop_price_raw)``.
    """
    anchor = float(signal.anchor_close)
    if not math.isfinite(anchor) or anchor <= 0.0:
        return (None, None)

    q90 = signal.h5_q90_price
    if q90 is None or not math.isfinite(q90) or float(q90) <= 0.0:
        return (None, None)

    raw_ret = (float(q90) / anchor - 1.0) + 0.0020
    stop_ret = min(0.075, max(0.018, raw_ret))
    stop_price_raw = round(anchor * (1.0 + stop_ret), 2)
    return (float(stop_ret), float(stop_price_raw))


def _is_h1_elevated(signal: SignalSnapshot) -> bool:
    return (
        signal.h1_p_breach is not None
        and math.isfinite(signal.h1_p_breach)
        and float(signal.h1_p_breach) >= float(signal.h1_breach_elevated_thr)
    )


def _is_h5_elevated(signal: SignalSnapshot) -> bool:
    return (
        signal.h5_p_breach is not None
        and math.isfinite(signal.h5_p_breach)
        and float(signal.h5_p_breach) >= float(signal.h5_breach_elevated_thr)
    ) or (signal.h5_selective_action == "hedge_downside_risk")


class LongOnlyRiskManagedPolicy:
    """Featured long-only NQ policy with breach dampers, anti-wick stop, and turnover deadband."""

    strategy_id: str = STRATEGY_A_LONG_SHIELD
    label_zh: str = str(STRATEGY_META[STRATEGY_A_LONG_SHIELD]["label_zh"])

    def decide(
        self,
        signal: SignalSnapshot,
        prev_state: AccountState,
        profile: InstrumentProfile,
    ) -> TargetOrder:
        p_up = float(signal.h5_p_up) if math.isfinite(signal.h5_p_up) else 0.5
        if signal.h5_conflict:
            w_raw = 0.50
            stance = "分歧半仓防守"
        elif signal.h5_selective_action == "act_short" or p_up <= 0.46:
            w_raw = 0.0
            stance = "偏空避险空仓"
        elif p_up < 0.50:
            w_raw = 0.35
            stance = "偏弱轻仓防守"
        elif signal.h5_selective_action == "act_long" or p_up >= 0.53:
            if (signal.h5_meta_rank_tier == "top30" and p_up >= 0.55) or p_up >= 0.58:
                w_raw = 1.00
                stance = "标准顺势满仓"
            else:
                w_raw = 0.85
                stance = "顺势偏多持仓"
        else:
            w_raw = 0.65
            stance = "中性底仓跟随"

        h1_elev = _is_h1_elevated(signal)
        h5_elev = _is_h5_elevated(signal)
        tags: list[str] = []
        if h1_elev and h5_elev:
            w_raw = min(w_raw, 0.35)
            stance = "双周期破位高危降仓"
            tags.append("双周期破位预警")
        elif h1_elev or h5_elev:
            w_raw = min(w_raw, 0.50)
            stance = "破位预警半仓防雷"
            tags.append("破位预警")

        if int(signal.radar_stage) >= 3:
            w_raw = min(w_raw, 0.60)
            tags.append(f"雷达L{int(signal.radar_stage)}限仓")

        prev_w = float(prev_state.weight)
        deadband_held = False
        if (
            w_raw > 0.0
            and prev_w > 0.0
            and not (h1_elev or h5_elev)
            and abs(w_raw - prev_w) < 0.12
        ):
            w_final = prev_w
            deadband_held = True
            tags.append("缓冲带免调仓")
        else:
            w_final = w_raw

        w_final = max(0.0, min(float(profile.max_long_weight), float(w_final)))
        stop_ret, stop_px = _long_anti_wick_stop(signal) if w_final > 0.0 else (None, None)

        extra = f"（同时留意：{' / '.join(tags)}）" if tags else ""
        stop_clause = (
            f"，万一盘中猛跌破 {stop_px:,.0f} 保命线就先止损离场。"
            if stop_px is not None
            else "，暂时空仓观望不冒风险。"
        )
        reason_zh = f"未来 1 周看涨概率 {p_up:.1%}{extra}，明天开盘建议把仓位调到 {w_final:.0%}{stop_clause}"
        if deadband_held:
            reason_zh = f"未来 1 周看涨概率 {p_up:.1%}，因仓位变化不到 12% 没必要频繁折腾交手续费，继续保持 {w_final:.0%} 仓位{stop_clause}"

        return TargetOrder(
            signal_date=signal.date,
            strategy_id=self.strategy_id,
            target_weight=w_final,
            stop_return_from_signal_close=stop_ret,
            stop_price_raw=stop_px,
            stance_label_zh=stance,
            reason_zh=reason_zh,
        )


class VolTargetCtaPolicy:
    """Asymmetric volatility-targeted CTA policy with 15% target vol and 0.15 no-trade deadband."""

    strategy_id: str = STRATEGY_B_VOL_CTA
    label_zh: str = str(STRATEGY_META[STRATEGY_B_VOL_CTA]["label_zh"])
    target_vol: float = 0.15

    def decide(
        self,
        signal: SignalSnapshot,
        prev_state: AccountState,
        profile: InstrumentProfile,
    ) -> TargetOrder:
        p_up = float(signal.h5_p_up) if math.isfinite(signal.h5_p_up) else 0.5
        rv_raw = signal.realized_vol_20d
        rv = float(rv_raw) if (rv_raw and math.isfinite(rv_raw)) else 0.20
        vol_scale = min(1.35, self.target_vol / max(rv, 0.08))

        if signal.h5_conflict:
            raw_dir = 0.25
            stance = "分歧降波轻多"
        elif signal.h5_selective_action == "act_short" or p_up <= 0.46:
            raw_dir = -min(0.50, 0.25 + 4.0 * max(0.0, 0.47 - p_up))
            stance = "波动率目标轻空"
        elif p_up < 0.50:
            raw_dir = 0.0
            stance = "中性空仓等待"
        else:
            raw_dir = min(1.0, 0.45 + 5.5 * (p_up - 0.50))
            stance = "波动率目标顺势多"

        max_long = float(profile.max_long_weight)
        max_short = float(profile.max_short_weight)
        w_raw = max(-max_short, min(max_long, raw_dir * vol_scale))

        h1_elev = _is_h1_elevated(signal)
        if h1_elev and w_raw > 0.0:
            w_raw = min(w_raw, 0.50)

        prev_w = float(prev_state.weight)
        if w_raw * prev_w > 0.0 and abs(w_raw - prev_w) < 0.15 and not h1_elev:
            w_final = max(-max_short, min(max_long, prev_w))
            reason_zh = f"{stance}：同向变动小于15%免调仓带，维持 {w_final:+.0%}"
        else:
            w_final = round(w_raw, 4)
            cap_note = "，1日破位上限50%" if (h1_elev and w_raw > 0.0) else ""
            reason_zh = (
                f"{stance}：20日波 {rv:.1%} 缩放 {vol_scale:.2f}x，目标 {w_final:+.0%}{cap_note}"
            )

        if w_final > 0.0:
            stop_ret, stop_px = _long_anti_wick_stop(signal)
        elif w_final < 0.0:
            stop_ret, stop_px = _short_stop(signal)
        else:
            stop_ret, stop_px = (None, None)

        return TargetOrder(
            signal_date=signal.date,
            strategy_id=self.strategy_id,
            target_weight=w_final,
            stop_return_from_signal_close=stop_ret,
            stop_price_raw=stop_px,
            stance_label_zh=stance,
            reason_zh=reason_zh,
        )


class CardDisciplinePolicy:
    """Mechanical 1:1 execution of discrete forecast-card stance tiers."""

    strategy_id: str = STRATEGY_C_CARD_DISCIPLINE
    label_zh: str = str(STRATEGY_META[STRATEGY_C_CARD_DISCIPLINE]["label_zh"])

    def decide(
        self,
        signal: SignalSnapshot,
        prev_state: AccountState,
        profile: InstrumentProfile,
    ) -> TargetOrder:
        del prev_state
        w_mapped, stance = _CARD_STANCE_MAP.get(signal.card_stance_code, (0.35, "默认观望档"))
        w_final = max(0.0, min(float(profile.max_long_weight), float(w_mapped)))
        stop_ret, stop_px = _long_anti_wick_stop(signal) if w_final > 0.0 else (None, None)
        reason_zh = f"{stance}：按卡片档位 {signal.card_stance_code} 执行 {w_final:.0%} 仓位"
        return TargetOrder(
            signal_date=signal.date,
            strategy_id=self.strategy_id,
            target_weight=w_final,
            stop_return_from_signal_close=stop_ret,
            stop_price_raw=stop_px,
            stance_label_zh=stance,
            reason_zh=reason_zh,
        )


class BenchmarkBuyAndHoldPolicy:
    """Passive 1.0x buy-and-hold benchmark without active rebalancing or hard stops."""

    strategy_id: str = STRATEGY_BENCHMARK_BH
    label_zh: str = str(STRATEGY_META[STRATEGY_BENCHMARK_BH]["label_zh"])

    def decide(
        self,
        signal: SignalSnapshot,
        prev_state: AccountState,
        profile: InstrumentProfile,
    ) -> TargetOrder:
        del prev_state
        target_w = min(1.0, float(profile.max_long_weight))
        return TargetOrder(
            signal_date=signal.date,
            strategy_id=self.strategy_id,
            target_weight=target_w,
            stop_return_from_signal_close=None,
            stop_price_raw=None,
            stance_label_zh="基准 1x 买入持有",
            reason_zh=f"基准长期持有 {target_w:.0%} 多头（无主动调仓与硬止损）",
        )


def build_default_policies() -> dict[str, PositionSizingPolicy]:
    """Instantiate the 4 standard policies ordered strictly by ``STRATEGY_ORDER``."""
    instances: dict[str, PositionSizingPolicy] = {
        STRATEGY_A_LONG_SHIELD: LongOnlyRiskManagedPolicy(),
        STRATEGY_B_VOL_CTA: VolTargetCtaPolicy(),
        STRATEGY_C_CARD_DISCIPLINE: CardDisciplinePolicy(),
        STRATEGY_BENCHMARK_BH: BenchmarkBuyAndHoldPolicy(),
    }
    return {sid: instances[sid] for sid in STRATEGY_ORDER}


__all__ = [
    "BenchmarkBuyAndHoldPolicy",
    "CardDisciplinePolicy",
    "LongOnlyRiskManagedPolicy",
    "VolTargetCtaPolicy",
    "_long_anti_wick_stop",
    "_short_stop",
    "build_default_policies",
]
