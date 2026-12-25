"""Pure domain formatting, honesty-gating badges, and execution-discipline policy.

Zero imports from SVG/HTML renderers, orchestrators, or CLI modules.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _clean_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _fmt_price(value: float | None) -> str:
    return f"{value:,.2f}" if value is not None and math.isfinite(value) else "—"


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    return f"{value:.{digits}%}" if value is not None and math.isfinite(value) else "—"


def _fmt_signed_pct(value: float | None) -> str:
    return f"{value:+.2%}" if value is not None and math.isfinite(value) else "—"


def _signal_label(p_up: float) -> tuple[str, str]:
    edge = abs(p_up - 0.5)
    if edge < 0.03:
        return "五五开，先观望", "neutral"
    if edge < 0.05:
        return ("轻度偏涨（谨慎参考）" if p_up >= 0.5 else "轻度偏跌（谨慎参考）"), "moderate"
    if edge < 0.08:
        return ("偏看涨（信号较明确）" if p_up >= 0.5 else "偏看跌（信号较明确）"), "moderate"
    return ("明确看涨（把握相对大）" if p_up >= 0.5 else "明确看跌（把握相对大）"), "high"


def _radar_badge(stage: int) -> str:
    if stage >= 3:
        return "🔴 高危警报"
    if stage in (1, 2):
        return "🟡 留心观察"
    return "🟢 安全正常"


def _selective_action_zh(
    action: str | None,
    *,
    meta_rank_tier: str | None = None,
    p_up: float | None = None,
    item: dict[str, Any] | None = None,
    is_month: bool | None = None,
) -> str:
    if isinstance(item, dict):
        if item.get("direction_median_conflict"):
            return "★☆☆ 模型分歧（建议观望）"
        bt = item.get("backtest") if isinstance(item.get("backtest"), dict) else None
        ho_ver = bt.get("holdout_verified") if bt else None
        dev_qual = (
            item.get("dev_qualified")
            if item.get("dev_qualified") is not None
            else (bt.get("dev_qualified") if bt else None)
        )
        if (dev_qual is False) or (ho_ver is False):
            return "★☆☆ 侧重区间（方向仅供参考）"
    if not action:
        return "常规参考"
    edge = abs(float(p_up) - 0.5) if (p_up is not None and math.isfinite(p_up)) else None
    if action in ("act_long", "act_short") and edge is not None and edge < 0.03:
        return "★☆☆ 建议观望（方向边际不足）"
    is_strong = (
        (meta_rank_tier == "top30" and (edge is None or edge >= 0.05))
        or (edge is not None and edge >= 0.08)
    )
    if action == "act_long":
        return "★★★ 强信号出手（偏多）" if is_strong else "★★☆ 精选试多（轻仓偏多）"
    if action == "act_short":
        return "★★★ 强信号出手（偏空）" if is_strong else "★★☆ 精选试空（轻仓防守）"
    if action == "hedge_downside_risk":
        return "⚠️ 建议观望 / 防暴跌对冲"
    if action == "abstain":
        return "★☆☆ 建议观望（把握一般）"
    return action


def _conviction_detail_zh(item: dict[str, Any]) -> str | None:
    """Format human-intuitive directional win-probability + historical conviction tier."""
    p_up = item.get("p_up")
    p_down = item.get("p_down")
    rank = item.get("meta_rank_tier")
    action = item.get("selective_action")
    edge = abs(float(p_up) - 0.5) if (p_up is not None and math.isfinite(p_up)) else None
    rank_map = {
        "top30": "历史前30%强信号档",
        "top50": "历史前50%精选档",
        "bottom50": "历史后50%观望档",
    }
    if action == "abstain" or (edge is not None and edge < 0.03):
        rank_zh = "方向边际不足，归入观望" if (edge is not None and edge < 0.03) else rank_map.get(str(rank or ""), "")
    elif rank == "top30" and edge is not None and edge < 0.05:
        rank_zh = "历史前30%排位·边际偏轻"
    else:
        rank_zh = rank_map.get(str(rank or ""), "")
    if p_up is None or not math.isfinite(p_up):
        return rank_zh or None
    if p_up >= 0.5:
        base = f"看涨 {_fmt_pct(p_up)}"
    else:
        pd_val = p_down if (p_down is not None and math.isfinite(p_down)) else (1.0 - p_up)
        base = f"看跌 {_fmt_pct(pd_val)}"
    return f"{base}（{rank_zh}）" if rank_zh else base


def _barrier_alert_suffix(item: dict[str, Any], stop_p: float | None, *, slash: bool = False) -> str:
    rail_lbl = "支撑破位轨" if item.get("barrier_target_mode") == "support_breach" else "破位轨"
    short_rail_lbl = "支撑轨" if item.get("barrier_target_mode") == "support_breach" else "轨"
    stop_txt = (
        (f" / {rail_lbl} {_fmt_price(stop_p)}" if slash else f"（{short_rail_lbl} `{_fmt_price(stop_p)}`）")
        if (stop_p is not None and math.isfinite(stop_p))
        else ""
    )
    bv = item.get("barrier_verified")
    if bv is False:
        if slash:
            return f"{stop_txt}（近期区分度偏弱·仅供参考）"
        if stop_p is not None and math.isfinite(stop_p):
            return f"（{short_rail_lbl} `{_fmt_price(stop_p)}`，近期区分度偏弱·仅供参考）"
        return "（近期区分度偏弱·仅供参考）"
    if bv is None:
        if slash:
            return f"{stop_txt}（未启用回测核验）"
        if stop_p is not None and math.isfinite(stop_p):
            return f"（{short_rail_lbl} `{_fmt_price(stop_p)}`，未启用回测核验）"
        return "（未启用回测核验）"
    return stop_txt


def _breach_level_zh(prob: float | None, item: dict[str, Any] | None = None) -> tuple[str, str]:
    """Classify barrier breach probability using per-horizon causal thresholds."""
    if prob is None or isinstance(prob, bool) or not math.isfinite(float(prob)):
        return "—", "neutral"
    p_val = float(prob)
    elev_raw = item.get("barrier_elevated_threshold") if isinstance(item, dict) else None
    elev_thr = (
        float(elev_raw)
        if (elev_raw is not None and not isinstance(elev_raw, bool) and math.isfinite(float(elev_raw)))
        else 0.30
    )
    mod_raw = item.get("barrier_moderate_threshold") if isinstance(item, dict) else None
    mod_thr = (
        float(mod_raw)
        if (mod_raw is not None and not isinstance(mod_raw, bool) and math.isfinite(float(mod_raw)))
        else min(0.15, elev_thr - 0.03)
    )
    if p_val < mod_thr:
        return "风险较低", "bull"
    if p_val < elev_thr:
        return "中等留意", "warn"
    return "风险偏高", "bear"


def _plain_action_badge(item: dict[str, Any], *, is_month: bool = False) -> tuple[str, str]:
    """Return crisp, non-slangy (label, tone) badge for Inspira UI cards."""
    if item.get("direction_median_conflict"):
        return "模型分歧 · 观望为主", "neutral"
    bt = item.get("backtest") if isinstance(item.get("backtest"), dict) else None
    ho_ver = bt.get("holdout_verified") if bt else None
    dev_qual = (
        item.get("dev_qualified")
        if item.get("dev_qualified") is not None
        else (bt.get("dev_qualified") if bt else None)
    )
    if (dev_qual is False) or (ho_ver is False):
        return "侧重区间 · 方向参考", "neutral"
    act = item.get("selective_action")
    p_up = float(item.get("p_up") if item.get("p_up") is not None else 0.5)
    edge = abs(p_up - 0.5)
    rank = item.get("meta_rank_tier")
    is_strong = (rank == "top30" and edge >= 0.05) or edge >= 0.08
    if act == "hedge_downside_risk":
        return "防范风险 · 宜观望", "warn"
    if act == "abstain" or edge < 0.03:
        return "方向均衡 · 观望为主", "neutral"
    if act == "act_long" or (act is None and p_up >= 0.53):
        return ("明确偏多 · 顺势参考" if is_strong else "轻度偏多 · 谨慎试探"), "bull"
    if act == "act_short" or (act is None and p_up <= 0.47):
        return ("明确偏空 · 防守为主" if is_strong else "轻度偏空 · 轻仓防守"), "bear"
    return "方向均衡 · 观望为主", "neutral"


def build_horizon_execution_guidance(
    item: dict[str, Any],
    *,
    h1_item: dict[str, Any] | None = None,
    radar_stage: int = 0,
    is_month: bool = False,
) -> dict[str, Any]:
    """Return fixed, non-contradictory position-sizing & anti-wick stop-loss discipline."""
    q10 = float(item.get("q10_price") or 0.0)
    q90 = float(item.get("q90_price") or 0.0)
    plow_raw = item.get("path_low_q20_price")
    has_plow = (
        plow_raw is not None
        and not isinstance(plow_raw, bool)
        and math.isfinite(float(plow_raw))
    )
    plow = float(plow_raw) if has_plow else q10
    low_lbl = f"防插针 {plow:,.0f}" if has_plow else f"下沿 {q10:,.0f}"

    bt = item.get("backtest") if isinstance(item.get("backtest"), dict) else None
    ho_ver = bt.get("holdout_verified") if bt else None
    dev_qual = (
        item.get("dev_qualified")
        if item.get("dev_qualified") is not None
        else (bt.get("dev_qualified") if bt else None)
    )
    unqualified = bool(is_month or (dev_qual is False) or (ho_ver is False))
    conflict = bool(item.get("direction_median_conflict", False))

    _risk_lbl, risk_tone = _breach_level_zh(item.get("p_downside_breach"), item)
    h1_risk_tone = (
        _breach_level_zh(h1_item.get("p_downside_breach"), h1_item)[1]
        if isinstance(h1_item, dict)
        else "neutral"
    )

    p_up = float(item.get("p_up") if item.get("p_up") is not None else 0.5)
    edge = abs(p_up - 0.5)
    act = item.get("selective_action")
    rank = item.get("meta_rank_tier")
    is_strong = (rank == "top30" and edge >= 0.05) or edge >= 0.08

    if conflict:
        stance_code = "conflict_flat"
        tone = "neutral"
        position_tier_zh = "分歧观望档 · 暂不加仓"
        stop_ref = plow
        risk_rule_zh = f"未走出 {q10:,.0f}～{q90:,.0f} 前空仓/轻底仓等待；底仓保护放在 {low_lbl} 下方"
    elif unqualified:
        stance_code = "range_only"
        tone = "neutral"
        position_tier_zh = "区间边界档 · 不赌单边"
        stop_ref = plow
        risk_rule_zh = f"不按方向重仓；大级别防守线参考 {low_lbl} 外侧，上沿参考 {q90:,.0f}"
    elif risk_tone == "bear" or act == "hedge_downside_risk":
        if (act == "act_short" or (act is None and p_up <= 0.47)) and edge >= 0.03:
            stance_code = "defensive_bear_high_risk"
            tone = "bear"
            position_tier_zh = "防守收缩 / 轻仓对冲档"
            stop_ref = q90
            risk_rule_zh = f"暂停追多，防盘中下探 {low_lbl}；对冲/防守失效线参考 {q90:,.0f} 上方"
        else:
            stance_code = "risk_cap_delever"
            tone = "warn"
            position_tier_zh = "防雷降杠杆档（上限半仓）"
            stop_ref = plow
            risk_rule_zh = f"破位警报偏高但非裸空信号：忌追高，多单硬止损务必放在 {low_lbl} 下方防扫损"
    elif (act == "act_long" or (act is None and p_up >= 0.53)) and edge >= 0.03:
        short_term_caution = (int(item.get("horizon") or 0) == 5) and (
            h1_risk_tone == "bear" or int(radar_stage) >= 3
        )
        if is_strong and not short_term_caution and risk_tone == "bull":
            stance_code = "standard_long"
            tone = "bull"
            position_tier_zh = "标准顺势多头档（主力仓位）"
        else:
            stance_code = "light_long"
            tone = "bull"
            position_tier_zh = "轻仓顺势试多档（分批入场）"
        stop_ref = plow
        risk_rule_zh = f"硬止损设于 {low_lbl} 下方（勿卡在收盘框 {q10:,.0f}）；推进至 {q90:,.0f} 附近分批止盈"
    elif (act == "act_short" or (act is None and p_up <= 0.47)) and edge >= 0.03:
        stance_code = "defensive_short" if is_strong else "light_defensive"
        tone = "bear"
        position_tier_zh = "防守减仓 / 轻仓试空档" if is_strong else "降仓防守档（暂停做多）"
        stop_ref = q90
        risk_rule_zh = f"反抽保护线参考 {q90:,.0f} 上方；下方回撤留意 {q10:,.0f} 至 {low_lbl}"
    else:
        stance_code = "neutral_wait"
        tone = "neutral"
        position_tier_zh = "低把握观望档（仅留轻底仓）"
        stop_ref = plow
        risk_rule_zh = f"区间 {q10:,.0f}～{q90:,.0f} 内少动多看；底仓硬止损放在 {low_lbl} 下方"

    return {
        "stance_code": stance_code,
        "tone": tone,
        "position_tier_zh": position_tier_zh,
        "stop_reference_price": round(float(stop_ref), 2) if math.isfinite(float(stop_ref)) else None,
        "risk_rule_zh": risk_rule_zh,
    }


def _channel_position_plain(pos: float | None, direction: int) -> str:
    if pos is None or not math.isfinite(pos):
        return "轨道中间附近"
    if direction > 0:
        if pos > 1.0:
            return "已经冲出轨道天花板（偏热，小心涨过头）"
        if pos >= 0.75:
            return "靠近轨道天花板（上沿压力区）"
        if pos <= 0.0:
            return "已经跌破轨道地板（上升节奏可能坏了）"
        if pos <= 0.25:
            return "靠近轨道地板（下沿支撑区）"
        return "在轨道中间稳步运行"
    if pos < 0.0:
        return "已经向上冲破下降轨道天花板（有转强苗头）"
    if pos <= 0.25:
        return "靠近下降轨道上沿（反弹阻力区）"
    if pos > 1.0:
        return "加速跌破下降轨道地板（跌势偏急）"
    if pos >= 0.75:
        return "靠近下降轨道下沿（可能快跌到位）"
    return "在下降轨道中间运行"


def plain_direction_word(item: dict[str, Any]) -> tuple[str, str]:
    p_up = float(item.get("p_up") if item.get("p_up") is not None else 0.5)
    edge = abs(p_up - 0.5)
    if edge < 0.03:
        return "震荡中性", "neutral"
    if p_up > 0.5:
        return ("明确看涨" if edge >= 0.08 else ("偏看涨" if edge >= 0.05 else "轻度偏涨")), "bull"
    return ("明确看跌" if edge >= 0.08 else ("偏看跌" if edge >= 0.05 else "轻度偏跌")), "bear"


def concise_phase_zh(raw_phase: str) -> str:
    text = str(raw_phase or "").strip()
    replacements = (
        ("第 5 浪（这轮行情的最后冲刺段）", "第 5 浪（末段冲刺）"),
        ("第 4 浪（中段休整，消化前面涨跌）", "第 4 浪（中段休整）"),
        ("第 3 浪（走势最猛的主升/主跌段）", "第 3 浪（主推阶段）"),
        ("第 2 浪（刚开始的第一次回调/反弹）", "第 2 浪（首次回踩）"),
        ("五浪刚走完（小心拐头）", "五浪末端（防转折）"),
        ("来回拉锯的横盘磨人期", "区间横盘震荡"),
        ("走势比较乱，还没看出标准波浪", "结构未明（震荡）"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    if "已冲出下降通道上沿" in text:
        head = text.split("（", 1)[0].strip()
        return f"{head} · 已破下降通道"
    return text or "常规震荡"


def concise_divergence_zh(item: dict[str, Any]) -> str | None:
    if not item.get("quant_wave_divergence"):
        return None
    qb = int(item.get("quant_bias") or 0)
    if qb > 0:
        return "量价模型偏多而原有波浪偏空，暂不追空，待站稳上方边界再顺势转多。"
    if qb < 0:
        return "量价模型偏空而原有波浪偏多，避免盲目追高，跌破下方边界再转防守。"
    return str(item.get("divergence_note") or "") or None


def compact_action_pair_zh(
    pb: dict[str, Any],
    item: dict[str, Any],
    row: dict[str, Any],
    anchor_close: float,
) -> tuple[str, str]:
    """Distill verbose playbook clauses into two crisp, non-repetitive plain-Chinese sentences."""
    del row
    q10 = float(item["q10_price"])
    q50 = float(item["q50_price"])
    q90 = float(item["q90_price"])
    inv = item.get("invalidation_raw_price")
    bias = int(pb.get("plan_a_bias") or 0)
    inv_s = f"{float(inv):,.0f}" if (inv is not None and math.isfinite(float(inv))) else None

    if bias > 0:
        up_mid = max(q50, anchor_close * 1.004)
        main_txt = f"收盘守稳 {q10:,.0f} 上方，关注向 {up_mid:,.0f}～{q90:,.0f} 推进，顺势持有并逢高分批止盈。"
        inv_part = f"（跌破 {inv_s} 则大结构失效）" if (inv_s and abs(float(inv) - q10) > 1.0) else ""
        alt_txt = f"若上攻乏力且收盘跌破 {q10:,.0f}，停止追多并转入防守减仓{inv_part}。"
        return main_txt, alt_txt
    if bias < 0:
        main_txt = f"反弹受压于 {q90:,.0f} 下方、回落跌破 {q10:,.0f}，确认偏弱延续，以防守偏空为主。"
        inv_part = f"（远期大浪失效位 {inv_s}）" if (inv_s and abs(float(inv) - q90) > 1.0) else ""
        alt_txt = f"若收盘站稳 {q90:,.0f} 上方，停止看空并顺势切换偏多思路{inv_part}。"
        return main_txt, alt_txt
    main_txt = f"收盘有效站稳 {q90:,.0f} 上方可视为向上突破；位于 {q10:,.0f}～{q90:,.0f} 区间内保持观望。"
    alt_txt = f"收盘跌破 {q10:,.0f} 下方则转弱防守，未突破边界前不提前预判方向。"
    return main_txt, alt_txt


__all__ = [
    "_barrier_alert_suffix",
    "_breach_level_zh",
    "_channel_position_plain",
    "_clean_float",
    "_conviction_detail_zh",
    "_fmt_pct",
    "_fmt_price",
    "_fmt_signed_pct",
    "_plain_action_badge",
    "_radar_badge",
    "_selective_action_zh",
    "_signal_label",
    "build_horizon_execution_guidance",
    "compact_action_pair_zh",
    "concise_divergence_zh",
    "concise_phase_zh",
    "plain_direction_word",
]
