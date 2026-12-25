"""Plain-Chinese terminal summary, Markdown report, and zero-dependency offline HTML/SVG chart renderer."""

from __future__ import annotations

import html
import json
import math
from typing import Any

import pandas as pd


def _fmt_price(value: float | None) -> str:
    return f"{value:,.2f}" if value is not None and math.isfinite(value) else "—"


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    return f"{value:.{digits}%}" if value is not None and math.isfinite(value) else "—"


def _fmt_signed_pct(value: float | None) -> str:
    return f"{value:+.2%}" if value is not None and math.isfinite(value) else "—"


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
        eff_is_month = (int(item.get("horizon", 0) or 0) == 21) if is_month is None else bool(is_month)
        if (dev_qual is False and ho_ver is False) or (eff_is_month and ho_ver is False):
            return "★☆☆ 侧重区间（方向仅供参考）"
    if not action:
        return "常规参考"
    edge = abs(float(p_up) - 0.5) if (p_up is not None and math.isfinite(p_up)) else None
    if action in ("act_long", "act_short") and edge is not None and edge < 0.03:
        return "★☆☆ 建议观望（方向边际不足）"
    # Require both relative rank AND absolute directional edge >= 5% (p >= 55% or <= 45%) for 3-star signal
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
    if (dev_qual is False and ho_ver is False) or (is_month and ho_ver is False):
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


def render_terminal_summary(payload: dict[str, Any]) -> str:
    eff = payload["effective_date"]
    close = _fmt_price(payload["anchor_close"])
    radar = payload["fifth_extension_radar"]
    playbooks = payload.get("strategy_playbooks") or {}
    checklist = payload.get("turning_point_checklist") or []

    lines = [
        "=" * 78,
        f"纳指 100（NQ1!）波浪策略与变盘验收清单 | {eff} 收盘 {close} | 防雷：{_radar_badge(radar['stage'])}",
        "=" * 78,
    ]
    sync_note = (payload.get("sync_info") or {}).get("status_note_zh")
    if sync_note:
        lines += [
            f"🔄 {sync_note}",
            "-" * 78,
        ]
    if payload.get("context_warning"):
        lines += [
            f"⚠️  [离线降级告警] {payload['context_warning']}",
            "-" * 78,
        ]
    if payload.get("upstream_lag_warning"):
        lines += [
            f"⚠️  [行情结算延迟] {payload['upstream_lag_warning']}",
            "-" * 78,
        ]
    if payload.get("calendar_fallback_warning"):
        lines += [
            f"⚠️  [交易日历回退] {payload['calendar_fallback_warning']}",
            "-" * 78,
        ]
    lines += [
        "用法：到了到期结算日对照价位 — 符合就按剧本A；没达标立刻切剧本B；夹中间继续观望。",
        "",
    ]
    for row in checklist:
        h_str = str(row["horizon"])
        item = payload["horizons"][h_str]
        pb = playbooks.get(h_str, {})
        short_lbl = {"1": "未来1天", "5": "未来1周", "21": "未来1月"}[h_str]
        rng = f"{_fmt_price(item['q10_price'])}～{_fmt_price(item['q90_price'])}"
        plow = item.get("path_low_q20_price")
        plow_part = (
            f"｜盘中防插针下沿 {_fmt_price(float(plow))}"
            if (plow is not None and not isinstance(plow, bool) and math.isfinite(float(plow)))
            else ""
        )
        act_zh = _selective_action_zh(
            item.get("selective_action"),
            meta_rank_tier=item.get("meta_rank_tier"),
            p_up=item.get("p_up"),
            item=item,
        )
        conv_zh = _conviction_detail_zh(item)
        breach_p = item.get("p_downside_breach")
        stop_p = item.get("barrier_stop_price")
        adv_parts: list[str] = [f"今日出手建议：{act_zh}"]
        if conv_zh:
            adv_parts[-1] += f" · {conv_zh}"
        if breach_p is not None and math.isfinite(breach_p):
            adv_parts.append(f"路径破位警报率：{_fmt_pct(breach_p)}{_barrier_alert_suffix(item, stop_p, slash=True)}")
        div_note = pb.get("divergence_note") or item.get("divergence_note")
        lines += [
            f"【{short_lbl}｜到期结算 {row['date']}（{row['tag']}）｜到期收盘区间 {rng}{plow_part}】",
            f"  📌 {' ｜ '.join(adv_parts)}",
        ]
        if row.get("wave_window_note"):
            lines.append(f"  🕒 波浪变盘窗：{row['wave_window_note']}（仅观察节奏拐点）")
        if div_note:
            lines.append(f"  ⚡ 量价与数浪分歧：{div_note}")
        lines += [
            f"  当前：{pb.get('current_phase_short', '')}",
            f"  ✅ 正常（{pb.get('plan_a_title', '剧本A')}）：{row['normal_if']}",
            f"  🔄 切B（不成立切换）：{row['switch_if']}",
            "",
        ]

    if payload.get("volume_warning"):
        lines.append(f"小注：{payload['volume_warning']}")

    if payload.get("report_path"):
        lines.append(f"简报：{payload['report_path']}")
    lines.append(f"预测报告（单文件 HTML）：{payload.get('chart_path', '')}")
    if payload.get("backtest_report_path"):
        lines.append(f"27年成绩单：{payload['backtest_report_path']}")
    lines.append("=" * 78)
    return "\n".join(lines)


def render_markdown(payload: dict[str, Any]) -> str:
    eff = payload["effective_date"]
    close = _fmt_price(payload["anchor_close"])
    radar = payload["fifth_extension_radar"]
    playbooks = payload.get("strategy_playbooks") or {}
    checklist = payload.get("turning_point_checklist") or []

    lines = [
        f"# 纳指 100（NQ1!）波浪策略与变盘验收表（{eff}）",
        "",
    ]
    if payload.get("context_warning"):
        lines += [
            f"> ⚠️ **离线降级告警**：{payload['context_warning']}",
            "",
        ]
    if payload.get("upstream_lag_warning"):
        lines += [
            f"> ⚠️ **行情结算延迟**：{payload['upstream_lag_warning']}",
            "",
        ]
    if payload.get("calendar_fallback_warning"):
        lines += [
            f"> ⚠️ **交易日历提示**：{payload['calendar_fallback_warning']}",
            "",
        ]
    lines += [
        f"- **基准收盘**：`{close}` ｜ **防见顶陷阱雷达**：**{_radar_badge(radar['stage'])}**（{radar['stage_zh']}）",
        "- **判断铁律**：不赌单边预测。到了到期结算日——**符合正常特征 → 按剧本 A**；**没达标/破线 → 剧本 A 不成立，立刻切剧本 B**；**夹在中间两边都没碰 → 继续观望不动**。",
    ]
    sync_note = (payload.get("sync_info") or {}).get("status_note_zh")
    if sync_note:
        lines.append(f"- **前置数据同步**：{sync_note}")
    if payload.get("volume_warning"):
        lines.append(f"- **成交量小注**：{payload['volume_warning']}")

    # Section 1: The core Turning-Point Verification Table right at the top!
    if checklist:
        lines += [
            "",
            "## 一、到期结算与策略验收表（到了那天直接对照切策略）",
            "",
            "| 周期 / 到期结算日 | 当前浪位与到期收盘区间 | 今日出手建议与路径破位警报 | 符合这些特征 = 正常（按剧本 A） | 没达标 / 反着走 = 不成立（立刻切剧本 B） |",
            "|---|---|---|---|---|",
        ]
        for row in checklist:
            h_str = str(row["horizon"])
            item = payload["horizons"][h_str]
            pb = playbooks.get(h_str, {})
            lbl = {"1": "未来 1 天", "5": "未来 1 周", "21": "未来 1 个月"}[h_str]
            rng = f"{_fmt_price(item['q10_price'])}～{_fmt_price(item['q90_price'])}"
            plow = item.get("path_low_q20_price")
            plow_md = (
                f"<br>盘中防插针下沿：`{_fmt_price(float(plow))}`"
                if (plow is not None and not isinstance(plow, bool) and math.isfinite(float(plow)))
                else ""
            )
            win_md = f"<br>波浪变盘窗：`{row['wave_window_note']}`" if row.get("wave_window_note") else ""
            act_zh = _selective_action_zh(
                item.get("selective_action"),
                meta_rank_tier=item.get("meta_rank_tier"),
                p_up=item.get("p_up"),
                item=item,
            )
            conv_zh = _conviction_detail_zh(item)
            breach_p = item.get("p_downside_breach")
            stop_p = item.get("barrier_stop_price")
            div_note = pb.get("divergence_note") or item.get("divergence_note")
            adv_cell_parts: list[str] = [f"**{act_zh}**"]
            if conv_zh:
                adv_cell_parts.append(f"概率与排位：`{conv_zh}`")
            if breach_p is not None and math.isfinite(breach_p):
                adv_cell_parts.append(f"路径破位警报率：`{_fmt_pct(breach_p)}`{_barrier_alert_suffix(item, stop_p, slash=False)}")
            if div_note:
                adv_cell_parts.append(f"⚡ **分歧提醒**：{div_note}")
            lines.append(
                f"| **{lbl}**<br>到期结算 `{row['date']}`（{row['tag']}）{win_md} | "
                f"{pb.get('current_phase_short', '')}<br>到期收盘区间：`{rng}`{plow_md} | "
                f"{'<br>'.join(adv_cell_parts)} | "
                f"**{pb.get('plan_a_title', '剧本 A')}**：{row['normal_if']} | "
                f"{row['switch_if']} |"
            )
        lines.append("")

    # Section 3: 5th-wave trap radar (only expand details when yellow/red)
    if radar["active"]:
        lines += [
            "## 三、防见顶/见底陷阱关键位（已触发预警）",
            "",
            f"- **量能核验**：{radar['volume_status_zh']}",
            f"- **前期过热极值**：`{_fmt_price(radar.get('w5_extreme_raw'))}` ｜ **第一波回头目标**：`{_fmt_price(radar.get('ext_subwave2_raw'))}` ｜ **急转回归起点**：`{_fmt_price(radar.get('w4_origin_raw'))}`",
            "",
        ]

    # Section 4: Ultra-compact 3-row historical accuracy reference
    bt_sum = payload.get("backtest_summary")
    bt_ev = payload.get("backtest_event_stats")
    if bt_sum is not None:
        lines += [
            "## 附：历史参考准度（近 2 年闭卷实测，完整 27 年细表另存）",
            "",
            "| 周期 | 近2年全天猜对率 | 最有把握时猜对率（≥58%） | 到期收盘区间兜住率 |",
            "|---|---:|---:|---:|",
        ]
        for h_str, lbl in (("1", "未来 1 天"), ("5", "未来 1 周"), ("21", "未来 1 个月")):
            hb = bt_sum["horizons"][h_str]
            best = hb["selected_wave_arm"]
            ho = hb["holdout"][best]
            cov = (ho.get("interval") or {}).get("coverage")
            hi_rate = bt_ev[h_str]["holdout"]["confidence_tiers"]["high"]["model_hit_rate"] if bt_ev else None
            lines.append(
                f"| {lbl} | {_fmt_pct(ho.get('accuracy'))} | {_fmt_pct(hi_rate)} | {_fmt_pct(cov)} |"
            )
        if payload.get("backtest_report_path"):
            lines.append(f"\n> 完整 27 年对比成绩单：`{payload['backtest_report_path']}`")

    return "\n".join(lines) + "\n"


def _resolve_pivot_x(
    pivot: dict[str, Any],
    bars: list[dict[str, Any]],
    date_to_x: dict[str, int],
    bar_idx_to_x: dict[int, int],
) -> int | None:
    """Resolve a pivot's exact local x-index on daily or weekly canvases (handling live in-progress weeks)."""
    b_idx = pivot.get("bar_index")
    if b_idx is not None:
        try:
            b_int = int(b_idx)
            if b_int in bar_idx_to_x:
                return bar_idx_to_x[b_int]
        except (TypeError, ValueError):
            pass
    p_date = pivot.get("date")
    if p_date in date_to_x:
        return date_to_x[str(p_date)]
    if p_date:
        p_str = str(p_date)
        for idx, b in enumerate(bars):
            s_d = b.get("start_date")
            e_d = b.get("date")
            if s_d and e_d and str(s_d) <= p_str <= str(e_d):
                return idx
    return None


def _eval_channel_rails_exact(
    ch: dict[str, Any],
    x_start: float,
    x_end: float,
    x_now: float,
    *,
    log_scale: bool,
) -> tuple[float, float, float, float] | None:
    """Evaluate exact channel (b_start, t_start, b_end, t_end) at arbitrary x without slope distortion."""
    b_now = ch.get("now_base_raw")
    t_now = ch.get("now_target_raw")
    if b_now is None or t_now is None or not (math.isfinite(b_now) and math.isfinite(t_now)):
        return None
    b_now_f = float(b_now)
    t_now_f = float(t_now)
    use_log = bool(log_scale or ch.get("log_scale"))

    # Prefer exact 1-bar forward step (or smallest positive future offset) to preserve true rail slope
    fut_items = sorted(
        (
            (int(k), v)
            for k, v in (ch.get("future") or {}).items()
            if isinstance(v, dict)
            and v.get("base_raw") is not None
            and v.get("target_raw") is not None
            and math.isfinite(float(v["base_raw"]))
            and math.isfinite(float(v["target_raw"]))
            and int(k) > 0
        ),
        key=lambda item: item[0],
    )
    if fut_items:
        f_off, f_vals = fut_items[0]
        b_f = float(f_vals["base_raw"])
        t_f = float(f_vals["target_raw"])
        if use_log and b_now_f > 0.0 and t_now_f > 0.0 and b_f > 0.0 and t_f > 0.0:
            rate_b = math.log(b_f / b_now_f) / float(f_off)
            rate_t = math.log(t_f / t_now_f) / float(f_off)

            def _eval_b(dx: float) -> float:
                return b_now_f * math.exp(rate_b * dx)

            def _eval_t(dx: float) -> float:
                return t_now_f * math.exp(rate_t * dx)
        else:
            slope_b = (b_f - b_now_f) / float(f_off)
            slope_t = (t_f - t_now_f) / float(f_off)

            def _eval_b(dx: float) -> float:
                return b_now_f + slope_b * dx

            def _eval_t(dx: float) -> float:
                return t_now_f + slope_t * dx
    else:
        return b_now_f, t_now_f, b_now_f, t_now_f

    dx_start = float(x_start) - float(x_now)
    dx_end = float(x_end) - float(x_now)
    return _eval_b(dx_start), _eval_t(dx_start), _eval_b(dx_end), _eval_t(dx_end)


def _layout_right_labels(
    items: list[dict[str, Any]],
    *,
    min_gap: float = 20.0,
    y_min: float = 52.0,
    y_max: float = 380.0,
) -> list[dict[str, Any]]:
    """Deterministically resolve vertical collisions among right-margin price pills."""
    if not items:
        return []
    ordered = sorted(items, key=lambda it: (float(it["true_y"]), -int(it.get("priority", 0))))
    ys = [max(y_min, min(y_max, float(it["true_y"]))) for it in ordered]
    # Forward push-down pass
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    # Backward clamp pass if bottom overflowed
    if ys[-1] > y_max:
        overflow = ys[-1] - y_max
        ys[-1] = y_max
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - min_gap)
        if ys[0] < y_min:
            # Evenly distribute inside [y_min, y_max] when tightly packed
            if len(ys) > 1:
                step = (y_max - y_min) / float(len(ys) - 1)
                ys = [y_min + i * step for i in range(len(ys))]
            else:
                ys = [0.5 * (y_min + y_max)]
        else:
            del overflow
    out: list[dict[str, Any]] = []
    for it, ry in zip(ordered, ys):
        out.append({**it, "draw_y": ry})
    return out


def _build_svg_panel(
    panel_id: str,
    title: str,
    bars: list[dict[str, Any]],
    wave_primary: dict[str, Any],
    wave_alternate: dict[str, Any] | None,
    forecast_fan: list[dict[str, Any]],
    primary_path: list[dict[str, Any]],
    alternate_path: list[dict[str, Any]],
    future_count: int,
    *,
    log_scale: bool = False,
    ext_radar: dict[str, Any] | None = None,
    forecast_horizons: list[dict[str, Any]] | None = None,
    support_stop_price: float | None = None,
    target_prefix: str = "",
) -> str:
    """Render one crisp interactive dark-theme SVG panel (zero external dependencies)."""
    W, H = 1160, 440
    PL, PR, PT, PB = 76, 128, 44, 46
    plot_w = W - PL - PR
    plot_h = H - PT - PB

    n_hist = len(bars)
    total_x = max(n_hist + future_count, 10)

    def x_of(idx: float) -> float:
        return PL + (idx / max(total_x - 1, 1)) * plot_w

    # Collect all y-values to compute clean bounds (keep candles crisp; clip extreme channel tails)
    all_prices: list[float] = []
    candle_prices: list[float] = []
    for b in bars:
        all_prices.extend([b["high"], b["low"]])
        candle_prices.extend([b["high"], b["low"]])
    for pt in forecast_fan:
        for k in ("q10", "q90", "q50"):
            if pt.get(k) is not None:
                all_prices.append(pt[k])
    for pt in primary_path + alternate_path:
        if pt.get("price") is not None:
            all_prices.append(pt["price"])
    if wave_primary.get("invalidation_raw_price") is not None:
        all_prices.append(wave_primary["invalidation_raw_price"])
    if support_stop_price is not None and math.isfinite(support_stop_price) and candle_prices:
        c_lo, c_hi = min(candle_prices), max(candle_prices)
        if c_lo * 0.80 <= support_stop_price <= c_hi * 1.15:
            all_prices.append(support_stop_price)

    positive = [p for p in all_prices if p is not None and math.isfinite(p) and p > 0]
    p_min = min(positive) if positive else 1.0
    p_max = max(positive) if positive else 2.0

    def y_tf(price: float) -> float:
        return math.log(max(price, 1e-6)) if log_scale else price

    y_lo = y_tf(p_min)
    y_hi = y_tf(p_max)
    pad = max((y_hi - y_lo) * 0.08, 1e-4)
    y_lo -= pad
    y_hi += pad

    def y_of(price: float) -> float:
        val = y_tf(price)
        return PT + (1.0 - (val - y_lo) / max(y_hi - y_lo, 1e-9)) * plot_h

    elems: list[str] = []
    # Clip path so steep channel rails never spill outside the plot frame
    elems.append(
        f'<defs><clipPath id="{panel_id}-clip"><rect x="{PL}" y="{PT}" width="{plot_w}" height="{plot_h}"/></clipPath></defs>'
    )
    # Background & title
    elems.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#070d1a" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>')
    elems.append(f'<text x="{PL}" y="27" fill="#f1f5f9" font-size="14.5" font-weight="600">{html.escape(title)}</text>')

    # Shaded forecast zone background (header placed cleanly above plot top edge to avoid colliding with time windows)
    split_x = x_of(n_hist - 1)
    elems.append(
        f'<rect x="{split_x:.1f}" y="{PT}" width="{W - PR - split_x:.1f}" height="{plot_h}" fill="#1e293b" opacity="0.55"/>'
    )
    elems.append(
        f'<line x1="{split_x:.1f}" y1="{PT}" x2="{split_x:.1f}" y2="{H - PB}" stroke="#475569" stroke-dasharray="4,4" stroke-width="1"/>'
    )
    elems.append(
        f'<text x="{W - PR:.1f}" y="{PT - 9}" fill="#94a3b8" font-size="10.5" text-anchor="end">未来预测区 →</text>'
    )

    # Horizontal grid & price labels
    for step in range(6):
        frac = step / 5.0
        yv = y_lo + frac * (y_hi - y_lo)
        price_lbl = math.exp(yv) if log_scale else yv
        yp = PT + (1.0 - frac) * plot_h
        elems.append(
            f'<line x1="{PL}" y1="{yp:.1f}" x2="{W - PR}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{PL - 8}" y="{yp + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{price_lbl:,.0f}</text>'
        )

    # Vertical date ticks (suppress any tick within 48px of split_x so it never collides with 1日/1周 labels)
    tick_step = max(1, n_hist // 7)
    for i in range(0, n_hist, tick_step):
        xp = x_of(i)
        elems.append(
            f'<line x1="{xp:.1f}" y1="{PT}" x2="{xp:.1f}" y2="{H - PB}" stroke="#1e293b" stroke-width="1"/>'
        )
        if split_x - xp >= 48.0:
            elems.append(
                f'<text x="{xp:.1f}" y="{H - PB + 18}" fill="#94a3b8" font-size="11" text-anchor="middle">{bars[i]["date"]}</text>'
            )

    # Map bar dates and bar_index -> local panel x-index
    date_to_x = {b["date"]: idx for idx, b in enumerate(bars)}
    bar_idx_to_x = {int(b["bar_index"]): idx for idx, b in enumerate(bars) if b.get("bar_index") is not None}

    # Exact progressive parallel channel polygon (zero slope distortion, extended seamlessly for intuitive visual framing)
    ch = wave_primary.get("channel")
    if ch and ch.get("now_base_raw") and ch.get("now_target_raw"):
        pivs = wave_primary.get("pivots", [])
        stage = str(ch.get("stage") or "")
        stage_anchor_idx = 1 if stage == "1-3||2" else (2 if stage == "2-4||3" else 0)
        anchor_piv_indices = (
            (1, 2, 3) if stage == "1-3||2" else ((2, 3, 4) if stage == "2-4||3" else (0, 1, 2))
        )

        x_anchor: int | None = None
        if ch.get("start_bar_index") is not None and int(ch["start_bar_index"]) in bar_idx_to_x:
            cand_x = bar_idx_to_x[int(ch["start_bar_index"])]
            if len(pivs) > stage_anchor_idx:
                anc_x = _resolve_pivot_x(pivs[stage_anchor_idx], bars, date_to_x, bar_idx_to_x)
                x_anchor = max(cand_x, anc_x) if anc_x is not None else cand_x
            else:
                x_anchor = cand_x
        elif len(pivs) > stage_anchor_idx:
            x_anchor = _resolve_pivot_x(pivs[stage_anchor_idx], bars, date_to_x, bar_idx_to_x)
        if x_anchor is None:
            if len(pivs) > stage_anchor_idx and pivs[stage_anchor_idx].get("date", "") < (bars[0]["date"] if bars else ""):
                x_anchor = 0
            else:
                first_vis = next(
                    (
                        rx
                        for rx in (_resolve_pivot_x(p, bars, date_to_x, bar_idx_to_x) for p in pivs)
                        if rx is not None
                    ),
                    0,
                )
                x_anchor = first_vis

        # Extend leftward smoothly across the whole wave (past Pivot 0) so the channel reads as a long continuous guide
        p0_x = _resolve_pivot_x(pivs[0], bars, date_to_x, bar_idx_to_x) if pivs else None
        if p0_x is None and pivs and pivs[0].get("date", "") < (bars[0]["date"] if bars else ""):
            p0_x = 0
        left_target = min(p0_x - 24, x_anchor - 34) if p0_x is not None else (x_anchor - 34)
        x_start = max(0, left_target)

        x_now = n_hist - 1
        x_end_idx = min(x_now + future_count, total_x - 1)
        rails = _eval_channel_rails_exact(ch, float(x_start), float(x_end_idx), float(x_now), log_scale=log_scale)
        if rails is not None:
            b_start, t_start, b_end, t_end = rails
            pts_poly = (
                f"{x_of(x_start):.1f},{y_of(t_start):.1f} "
                f"{x_of(x_end_idx):.1f},{y_of(t_end):.1f} "
                f"{x_of(x_end_idx):.1f},{y_of(b_end):.1f} "
                f"{x_of(x_start):.1f},{y_of(b_start):.1f}"
            )
            span_x = max(1.0, float(x_end_idx - x_start))
            anchor_stop_pct = max(8.0, min(55.0, 100.0 * float(max(0, x_anchor - x_start)) / span_x))
            grad_id = f"{panel_id}-ch-grad"
            elems.append(
                f'<defs><linearGradient id="{grad_id}" x1="0%" y1="0%" x2="100%" y2="0%">'
                f'<stop offset="0%" stop-color="#38bdf8" stop-opacity="0.03"/>'
                f'<stop offset="{anchor_stop_pct:.1f}%" stop-color="#38bdf8" stop-opacity="0.12"/>'
                f'<stop offset="100%" stop-color="#38bdf8" stop-opacity="0.13"/>'
                f'</linearGradient></defs>'
            )
            elems.append(f'<g clip-path="url(#{panel_id}-clip)">')
            elems.append(f'<polygon points="{pts_poly}" fill="url(#{grad_id})"/>')
            elems.append(
                f'<line x1="{x_of(x_start):.1f}" y1="{y_of(t_start):.1f}" x2="{x_of(x_end_idx):.1f}" y2="{y_of(t_end):.1f}" '
                f'stroke="#38bdf8" stroke-width="1.4" stroke-dasharray="5,3" opacity="0.88"/>'
            )
            elems.append(
                f'<line x1="{x_of(x_start):.1f}" y1="{y_of(b_start):.1f}" x2="{x_of(x_end_idx):.1f}" y2="{y_of(b_end):.1f}" '
                f'stroke="#38bdf8" stroke-width="1.4" stroke-dasharray="5,3" opacity="0.88"/>'
            )
            # Subtle blue anchor rings on the exact channel-defining pivots so the user sees what defines the slope
            for a_idx in anchor_piv_indices:
                if 0 <= a_idx < len(pivs) and pivs[a_idx].get("raw_price") is not None:
                    ax_i = _resolve_pivot_x(pivs[a_idx], bars, date_to_x, bar_idx_to_x)
                    if ax_i is not None:
                        elems.append(
                            f'<circle cx="{x_of(ax_i):.1f}" cy="{y_of(pivs[a_idx]["raw_price"]):.1f}" '
                            f'r="6.2" fill="none" stroke="#38bdf8" stroke-width="1.2" opacity="0.85"/>'
                        )

            # Place channel tag along a visible unobstructed rail segment maximally clear of pivot labels
            if stage:
                stage_disp = stage.replace("||", "∥")
                brkd = float(ch.get("channel_breakdown") or 0.0)
                thro = float(ch.get("throw_over") or 0.0)
                if brkd > 0.15:
                    ch_state = "·已向上突破" if int(ch.get("direction") or 0) < 0 else "·已跌破下沿"
                elif thro > 0.15:
                    ch_state = "·已冲出外沿"
                else:
                    ch_state = ""
                tag_txt = stage_disp + "通道" + ch_state
                pill_tag_w = max(62.0, len(tag_txt) * 8.6 + 12.0)

                piv_screen_pts: list[tuple[float, float]] = []
                for pv in pivs:
                    if pv.get("raw_price") is None:
                        continue
                    px_i = _resolve_pivot_x(pv, bars, date_to_x, bar_idx_to_x)
                    if px_i is not None:
                        piv_screen_pts.append((x_of(px_i), y_of(pv["raw_price"])))

                best_tag: tuple[float, float, float] | None = None  # (score, lbl_x, lbl_y)
                half_w = pill_tag_w / 2.0 + 4.0
                for frac in (0.16, 0.24, 0.32, 0.40, 0.48, 0.56, 0.64, 0.72, 0.80, 0.88):
                    tx_idx = float(x_start) + frac * (float(x_now) - float(x_start))
                    tr = _eval_channel_rails_exact(ch, tx_idx, tx_idx, float(x_now), log_scale=log_scale)
                    if tr is None:
                        continue
                    mb, mt, _, _ = tr
                    y_top_rail = min(y_of(mb), y_of(mt))
                    y_bot_rail = max(y_of(mb), y_of(mt))
                    lx = max(PL + pill_tag_w / 2 + 8.0, min(split_x - pill_tag_w / 2 - 8.0, x_of(tx_idx)))
                    cands: list[float] = []
                    if PT + 26.0 <= y_top_rail - 10.0 <= H - PB - 14.0:
                        cands.append(y_top_rail - 10.0)
                    if PT + 26.0 <= y_bot_rail + 15.0 <= H - PB - 12.0:
                        cands.append(y_bot_rail + 15.0)
                    for ly in cands:
                        min_d = min(
                            (math.hypot(lx - px_s, ly - py_s) for px_s, py_s in piv_screen_pts),
                            default=200.0,
                        )
                        # Count candlestick & wick overlaps with the label pill bounding box [lx-half_w, lx+half_w] x [ly-13, ly+5]
                        candle_hits = 0
                        for ci, cb in enumerate(bars):
                            cx = x_of(ci)
                            if abs(cx - lx) <= half_w:
                                cy_top = y_of(cb["high"])
                                cy_bot = y_of(cb["low"])
                                if not (ly + 6.0 < cy_top or ly - 14.0 > cy_bot):
                                    candle_hits += 1
                        score = min(min_d, 100.0) - 45.0 * candle_hits + 10.0 * frac
                        if best_tag is None or score > best_tag[0]:
                            best_tag = (score, lx, ly)

                if best_tag is not None:
                    _, lbl_x, lbl_y = best_tag
                    elems.append(
                        f'<rect x="{lbl_x - pill_tag_w / 2:.1f}" y="{lbl_y - 11:.1f}" width="{pill_tag_w:.1f}" height="15" '
                        f'rx="3" fill="#0f172a" fill-opacity="0.86" stroke="#38bdf8" stroke-opacity="0.50" stroke-width="0.75"/>'
                    )
                    elems.append(
                        f'<text x="{lbl_x:.1f}" y="{lbl_y:.1f}" fill="#7dd3fc" font-size="9.8" '
                        f'text-anchor="middle">{html.escape(tag_txt)}</text>'
                    )
            elems.append("</g>")

    # Upcoming Fib / Lucas vertical time window markers (strictly chronological left-to-right, zero inversion or overlap)
    vis_wins = sorted(
        (w for w in wave_primary.get("upcoming_time_windows", []) if 1 <= w.get("offset_bars", 0) <= future_count),
        key=lambda w: float(w["offset_bars"]),
    )[:4]
    row_right_edges = [-1e9, -1e9, -1e9]
    for win in vis_wins:
        bar_off = win["offset_bars"]
        xw = x_of(n_hist - 1 + bar_off)
        elems.append(
            f'<line x1="{xw:.1f}" y1="{PT}" x2="{xw:.1f}" y2="{H - PB}" stroke="#fbbf24" stroke-dasharray="2,3" stroke-width="1.1" opacity="0.72"/>'
        )
        raw_lbl = str(win.get("plain_tag") or win["tag"])
        dt_short = str(win.get("date") or "")[5:]
        w_lbl = f"{dt_short} {raw_lbl}" if dt_short else raw_lbl
        pill_w = max(46.0, len(w_lbl) * 6.4 + 10.0)
        # Keep centered pill strictly inside [split_x + 2, W - PR - 2] without flipping left/right order
        cx = max(split_x + pill_w / 2.0 + 2.0, min(W - PR - pill_w / 2.0 - 2.0, xw))
        left_e = cx - pill_w / 2.0
        chosen_row = 0
        for r_idx in range(3):
            if left_e >= row_right_edges[r_idx] + 4.0:
                chosen_row = r_idx
                break
            chosen_row = r_idx
        row_right_edges[chosen_row] = max(row_right_edges[chosen_row], cx + pill_w / 2.0)
        yw = PT + 14.0 + chosen_row * 16.0
        elems.append(
            f'<circle cx="{xw:.1f}" cy="{yw - 3.5:.1f}" r="2.2" fill="#fbbf24" opacity="0.95"/>'
        )
        elems.append(
            f'<rect x="{cx - pill_w / 2.0:.1f}" y="{yw - 10.5:.1f}" width="{pill_w:.1f}" height="13.5" '
            f'rx="3" fill="#070d1a" fill-opacity="0.88" stroke="#fbbf24" stroke-opacity="0.42" stroke-width="0.7"/>'
        )
        elems.append(
            f'<text x="{cx:.1f}" y="{yw - 0.5:.1f}" fill="#fde68a" font-size="9.2" text-anchor="middle">{html.escape(w_lbl)}</text>'
        )

    # 80% Forecast Fan polygon (q10 - q90) + crisp upper/lower borders & calibrated q50 median line
    if len(forecast_fan) >= 2:
        upper_pts = [(x_of(n_hist - 1 + pt["offset"]), y_of(pt["q90"])) for pt in forecast_fan]
        lower_pts = [(x_of(n_hist - 1 + pt["offset"]), y_of(pt["q10"])) for pt in forecast_fan]
        med_pts = [(x_of(n_hist - 1 + pt["offset"]), y_of(pt["q50"])) for pt in forecast_fan]
        poly_fan = " ".join(f"{x:.1f},{y:.1f}" for x, y in (upper_pts + list(reversed(lower_pts))))
        elems.append(f'<polygon points="{poly_fan}" fill="#22d3ee" opacity="0.16"/>')
        elems.append(
            f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in upper_pts)}" '
            f'fill="none" stroke="#38bdf8" stroke-width="0.9" opacity="0.48"/>'
        )
        elems.append(
            f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in lower_pts)}" '
            f'fill="none" stroke="#38bdf8" stroke-width="0.9" opacity="0.48"/>'
        )
        elems.append(
            f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in med_pts)}" '
            f'fill="none" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="2,3" opacity="0.75"/>'
        )

    # Evaluated horizon vertical 80% brackets & x-axis horizon ticks (1日 / 1周 or 1周 / 1月)
    last_fh_x = -1e9
    for fh in (forecast_horizons or []):
        off = float(fh["offset"])
        if off <= 0 or off > future_count:
            continue
        xf = x_of(n_hist - 1 + off)
        y_hi_f = y_of(float(fh["q90"]))
        y_lo_f = y_of(float(fh["q10"]))
        y_md_f = y_of(float(fh["q50"]))
        elems.append(
            f'<line x1="{xf:.1f}" y1="{y_hi_f:.1f}" x2="{xf:.1f}" y2="{y_lo_f:.1f}" '
            f'stroke="#67e8f9" stroke-width="1.4" opacity="0.55"/>'
        )
        elems.append(
            f'<line x1="{xf - 4:.1f}" y1="{y_hi_f:.1f}" x2="{xf + 4:.1f}" y2="{y_hi_f:.1f}" '
            f'stroke="#67e8f9" stroke-width="1.4" opacity="0.7"/>'
        )
        elems.append(
            f'<line x1="{xf - 4:.1f}" y1="{y_lo_f:.1f}" x2="{xf + 4:.1f}" y2="{y_lo_f:.1f}" '
            f'stroke="#67e8f9" stroke-width="1.4" opacity="0.7"/>'
        )
        elems.append(
            f'<circle cx="{xf:.1f}" cy="{y_md_f:.1f}" r="2.4" fill="#cbd5e1" stroke="#0f172a" stroke-width="0.8" opacity="0.85"/>'
        )
        h_lbl = str(fh.get("short_label") or "")
        if h_lbl:
            lbl_xf = max(xf, last_fh_x + 24.0)
            last_fh_x = lbl_xf
            elems.append(
                f'<text x="{lbl_xf:.1f}" y="{H - PB + 18}" fill="#67e8f9" font-size="10.5" font-weight="600" text-anchor="middle">{html.escape(h_lbl)}</text>'
            )

    # Candlesticks
    candle_w = max(2.0, min(7.0, (plot_w / total_x) * 0.62))
    for i, b in enumerate(bars):
        xc = x_of(i)
        up = b["close"] >= b["open"]
        col = "#22c55e" if up else "#ef4444"
        yh, yl = y_of(b["high"]), y_of(b["low"])
        yo, yc = y_of(b["open"]), y_of(b["close"])
        elems.append(f'<line x1="{xc:.1f}" y1="{yh:.1f}" x2="{xc:.1f}" y2="{yl:.1f}" stroke="{col}" stroke-width="1.1"/>')
        top = min(yo, yc)
        bh = max(1.2, abs(yc - yo))
        elems.append(
            f'<rect x="{xc - candle_w / 2:.1f}" y="{top:.1f}" width="{candle_w:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>'
        )

    # Confirmed + live Wave ZigZag polyline & circled labels (resolving live weekly pivots accurately)
    vis_pivs_with_x: list[tuple[int, dict[str, Any]]] = []
    for p in wave_primary.get("pivots", []):
        if p.get("raw_price") is None:
            continue
        px_idx = _resolve_pivot_x(p, bars, date_to_x, bar_idx_to_x)
        if px_idx is not None:
            vis_pivs_with_x.append((px_idx, p))
    if len(vis_pivs_with_x) >= 2:
        poly_pts = " ".join(f"{x_of(px_idx):.1f},{y_of(p['raw_price']):.1f}" for px_idx, p in vis_pivs_with_x)
        elems.append(f'<polyline points="{poly_pts}" fill="none" stroke="#facc15" stroke-width="2.2" opacity="0.95"/>')
        for px_idx, p in vis_pivs_with_x:
            xp = x_of(px_idx)
            yp = y_of(p["raw_price"])
            dy = -14 if p["kind"] == "high" else 16
            elems.append(f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="3.5" fill="#facc15" stroke="#0f172a" stroke-width="1"/>')
            elems.append(
                f'<rect x="{xp - 13:.1f}" y="{yp + dy - 11:.1f}" width="26" height="15" rx="4" fill="#1e293b" stroke="#facc15" stroke-width="0.9"/>'
            )
            elems.append(
                f'<text x="{xp:.1f}" y="{yp + dy:.1f}" fill="#fef08a" font-size="10.5" font-weight="700" text-anchor="middle">{html.escape(p["label"])}</text>'
            )

    # Collect right-margin price pills for collision-free placement
    right_labels: list[dict[str, Any]] = []

    # Wave-structure invalidation reference line (NOT a short-term trading stop-loss)
    inv_p = wave_primary.get("invalidation_raw_price")
    if inv_p is not None and math.isfinite(inv_p):
        cur_c = float(bars[-1]["close"]) if bars else inv_p
        far_structural = cur_c > 0.0 and abs(inv_p - cur_c) / cur_c > 0.08
        yi = y_of(inv_p)
        line_col = "#94a3b8" if far_structural else "#fb7185"
        line_op = "0.65" if far_structural else "0.90"
        badge_bg = "#334155" if far_structural else "#881337"
        badge_fg = "#e2e8f0" if far_structural else "#fecdd3"
        badge_lbl = f"浪型作废 {inv_p:,.0f}" if far_structural else f"浪型失效 {inv_p:,.0f}"
        elems.append(
            f'<line x1="{PL}" y1="{yi:.1f}" x2="{W - PR}" y2="{yi:.1f}" stroke="{line_col}" stroke-dasharray="6,4" stroke-width="1.25" opacity="{line_op}"/>'
        )
        right_labels.append(
            {"true_y": yi, "text": badge_lbl, "bg": badge_bg, "fg": badge_fg, "stroke": line_col, "priority": 2}
        )

    # Short-term verified support-breach risk rail strictly inside forecast zone (distinct from far wave invalidation)
    if support_stop_price is not None and math.isfinite(support_stop_price) and p_min * 0.90 <= support_stop_price <= p_max * 1.10:
        ys = y_of(support_stop_price)
        elems.append(
            f'<line x1="{split_x:.1f}" y1="{ys:.1f}" x2="{W - PR}" y2="{ys:.1f}" stroke="#f59e0b" stroke-dasharray="4,3" stroke-width="1.35" opacity="0.9"/>'
        )
        right_labels.append(
            {"true_y": ys, "text": f"支撑轨 {support_stop_price:,.0f}", "bg": "#78350f", "fg": "#fde68a", "stroke": "#f59e0b", "priority": 3}
        )

    # 5th-wave extension reference lines (when active)
    if ext_radar and ext_radar.get("active"):
        for ref_key, ref_lbl, ref_col, ref_bg in (
            ("ext_subwave2_raw", "第一波目标", "#c084fc", "#3b0764"),
            ("w4_origin_raw", "急跌起点位", "#fb7185", "#881337"),
        ):
            rp = ext_radar.get(ref_key)
            if rp is not None and math.isfinite(rp) and p_min * 0.85 <= rp <= p_max * 1.15:
                yr = y_of(rp)
                elems.append(
                    f'<line x1="{split_x - 60:.1f}" y1="{yr:.1f}" x2="{W - PR}" y2="{yr:.1f}" stroke="{ref_col}" stroke-dasharray="3,3" stroke-width="1.2"/>'
                )
                right_labels.append(
                    {"true_y": yr, "text": f"{ref_lbl} {rp:,.0f}", "bg": ref_bg, "fg": ref_col, "stroke": ref_col, "priority": 1}
                )

    # Projected Primary (cyan solid) & Alternate (orange dashed) wave target guidance paths
    if len(primary_path) >= 2:
        p_coords = [(x_of(n_hist - 1 + pt["offset"]), y_of(pt["price"])) for pt in primary_path if pt.get("price")]
        p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in p_coords)
        elems.append(f'<polyline points="{p_str}" fill="none" stroke="#22d3ee" stroke-width="2.4" opacity="0.95"/>')
        last_p = primary_path[-1]
        if last_p.get("price"):
            xl, yl = x_of(n_hist - 1 + last_p["offset"]), y_of(last_p["price"])
            elems.append(f'<circle cx="{xl:.1f}" cy="{yl:.1f}" r="4.2" fill="#22d3ee" stroke="#0f172a" stroke-width="1"/>')
            elems.append(
                f'<line x1="{xl + 4:.1f}" y1="{yl:.1f}" x2="{W - PR}" y2="{yl:.1f}" stroke="#22d3ee" stroke-dasharray="2,2" stroke-width="0.9" opacity="0.55"/>'
            )
            right_labels.append(
                {
                    "true_y": yl,
                    "text": f"{target_prefix}主看 {last_p['price']:,.0f}",
                    "bg": "#083344",
                    "fg": "#67e8f9",
                    "stroke": "#22d3ee",
                    "priority": 5,
                }
            )

    if len(alternate_path) >= 2:
        a_coords = [(x_of(n_hist - 1 + pt["offset"]), y_of(pt["price"])) for pt in alternate_path if pt.get("price")]
        a_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in a_coords)
        elems.append(f'<polyline points="{a_str}" fill="none" stroke="#fb923c" stroke-width="1.9" stroke-dasharray="5,4" opacity="0.92"/>')
        last_a = alternate_path[-1]
        if last_a.get("price"):
            xl, yl = x_of(n_hist - 1 + last_a["offset"]), y_of(last_a["price"])
            elems.append(f'<circle cx="{xl:.1f}" cy="{yl:.1f}" r="3.6" fill="#fb923c" stroke="#0f172a" stroke-width="1"/>')
            elems.append(
                f'<line x1="{xl + 4:.1f}" y1="{yl:.1f}" x2="{W - PR}" y2="{yl:.1f}" stroke="#fb923c" stroke-dasharray="2,2" stroke-width="0.9" opacity="0.55"/>'
            )
            right_labels.append(
                {
                    "true_y": yl,
                    "text": f"{target_prefix}备选 {last_a['price']:,.0f}",
                    "bg": "#431407",
                    "fg": "#fdba74",
                    "stroke": "#fb923c",
                    "priority": 4,
                }
            )

    # Render de-overlapped right-margin price pills with crisp leader connectors
    placed_labels = _layout_right_labels(right_labels, min_gap=21.0, y_min=PT + 10.0, y_max=H - PB - 10.0)
    pill_w = PR - 10
    for lbl in placed_labels:
        ty = float(lbl["true_y"])
        dy = float(lbl["draw_y"])
        if abs(dy - ty) > 1.5:
            elems.append(
                f'<line x1="{W - PR}" y1="{ty:.1f}" x2="{W - PR + 5}" y2="{dy:.1f}" '
                f'stroke="{lbl["stroke"]}" stroke-width="1.0" opacity="0.7"/>'
            )
        elems.append(
            f'<rect x="{W - PR + 5}" y="{dy - 9:.1f}" width="{pill_w}" height="18" rx="4" '
            f'fill="{lbl["bg"]}" stroke="{lbl["stroke"]}" stroke-width="0.7" opacity="0.96"/>'
        )
        elems.append(
            f'<text x="{W - PR + 5 + pill_w / 2:.1f}" y="{dy + 3.5:.1f}" fill="{lbl["fg"]}" '
            f'font-size="10" font-weight="600" text-anchor="middle">{html.escape(lbl["text"])}</text>'
        )

    # Interactive hover layer
    elems.append(f'<line id="{panel_id}-xhair" x1="0" y1="{PT}" x2="0" y2="{H - PB}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1" visibility="hidden"/>')
    elems.append(
        f'<rect id="{panel_id}-hit" x="{PL}" y="{PT}" width="{plot_w}" height="{plot_h}" fill="transparent" style="cursor:crosshair"/>'
    )

    svg = f'<svg id="{panel_id}" viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">{"".join(elems)}</svg>'
    return svg


def render_html_chart(
    payload: dict[str, Any],
    daily_bars: pd.DataFrame,
    weekly_bars: pd.DataFrame,
) -> str:
    """Render self-contained offline dual-panel HTML/SVG interactive Elliott Wave workbench."""
    scale = float(payload["price_scale"])
    # Prepare focused recent windows (84 daily / 68 weekly) so bars, channels, and the right forecast zone all breathe cleanly
    d_full = daily_bars.reset_index(drop=True)
    d_start_idx = max(0, len(d_full) - 84)
    d_tail = d_full.iloc[d_start_idx:].reset_index(drop=True)
    d_list = [
        {
            "bar_index": int(d_start_idx + i),
            "date": str(r.date),
            "open": float(r.index_open * scale),
            "high": float(r.index_high * scale),
            "low": float(r.index_low * scale),
            "close": float(r.index_close * scale),
        }
        for i, r in enumerate(d_tail.itertuples(index=False))
    ]

    w_full = weekly_bars.reset_index(drop=True)
    w_start_idx = max(0, len(w_full) - 68)
    w_tail = w_full.iloc[w_start_idx:].reset_index(drop=True)
    w_list = [
        {
            "bar_index": int(getattr(r, "week_index", w_start_idx + i)),
            "start_date": str(getattr(r, "start_date", r.end_date)),
            "date": str(r.end_date),
            "open": float(r.index_open * scale),
            "high": float(r.index_high * scale),
            "low": float(r.index_low * scale),
            "close": float(r.index_close * scale),
        }
        for i, r in enumerate(w_tail.itertuples(index=False))
    ]

    anchor_close = float(payload["anchor_close"])
    h1, h5, h21 = payload["horizons"]["1"], payload["horizons"]["5"], payload["horizons"]["21"]
    # Daily panel focuses strictly on 1d–1w (5 trading days); weekly panel owns the 1m (21d) horizon
    daily_fan = [
        {"offset": 0, "q10": anchor_close, "q50": anchor_close, "q90": anchor_close},
        {"offset": 1, "q10": h1["q10_price"], "q50": h1["q50_price"], "q90": h1["q90_price"]},
        {"offset": 5, "q10": h5["q10_price"], "q50": h5["q50_price"], "q90": h5["q90_price"]},
    ]
    d_primary_path = list(h5["projected_path"]["primary"])
    d_alt_path = list(h5["projected_path"]["alternate"])

    def _horizon_tip(item: dict[str, Any], offset: float, short_label: str, *, include_targets: bool = False) -> dict[str, Any]:
        p_path = (item.get("projected_path") or {}).get("primary") or []
        a_path = (item.get("projected_path") or {}).get("alternate") or []
        return {
            "offset": offset,
            "short_label": short_label,
            "label": item.get("label", short_label),
            "date": item.get("target_date", ""),
            "q10": item.get("q10_price"),
            "q50": item.get("q50_price"),
            "q90": item.get("q90_price"),
            "path_low_q20": item.get("path_low_q20_price"),
            "p_up": item.get("p_up"),
            "p_down": item.get("p_down"),
            "action_zh": _selective_action_zh(
                item.get("selective_action"),
                meta_rank_tier=item.get("meta_rank_tier"),
                p_up=item.get("p_up"),
                item=item,
            ),
            "p_downside_breach": item.get("p_downside_breach"),
            "barrier_stop_price": item.get("barrier_stop_price"),
            "primary_end": p_path[-1].get("price") if (include_targets and p_path) else None,
            "alt_end": a_path[-1].get("price") if (include_targets and a_path) else None,
        }

    daily_horizons = [
        _horizon_tip(h1, 1.0, "1日", include_targets=False),
        _horizon_tip(h5, 5.0, "1周", include_targets=True),
    ]

    # Weekly canvas projects +1w (~5d) to +4.2w (~21d)
    weekly_fan = [
        {"offset": 0, "q10": anchor_close, "q50": anchor_close, "q90": anchor_close},
        {"offset": 1, "q10": h5["q10_price"], "q50": h5["q50_price"], "q90": h5["q90_price"]},
        {"offset": 4.2, "q10": h21["q10_price"], "q50": h21["q50_price"], "q90": h21["q90_price"]},
    ]
    # Weekly panel focuses on the 1-month target rays cleanly (without conflicting intermediate 1w spline kinks)
    w_primary_raw = h21["projected_path"]["primary"]
    w_alt_raw = h21["projected_path"]["alternate"]
    w_primary_path = (
        [
            {"offset": w_primary_raw[0]["offset"] / 5.0, "date": w_primary_raw[0]["date"], "price": w_primary_raw[0]["price"]},
            {"offset": w_primary_raw[-1]["offset"] / 5.0, "date": w_primary_raw[-1]["date"], "price": w_primary_raw[-1]["price"]},
        ]
        if len(w_primary_raw) >= 2
        else []
    )
    w_alt_path = (
        [
            {"offset": w_alt_raw[0]["offset"] / 5.0, "date": w_alt_raw[0]["date"], "price": w_alt_raw[0]["price"]},
            {"offset": w_alt_raw[-1]["offset"] / 5.0, "date": w_alt_raw[-1]["date"], "price": w_alt_raw[-1]["price"]},
        ]
        if len(w_alt_raw) >= 2
        else []
    )
    weekly_horizons = [
        _horizon_tip(h5, 1.0, "1周", include_targets=False),
        _horizon_tip(h21, 4.2, "1月", include_targets=True),
    ]

    di_deg = payload["degrees"]["daily_intermediate"]
    wk_deg = payload["degrees"]["weekly_primary"]
    radar = payload["fifth_extension_radar"]

    daily_svg = _build_svg_panel(
        "daily-svg",
        f"短期日线（1 天～1 周）· 当前阶段：{di_deg['primary']['phase_zh']}",
        d_list,
        di_deg["primary"],
        di_deg.get("alternate"),
        daily_fan,
        d_primary_path,
        d_alt_path,
        future_count=8,
        log_scale=False,
        ext_radar=radar,
        forecast_horizons=daily_horizons,
        support_stop_price=h5.get("barrier_stop_price"),
        target_prefix="1周",
    )
    weekly_svg = _build_svg_panel(
        "weekly-svg",
        f"长期周线（未来 1 个月）· 当前阶段：{wk_deg['primary']['phase_zh']}",
        w_list,
        wk_deg["primary"],
        wk_deg.get("alternate"),
        weekly_fan,
        w_primary_path,
        w_alt_path,
        future_count=6,
        log_scale=True,
        ext_radar=None,
        forecast_horizons=weekly_horizons,
        support_stop_price=h21.get("barrier_stop_price"),
        target_prefix="1月",
    )

    playbooks = payload.get("strategy_playbooks") or {}
    checklist = payload.get("turning_point_checklist") or []
    bt_sum = payload.get("backtest_summary")
    bt_study_id = str(bt_sum.get("study_id") or "") if isinstance(bt_sum, dict) else ""
    if not bt_study_id and payload.get("backtest_report_path"):
        from pathlib import Path as _Path

        bt_study_id = _Path(str(payload["backtest_report_path"])).parent.name

    def _plain_direction_word(item: dict[str, Any]) -> tuple[str, str]:
        p_up = float(item.get("p_up") if item.get("p_up") is not None else 0.5)
        edge = abs(p_up - 0.5)
        if edge < 0.03:
            return "震荡中性", "neutral"
        if p_up > 0.5:
            return ("明确看涨" if edge >= 0.08 else ("偏看涨" if edge >= 0.05 else "轻度偏涨")), "bull"
        return ("明确看跌" if edge >= 0.08 else ("偏看跌" if edge >= 0.05 else "轻度偏跌")), "bear"

    def _concise_phase(raw_phase: str) -> str:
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

    def _concise_divergence(item: dict[str, Any]) -> str | None:
        if not item.get("quant_wave_divergence"):
            return None
        qb = int(item.get("quant_bias") or 0)
        if qb > 0:
            return "量价模型偏多而原有波浪偏空，暂不追空，待站稳上方边界再顺势转多。"
        if qb < 0:
            return "量价模型偏空而原有波浪偏多，避免盲目追高，跌破下方边界再转防守。"
        return str(item.get("divergence_note") or "") or None

    def _compact_action_pair(pb: dict[str, Any], item: dict[str, Any], row: dict[str, Any]) -> tuple[str, str]:
        """Distill verbose playbook clauses into two crisp, non-repetitive plain-Chinese sentences."""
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

    def _kpi_card(
        title: str,
        role_hint: str,
        item: dict[str, Any],
        *,
        featured: bool = False,
        is_month: bool = False,
    ) -> str:
        dir_w, tone = _plain_direction_word(item)
        act_lbl, act_tone = _plain_action_badge(item, is_month=is_month)
        p_up = float(item.get("p_up") if item.get("p_up") is not None else 0.5)
        p_dn = float(item.get("p_down") if item.get("p_down") is not None else (1.0 - p_up))
        up_pct = max(0.0, min(100.0, p_up * 100.0))
        dn_pct = max(0.0, min(100.0, p_dn * 100.0))

        breach_p = item.get("p_downside_breach")
        stop_p = item.get("barrier_stop_price")
        risk_lbl, risk_tone = _breach_level_zh(breach_p, item)
        bv = item.get("barrier_verified")
        bt_d = item.get("backtest") if isinstance(item.get("backtest"), dict) else None
        ho_prec = bt_d.get("holdout_barrier_precision") if bt_d else None
        cal_prec = item.get("barrier_cal_precision")
        prec_val: float | None = None
        for cand in (ho_prec, cal_prec):
            if cand is not None and not isinstance(cand, bool) and math.isfinite(float(cand)):
                prec_val = float(cand)
                break
        if bv is False:
            bv_note = " · 近期区分度偏弱"
        elif bv is None:
            bv_note = " · 未启用回测核验"
        elif prec_val is not None:
            bv_note = f" · 历史报警命中 {prec_val:.0%}"
        else:
            bv_note = ""
        rail_lbl = "支撑轨" if item.get("barrier_target_mode") == "support_breach" else "破位轨"
        stop_sub = (
            f"{rail_lbl} {stop_p:,.0f}{bv_note}"
            if (stop_p is not None and math.isfinite(stop_p))
            else (bv_note.lstrip(" ·") or "暂无参考轨")
        )
        breach_val = f"{_fmt_pct(breach_p)} · {risk_lbl}" if (breach_p is not None and math.isfinite(breach_p)) else "—"

        plow_raw = item.get("path_low_q20_price")
        if plow_raw is not None and not isinstance(plow_raw, bool) and math.isfinite(float(plow_raw)):
            range_sub = f"中轴 {item['q50_price']:,.0f} ｜ 盘中防插针 {float(plow_raw):,.0f}"
        else:
            range_sub = f"区间中轴 {item['q50_price']:,.0f}"

        inv_val = item.get("invalidation_raw_price")
        far_inv = (
            inv_val is not None
            and math.isfinite(inv_val)
            and anchor_close > 0.0
            and abs(float(inv_val) - anchor_close) / anchor_close > 0.08
        )
        inv_tag = "远期大浪作废线（非短线止损）" if far_inv else "当前浪型作废边界"
        div_short = _concise_divergence(item)
        if div_short:
            note_html = f'<div class="div-callout"><span>⚡ 量价与数浪分歧：</span>{html.escape(div_short)}</div>'
        elif is_month:
            note_html = '<div class="role-callout">月度侧重把握大区间边界与破位风控，方向仅作大框架参考。</div>'
        elif featured:
            note_html = '<div class="role-callout">主力参考周期：方向与波段节奏结合，重点盯上下边界切换。</div>'
        else:
            note_html = '<div class="role-callout">短线择时周期：用于防隔夜急跌与微调入场节奏。</div>'

        feat_cls = " spotlight-card border-beam-card" if featured else " spotlight-card"
        feat_pill = '<span class="feat-tag">主力周期</span>' if featured else ""
        beam_dom = '<div class="border-beam" aria-hidden="true"></div>' if featured else ""

        return (
            f'<div class="bento-card{feat_cls}" data-horizon-card="{int(item["horizon"])}">'
            f'{beam_dom}'
            f'<div class="card-top">'
            f'<div><div class="card-kicker">{html.escape(title)} {feat_pill}</div>'
            f'<div class="card-date">{html.escape(role_hint)} · 截至 {html.escape(item["target_date"])}</div></div>'
            f'<span class="action-pill tone-pill-{act_tone}">{html.escape(act_lbl)}</span>'
            f'</div>'
            f'<div class="card-verdict tone-{tone}">{html.escape(dir_w)}</div>'
            f'<div class="prob-wrap">'
            f'<div class="prob-labels"><span class="tone-bull">看涨 {up_pct:.1f}%</span><span class="tone-bear">看跌 {dn_pct:.1f}%</span></div>'
            f'<div class="prob-bar"><div class="prob-up" style="width:{up_pct:.1f}%"></div><div class="prob-dn" style="width:{dn_pct:.1f}%"></div></div>'
            f'</div>'
            f'<div class="metric-grid">'
            f'<div class="metric-tile" title="仅针对截至日收盘价的常规波动上下沿；持有期间盘中最低点请参考盘中防插针下沿">'
            f'<div class="metric-label">到期收盘范围</div>'
            f'<div class="metric-val mono">{item["q10_price"]:,.0f} ～ {item["q90_price"]:,.0f}</div>'
            f'<div class="metric-sub">{html.escape(range_sub)}</div>'
            f'</div>'
            f'<div class="metric-tile">'
            f'<div class="metric-label">短期破位风险</div>'
            f'<div class="metric-val tone-{risk_tone}">{html.escape(breach_val)}</div>'
            f'<div class="metric-sub">{html.escape(stop_sub)}</div>'
            f'</div>'
            f'</div>'
            f'{note_html}'
            f'<div class="card-foot">'
            f'<span>波浪结构失效位 <b class="mono">{_fmt_price(inv_val)}</b></span>'
            f'<span class="foot-hint">{html.escape(inv_tag)}</span>'
            f'</div>'
            f'</div>'
        )

    cards_html = "".join(
        [
            _kpi_card("未来 1 天", "短线择时防雷", h1),
            _kpi_card("未来 1 周", "核心方向参考", h5, featured=True),
            _kpi_card("未来 1 个月", "月度区间格局", h21, is_month=True),
        ]
    )

    radar_stage = int(radar.get("stage") or 0)
    radar_tone = "bear" if radar_stage >= 3 else ("warn" if radar_stage >= 1 else "bull")
    radar_short = "高危预警" if radar_stage >= 3 else ("留意过热" if radar_stage >= 1 else "正常")
    radar_banner = (
        f'<div class="alert-strip tone-strip-{radar_tone}">'
        f'<b>过热反转提示（{html.escape(radar_short)}）：</b>{html.escape(str(radar.get("stage_zh") or ""))}'
        f'</div>'
        if radar_stage >= 1
        else ""
    )

    chk_rows_html = ""
    for r in checklist:
        h_s = str(r["horizon"])
        pb = playbooks.get(h_s, {})
        it_row = payload["horizons"][h_s]
        phase_s = _concise_phase(pb.get("current_phase_short", ""))
        main_s, alt_s = _compact_action_pair(pb, it_row, r)
        div_short = _concise_divergence(it_row)
        div_tag_html = f'<div class="tbl-div">⚡ {html.escape(div_short)}</div>' if div_short else ""
        wave_win_note = r.get("wave_window_note")
        wave_hint_html = (
            f'<div class="wave-win-hint">波浪变盘窗：{html.escape(str(wave_win_note))}（仅观察节奏拐点）</div>'
            if wave_win_note
            else ""
        )
        chk_rows_html += (
            f"<tr>"
            f"<td class='mono time-col'><div>{html.escape(r['date'])}</div>"
            f"<div class='time-sub'>{html.escape(r['scope'])} · <span class='node-tag'>{html.escape(r['tag'])}</span></div>"
            f"{wave_hint_html}</td>"
            f"<td class='phase-col'>{html.escape(phase_s)}</td>"
            f"<td class='ok'>{html.escape(main_s)}{div_tag_html}</td>"
            f"<td class='sw'>{html.escape(alt_s)}</td>"
            f"</tr>"
        )

    checklist_block = (
        f'<section class="glass-panel">'
        f'<div class="sec-head"><div><h2>关键节点与应对方案</h2>'
        f'<p>到达到期结算日直接对照价位：符合主方案顺势持有；触及切换条件及时转向；介于两者之间耐心观望。</p></div></div>'
        f'<div class="tbl-wrap"><table class="chk-tbl"><thead><tr>'
        f'<th>到期结算日与周期</th><th>当前波段</th><th>顺势主方案</th><th>反向切换条件</th>'
        f'</tr></thead><tbody>{chk_rows_html}</tbody></table></div>'
        f'</section>'
        if chk_rows_html
        else ""
    )

    # Single-HTML live forward-ledger tracking pill & compact 3-card panel (V3-10)
    ledger_sum = payload.get("forward_ledger_summary")
    has_ledger = isinstance(ledger_sum, dict)
    ledger_origins_cnt = int(ledger_sum.get("total_origins") or 0) if has_ledger else 0
    ledger_matured_cnt = int(ledger_sum.get("total_matured_predictions") or 0) if has_ledger else 0
    ledger_pending_cnt = int(ledger_sum.get("total_pending_predictions") or 0) if has_ledger else 0
    ledger_pill_html = (
        f'<span class="shimmer-pill" data-role="ledger-pill">'
        f'<span class="dot-tone tone-bg-info"></span>'
        f'实盘账本：已封存 {ledger_origins_cnt} 期 · 到期 {ledger_matured_cnt} 笔'
        f'</span>'
        if has_ledger
        else ""
    )

    forward_ledger_block = ""
    if has_ledger:
        first_d = ledger_sum.get("first_origin_date")
        last_d = ledger_sum.get("last_origin_date")
        span_txt = (
            f"覆盖 {first_d}～{last_d} · 待结算 {ledger_pending_cnt} 笔"
            if (first_d and last_d)
            else f"已封存 {ledger_origins_cnt} 期 · 待结算 {ledger_pending_cnt} 笔"
        )
        by_h = ledger_sum.get("by_horizon") if isinstance(ledger_sum.get("by_horizon"), dict) else {}
        ledger_cards: list[str] = []
        for h_k, h_title in (("1", "未来 1 天"), ("5", "未来 1 周"), ("21", "未来 1 个月")):
            hs = by_h.get(h_k) if isinstance(by_h.get(h_k), dict) else {}
            m_n = int(hs.get("matured_n") or 0)
            p_n = int(hs.get("pending_n") or 0)
            if m_n == 0:
                body_html = (
                    f'<div class="ledger-pending">待到期结算 · 已封存 {p_n} 笔</div>'
                )
            else:
                acc_v = hs.get("accuracy")
                gain_v = hs.get("gain_vs_always_up")
                if acc_v is not None and not isinstance(acc_v, bool) and math.isfinite(float(acc_v)):
                    acc_s = _fmt_pct(float(acc_v))
                    if gain_v is not None and not isinstance(gain_v, bool) and math.isfinite(float(gain_v)):
                        acc_s += f"（较常涨 {float(gain_v):+.1%}）"
                else:
                    acc_s = "平盘未计"
                cov_s = _fmt_pct(hs.get("close_interval_coverage"))
                pl_cov = hs.get("path_low_coverage")
                pl_row = (
                    f'<div class="ledger-stat-row"><span>盘中未破防插针位</span><b class="mono">{_fmt_pct(float(pl_cov))}</b></div>'
                    if (pl_cov is not None and not isinstance(pl_cov, bool) and math.isfinite(float(pl_cov)))
                    else ""
                )
                b_fired = int(hs.get("barrier_alerts_fired") or 0)
                b_prec = hs.get("barrier_alert_precision")
                if b_fired > 0 and b_prec is not None and not isinstance(b_prec, bool) and math.isfinite(float(b_prec)):
                    bar_s = f"{_fmt_pct(float(b_prec))}（{b_fired} 次触发）"
                else:
                    bar_s = "0 次触发"
                body_html = (
                    f'<div class="ledger-matured-sub">已到期 {m_n} 笔（待结算 {p_n} 笔）</div>'
                    f'<div class="ledger-stats">'
                    f'<div class="ledger-stat-row"><span>方向胜率</span><b class="mono">{html.escape(acc_s)}</b></div>'
                    f'<div class="ledger-stat-row"><span>收盘落入范围</span><b class="mono">{html.escape(cov_s)}</b></div>'
                    f'{pl_row}'
                    f'<div class="ledger-stat-row"><span>破位警报命中</span><b class="mono">{html.escape(bar_s)}</b></div>'
                    f'</div>'
                )
            ledger_cards.append(
                f'<div class="ledger-card" data-ledger-horizon="{h_k}">'
                f'<div class="ledger-card-head">{html.escape(h_title)}</div>'
                f'{body_html}'
                f'</div>'
            )
        forward_ledger_block = (
            f'<section class="glass-panel" data-role="forward-ledger-panel" aria-label="实盘前向跟踪账本">'
            f'<div class="sec-head"><div><h2>实盘前向跟踪账本</h2>'
            f'<p>永久哈希链封存首次预判，收盘数据成熟后自动核对胜率与区间覆盖 · {html.escape(span_txt)}</p></div></div>'
            f'<div class="ledger-grid">{"".join(ledger_cards)}</div>'
            f'</section>'
        )

    upstream_lag_banner = (
        f'<div class="alert-strip" data-role="upstream-lag-warning"><b>行情结算延迟提示：</b>{html.escape(str(payload["upstream_lag_warning"]))}</div>'
        if payload.get("upstream_lag_warning")
        else ""
    )
    calendar_fallback_banner = (
        f'<div class="alert-strip" data-role="calendar-fallback-warning"><b>交易日历提示：</b>{html.escape(str(payload["calendar_fallback_warning"]))}</div>'
        if payload.get("calendar_fallback_warning")
        else ""
    )

    # Structured machine-readable DOM audit trail & collapsed drawer at footer (zero visual noise, 100% lossless!)
    def _attr_num(val: Any) -> str:
        if val is None:
            return ""
        try:
            f = float(val)
            return f"{f:.6f}" if math.isfinite(f) else ""
        except (TypeError, ValueError):
            return ""

    horizon_audit_articles: list[str] = []
    audit_table_rows: list[str] = []
    for h_s in ("1", "5", "21"):
        it = payload["horizons"][h_s]
        bt = it.get("backtest") or {}
        ho_summary = (bt_sum.get("horizons", {}).get(h_s, {}).get("holdout", {}).get(it["model_arm"], {})) if isinstance(bt_sum, dict) else {}
        ho_bar = ho_summary.get("downside_barrier") or {}
        deg_pri = payload["degrees"].get(it["anchor_degree"], {}).get("primary", {})
        analogs = it.get("historical_analogs") or {}
        horizon_audit_articles.append(
            f'<article data-role="horizon-record" '
            f'data-horizon="{html.escape(h_s)}" '
            f'data-target-date="{html.escape(str(it.get("target_date") or ""))}" '
            f'data-model-arm="{html.escape(str(it.get("model_arm") or ""))}" '
            f'data-signal="{html.escape(str(it.get("signal_zh") or ""))}" '
            f'data-action="{html.escape(str(it.get("selective_action") or ""))}" '
            f'data-rank-tier="{html.escape(str(it.get("meta_rank_tier") or ""))}" '
            f'data-p-up="{_attr_num(it.get("p_up"))}" '
            f'data-p-down="{_attr_num(it.get("p_down"))}" '
            f'data-q10="{_attr_num(it.get("q10_price"))}" '
            f'data-q50="{_attr_num(it.get("q50_price"))}" '
            f'data-q90="{_attr_num(it.get("q90_price"))}" '
            f'data-path-low-q20="{_attr_num(it.get("path_low_q20_price"))}" '
            f'data-breach-prob="{_attr_num(it.get("p_downside_breach"))}" '
            f'data-stop-price="{_attr_num(it.get("barrier_stop_price"))}" '
            f'data-barrier-mode="{html.escape(str(it.get("barrier_target_mode") or ""))}" '
            f'data-barrier-verified="{html.escape(str(it.get("barrier_verified")))}" '
            f'data-barrier-elevated-threshold="{_attr_num(it.get("barrier_elevated_threshold"))}" '
            f'data-barrier-cal-precision="{_attr_num(it.get("barrier_cal_precision"))}" '
            f'data-dev-qualified="{html.escape(str(it.get("dev_qualified")))}" '
            f'data-direction-median-conflict="{html.escape(str(bool(it.get("direction_median_conflict", False))))}" '
            f'data-invalidation-price="{_attr_num(it.get("invalidation_raw_price"))}" '
            f'data-wave-phase="{html.escape(str(deg_pri.get("phase") or ""))}" '
            f'data-wave-dir="{html.escape(str(deg_pri.get("direction") or ""))}" '
            f'data-holdout-accuracy="{_attr_num(bt.get("holdout_accuracy"))}" '
            f'data-holdout-brier="{_attr_num(bt.get("holdout_brier"))}" '
            f'data-holdout-coverage="{_attr_num(bt.get("holdout_interval_coverage_80"))}" '
            f'data-barrier-auc="{_attr_num(ho_bar.get("roc_auc"))}">'
            f'</article>'
        )
        b_auc_txt = f"{float(ho_bar['roc_auc']):.3f}" if ho_bar.get("roc_auc") is not None else "—"
        audit_table_rows.append(
            f"<tr>"
            f"<td class='mono'>{h_s}d ({html.escape(str(it.get('target_date') or ''))})</td>"
            f"<td class='mono'>{html.escape(str(it.get('model_arm') or ''))}</td>"
            f"<td class='mono'>{_fmt_pct(it.get('p_up'))} / {_fmt_pct(it.get('p_down'))}</td>"
            f"<td class='mono'>{_fmt_price(it.get('q10_price'))} / {_fmt_price(it.get('q50_price'))} / {_fmt_price(it.get('q90_price'))}</td>"
            f"<td class='mono'>{_fmt_pct(it.get('p_downside_breach'))} @ {_fmt_price(it.get('barrier_stop_price'))}</td>"
            f"<td class='mono'>{_fmt_pct(bt.get('holdout_accuracy'))} · Cov {_fmt_pct(bt.get('holdout_interval_coverage_80'))} · B-AUC {b_auc_txt}</td>"
            f"<td class='mono'>n={analogs.get('n_days', 0)} ({analogs.get('distinct_episodes', 0)}段)</td>"
            f"</tr>"
        )

    # Lossless JSON audit snapshot embedded inside DOM (escaped cleanly against </script>)
    audit_payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")

    sync_note = (payload.get("sync_info") or {}).get("status_note_zh")
    sync_status_badge = (
        f'<span class="shimmer-pill" title="{html.escape(sync_note)}"><span class="pulse-dot tone-bg-bull"></span>前置同步已完成</span>'
        if sync_note
        else '<span class="shimmer-pill"><span class="pulse-dot tone-bg-info"></span>本地最新快照</span>'
    )
    contract_txt = str(payload.get("contract") or "NQ1!")
    eff = html.escape(payload["effective_date"])
    close_txt = html.escape(_fmt_price(anchor_close))

    audit_footer_html = (
        f'<details class="audit-drawer" data-role="audit-drawer">'
        f'<summary>回溯留痕与量化审计记录（默认收起 · 供程序按 <code>data-role="audit-trail"</code> 提取复盘）</summary>'
        f'<section id="audit-trail" class="audit-body" '
        f'data-role="audit-trail" '
        f'data-schema="violet-nas-audit-v1" '
        f'data-forecast-id="{html.escape(str(payload.get("id") or ""))}" '
        f'data-effective-date="{eff}" '
        f'data-created-at="{html.escape(str(payload.get("created_at") or ""))}" '
        f'data-contract="{html.escape(contract_txt)}" '
        f'data-anchor-close="{_attr_num(anchor_close)}" '
        f'data-code-sha256="{html.escape(str(payload.get("wave_code_sha256") or ""))}" '
        f'data-market-sha256="{html.escape(str(payload.get("market_sha256") or ""))}" '
        f'data-context-fingerprint="{html.escape(str(payload.get("context_fingerprint") or ""))}" '
        f'data-context-mode="{html.escape(str(payload.get("context_mode") or ""))}" '
        f'data-backtest-study-id="{html.escape(bt_study_id)}" '
        f'data-ledger-origins="{html.escape(str(ledger_origins_cnt) if has_ledger else "")}" '
        f'data-ledger-matured="{html.escape(str(ledger_matured_cnt) if has_ledger else "")}">'
        f'<div class="audit-meta-grid">'
        f'<div><span>Forecast ID</span><b class="mono">{html.escape(str(payload.get("id") or ""))}</b></div>'
        f'<div><span>合约 / 时点</span><b class="mono">{html.escape(contract_txt)} · {eff}</b></div>'
        f'<div><span>回测研究 ID</span><b class="mono">{html.escape(bt_study_id or "skipped")}</b></div>'
        f'<div><span>代码指纹</span><b class="mono">{html.escape(str(payload.get("wave_code_sha256") or "")[:16])}</b></div>'
        f'<div><span>行情指纹</span><b class="mono">{html.escape(str(payload.get("market_sha256") or "override")[:16])}</b></div>'
        f'<div><span>上下文指纹</span><b class="mono">{html.escape(str(payload.get("context_fingerprint") or ""))}</b></div>'
        f'</div>'
        + (f'<div class="audit-note"><b>前置数据同步：</b>{html.escape(sync_note)}</div>' if sync_note else "")
        + (f'<div class="audit-note"><b>成交量说明：</b>{html.escape(str(payload["volume_warning"]))}</div>' if payload.get("volume_warning") else "")
        + f'<div class="audit-note"><b>过热雷达明细：</b>{html.escape(str(radar.get("stage_zh") or ""))} ｜ {html.escape(str(radar.get("volume_status_zh") or ""))}</div>'
        + f'<div class="tbl-wrap"><table class="audit-tbl"><thead><tr>'
        f'<th>周期</th><th>模型</th><th>涨/跌概率</th><th>q10 / q50 / q90</th><th>破位风险@支撑轨</th><th>近2年闭卷验证</th><th>历史相似段</th>'
        f'</tr></thead><tbody>{"".join(audit_table_rows)}</tbody></table></div>'
        f'<div hidden aria-hidden="true" data-role="horizon-records">{"".join(horizon_audit_articles)}</div>'
        f'<script type="application/json" id="forecast-audit-json" data-role="audit-json">{audit_payload_json}</script>'
        f'</section>'
        f'</details>'
    )

    meta_json = json.dumps(
        {
            "daily": d_list,
            "weekly": w_list,
            "forecast": {
                "daily-svg": daily_horizons,
                "weekly-svg": weekly_horizons,
            },
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>纳指 100（NQ1!）行情预判 — {eff}</title>
<style>
  :root {{
    --bg: #030712;
    --surface: rgba(10, 17, 32, 0.78);
    --surface-solid: #0a1120;
    --border: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(56, 189, 248, 0.34);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --dim: #64748b;
    --bull: #34d399;
    --bear: #fb7185;
    --warn: #fbbf24;
    --info: #38bdf8;
    --accent: #22d3ee;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    min-height: 100%;
    background-color: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  /* Inspira UI Ambient Dot Background + Aurora Radial Glow */
  body::before {{
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
      radial-gradient(ellipse 75% 42% at 50% -8%, rgba(56, 189, 248, 0.16), transparent 68%),
      radial-gradient(ellipse 45% 32% at 86% 6%, rgba(99, 102, 241, 0.13), transparent 70%),
      radial-gradient(rgba(148, 163, 184, 0.12) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 24px 24px;
  }}
  .wrap {{
    position: relative;
    z-index: 1;
    max-width: 1200px;
    margin: 0 auto;
    padding: 24px 20px 36px;
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }}
  /* Inspira BlurReveal entrance */
  @keyframes blurReveal {{
    from {{ opacity: 0; transform: translateY(6px); filter: blur(4px); }}
    to {{ opacity: 1; transform: translateY(0); filter: blur(0); }}
  }}
  @keyframes borderBeamSpin {{
    from {{ transform: translate(-50%, -50%) rotate(0deg); }}
    to {{ transform: translate(-50%, -50%) rotate(360deg); }}
  }}
  @keyframes shimmerSweep {{
    0% {{ background-position: -180% 0; }}
    100% {{ background-position: 180% 0; }}
  }}
  @keyframes pulseRing {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.45); }}
    50% {{ box-shadow: 0 0 0 5px rgba(52, 211, 153, 0); }}
  }}
  .hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px 16px;
    margin-bottom: 16px;
  }}
  .hdr-title {{
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .hdr h1 {{
    margin: 0;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.015em;
    background: linear-gradient(120deg, #f8fafc 15%, #bae6fd 70%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .hdr-sub {{
    font-size: 13px;
    color: var(--muted);
  }}
  .hdr-pills {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  /* Inspira Shimmer Pill */
  .shimmer-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.20);
    background: linear-gradient(110deg, rgba(15, 23, 42, 0.88) 40%, rgba(56, 189, 248, 0.16) 50%, rgba(15, 23, 42, 0.88) 60%);
    background-size: 220% 100%;
    animation: shimmerSweep 6s linear infinite;
    backdrop-filter: blur(10px);
  }}
  .pulse-dot {{
    width: 7px;
    height: 7px;
    border-radius: 999px;
    display: inline-block;
    animation: pulseRing 2.6s ease-in-out infinite;
  }}
  .dot-tone {{ width: 8px; height: 8px; border-radius: 999px; display: inline-block; flex: none; }}
  .tone-bull {{ color: var(--bull); }}
  .tone-bear {{ color: var(--bear); }}
  .tone-warn {{ color: var(--warn); }}
  .tone-neutral {{ color: #cbd5e1; }}
  .tone-bg-bull {{ background: var(--bull); }}
  .tone-bg-bear {{ background: var(--bear); }}
  .tone-bg-warn {{ background: var(--warn); }}
  .tone-bg-info {{ background: var(--info); }}
  .tone-bg-neutral {{ background: #94a3b8; }}
  .tone-pill-bull {{ color: #a7f3d0; background: rgba(16, 185, 129, 0.14); border-color: rgba(52, 211, 153, 0.35); }}
  .tone-pill-bear {{ color: #fecdd3; background: rgba(244, 63, 94, 0.14); border-color: rgba(251, 113, 133, 0.35); }}
  .tone-pill-warn {{ color: #fde68a; background: rgba(245, 158, 11, 0.14); border-color: rgba(251, 191, 36, 0.35); }}
  .tone-pill-neutral {{ color: #cbd5e1; background: rgba(148, 163, 184, 0.12); border-color: rgba(148, 163, 184, 0.28); }}
  .alert-strip {{
    border-radius: 12px;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 13px;
    line-height: 1.5;
    border: 1px solid rgba(251, 191, 36, 0.32);
    background: rgba(245, 158, 11, 0.10);
    color: #fde68a;
  }}
  .tone-strip-bear {{
    border-color: rgba(251, 113, 133, 0.42);
    background: rgba(244, 63, 94, 0.12);
    color: #fecdd3;
  }}
  /* Inspira Bento Grid + CardSpotlight */
  .bento-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
  }}
  .bento-card {{
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 16px 17px 14px;
    backdrop-filter: blur(14px);
    display: flex;
    flex-direction: column;
    gap: 11px;
    transition: border-color 0.25s ease, transform 0.25s ease;
  }}
  .bento-card:hover {{
    border-color: rgba(56, 189, 248, 0.36);
    transform: translateY(-1px);
  }}
  .spotlight-card::after {{
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: inherit;
    opacity: 0;
    transition: opacity 0.28s ease;
    background: radial-gradient(320px circle at var(--mx, 50%) var(--my, 50%), rgba(56, 189, 248, 0.13), transparent 62%);
  }}
  .spotlight-card:hover::after {{ opacity: 1; }}
  .border-beam-card {{
    border-color: rgba(56, 189, 248, 0.30);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.08), 0 12px 32px -16px rgba(14, 165, 233, 0.35);
  }}
  .border-beam {{
    position: absolute;
    inset: 0 0 auto 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #38bdf8, #818cf8, transparent);
    background-size: 200% 100%;
    animation: shimmerSweep 4.2s linear infinite;
  }}
  .card-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
  }}
  .card-kicker {{
    font-size: 14px;
    font-weight: 700;
    color: #f8fafc;
    display: flex;
    align-items: center;
    gap: 7px;
  }}
  .feat-tag {{
    font-size: 10.5px;
    font-weight: 600;
    padding: 1px 7px;
    border-radius: 999px;
    color: #bae6fd;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }}
  .card-date {{
    font-size: 11.5px;
    color: var(--dim);
    margin-top: 2px;
  }}
  .action-pill {{
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid transparent;
    white-space: nowrap;
  }}
  .card-verdict {{
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
  }}
  .prob-wrap {{
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .prob-labels {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }}
  .prob-bar {{
    display: flex;
    height: 6px;
    border-radius: 999px;
    overflow: hidden;
    background: rgba(30, 41, 59, 0.9);
    gap: 2px;
  }}
  .prob-up {{
    background: linear-gradient(90deg, #10b981, #34d399);
    border-radius: 999px 0 0 999px;
  }}
  .prob-dn {{
    background: linear-gradient(90deg, #f43f5e, #fb7185);
    border-radius: 0 999px 999px 0;
  }}
  .metric-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .metric-tile {{
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.10);
    border-radius: 10px;
    padding: 9px 10px;
  }}
  .metric-label {{
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .metric-val {{
    font-size: 13.5px;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.25;
  }}
  .metric-sub {{
    font-size: 11px;
    color: var(--dim);
    margin-top: 3px;
    line-height: 1.35;
  }}
  .div-callout {{
    font-size: 11.5px;
    line-height: 1.45;
    color: #fde68a;
    background: rgba(245, 158, 11, 0.09);
    border: 1px solid rgba(251, 191, 36, 0.25);
    border-radius: 9px;
    padding: 7px 10px;
  }}
  .div-callout span {{ font-weight: 600; }}
  .role-callout {{
    font-size: 11.5px;
    line-height: 1.45;
    color: var(--muted);
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.10);
    border-radius: 9px;
    padding: 7px 10px;
  }}
  .card-foot {{
    margin-top: auto;
    padding-top: 9px;
    border-top: 1px solid rgba(148, 163, 184, 0.10);
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 4px 8px;
    font-size: 11.5px;
    color: var(--muted);
  }}
  .card-foot b {{ color: #e2e8f0; }}
  .foot-hint {{ font-size: 11px; color: var(--dim); }}
  /* Glass Panels for Table & Charts */
  .glass-panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 16px;
    backdrop-filter: blur(14px);
  }}
  .sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .sec-head h2 {{
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    color: #f8fafc;
  }}
  .sec-head p {{
    margin: 3px 0 0;
    font-size: 12px;
    color: var(--muted);
  }}
  .tbl-wrap {{ overflow-x: auto; }}
  .chk-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    line-height: 1.55;
  }}
  .chk-tbl th {{
    text-align: left;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 7px 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    white-space: nowrap;
  }}
  .chk-tbl td {{
    padding: 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    vertical-align: top;
  }}
  .chk-tbl tr:last-child td {{ border-bottom: none; }}
  .time-col {{ white-space: nowrap; color: #fde047; font-weight: 600; }}
  .time-sub {{ font-family: inherit; font-weight: 400; font-size: 11.5px; color: var(--muted); margin-top: 3px; }}
  .wave-win-hint {{
    font-family: inherit;
    font-weight: 400;
    font-size: 11px;
    color: var(--dim);
    margin-top: 4px;
    white-space: normal;
  }}
  .node-tag {{
    display: inline-block;
    padding: 0 6px;
    border-radius: 4px;
    font-size: 10.5px;
    background: rgba(250, 204, 21, 0.12);
    border: 1px solid rgba(250, 204, 21, 0.28);
    color: #fde68a;
  }}
  .phase-col {{ color: #cbd5e1; white-space: nowrap; }}
  .chk-tbl .ok {{ color: #a7f3d0; }}
  .chk-tbl .sw {{ color: #fed7aa; }}
  .tbl-div {{
    margin-top: 5px;
    font-size: 11.5px;
    color: #fde68a;
  }}
  /* Inspira Segmented Chart Tabs */
  .tabs {{
    display: inline-flex;
    padding: 3px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.14);
    gap: 3px;
  }}
  .tab-btn {{
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.2s ease;
  }}
  .tab-btn:hover {{ color: #f8fafc; }}
  .tab-btn.active {{
    color: #f8fafc;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.24), rgba(99, 102, 241, 0.24));
    box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.35);
  }}
  .legend-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 12px;
    padding: 8px 12px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.09);
  }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .chart-stack {{ display: flex; flex-direction: column; gap: 14px; }}
  .panel {{ position: relative; }}
  .panel.is-hidden {{ display: none; }}
  /* Forward-Ledger Compact 3-Card Grid */
  .ledger-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
  }}
  .ledger-card {{
    background: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .ledger-card-head {{
    font-size: 13px;
    font-weight: 700;
    color: #f8fafc;
  }}
  .ledger-pending {{
    font-size: 12px;
    color: var(--dim);
    padding: 6px 0 2px;
  }}
  .ledger-matured-sub {{
    font-size: 11.5px;
    color: var(--muted);
  }}
  .ledger-stats {{
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .ledger-stat-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    font-size: 12px;
    color: var(--muted);
  }}
  .ledger-stat-row b {{
    color: #e2e8f0;
    font-weight: 600;
  }}
  /* Quiet Footer Audit Drawer */
  .audit-drawer {{
    margin-top: 18px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.10);
    background: rgba(10, 17, 32, 0.45);
    color: var(--dim);
    font-size: 12px;
  }}
  .audit-drawer > summary {{
    cursor: pointer;
    padding: 10px 14px;
    list-style: none;
    user-select: none;
    display: flex;
    align-items: center;
    gap: 8px;
    color: var(--dim);
    transition: color 0.2s ease;
  }}
  .audit-drawer > summary::-webkit-details-marker {{ display: none; }}
  .audit-drawer > summary::before {{ content: "▸"; font-size: 11px; transition: transform 0.2s ease; }}
  .audit-drawer[open] > summary::before {{ transform: rotate(90deg); }}
  .audit-drawer > summary:hover {{ color: var(--muted); }}
  .audit-drawer code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #7dd3fc;
    background: rgba(56, 189, 248, 0.08);
    padding: 1px 5px;
    border-radius: 4px;
  }}
  .audit-body {{
    padding: 0 14px 14px;
    border-top: 1px solid rgba(148, 163, 184, 0.08);
    color: var(--muted);
  }}
  .audit-meta-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 8px;
    padding: 10px 0;
  }}
  .audit-meta-grid div {{
    background: rgba(15, 23, 42, 0.55);
    border-radius: 8px;
    padding: 7px 10px;
    border: 1px solid rgba(148, 163, 184, 0.08);
  }}
  .audit-meta-grid span {{
    display: block;
    font-size: 10.5px;
    color: var(--dim);
    margin-bottom: 2px;
  }}
  .audit-meta-grid b {{ font-size: 11.5px; color: #cbd5e1; }}
  .audit-note {{
    font-size: 11.5px;
    line-height: 1.5;
    padding: 4px 0;
    color: var(--muted);
  }}
  .audit-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
    margin-top: 8px;
  }}
  .audit-tbl th, .audit-tbl td {{
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    white-space: nowrap;
  }}
  .audit-tbl th {{ color: var(--dim); font-weight: 600; }}
  .audit-tbl td {{ color: #cbd5e1; }}
  #tooltip {{
    position: fixed;
    pointer-events: none;
    background: rgba(7, 13, 26, 0.96);
    border: 1px solid rgba(56, 189, 248, 0.30);
    box-shadow: 0 14px 36px -12px rgba(0, 0, 0, 0.75);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 12px;
    line-height: 1.55;
    color: #f1f5f9;
    display: none;
    z-index: 99;
    max-width: 300px;
    backdrop-filter: blur(12px);
  }}
  @media (max-width: 920px) {{
    .bento-grid {{ grid-template-columns: 1fr; }}
    .ledger-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hdr">
    <div class="hdr-title">
      <h1>纳指 100 期货（NQ1!）行情预判</h1>
      <span class="hdr-sub mono">{eff} 收盘 {close_txt} · {html.escape(contract_txt)}</span>
    </div>
    <div class="hdr-pills">
      {sync_status_badge}
      <span class="shimmer-pill"><span class="dot-tone tone-bg-{radar_tone}"></span>过热反转：{html.escape(radar_short)}</span>
      {ledger_pill_html}
    </div>
  </header>

  {radar_banner}
  {upstream_lag_banner}
  {calendar_fallback_banner}
  {(f'<div class="alert-strip"><b>离线降级模式：</b>{html.escape(payload["context_warning"])}</div>' if payload.get("context_warning") else "")}

  <section class="bento-grid" aria-label="多周期预判卡片">{cards_html}</section>

  {checklist_block}

  <section class="glass-panel" aria-label="波浪与通道交互图">
    <div class="sec-head">
      <div>
        <h2>走势结构与目标路径图</h2>
        <p>悬停历史 K 线查看当日价格；悬停右侧预测区查看各周期到期收盘范围与防守参考位。</p>
      </div>
      <div class="tabs" role="tablist" aria-label="图表视图切换">
        <button class="tab-btn active" type="button" data-tab="all">全部展开</button>
        <button class="tab-btn" type="button" data-tab="daily">仅看日线</button>
        <button class="tab-btn" type="button" data-tab="weekly">仅看周线</button>
      </div>
    </div>
    <div class="legend-bar">
      <span><i class="dot" style="background:#facc15"></i>波浪结构（0→5）</span>
      <span><i class="dot" style="background:#38bdf8"></i>平行通道（锚点蓝圈）</span>
      <span><i class="dot" style="background:#22d3ee"></i>到期收盘范围与中轴</span>
      <span><i class="dot" style="background:#fb923c"></i>青/橙线：波浪情景示意线（非逐日预测）</span>
      <span><i class="dot" style="background:#f59e0b"></i>短期支撑防守轨</span>
      <span><i class="dot" style="background:#94a3b8"></i>波浪结构失效位</span>
      <span><i class="dot" style="background:#fbbf24"></i>关键时间窗口</span>
    </div>
    <div class="chart-stack">
      <div class="panel" data-panel="daily">{daily_svg}</div>
      <div class="panel" data-panel="weekly">{weekly_svg}</div>
    </div>
  </section>

  {forward_ledger_block}

  {audit_footer_html}
</div>
<div id="tooltip"></div>
<script>
(function() {{
  const DATA = {meta_json};
  const tip = document.getElementById('tooltip');

  // Inspira CardSpotlight cursor-tracking glow
  document.querySelectorAll('.spotlight-card').forEach(function(card) {{
    card.addEventListener('mousemove', function(e) {{
      const r = card.getBoundingClientRect();
      card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
      card.style.setProperty('--my', (e.clientY - r.top) + 'px');
    }});
  }});

  // Inspira Segmented Tabs for chart panels
  document.querySelectorAll('.tab-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      const mode = btn.getAttribute('data-tab');
      document.querySelectorAll('.tab-btn').forEach(function(b) {{ b.classList.toggle('active', b === btn); }});
      document.querySelectorAll('.panel[data-panel]').forEach(function(p) {{
        const k = p.getAttribute('data-panel');
        p.classList.toggle('is-hidden', mode !== 'all' && k !== mode);
      }});
    }});
  }});

  function fmtP(v) {{
    return (v !== null && v !== undefined && isFinite(v)) ? Number(v).toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) : '—';
  }}
  function fmtPct(v) {{
    return (v !== null && v !== undefined && isFinite(v)) ? (Number(v) * 100).toFixed(1) + '%' : '—';
  }}
  function placeTip(e, fallbackW, fallbackH) {{
    tip.style.display = 'block';
    const tw = tip.offsetWidth || fallbackW;
    const th = tip.offsetHeight || fallbackH;
    let lx = e.clientX + 14;
    if (lx + tw > window.innerWidth - 12) lx = Math.max(10, e.clientX - tw - 14);
    let ty = e.clientY - 20;
    if (ty + th > window.innerHeight - 10) ty = Math.max(10, window.innerHeight - th - 10);
    tip.style.left = lx + 'px';
    tip.style.top = Math.max(10, ty) + 'px';
  }}
  function bind(svgId, series, futureCount) {{
    const svg = document.getElementById(svgId);
    const hit = document.getElementById(svgId + '-hit');
    const xh = document.getElementById(svgId + '-xhair');
    if (!svg || !hit || !series.length) return;
    const PL = 76, PR = 128, W = 1160, plotW = W - PL - PR;
    const totalX = Math.max(series.length + futureCount, 10);
    const fItems = (DATA.forecast && DATA.forecast[svgId]) ? DATA.forecast[svgId] : [];
    hit.addEventListener('mousemove', function(e) {{
      const rect = svg.getBoundingClientRect();
      const vx = ((e.clientX - rect.left) / rect.width) * W;
      const rawIdx = ((vx - PL) / plotW) * (totalX - 1);
      const idx = Math.round(rawIdx);
      if (idx >= 0 && idx < series.length) {{
        const b = series[idx];
        const xp = PL + (idx / Math.max(totalX - 1, 1)) * plotW;
        xh.setAttribute('x1', xp.toFixed(1));
        xh.setAttribute('x2', xp.toFixed(1));
        xh.setAttribute('visibility', 'visible');
        const dtHdr = (b.start_date && b.start_date !== b.date) ? (b.start_date + ' ～ ' + b.date) : b.date;
        tip.innerHTML = '<b>' + dtHdr + '</b><br>开: ' + fmtP(b.open) + ' · 高: ' + fmtP(b.high) +
          '<br>低: ' + fmtP(b.low) + ' · 收: ' + fmtP(b.close);
        placeTip(e, 240, 90);
      }} else if (rawIdx >= series.length - 0.5 && fItems.length) {{
        const relOff = rawIdx - (series.length - 1);
        let best = fItems[0], bestDist = Math.abs(relOff - fItems[0].offset);
        for (let k = 1; k < fItems.length; k++) {{
          const d = Math.abs(relOff - fItems[k].offset);
          if (d < bestDist) {{ best = fItems[k]; bestDist = d; }}
        }}
        const xp = PL + ((series.length - 1 + best.offset) / Math.max(totalX - 1, 1)) * plotW;
        xh.setAttribute('x1', xp.toFixed(1));
        xh.setAttribute('x2', xp.toFixed(1));
        xh.setAttribute('visibility', 'visible');
        let htmlTip = '<b>' + best.label + '（' + best.date + '）</b>' +
          '<br>方向倾向：涨 ' + fmtPct(best.p_up) + ' / 跌 ' + fmtPct(best.p_down) +
          '<br>到期收盘范围：' + fmtP(best.q10) + ' ～ ' + fmtP(best.q90) +
          '<br>区间中轴：' + fmtP(best.q50);
        if (best.path_low_q20 !== null && best.path_low_q20 !== undefined && isFinite(best.path_low_q20)) {{
          htmlTip += '<br>盘中防插针下沿：' + fmtP(best.path_low_q20);
        }}
        if (best.primary_end !== null && best.primary_end !== undefined) {{
          htmlTip += '<br>顺势主看：' + fmtP(best.primary_end) + ' ｜ 反向备选：' + fmtP(best.alt_end);
        }}
        if (best.p_downside_breach !== null && best.p_downside_breach !== undefined) {{
          htmlTip += '<br>短期破位风险：' + fmtPct(best.p_downside_breach) + '（支撑轨 ' + fmtP(best.barrier_stop_price) + '）';
        }}
        tip.innerHTML = htmlTip;
        placeTip(e, 295, 135);
      }} else {{
        xh.setAttribute('visibility', 'hidden');
        tip.style.display = 'none';
      }}
    }});
    hit.addEventListener('mouseleave', function() {{
      xh.setAttribute('visibility', 'hidden');
      tip.style.display = 'none';
    }});
  }}
  bind('daily-svg', DATA.daily, 8);
  bind('weekly-svg', DATA.weekly, 6);
}})();
</script>
</body>
</html>
"""
