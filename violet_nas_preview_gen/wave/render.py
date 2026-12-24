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
) -> str:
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
    lines += [
        "用法：到了变盘窗对照特征 — 符合就按剧本A；没达标立刻切剧本B；夹中间继续观望。",
        "",
    ]
    for row in checklist:
        h_str = str(row["horizon"])
        item = payload["horizons"][h_str]
        pb = playbooks.get(h_str, {})
        short_lbl = {"1": "未来1天", "5": "未来1周", "21": "未来1月"}[h_str]
        rng = f"{_fmt_price(item['q10_price'])}～{_fmt_price(item['q90_price'])}"
        act_zh = _selective_action_zh(
            item.get("selective_action"),
            meta_rank_tier=item.get("meta_rank_tier"),
            p_up=item.get("p_up"),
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
            f"【{short_lbl}｜变盘窗 {row['date']}（{row['tag']}）｜八成区间 {rng}】",
            f"  📌 {' ｜ '.join(adv_parts)}",
        ]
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

    lines += [
        f"简报：{payload.get('report_path', '')}",
        f"图表：{payload.get('chart_path', '')}",
    ]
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
    lines += [
        f"- **基准收盘**：`{close}` ｜ **防见顶陷阱雷达**：**{_radar_badge(radar['stage'])}**（{radar['stage_zh']}）",
        "- **判断铁律**：不赌单边预测。到了变盘时间——**符合正常特征 → 按剧本 A**；**没达标/破线 → 剧本 A 不成立，立刻切剧本 B**；**夹在中间两边都没碰 → 继续观望不动**。",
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
            "## 一、变盘时间验收表（到了那天直接对照切策略）",
            "",
            "| 周期 / 变盘时间窗 | 当前浪位与八成区间 | 今日出手建议与路径破位警报 | 符合这些特征 = 正常（按剧本 A） | 没达标 / 反着走 = 不成立（立刻切剧本 B） |",
            "|---|---|---|---|---|",
        ]
        for row in checklist:
            h_str = str(row["horizon"])
            item = payload["horizons"][h_str]
            pb = playbooks.get(h_str, {})
            lbl = {"1": "未来 1 天", "5": "未来 1 周", "21": "未来 1 个月"}[h_str]
            rng = f"{_fmt_price(item['q10_price'])}～{_fmt_price(item['q90_price'])}"
            act_zh = _selective_action_zh(
                item.get("selective_action"),
                meta_rank_tier=item.get("meta_rank_tier"),
                p_up=item.get("p_up"),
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
                f"| **{lbl}**<br>`{row['date']}`<br>（{row['tag']}） | "
                f"{pb.get('current_phase_short', '')}<br>区间：`{rng}` | "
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
            "| 周期 | 近2年全天猜对率 | 最有把握时猜对率（≥58%） | 八成区间真实兜住率 |",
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
    elems.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="10" fill="#0f172a"/>')
    elems.append(f'<text x="{PL}" y="27" fill="#e2e8f0" font-size="15" font-weight="600">{html.escape(title)}</text>')

    # Shaded forecast zone background
    split_x = x_of(n_hist - 1)
    elems.append(
        f'<rect x="{split_x:.1f}" y="{PT}" width="{W - PR - split_x:.1f}" height="{plot_h}" fill="#1e293b" opacity="0.55"/>'
    )
    elems.append(
        f'<line x1="{split_x:.1f}" y1="{PT}" x2="{split_x:.1f}" y2="{H - PB}" stroke="#475569" stroke-dasharray="4,4" stroke-width="1"/>'
    )
    elems.append(
        f'<text x="{split_x + 6:.1f}" y="{PT + 14}" fill="#94a3b8" font-size="10.5">未来预测区 →</text>'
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

    # Upcoming Fib / Lucas vertical time window markers (clamped safely inside plot; never collides with badges)
    last_win_x = -1e9
    win_row = 0
    for win in wave_primary.get("upcoming_time_windows", [])[:4]:
        bar_off = win["offset_bars"]
        if 1 <= bar_off <= future_count:
            xw = x_of(n_hist - 1 + bar_off)
            if xw - last_win_x < 56.0:
                win_row = (win_row + 1) % 3
            else:
                win_row = 0
            last_win_x = xw
            yw = PT + 34 + win_row * 14
            elems.append(
                f'<line x1="{xw:.1f}" y1="{PT}" x2="{xw:.1f}" y2="{H - PB}" stroke="#fbbf24" stroke-dasharray="2,3" stroke-width="1.1" opacity="0.75"/>'
            )
            w_lbl = win.get("plain_tag") or win["tag"]
            # Keep text inside [split_x + 24, W - PR - 4] so it never spills into right-margin badges
            if xw > W - PR - 30:
                tx_anchor = "end"
                tx_pos = min(xw - 3.0, W - PR - 4.0)
            elif xw < split_x + 26:
                tx_anchor = "start"
                tx_pos = max(xw + 3.0, split_x + 4.0)
            else:
                tx_anchor = "middle"
                tx_pos = xw
            elems.append(
                f'<text x="{tx_pos:.1f}" y="{yw}" fill="#fbbf24" font-size="10" text-anchor="{tx_anchor}">{html.escape(w_lbl)}</text>'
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
        # Mark genuine non-collinear intermediate inflection waypoints (e.g. Fib/Lucas turning windows)
        if len(p_coords) >= 3:
            x0, y0 = p_coords[0]
            xe, ye = p_coords[-1]
            dx_all = max(xe - x0, 1e-6)
            for xi, yi in p_coords[1:-1]:
                y_lin = y0 + ((xi - x0) / dx_all) * (ye - y0)
                if abs(yi - y_lin) >= 3.0:
                    elems.append(
                        f'<circle cx="{xi:.1f}" cy="{yi:.1f}" r="3.2" fill="#0f172a" stroke="#22d3ee" stroke-width="1.8"/>'
                    )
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
    # Prepare last 120 daily bars in rebased roll-free raw NQ1! coordinates (preserving exact bar_index)
    d_full = daily_bars.reset_index(drop=True)
    d_start_idx = max(0, len(d_full) - 120)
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
    w_start_idx = max(0, len(w_full) - 104)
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
            "p_up": item.get("p_up"),
            "p_down": item.get("p_down"),
            "action_zh": _selective_action_zh(
                item.get("selective_action"),
                meta_rank_tier=item.get("meta_rank_tier"),
                p_up=item.get("p_up"),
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
    w_primary_path = [
        {"offset": pt["offset"] / 5.0, "date": pt["date"], "price": pt["price"]}
        for pt in h21["projected_path"]["primary"]
    ]
    w_alt_path = [
        {"offset": pt["offset"] / 5.0, "date": pt["date"], "price": pt["price"]}
        for pt in h21["projected_path"]["alternate"]
    ]
    weekly_horizons = [
        _horizon_tip(h5, 1.0, "1周", include_targets=False),
        _horizon_tip(h21, 4.2, "1月", include_targets=True),
    ]

    di_deg = payload["degrees"]["daily_intermediate"]
    wk_deg = payload["degrees"]["weekly_primary"]
    radar = payload["fifth_extension_radar"]

    daily_svg = _build_svg_panel(
        "daily-svg",
        f"短期日线图（看未来 1 天到 1 周）— 现在处于：{di_deg['primary']['phase_zh']}",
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
        f"长期周线大趋势图（看未来 1 个月大方向）— 现在处于：{wk_deg['primary']['phase_zh']}",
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
        support_stop_price=None,
        target_prefix="1月",
    )

    def _kpi_card(title: str, item: dict[str, Any]) -> str:
        bt = item.get("backtest")
        ho_txt = f"近2年闭卷实测猜对率 {_fmt_pct(bt['holdout_accuracy'])}" if bt and bt.get("holdout_accuracy") is not None else "历史回测未启用"
        accent = "#22c55e" if (item["p_up"] or 0.5) >= 0.53 else ("#ef4444" if (item["p_up"] or 0.5) <= 0.47 else "#f59e0b")
        act_zh = _selective_action_zh(
            item.get("selective_action"),
            meta_rank_tier=item.get("meta_rank_tier"),
            p_up=item.get("p_up"),
        )
        conv_zh = _conviction_detail_zh(item)
        breach_p = item.get("p_downside_breach")
        stop_p = item.get("barrier_stop_price")
        div_note = item.get("divergence_note")
        extra_rows = f'<div class="card-row">今日出手建议：<b>{html.escape(act_zh)}</b></div>'
        if conv_zh:
            extra_rows += f'<div class="card-row">信号排位：<b>{html.escape(conv_zh)}</b></div>'
        if breach_p is not None and math.isfinite(breach_p):
            rail_lbl = "支撑轨" if item.get("barrier_target_mode") == "support_breach" else "轨"
            stop_txt = f"（{rail_lbl} {_fmt_price(stop_p)}）" if (stop_p is not None and math.isfinite(stop_p)) else ""
            bv = item.get("barrier_verified")
            weak_note = (
                "·近期区分度偏弱，仅供参考"
                if bv is False
                else ("·未启用回测核验" if bv is None else "")
            )
            extra_rows += f'<div class="card-row">路径破位警报率：<b>{_fmt_pct(breach_p)}</b>{html.escape(stop_txt + weak_note)}</div>'
        if div_note:
            extra_rows += (
                f'<div class="card-row" style="color:#fcd34d;margin-top:4px">'
                f'⚡ <b>量价与数浪分歧：</b>{html.escape(div_note)}</div>'
            )
        inv_val = item.get("invalidation_raw_price")
        far_inv = (
            inv_val is not None
            and math.isfinite(inv_val)
            and anchor_close > 0.0
            and abs(float(inv_val) - anchor_close) / anchor_close > 0.08
        )
        inv_hint = (
            ' <span style="color:#94a3b8;font-size:11px">（远期浪型起点，非短线止损）</span>'
            if far_inv
            else ' <span style="color:#94a3b8;font-size:11px">（浪型作废边界）</span>'
        )
        inv_col = "#cbd5e1" if far_inv else "#fb7185"
        return (
            f'<div class="card" style="border-top:3px solid {accent}">'
            f'<div class="card-title">{html.escape(title)} · 到 {html.escape(item["target_date"])}</div>'
            f'<div class="card-main" style="color:{accent}">{html.escape(item["signal_zh"])}</div>'
            f'<div class="card-row">涨 <b>{_fmt_pct(item["p_up"])}</b> / 跌 <b>{_fmt_pct(item["p_down"])}</b></div>'
            f'{extra_rows}'
            f'<div class="card-row">八成落在这个范围：<b>{_fmt_price(item["q10_price"])}</b> ～ <b>{_fmt_price(item["q90_price"])}</b></div>'
            f'<div class="card-row">波浪结构失效位：<b style="color:{inv_col}">{_fmt_price(inv_val)}</b>{inv_hint}</div>'
            f'<div class="card-sub">{html.escape(ho_txt)}</div>'
            f"</div>"
        )

    radar_col = "#ef4444" if radar["stage"] >= 3 else ("#f59e0b" if radar["stage"] >= 1 else "#22c55e")
    radar_card = (
        f'<div class="card" style="border-top:3px solid {radar_col}">'
        f'<div class="card-title">防见顶/见底陷阱雷达</div>'
        f'<div class="card-main" style="color:{radar_col}">{html.escape(_radar_badge(radar["stage"]))}</div>'
        f'<div class="card-row">{html.escape(radar["stage_zh"])}</div>'
        f'<div class="card-sub">{html.escape(radar["volume_status_zh"])}</div>'
        f"</div>"
    )

    cards_html = "".join(
        [
            _kpi_card("未来 1 天", h1),
            _kpi_card("未来 1 周（5交易日）", h5),
            _kpi_card("未来 1 个月（21交易日）", h21),
            radar_card,
        ]
    )

    checklist = payload.get("turning_point_checklist") or []
    def _chk_div_html(row_item: dict[str, Any]) -> str:
        dn = row_item.get("divergence_note")
        if not dn:
            return ""
        return f'<div style="color:#fcd34d;margin-top:4px;font-size:12px">⚡ <b>分歧提醒：</b>{html.escape(str(dn))}</div>'

    chk_rows_html = "".join(
        f"<tr>"
        f"<td class='mono'>{html.escape(r['date'])}</td>"
        f"<td style='white-space:nowrap'><div style='margin-bottom:3px;font-weight:600'>{html.escape(r['scope'])}</div><span class='pill'>{html.escape(r['tag'])}</span></td>"
        f"<td class='ok'>{html.escape(r['normal_if'])}{_chk_div_html(r)}</td>"
        f"<td class='sw'>{html.escape(r['switch_if'])}</td>"
        f"</tr>"
        for r in checklist
    )
    checklist_block = (
        f'<div class="chk-box">'
        f'<div class="chk-title">变盘时间验收打卡表（到了那天直接对照：正常继续剧本 A；没达标立刻切剧本 B；夹在中间继续观望）</div>'
        f'<table class="chk-tbl"><thead><tr>'
        f'<th>变盘时间窗</th><th>周期 / 节点</th><th>符合特征 = 正常（继续剧本 A）</th><th>没达标 / 反着走 = 立刻切剧本 B</th>'
        f'</tr></thead><tbody>{chk_rows_html}</tbody></table>'
        f'</div>'
        if chk_rows_html
        else ""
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
    )
    eff = html.escape(payload["effective_date"])
    close_txt = html.escape(_fmt_price(anchor_close))

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>纳指 100 期货（NQ1!）波浪策略与变盘图 — {eff}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px; background: #020617; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
  .hdr h1 {{ margin: 0; font-size: 21px; color: #f8fafc; }}
  .hdr .meta {{ color: #94a3b8; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(255px, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 14px; }}
  .card-title {{ font-size: 12px; color: #94a3b8; margin-bottom: 6px; }}
  .card-main {{ font-size: 17px; font-weight: 700; margin-bottom: 6px; }}
  .card-row {{ font-size: 13px; color: #cbd5e1; margin: 3px 0; }}
  .card-sub {{ font-size: 12px; color: #94a3b8; margin-top: 6px; }}
  .panel {{ margin-bottom: 14px; position: relative; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px 16px; font-size: 12px; color: #cbd5e1; background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 10px 14px; }}
  .legend-note {{ width: 100%; font-size: 11.5px; color: #94a3b8; padding-top: 6px; border-top: 1px solid #1e293b; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }}
  .chk-box {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; overflow-x: auto; }}
  .chk-title {{ font-size: 14px; font-weight: 700; color: #f8fafc; margin-bottom: 10px; }}
  .chk-tbl {{ width: 100%; border-collapse: collapse; font-size: 12.5px; line-height: 1.5; }}
  .chk-tbl th {{ text-align: left; color: #94a3b8; font-weight: 600; padding: 6px 8px; border-bottom: 1px solid #1e293b; white-space: nowrap; }}
  .chk-tbl td {{ padding: 8px; border-bottom: 1px solid #1e293b; vertical-align: top; color: #e2e8f0; }}
  .chk-tbl tr:last-child td {{ border-bottom: none; }}
  .chk-tbl .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: nowrap; color: #fde047; font-weight: 600; }}
  .chk-tbl .ok {{ color: #a7f3d0; }}
  .chk-tbl .sw {{ color: #fdba74; }}
  .pill {{ display: inline-block; white-space: nowrap; background: #1e293b; border: 1px solid #475569; color: #fde047; border-radius: 4px; padding: 1px 6px; font-size: 11px; }}
  #tooltip {{ position: fixed; pointer-events: none; background: rgba(15, 23, 42, 0.97); border: 1px solid #334155; border-radius: 6px; padding: 8px 11px; font-size: 12px; line-height: 1.5; color: #f1f5f9; display: none; z-index: 99; max-width: 290px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <h1>纳指 100 期货（NQ1!）波浪策略与变盘图</h1>
    <div class="meta">数据截止：{eff} · 最新收盘：{close_txt}（已去掉换合约假跳空）</div>
  </div>
  {(f'<div class="card" style="border-left:4px solid #38bdf8;margin-bottom:14px;color:#bae6fd;font-size:13px"><b>🔄 前置数据同步：</b>{html.escape((payload.get("sync_info") or {}).get("status_note_zh") or "")}</div>' if (payload.get("sync_info") or {}).get("status_note_zh") else "")}
  {(f'<div class="card" style="border-left:4px solid #f59e0b;margin-bottom:14px;color:#fde68a"><b>⚠️ 离线降级告警：</b>{html.escape(payload["context_warning"])}</div>' if payload.get("context_warning") else "")}
  <div class="grid">{cards_html}</div>
  {checklist_block}
  <div class="legend" style="margin-bottom:14px">
    <span><i class="dot" style="background:#facc15"></i>黄线：波浪节奏（0→1→2→3→4→5）</span>
    <span><i class="dot" style="background:#38bdf8"></i>浅蓝带：严格贴合拐点的艾略特平行通道（1-3∥2 / 2-4∥3）</span>
    <span><i class="dot" style="background:#22d3ee"></i>青色扇形与竖标：各周期真实 80% 概率区间与中位线（q10～q90）</span>
    <span><i class="dot" style="background:#fb923c"></i>青实线 / 橙虚线：剧本 A 主看 / 剧本 B 备选目标导向</span>
    <span><i class="dot" style="background:#f59e0b"></i>琥珀短虚线：近期支撑破位轨（防短期破位风险）</span>
    <span><i class="dot" style="background:#94a3b8"></i>全宽灰/红虚线：波浪结构失效位（整套浪型作废边界，非短线止损）</span>
    <span><i class="dot" style="background:#fbbf24"></i>金色竖线：变盘验收日</span>
    <div class="legend-note">提示：右侧「主看 / 备选」线仅连接当前收盘价与周期目标/变盘节点，不代表未来会逐日匀速直线波动；鼠标移到右侧「未来预测区」可查看每个周期的精确 80% 价格框与破位警报。</div>
  </div>
  <div class="panel">{daily_svg}</div>
  <div class="panel">{weekly_svg}</div>
</div>
<div id="tooltip"></div>
<script>
(function() {{
  const DATA = {meta_json};
  const tip = document.getElementById('tooltip');
  function fmtP(v) {{
    return (v !== null && v !== undefined && isFinite(v)) ? Number(v).toLocaleString('en-US', {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) : '—';
  }}
  function fmtPct(v) {{
    return (v !== null && v !== undefined && isFinite(v)) ? (Number(v) * 100).toFixed(1) + '%' : '—';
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
        tip.style.display = 'block';
        const tw = tip.offsetWidth || 240;
        const th = tip.offsetHeight || 90;
        let lx = e.clientX + 14;
        if (lx + tw > window.innerWidth - 12) lx = Math.max(10, e.clientX - tw - 14);
        let ty = e.clientY - 20;
        if (ty + th > window.innerHeight - 10) ty = Math.max(10, window.innerHeight - th - 10);
        tip.style.left = lx + 'px';
        tip.style.top = Math.max(10, ty) + 'px';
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
          '<br>方向概率：涨 ' + fmtPct(best.p_up) + ' / 跌 ' + fmtPct(best.p_down) +
          '<br>80% 区间：' + fmtP(best.q10) + ' ～ ' + fmtP(best.q90) +
          '<br>概率中位(q50)：' + fmtP(best.q50);
        if (best.primary_end !== null && best.primary_end !== undefined) {{
          htmlTip += '<br>剧本 A 主看：' + fmtP(best.primary_end) + ' ｜ 剧本 B 备选：' + fmtP(best.alt_end);
        }}
        if (best.p_downside_breach !== null && best.p_downside_breach !== undefined) {{
          htmlTip += '<br>支撑破位警报：' + fmtPct(best.p_downside_breach) + '（轨 ' + fmtP(best.barrier_stop_price) + '）';
        }}
        tip.innerHTML = htmlTip;
        tip.style.display = 'block';
        const tw = tip.offsetWidth || 290;
        const th = tip.offsetHeight || 135;
        let lx = e.clientX + 14;
        if (lx + tw > window.innerWidth - 12) lx = Math.max(10, e.clientX - tw - 14);
        let ty = e.clientY - 20;
        if (ty + th > window.innerHeight - 10) ty = Math.max(10, window.innerHeight - th - 10);
        tip.style.left = lx + 'px';
        tip.style.top = Math.max(10, ty) + 'px';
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
