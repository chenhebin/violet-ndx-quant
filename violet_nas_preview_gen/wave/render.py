"""Plain-Chinese terminal summary, Markdown report, and offline HTML/SVG workbench orchestrator."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .html_assets import render_workbench_page
from .sim_render import (
    SIM_EMBED_HOST_CSS,
    SIM_EMBED_PARENT_RESIZE_JS,
    build_embedded_sim_blocks,
    compact_sim_summary_for_audit,
    format_sim_terminal_line,
)
from .policy import (
    _barrier_alert_suffix,
    _breach_level_zh,
    _channel_position_plain,
    _conviction_detail_zh,
    _fmt_pct,
    _fmt_price,
    _fmt_signed_pct,
    _plain_action_badge,
    _radar_badge,
    _selective_action_zh,
    build_horizon_execution_guidance,
    compact_action_pair_zh,
    concise_divergence_zh,
    concise_phase_zh,
    plain_direction_word,
)
from .svg_chart import (
    _build_svg_panel,
    _eval_channel_rails_exact,
    _layout_right_labels,
    _resolve_pivot_x,
)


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
        lines += [f"🔄 {sync_note}", "-" * 78]
    for flag, prefix in (
        ("context_warning", "⚠️  [离线降级告警] "),
        ("upstream_lag_warning", "⚠️  [行情结算延迟] "),
        ("calendar_fallback_warning", "⚠️  [交易日历回退] "),
        ("spot_ndx_warning", "⚠️  [现货隔夜源回退] "),
    ):
        if payload.get(flag):
            lines += [f"{prefix}{payload[flag]}", "-" * 78]
    lines += [
        "用法：到了到期结算日对照价位 — 符合就按剧本A；没达标立刻切剧本B；夹中间继续观望。",
        "",
    ]
    h1_ctx = (payload.get("horizons") or {}).get("1")
    radar_stage_val = int((radar or {}).get("stage") or 0)
    for row in checklist:
        h_str = str(row["horizon"])
        item = payload["horizons"][h_str]
        pb = playbooks.get(h_str, {})
        short_lbl = {"1": "未来1天", "5": "未来1周", "21": "未来1月"}[h_str]
        eg = item.get("execution_guidance") or build_horizon_execution_guidance(
            item,
            h1_item=h1_ctx,
            radar_stage=radar_stage_val,
            is_month=(h_str == "21"),
        )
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
            f"  🎯 仓位与风控纪律：{eg['position_tier_zh']} ｜ {eg['risk_rule_zh']}",
            f"  ✅ 正常（{pb.get('plan_a_title', '剧本A')}）：{row['normal_if']}",
            f"  🔄 切B（不成立切换）：{row['switch_if']}",
            "",
        ]

    if payload.get("volume_warning"):
        lines.append(f"小注：{payload['volume_warning']}")
    sim_line = format_sim_terminal_line(payload.get("simulation_summary"), payload.get("paper_portfolio"))
    if sim_line:
        lines.append(sim_line)
    if payload.get("report_path"):
        lines.append(f"简报：{payload['report_path']}")
    lines.append(f"预测报告（单文件 HTML）：{payload.get('chart_path', '')}")
    if payload.get("sim_html_path"):
        lines.append(f"虚拟工作台（独立 HTML）：{payload['sim_html_path']}")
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

    lines = [f"# 纳指 100（NQ1!）波浪策略与变盘验收表（{eff}）", ""]
    for flag, label in (
        ("context_warning", "离线降级告警"),
        ("upstream_lag_warning", "行情结算延迟"),
        ("calendar_fallback_warning", "交易日历提示"),
        ("spot_ndx_warning", "现货隔夜源回退"),
    ):
        if payload.get(flag):
            lines += [f"> ⚠️ **{label}**：{payload[flag]}", ""]

    lines += [
        f"- **基准收盘**：`{close}` ｜ **防见顶陷阱雷达**：**{_radar_badge(radar['stage'])}**（{radar['stage_zh']}）",
        "- **判断铁律**：不赌单边预测。到了到期结算日——**符合正常特征 → 按剧本 A**；**没达标/破线 → 剧本 A 不成立，立刻切剧本 B**；**夹在中间两边都没碰 → 继续观望不动**。",
    ]
    sync_note = (payload.get("sync_info") or {}).get("status_note_zh")
    if sync_note:
        lines.append(f"- **前置数据同步**：{sync_note}")
    if payload.get("volume_warning"):
        lines.append(f"- **成交量小注**：{payload['volume_warning']}")

    if checklist:
        lines += [
            "",
            "## 一、到期结算与策略验收表（到了那天直接对照切策略）",
            "",
            "| 周期 / 到期结算日 | 当前浪位与到期收盘区间 | 今日出手建议与路径破位警报 | 符合这些特征 = 正常（按剧本 A） | 没达标 / 反着走 = 不成立（立刻切剧本 B） |",
            "|---|---|---|---|---|",
        ]
        h1_md_ctx = (payload.get("horizons") or {}).get("1")
        radar_stage_md = int((radar or {}).get("stage") or 0)
        for row in checklist:
            h_str = str(row["horizon"])
            item = payload["horizons"][h_str]
            pb = playbooks.get(h_str, {})
            eg_md = item.get("execution_guidance") or build_horizon_execution_guidance(
                item,
                h1_item=h1_md_ctx,
                radar_stage=radar_stage_md,
                is_month=(h_str == "21"),
            )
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
            adv_cell_parts.append(f"执行纪律：**{eg_md['position_tier_zh']}**（{eg_md['risk_rule_zh']}）")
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

    if radar["active"]:
        lines += [
            "## 三、防见顶/见底陷阱关键位（已触发预警）",
            "",
            f"- **量能核验**：{radar['volume_status_zh']}",
            f"- **前期过热极值**：`{_fmt_price(radar.get('w5_extreme_raw'))}` ｜ **第一波回头目标**：`{_fmt_price(radar.get('ext_subwave2_raw'))}` ｜ **急转回归起点**：`{_fmt_price(radar.get('w4_origin_raw'))}`",
            "",
        ]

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
            lines.append(f"| {lbl} | {_fmt_pct(ho.get('accuracy'))} | {_fmt_pct(hi_rate)} | {_fmt_pct(cov)} |")
        if payload.get("backtest_report_path"):
            lines.append(f"\n> 完整 27 年对比成绩单：`{payload['backtest_report_path']}`")

    return "\n".join(lines) + "\n"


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


def _build_daily_and_weekly_chart_views(
    payload: dict[str, Any],
    daily_bars: pd.DataFrame,
    weekly_bars: pd.DataFrame,
) -> tuple[str, str, dict[str, Any]]:
    scale = float(payload["price_scale"])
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
    daily_fan = [
        {"offset": 0, "q10": anchor_close, "q50": anchor_close, "q90": anchor_close},
        {"offset": 1, "q10": h1["q10_price"], "q50": h1["q50_price"], "q90": h1["q90_price"]},
        {"offset": 5, "q10": h5["q10_price"], "q50": h5["q50_price"], "q90": h5["q90_price"]},
    ]
    d_primary_path = list(h5["projected_path"]["primary"])
    d_alt_path = list(h5["projected_path"]["alternate"])
    daily_horizons = [
        _horizon_tip(h1, 1.0, "1日", include_targets=False),
        _horizon_tip(h5, 5.0, "1周", include_targets=True),
    ]

    weekly_fan = [
        {"offset": 0, "q10": anchor_close, "q50": anchor_close, "q90": anchor_close},
        {"offset": 1, "q10": h5["q10_price"], "q50": h5["q50_price"], "q90": h5["q90_price"]},
        {"offset": 4.2, "q10": h21["q10_price"], "q50": h21["q50_price"], "q90": h21["q90_price"]},
    ]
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
    meta = {
        "daily": d_list,
        "weekly": w_list,
        "forecast": {
            "daily-svg": daily_horizons,
            "weekly-svg": weekly_horizons,
        },
    }
    return daily_svg, weekly_svg, meta


def _render_kpi_cards(
    anchor_close: float,
    h1: dict[str, Any],
    h5: dict[str, Any],
    h21: dict[str, Any],
    radar: dict[str, Any],
) -> str:
    radar_stage = int(radar.get("stage") or 0)

    def _one_card(
        title: str,
        role_hint: str,
        item: dict[str, Any],
        *,
        featured: bool = False,
        is_month: bool = False,
    ) -> str:
        dir_w, tone = plain_direction_word(item)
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
            bv_note = f" · 发警报时真破率 {prec_val:.0%}"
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
        div_short = concise_divergence_zh(item)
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
        eg = item.get("execution_guidance") or build_horizon_execution_guidance(
            item,
            h1_item=h1,
            radar_stage=radar_stage,
            is_month=is_month,
        )
        exec_strip_html = (
            f'<div class="exec-strip" data-role="execution-guidance" data-stance="{html.escape(str(eg["stance_code"]))}">'
            f'<div class="exec-head"><span class="exec-lbl">仓位与止损纪律</span>'
            f'<span class="exec-tier tone-{html.escape(str(eg["tone"]))}">{html.escape(str(eg["position_tier_zh"]))}</span></div>'
            f'<div class="exec-rule">{html.escape(str(eg["risk_rule_zh"]))}</div>'
            f'</div>'
        )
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
            f'{exec_strip_html}'
            f'{note_html}'
            f'<div class="card-foot">'
            f'<span>波浪结构失效位 <b class="mono">{_fmt_price(inv_val)}</b></span>'
            f'<span class="foot-hint">{html.escape(inv_tag)}</span>'
            f'</div>'
            f'</div>'
        )

    return "".join(
        [
            _one_card("未来 1 天", "短线择时防雷", h1),
            _one_card("未来 1 周", "核心方向参考", h5, featured=True),
            _one_card("未来 1 个月", "月度区间格局", h21, is_month=True),
        ]
    )


def _render_checklist_panel(
    payload: dict[str, Any],
    playbooks: dict[str, Any],
    checklist: list[dict[str, Any]],
    anchor_close: float,
) -> str:
    chk_rows_html = ""
    for r in checklist:
        h_s = str(r["horizon"])
        pb = playbooks.get(h_s, {})
        it_row = payload["horizons"][h_s]
        phase_s = concise_phase_zh(pb.get("current_phase_short", ""))
        main_s, alt_s = compact_action_pair_zh(pb, it_row, r, anchor_close)
        div_short = concise_divergence_zh(it_row)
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
    if not chk_rows_html:
        return ""
    return (
        f'<section class="glass-panel">'
        f'<div class="sec-head"><div><h2>关键节点与应对方案</h2>'
        f'<p>到达到期结算日直接对照价位：符合主方案顺势持有；触及切换条件及时转向；介于两者之间耐心观望。</p></div></div>'
        f'<div class="tbl-wrap"><table class="chk-tbl"><thead><tr>'
        f'<th>到期结算日与周期</th><th>当前波段</th><th>顺势主方案</th><th>反向切换条件</th>'
        f'</tr></thead><tbody>{chk_rows_html}</tbody></table></div>'
        f'</section>'
    )


def _render_forward_ledger_panel(payload: dict[str, Any]) -> tuple[str, str, bool, int, int]:
    ledger_sum = payload.get("forward_ledger_summary")
    has_ledger = isinstance(ledger_sum, dict)
    ledger_origins_cnt = int(ledger_sum.get("total_origins") or 0) if has_ledger else 0
    ledger_matured_cnt = int(ledger_sum.get("total_matured_predictions") or 0) if has_ledger else 0
    ledger_pending_cnt = int(ledger_sum.get("total_pending_predictions") or 0) if has_ledger else 0
    if not has_ledger:
        return "", "", False, 0, 0

    ledger_pill_html = (
        f'<span class="shimmer-pill" data-role="ledger-pill">'
        f'<span class="dot-tone tone-bg-info"></span>'
        f'实盘账本：已封存 {ledger_origins_cnt} 期 · 到期 {ledger_matured_cnt} 笔'
        f'</span>'
    )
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
            body_html = f'<div class="ledger-pending">待到期结算 · 已封存 {p_n} 笔</div>'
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
    panel_html = (
        f'<section class="glass-panel" data-role="forward-ledger-panel" aria-label="实盘前向跟踪账本">'
        f'<div class="sec-head"><div><h2>实盘前向跟踪账本</h2>'
        f'<p>永久哈希链封存首次预判，收盘数据成熟后自动核对胜率与区间覆盖 · {html.escape(span_txt)}</p></div></div>'
        f'<div class="ledger-grid">{"".join(ledger_cards)}</div>'
        f'</section>'
    )
    return ledger_pill_html, panel_html, True, ledger_origins_cnt, ledger_matured_cnt


def _attr_num(val: Any) -> str:
    if val is None:
        return ""
    try:
        f = float(val)
        return f"{f:.6f}" if math.isfinite(f) else ""
    except (TypeError, ValueError):
        return ""


def _render_audit_drawer(
    payload: dict[str, Any],
    bt_sum: dict[str, Any] | None,
    bt_study_id: str,
    h1: dict[str, Any],
    radar: dict[str, Any],
    radar_stage: int,
    anchor_close: float,
    ledger_origins_cnt: int,
    ledger_matured_cnt: int,
    has_ledger: bool,
) -> str:
    horizon_audit_articles: list[str] = []
    audit_table_rows: list[str] = []
    for h_s in ("1", "5", "21"):
        it = payload["horizons"][h_s]
        bt = it.get("backtest") or {}
        ho_summary = (bt_sum.get("horizons", {}).get(h_s, {}).get("holdout", {}).get(it["model_arm"], {})) if isinstance(bt_sum, dict) else {}
        ho_bar = ho_summary.get("downside_barrier") or {}
        deg_pri = payload["degrees"].get(it["anchor_degree"], {}).get("primary", {})
        analogs = it.get("historical_analogs") or {}
        eg_aud = it.get("execution_guidance") or build_horizon_execution_guidance(
            it,
            h1_item=h1,
            radar_stage=radar_stage,
            is_month=(h_s == "21"),
        )
        horizon_audit_articles.append(
            f'<article data-role="horizon-record" '
            f'data-horizon="{html.escape(h_s)}" '
            f'data-target-date="{html.escape(str(it.get("target_date") or ""))}" '
            f'data-model-arm="{html.escape(str(it.get("model_arm") or ""))}" '
            f'data-signal="{html.escape(str(it.get("signal_zh") or ""))}" '
            f'data-action="{html.escape(str(it.get("selective_action") or ""))}" '
            f'data-position-stance="{html.escape(str(eg_aud.get("stance_code") or ""))}" '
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

    audit_payload_json = json.dumps(
        compact_sim_summary_for_audit(payload), ensure_ascii=False, allow_nan=False
    ).replace("</", "<\\/")
    sync_note = (payload.get("sync_info") or {}).get("status_note_zh")
    contract_txt = str(payload.get("contract") or "NQ1!")
    eff = html.escape(payload["effective_date"])

    return (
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
        + (
            f'<div class="audit-note"><b>回测缓存模式：</b>同重训周期封存复用（距上次全量回测 +{int(payload.get("backtest_study_lag_sessions") or 0)} 交易日，预测轨迹 100% 锚定同源）</div>'
            if payload.get("backtest_reused_epoch")
            else ""
        )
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


def render_html_chart(
    payload: dict[str, Any],
    daily_bars: pd.DataFrame,
    weekly_bars: pd.DataFrame,
    *,
    embedded_sim_html: str | None = None,
) -> str:
    """Render self-contained offline dual-panel HTML/SVG interactive Elliott Wave workbench."""
    anchor_close = float(payload["anchor_close"])
    h1, h5, h21 = payload["horizons"]["1"], payload["horizons"]["5"], payload["horizons"]["21"]
    radar = payload["fifth_extension_radar"]
    playbooks = payload.get("strategy_playbooks") or {}
    checklist = payload.get("turning_point_checklist") or []

    daily_svg, weekly_svg, meta_obj = _build_daily_and_weekly_chart_views(payload, daily_bars, weekly_bars)

    bt_sum = payload.get("backtest_summary")
    bt_study_id = str(bt_sum.get("study_id") or "") if isinstance(bt_sum, dict) else ""
    if not bt_study_id and payload.get("backtest_report_path"):
        bt_study_id = Path(str(payload["backtest_report_path"])).parent.name

    cards_html = _render_kpi_cards(anchor_close, h1, h5, h21, radar)
    radar_stage = int(radar.get("stage") or 0)
    radar_tone = "bear" if radar_stage >= 3 else ("warn" if radar_stage >= 1 else "bull")
    radar_short = "高危预警" if radar_stage >= 3 else ("留意过热" if radar_stage >= 1 else "正常")

    banners: list[str] = []
    if radar_stage >= 1:
        banners.append(
            f'<div class="alert-strip tone-strip-{radar_tone}">'
            f'<b>过热反转提示（{html.escape(radar_short)}）：</b>{html.escape(str(radar.get("stage_zh") or ""))}</div>'
        )
    if payload.get("upstream_lag_warning"):
        banners.append(
            f'<div class="alert-strip" data-role="upstream-lag-warning"><b>行情结算延迟提示：</b>{html.escape(str(payload["upstream_lag_warning"]))}</div>'
        )
    if payload.get("calendar_fallback_warning"):
        banners.append(
            f'<div class="alert-strip" data-role="calendar-fallback-warning"><b>交易日历提示：</b>{html.escape(str(payload["calendar_fallback_warning"]))}</div>'
        )
    if payload.get("spot_ndx_warning"):
        banners.append(
            f'<div class="alert-strip" data-role="spot-ndx-warning"><b>现货隔夜源回退提示：</b>{html.escape(str(payload["spot_ndx_warning"]))}</div>'
        )
    if payload.get("context_warning"):
        banners.append(
            f'<div class="alert-strip"><b>离线降级模式：</b>{html.escape(str(payload["context_warning"]))}</div>'
        )

    checklist_block = _render_checklist_panel(payload, playbooks, checklist, anchor_close)
    sim_pill_html, sim_workbench_block = build_embedded_sim_blocks(payload, anchor_close, embedded_sim_html)
    ledger_pill_html, forward_ledger_block, has_ledger, ledger_origins_cnt, ledger_matured_cnt = (
        _render_forward_ledger_panel(payload)
    )
    audit_footer_html = _render_audit_drawer(
        payload,
        bt_sum,
        bt_study_id,
        h1,
        radar,
        radar_stage,
        anchor_close,
        ledger_origins_cnt,
        ledger_matured_cnt,
        has_ledger,
    )

    sync_note = (payload.get("sync_info") or {}).get("status_note_zh")
    sync_status_badge = (
        f'<span class="shimmer-pill" title="{html.escape(sync_note)}"><span class="pulse-dot tone-bg-bull"></span>前置同步已完成</span>'
        if sync_note
        else '<span class="shimmer-pill"><span class="pulse-dot tone-bg-info"></span>本地最新快照</span>'
    )
    meta_json = json.dumps(meta_obj, ensure_ascii=False).replace("</", "<\\/")

    return render_workbench_page(
        effective_date_escaped=html.escape(payload["effective_date"]),
        close_text_escaped=html.escape(_fmt_price(anchor_close)),
        contract_text=str(payload.get("contract") or "NQ1!"),
        sync_status_badge=sync_status_badge,
        radar_tone=radar_tone,
        radar_short=radar_short,
        ledger_pill_html=ledger_pill_html,
        alert_banners_html="\n  ".join(banners),
        cards_html=cards_html,
        checklist_block=checklist_block,
        daily_svg=daily_svg,
        weekly_svg=weekly_svg,
        forward_ledger_block=forward_ledger_block,
        audit_footer_html=audit_footer_html,
        meta_json=meta_json,
        sim_pill_html=sim_pill_html,
        sim_workbench_block=sim_workbench_block,
        extra_css=SIM_EMBED_HOST_CSS if sim_workbench_block else "",
        extra_js=SIM_EMBED_PARENT_RESIZE_JS if sim_workbench_block else "",
    )


__all__ = [
    "_barrier_alert_suffix",
    "_breach_level_zh",
    "_build_svg_panel",
    "_channel_position_plain",
    "_conviction_detail_zh",
    "_eval_channel_rails_exact",
    "_fmt_pct",
    "_fmt_price",
    "_fmt_signed_pct",
    "_layout_right_labels",
    "_plain_action_badge",
    "_radar_badge",
    "_resolve_pivot_x",
    "_selective_action_zh",
    "build_horizon_execution_guidance",
    "render_html_chart",
    "render_markdown",
    "render_terminal_summary",
]
