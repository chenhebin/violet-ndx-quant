"""Elliott Wave count serialization, scenario projection, strategy playbooks, and historical analogs."""

from __future__ import annotations

from datetime import date as dt_date, timedelta
import json
import math
from typing import Any

import numpy as np
import pandas as pd

from violet_nas_preview_gen.calibration import matured_label_mask, parse_avail_ns
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.providers import resolve_session_calendar

from .constants import DEGREE_ZH, EXT_STAGE_ZH, PATTERN_ZH, PHASE_ZH, VOL_STATUS_ZH
from .parser import WaveCount
from .policy import _clean_float


def _future_trading_dates(project: Project, effective_date: str, count: int = 25) -> tuple[list[str], str]:
    """Resolve future CME trading dates via ``SessionCalendarPort`` (metadata or CME rule calendar)."""
    eff = dt_date.fromisoformat(effective_date)
    metadata: dict[str, Any] | None = None
    source_tag = "cme_rule_calendar"
    try:
        snapshot = project.latest_snapshot()
        sym_path = snapshot.parent / "symbol.json"
        if sym_path.exists():
            metadata = json.loads(sym_path.read_text(encoding="utf-8"))
            if isinstance(metadata, dict) and metadata.get("timezone") and metadata.get("session"):
                source_tag = "cme_provider_calendar"
    except Exception:
        metadata = None
    try:
        cal_port = resolve_session_calendar(metadata)
        cal = cal_port.sessions(eff, eff + timedelta(days=count * 2 + 20))
        sessions = sorted(day.isoformat() for day, _ in cal.values() if day > eff)
        if len(sessions) >= count:
            return sessions[:count], source_tag
    except Exception:
        pass
    fallback = pd.bdate_range(eff, periods=count + 1)[1:].strftime("%Y-%m-%d").tolist()
    return fallback, "business_day_fallback"


def _plain_wave_explanation(count: WaveCount) -> str:
    if count.phase == "unresolved":
        return "现在价格还在来回晃悠，还没走出规律的波浪节奏，最好先等它把上下关键价位突破清楚再说。"
    bull = count.direction > 0
    dir_txt = "上涨" if bull else "下跌"
    act_txt = "往上走" if count.active_leg_direction > 0 else ("往下走" if count.active_leg_direction < 0 else "横着走")
    phase_map = {
        "in_w2": (
            "整体在上涨行情里，目前是涨完第一波后的第一次正常回调（第 2 浪）。只要不跌破最开始的起涨点，后面还有机会迎来涨得最猛的第 3 浪。"
            if bull
            else "整体在下跌行情里，目前是跌完第一波后的第一次反弹喘息（第 2 浪）。只要不涨破最开始的起跌点，后面还要防跌得最猛的第 3 浪。"
        ),
        "in_w3": f"目前正处在这轮{dir_txt}行情劲头最足的主力段（第 3 浪），价格整体还在{act_txt}，顺势惯性通常比较强。",
        "in_w4": (
            "整体在上涨行情里，前面猛涨完之后，现在正处于中段歇口气（第 4 浪回调）。只要守住下面支撑区，后面往往还有最后冲刺的一波（第 5 浪）。"
            if bull
            else "整体在这段下跌行情里，前面猛跌完之后，现在正处于反弹喘口气（第 4 浪反弹）。只要上方阻力压得住，后面还要防再往下探一次底（第 5 浪）；但如果已经强势冲出了蓝色下降轨道，说明这轮下跌可能提前结束了。"
        ),
        "in_w5": (
            "已经走到这轮上涨的最后一波冲刺（第 5 浪）了！虽然顺势还能再往上冲一冲，但到了后半程要一边看涨、一边留个心眼，防涨过头后突然见顶回头。"
            if bull
            else "已经走到这轮下跌的最后一波下探（第 5 浪）了！虽然惯性可能还会往下砸一下，但跌到后半程容易跌不动，要留意随时企稳反弹。"
        ),
        "post_ext_a": f"前面最后一波{dir_txt}拉得太猛走过头了，现在正在走第一波回头（A 浪），先看它在前面那波拉升的半山腰能不能停住。",
        "post_ext_b_live": f"拉警报！前面{dir_txt}走过头、回头走了一波之后，现在又冲破了前高/前低（不规则 B 浪）。按博主讲的最核心见顶/见底规律，这很可能是假突破陷阱，随时可能掉头走出又急又深的反向行情（C 浪）。",
        "post_ext_c": f"前面「假突破」之后已经正式掉头了，现在正在往这波大拉升/大下跌的起点（第 5 浪起点）方向加速回头（C 浪）。",
        "abc_b": f"现在属于大震荡调整中间的反弹/回抽段（B 浪，整体{act_txt}），通常只是把前面一段拉回一半左右，小心反抽没劲后接着走最后一段（C 浪）。",
        "abc_c": f"现在走到了三段大调整的最后一段（C 浪，整体{act_txt}），等幅度走得和第一段差不多时，容易出现转折点。",
        "triangle_d_e": "现在价格上下幅度越来越窄（像个漏斗/三角形快收口了），这往往说明横盘快结束了，很快要选一个大方向。",
        "combination_range": "现在属于来回拉锯、磨来磨去的横盘震荡，追涨杀跌都很容易挨打，耐心等它走出箱体再看。",
    }
    return phase_map.get(count.phase, f"当前处于{PHASE_ZH.get(count.phase, count.phase)}。")


def _serialize_count(
    count: WaveCount,
    price_scale: float,
    current_bar_index: int,
    future_dates: list[str],
    *,
    is_weekly: bool = False,
) -> dict[str, Any]:
    pivots_out = [
        {
            "label": label,
            "date": pv.date,
            "confirmed_date": pv.confirmed_date,
            "bar_index": int(pv.index),
            "daily_index": int(pv.daily_index),
            "kind": pv.kind,
            "index_price": _clean_float(pv.index_price),
            "raw_price": _clean_float(pv.index_price * price_scale),
            "actual_bar_price": _clean_float(pv.raw_price),
        }
        for label, pv in zip(count.labels, count.pivots)
    ]

    ch_out: dict[str, Any] | None = None
    if count.channel is not None and count.channel.valid:
        ch = count.channel
        anchor_start = min(float(ch.base_anchor_t), float(ch.target_anchor_t))
        start_t = anchor_start if math.isfinite(anchor_start) else (
            float(count.pivots[0].index) if count.pivots else float(current_bar_index)
        )
        proj_steps = (1, 5) if is_weekly else (1, 5, 21)
        b0, t0 = ch.eval_index_prices(start_t)
        bn, tn = ch.eval_index_prices(float(current_bar_index))
        future_rails = {}
        for off in proj_steps:
            bf, tf = ch.eval_index_prices(float(current_bar_index + off))
            future_rails[str(off)] = {
                "base_raw": _clean_float(bf * price_scale),
                "target_raw": _clean_float(tf * price_scale),
            }
        ch_out = {
            "stage": ch.stage,
            "direction": int(ch.direction),
            "log_scale": bool(ch.log_scale),
            "slope_coord": _clean_float(ch.slope),
            "current_bar_index": int(current_bar_index),
            "channel_position": _clean_float(ch.channel_position),
            "throw_over": _clean_float(ch.throw_over),
            "channel_breakdown": _clean_float(ch.channel_breakdown),
            "channel_shortfall": _clean_float(ch.channel_shortfall),
            "start_bar_index": int(round(start_t)),
            "start_base_raw": _clean_float(b0 * price_scale),
            "start_target_raw": _clean_float(t0 * price_scale),
            "now_base_raw": _clean_float(bn * price_scale),
            "now_target_raw": _clean_float(tn * price_scale),
            "future": future_rails,
        }

    ext = count.extension_alert
    w4_raw = _clean_float(math.exp(ext.w4_origin_coord) * price_scale) if (ext.active and is_weekly and math.isfinite(ext.w4_origin_coord)) else (
        _clean_float(ext.w4_origin_coord * price_scale) if (ext.active and math.isfinite(ext.w4_origin_coord)) else None
    )
    w5_raw = _clean_float(math.exp(ext.w5_extreme_coord) * price_scale) if (ext.active and is_weekly and math.isfinite(ext.w5_extreme_coord)) else (
        _clean_float(ext.w5_extreme_coord * price_scale) if (ext.active and math.isfinite(ext.w5_extreme_coord)) else None
    )
    sub2_raw = _clean_float(math.exp(ext.ext_subwave2_coord) * price_scale) if (ext.active and is_weekly and math.isfinite(ext.ext_subwave2_coord)) else (
        _clean_float(ext.ext_subwave2_coord * price_scale) if (ext.active and math.isfinite(ext.ext_subwave2_coord)) else None
    )

    upcoming_dates = []
    for off, tag in count.upcoming_time_windows:
        day_off = off * 5 if is_weekly else off
        if 1 <= day_off <= len(future_dates):
            unit = "周" if is_weekly else "日"
            num_str = tag.split("(")[-1].rstrip(")") if "(" in tag else str(off)
            plain_tag = f"{num_str}{unit}变盘"
            upcoming_dates.append(
                {
                    "offset_bars": int(off),
                    "offset_trading_days": int(day_off),
                    "date": future_dates[day_off - 1],
                    "tag": tag,
                    "plain_tag": plain_tag,
                }
            )

    tz_raw = (
        [_clean_float(count.target_zone_raw[0]), _clean_float(count.target_zone_raw[1])]
        if count.target_zone_raw is not None
        else None
    )
    return {
        "degree": count.degree,
        "degree_zh": DEGREE_ZH.get(count.degree, count.degree),
        "pattern": count.pattern,
        "pattern_zh": PATTERN_ZH.get(count.pattern, count.pattern),
        "phase": count.phase,
        "phase_zh": PHASE_ZH.get(count.phase, count.phase),
        "direction": int(count.direction),
        "active_leg_direction": int(count.active_leg_direction),
        "plain_explanation": _plain_wave_explanation(count),
        "score": _clean_float(count.score),
        "overlap_ratio": _clean_float(count.overlap_ratio),
        "alternation_expectation": count.alternation_expectation,
        "wave_5_terminal": count.wave_5_terminal,
        "invalidation_raw_price": _clean_float(count.invalidation_raw_price),
        "invalidation_reason": count.invalidation_reason,
        "target_zone_raw": tz_raw,
        "upcoming_time_windows": upcoming_dates,
        "pivots": pivots_out,
        "channel": ch_out,
        "extension_alert": {
            "active": bool(ext.active),
            "direction": int(ext.direction),
            "stage": int(ext.stage),
            "stage_name": ext.stage_name,
            "stage_zh": EXT_STAGE_ZH.get(ext.stage, ext.stage_name),
            "signed_risk": _clean_float(ext.signed_risk),
            "w4_origin_raw": w4_raw,
            "w5_extreme_raw": w5_raw,
            "ext_subwave2_raw": sub2_raw,
            "subwave2_source": ext.subwave2_source,
            "subwaves_verified": bool(ext.subwaves_verified),
            "subwave_count": int(ext.subwave_count),
            "a_retrace_frac": _clean_float(ext.a_retrace_frac),
            "volume_ratio": _clean_float(ext.volume_ratio),
            "volume_status": ext.volume_status,
            "volume_status_zh": VOL_STATUS_ZH.get(ext.volume_status, ext.volume_status),
        },
        "episode_id": count.episode_id,
    }


def _project_wave_path(
    count: WaveCount,
    current_raw_close: float,
    price_scale: float,
    q10_price: float,
    q50_price: float,
    q90_price: float,
    p_up: float,
    step_offsets: tuple[int, ...],
    effective_date: str,
    future_dates: list[str],
    *,
    is_weekly: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic Primary & Alternate projected wave waypoints inside the calibrated 80% fan."""
    lo_b, hi_b = min(q10_price, q90_price), max(q10_price, q90_price)
    if count.target_zone_raw is not None:
        t_mid = 0.5 * (count.target_zone_raw[0] + count.target_zone_raw[1])
        agrees = (t_mid >= current_raw_close) == (p_up >= 0.5)
        primary_end = float(np.clip(t_mid, lo_b, hi_b)) if agrees else float(q50_price)
    else:
        primary_end = float(q50_price)

    alt_end = float(lo_b if primary_end >= current_raw_close else hi_b)
    max_off = max(step_offsets)
    inv = count.invalidation_raw_price

    inflect_price: float | None = None
    ext = count.extension_alert
    if ext.active and ext.stage in (3, 4) and math.isfinite(ext.ext_subwave2_coord):
        sub2 = (math.exp(ext.ext_subwave2_coord) if is_weekly else ext.ext_subwave2_coord) * price_scale
        inflect_price = float(np.clip(sub2, lo_b, hi_b))
    elif count.upcoming_time_windows:
        for off, _ in count.upcoming_time_windows:
            day_off = off * 5 if is_weekly else off
            if 0 < day_off < max_off:
                inflect_price = float(
                    np.clip(
                        current_raw_close + 0.65 * (primary_end - current_raw_close),
                        lo_b,
                        hi_b,
                    )
                )
                break

    primary_pts = [{"offset": 0, "date": effective_date, "price": _clean_float(current_raw_close)}]
    alt_pts = [{"offset": 0, "date": effective_date, "price": _clean_float(current_raw_close)}]
    n_steps = len(step_offsets)

    for idx, off in enumerate(step_offsets):
        frac = off / max_off
        dt = future_dates[off - 1] if off - 1 < len(future_dates) else effective_date
        if inflect_price is not None and n_steps >= 2 and idx == n_steps // 2 - 1:
            p_val = inflect_price
        else:
            p_val = current_raw_close + frac * (primary_end - current_raw_close)

        if inv is not None and lo_b <= inv <= hi_b and n_steps >= 2 and idx == n_steps // 2 - 1:
            a_val = float(inv)
        else:
            a_val = current_raw_close + frac * (alt_end - current_raw_close)

        primary_pts.append({"offset": int(off), "date": dt, "price": _clean_float(p_val)})
        alt_pts.append({"offset": int(off), "date": dt, "price": _clean_float(a_val)})

    return {"primary": primary_pts, "alternate": alt_pts}


def _fp(value: float | None) -> str:
    return f"{value:,.0f}" if value is not None and math.isfinite(value) else "—"


def _build_strategy_playbooks(
    anchor_close: float,
    horizons_out: dict[str, Any],
    degrees_out: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Turn Elliott Wave structure + statistical bands into plain-Chinese A/B strategy playbooks."""
    playbooks: dict[str, Any] = {}
    checklist: list[dict[str, Any]] = []

    scope_names = {"1": "超短(1天)", "5": "短期(1周)", "21": "长期(1个月)"}
    horizon_titles = {"1": "未来 1 天（超短）", "5": "未来 1 周（短期）", "21": "未来 1 个月（大方向）"}

    for h_str in ("1", "5", "21"):
        item = horizons_out[h_str]
        deg = degrees_out[item["anchor_degree"]]
        pri = deg["primary"]
        phase = pri["phase"]
        direction = int(pri["direction"])
        active_dir = int(pri["active_leg_direction"])
        q10 = float(item["q10_price"])
        q50 = float(item["q50_price"])
        q90 = float(item["q90_price"])
        inv = pri.get("invalidation_raw_price")
        tz = pri.get("target_zone_raw")
        ch = pri.get("channel")
        ext = pri.get("extension_alert") or {}
        close = float(anchor_close)

        target_dt = str(item["target_date"])
        settle_tag = {"1": "次日收盘结算", "5": "1周收盘结算", "21": "1个月收盘结算"}[h_str]
        max_days = int(h_str) + (2 if h_str != "21" else 3)
        raw_wins = [w for w in pri.get("upcoming_time_windows", []) if w["offset_trading_days"] <= max_days]
        dedup_by_date: dict[str, dict[str, Any]] = {}
        for w in sorted(raw_wins, key=lambda x: (str(x["date"]), int(x.get("offset_trading_days", 0)))):
            wd = str(w["date"])
            if wd not in dedup_by_date:
                dedup_by_date[wd] = w
        sorted_unique_wins = [dedup_by_date[d] for d in sorted(dedup_by_date)]
        wave_wins = [
            {"date": str(w["date"]), "tag": str(w.get("plain_tag") or w["tag"])}
            for w in sorted_unique_wins[:2]
        ]
        if len(wave_wins) == 0:
            wave_window_note: str | None = None
        elif len(wave_wins) == 1:
            wave_window_note = f"{wave_wins[0]['date']}（{wave_wins[0]['tag']}）"
        else:
            d1, d2 = wave_wins[0]["date"], wave_wins[1]["date"]
            same_yr = d1[:4] == d2[:4]
            span_str = f"{d1}～{d2[5:]}" if same_yr else f"{d1}～{d2}"
            t1, t2 = wave_wins[0]["tag"], wave_wins[1]["tag"]
            if t1.endswith("日变盘") and t2.endswith("日变盘"):
                tag_str = f"{t1[:-3]}/{t2}"
            elif t1.endswith("周变盘") and t2.endswith("周变盘"):
                tag_str = f"{t1[:-3]}/{t2}"
            else:
                tag_str = f"{t1} / {t2}"
            wave_window_note = f"{span_str}（{tag_str}）"

        up_step = max(q50, close * 1.004)
        up_cap = max(up_step, q90)
        if ch and ch.get("direction", 0) > 0 and ch.get("now_target_raw") and ch["now_target_raw"] > up_step:
            up_cap = max(up_step, min(ch["now_target_raw"], q90 * 1.03))
        down_step = min(q50, close * 0.996)
        down_cap = min(down_step, q10)

        ch_note = ""
        plan_a_bias = 0
        if phase in ("post_ext_b_live", "post_ext_c"):
            w5_ext = ext.get("w5_extreme_raw") or close
            sub2 = ext.get("ext_subwave2_raw") or (q10 if direction > 0 else q90)
            w4_ori = ext.get("w4_origin_raw") or (q10 if direction > 0 else q90)
            if direction > 0:
                plan_a_bias = -1
                safe_inv = inv if (inv is not None and inv > close) else q90
                plan_a_title = "剧本 A：假突破见顶，防急跌回头（C 浪）"
                normal_cond = f"收盘跌回 {_fp(w5_ext)} 下方且反弹无力 → 陷阱坐实，目标先看 {_fp(sub2)}，深则看 {_fp(w4_ori)}"
                switch_cond = f"放量站稳 {_fp(safe_inv)} 上方不回头 → 见顶警报失效"
                plan_b_title = "剧本 B：见顶警报解除，原牛市继续冲"
                plan_b_action = f"放弃看空，顺势上看 {_fp(max(q90, safe_inv * 1.02))}"
            else:
                plan_a_bias = 1
                safe_inv = inv if (inv is not None and inv < close) else q10
                plan_a_title = "剧本 A：假跌破见底，防急拉反转（C 浪）"
                normal_cond = f"收盘站回 {_fp(w5_ext)} 上方且回踩不破 → 见底坐实，上看 {_fp(sub2)}～{_fp(w4_ori)}"
                switch_cond = f"放量跌破 {_fp(safe_inv)} 不回头 → 见底警报失效"
                plan_b_title = "剧本 B：见底警报解除，原跌势继续下探"
                plan_b_action = f"放弃抄底，继续防守下看 {_fp(min(q10, safe_inv * 0.98))}"
        elif phase in ("in_w2", "in_w4"):
            next_w = 3 if phase == "in_w2" else 5
            if direction > 0:
                plan_a_bias = 1
                floor_p = inv if (inv is not None and inv < close) else q10
                tgt_hi = tz[1] if (tz and tz[1] > up_step) else up_cap
                plan_a_title = f"剧本 A：回调企稳，准备开启上涨第 {next_w} 浪"
                normal_cond = f"守住 {_fp(q10)}（波浪结构失效位 {_fp(floor_p)}）不创新低，并重新站上 {_fp(up_step)} → 回调结束，上看 {_fp(max(tgt_hi, up_cap))}"
                switch_cond = f"没企稳反而收盘跌破 {_fp(q10)}（跌破浪型失效位 {_fp(floor_p)} 则整套上涨浪结构作废）"
                plan_b_title = "剧本 B：回调失控，切防守/看跌"
                plan_b_action = f"不再抄底，按破位转弱处理，下看 {_fp(min(q10, floor_p))} 一带"
            else:
                plan_a_bias = -1
                ceil_p = inv if (inv is not None and inv > close) else q90
                if ch and ch.get("channel_position") is not None and ch["channel_position"] < 0:
                    ch_note = "（已冲出下降通道上沿，重点盯剧本 B 切换）"
                plan_a_title = f"剧本 A：反弹遇阻后掉头，走下跌第 {next_w} 浪"
                normal_cond = f"反弹受阻在 {_fp(q90)} 下方，并跌回 {_fp(q10)} 以下 → 反弹结束确认，按防守/看跌应对"
                switch_cond = f"跌不下去反而收盘站稳 {_fp(q90)} 以上（若远期冲破浪型失效位 {_fp(ceil_p)} 则整套下跌浪结构作废）"
                plan_b_title = "剧本 B：反弹太猛，下跌浪提前结束（切看涨）"
                plan_b_action = f"停止按反弹看空，切换顺势偏多，先看 {_fp(q90)} 上方延续（远期大结构失效位 {_fp(ceil_p)}）"
        elif phase in ("in_w3", "in_w5", "w5_done"):
            w_num = 3 if phase == "in_w3" else 5
            tail_hint = "（末段防冲高滞涨）" if w_num == 5 else ""
            if direction > 0:
                plan_a_bias = 1
                floor_p = inv if (inv is not None and inv < close) else q10
                plan_a_title = f"剧本 A：顺势继续往上推（第 {w_num} 浪）"
                normal_cond = f"收盘守在 {_fp(q10)} 上方，并推向 {_fp(up_step)}～{_fp(up_cap)}{tail_hint} → 走势正常，顺多头拿住/逢高分批止盈"
                switch_cond = f"冲不过 {_fp(up_step)} 反而收盘跌破 {_fp(q10)}（跌破浪型失效位 {_fp(floor_p)} 则整套上涨浪结构作废）"
                plan_b_title = "剧本 B：上涨熄火，提前转回调"
                plan_b_action = f"停止追涨、切防守减仓，下方先看浪型支撑/失效位 {_fp(floor_p)}"
            else:
                plan_a_bias = -1
                ceil_p = inv if (inv is not None and inv > close) else q90
                plan_a_title = f"剧本 A：惯性继续往下探（下跌第 {w_num} 浪）"
                normal_cond = f"收盘压在 {_fp(q90)} 下方，并跌向 {_fp(down_step)}～{_fp(down_cap)}{tail_hint} → 跌势延续，保持防守/偏空"
                switch_cond = f"跌不下去反而收盘站上 {_fp(q90)}（冲破浪型失效位 {_fp(ceil_p)} 则整套下跌浪结构作废）"
                plan_b_title = "剧本 B：下跌提前见底，切反弹看涨"
                plan_b_action = f"停止杀跌，切换反弹思路，上方先看 {_fp(q90)} 一带（远期结构失效位 {_fp(ceil_p)}）"
        elif phase in ("abc_a", "abc_b", "abc_c", "post_ext_a"):
            if active_dir >= 0:
                plan_a_bias = 1
                floor_p = inv if (inv is not None and inv < close) else q10
                plan_a_title = "剧本 A：调整中的反抽（先弹后防遇阻）"
                normal_cond = f"守住 {_fp(q10)} 并向上测试 {_fp(up_step)}～{_fp(q90)} → 反抽节奏正常"
                switch_cond = f"冲不动且收盘跌破 {_fp(q10)}（反抽提前结束失效）"
                plan_b_title = "剧本 B：反抽失败转弱"
                plan_b_action = f"切回防守/偏空，下看 {_fp(min(q10, floor_p))}"
            else:
                plan_a_bias = -1
                ceil_p = inv if (inv is not None and inv > close) else q90
                plan_a_title = "剧本 A：调整浪继续回落（等待企稳）"
                normal_cond = f"受压于 {_fp(q90)} 下方并回踩 {_fp(down_step)}～{_fp(q10)} → 正常回落消化"
                switch_cond = f"提前企稳并收盘站上 {_fp(q90)}（冲破浪型失效位 {_fp(ceil_p)} 则调整浪结构作废）"
                plan_b_title = "剧本 B：调整提前结束，转强看涨"
                plan_b_action = f"切换顺势看涨，上方先看 {_fp(q90)} 一带（结构失效位 {_fp(ceil_p)}）"
        else:
            plan_a_bias = 0
            plan_a_title = "剧本 A：横盘向上选方向"
            normal_cond = f"收盘站稳 {_fp(q90)} 上方 → 向上突破确认，顺势偏多"
            switch_cond = f"收盘跌破 {_fp(q10)} → 向上不成立（夹在 {_fp(q10)}～{_fp(q90)} 内继续观望）"
            plan_b_title = "剧本 B：横盘向下选方向"
            plan_b_action = f"有效跌破 {_fp(q10)} 后切防守/偏空，没破上下沿不动手"

        sel_act = item.get("selective_action")
        p_up_v = float(item.get("p_up") if item.get("p_up") is not None else 0.5)
        if sel_act == "act_long" or (sel_act is None and p_up_v >= 0.53):
            quant_bias = 1
        elif sel_act == "act_short" or (sel_act is None and p_up_v <= 0.47):
            quant_bias = -1
        else:
            quant_bias = 0

        quant_wave_divergence = bool(quant_bias != 0 and plan_a_bias != 0 and quant_bias != plan_a_bias)
        divergence_note: str | None = None
        if quant_wave_divergence:
            if quant_bias > 0:
                divergence_note = (
                    "量化模型已提前翻多，但传统数浪的旧下跌结构尚未冲破浪型失效位作废——"
                    "别急着按剧本 A 做空，重点盯能否站稳上方切换位转入剧本 B（多头反转）。"
                )
            else:
                divergence_note = (
                    "量化模型已提前转空预警，但传统数浪的旧上涨结构尚未跌破浪型失效位作废——"
                    "别盲目按剧本 A 追涨，严防冲高回落跌破下方切换位转入剧本 B（空头回调）。"
                )

        item["plan_a_bias"] = plan_a_bias
        item["quant_bias"] = quant_bias
        item["quant_wave_divergence"] = quant_wave_divergence
        item["divergence_note"] = divergence_note

        playbooks[h_str] = {
            "horizon": int(h_str),
            "title": horizon_titles[h_str],
            "scope": scope_names[h_str],
            "target_date": target_dt,
            "checkpoint_window": target_dt,
            "wave_time_windows": wave_wins,
            "wave_window_note": wave_window_note,
            "current_phase_short": f"{pri['phase_zh']}{ch_note}",
            "plan_a_title": plan_a_title,
            "plan_a_bias": plan_a_bias,
            "quant_bias": quant_bias,
            "quant_wave_divergence": quant_wave_divergence,
            "divergence_note": divergence_note,
            "normal_condition": normal_cond,
            "switch_condition": switch_cond,
            "plan_b_title": plan_b_title,
            "plan_b_action": plan_b_action,
            "invalidation_price": _clean_float(inv),
            "range_low": _clean_float(q10),
            "range_high": _clean_float(q90),
        }

        checklist.append(
            {
                "date": target_dt,
                "sort_date": target_dt,
                "tag": settle_tag,
                "wave_time_windows": wave_wins,
                "wave_window_note": wave_window_note,
                "horizon": int(h_str),
                "scope": scope_names[h_str],
                "normal_if": normal_cond,
                "switch_if": f"{switch_cond} → {plan_b_title}（{plan_b_action}）",
                "quant_wave_divergence": quant_wave_divergence,
                "divergence_note": divergence_note,
            }
        )

    checklist.sort(key=lambda r: (r["horizon"], r["sort_date"]))
    return playbooks, checklist


def _historical_analogs(
    market: pd.DataFrame,
    features: pd.DataFrame,
    phase: str,
    direction: int,
    horizon: int,
) -> dict[str, Any]:
    """Strictly causal matured historical analog lookup for the active daily_intermediate wave state."""
    labels = matured_labels(market, horizon).to_numpy(dtype=float)
    avail_ns = parse_avail_ns(market["available_at"]) if "available_at" in market.columns else None
    mat_mask = matured_label_mask(len(labels), horizon, len(market) - 1, avail_ns)
    elig = features["eligible"].fillna(False).to_numpy(dtype=bool)
    cur_ep = str(features["meta_di_episode_id"].iloc[-1])
    mask = (
        elig
        & mat_mask
        & np.isfinite(labels)
        & (labels != 0.0)
        & (features["meta_di_phase"].to_numpy() == phase)
        & (features["meta_di_dir"].to_numpy() == direction)
        & (features["meta_di_episode_id"].to_numpy() != cur_ep)
    )
    idxs = np.flatnonzero(mask)
    if len(idxs) == 0:
        return {
            "n_days": 0,
            "distinct_episodes": 0,
            "up_rate": None,
            "median_return": None,
            "q10_return": None,
            "q90_return": None,
            "low_sample": True,
        }
    rets = labels[idxs]
    eps = int(pd.Series(features["meta_di_episode_id"].iloc[idxs]).nunique())
    return {
        "n_days": int(len(idxs)),
        "distinct_episodes": eps,
        "up_rate": float((rets > 0.0).mean()),
        "median_return": float(np.median(rets)),
        "q10_return": float(np.quantile(rets, 0.10)),
        "q90_return": float(np.quantile(rets, 0.90)),
        "low_sample": eps < 10,
    }


__all__ = [
    "_build_strategy_playbooks",
    "_fp",
    "_future_trading_dates",
    "_historical_analogs",
    "_plain_wave_explanation",
    "_project_wave_path",
    "_serialize_count",
]
