"""Live and historical as-of multi-horizon Elliott Wave forecaster (1d, 1w, 1m)."""

from __future__ import annotations

from datetime import date as dt_date, timedelta
import json
import math
from pathlib import Path
import shutil
from typing import Any
import uuid

import numpy as np
import pandas as pd

from violet_nas_preview_gen.calibration import matured_label_mask, parse_avail_ns, validate_market_timeline
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.market import check_market_staleness, exchange_today, pre_forecast_sync
from violet_nas_preview_gen.project import Project, digest, now, write_json
from violet_nas_preview_gen.providers import (
    ContextDataProvider,
    MarketDataProvider,
    ProviderBundle,
    resolve_session_calendar,
)

from . import backtest as _bt_mod
from . import features as _feat_mod
from .backtest import (
    ARM_LABELS_ZH,
    CALIBRATION_SESSIONS,
    HOLDOUT_SESSIONS,
    HORIZON_LABELS_ZH,
    TRAINING_SESSIONS,
    WAVE_HORIZONS,
    _context_fingerprint,
    _promote_wave_symlink,
    backtest_wave,
    fit_wave_arm,
    predict_wave_arm,
    prune_wave_studies,
    warm_nq_aci_for_live_origin,
    wave_code_digest,
)
from .features import build_enriched_wave_features, build_wave_features, resolve_wave_context_dir
from .ledger import reconcile_forward_ledger, record_live_forecast
from .nq_arms import NQ_WAVE_ARMS, build_peer_panel_cache
from .parser import DegreeAnalysis, WaveCount, analyze_snapshot
from .render import render_html_chart, render_markdown
from .swings import run_swings

PHASE_ZH: dict[str, str] = {
    "in_w2": "第 2 浪（刚开始的第一次回调/反弹）",
    "in_w3": "第 3 浪（走势最猛的主升/主跌段）",
    "in_w4": "第 4 浪（中段休整，消化前面涨跌）",
    "in_w5": "第 5 浪（这轮行情的最后冲刺段）",
    "w5_done": "五浪刚走完（小心拐头）",
    "post_ext_a": "涨/跌过头后的第一波回头（A 浪）",
    "post_ext_b_live": "【高危】假突破再创新高/新低（不规则 B 浪）",
    "post_ext_c": "假突破后正在加速掉头（C 浪）",
    "abc_a": "大调整的第 1 段（A 浪）",
    "abc_b": "大调整中的反抽（B 浪）",
    "abc_c": "大调整的最后 1 段（C 浪）",
    "triangle_d_e": "越走越窄的横盘收口（快选方向了）",
    "combination_range": "来回拉锯的横盘磨人期",
    "unresolved": "走势比较乱，还没看出标准波浪",
}

PATTERN_ZH: dict[str, str] = {
    "impulse": "标准的五浪单边走势",
    "post_extension": "涨/跌过头后的「假突破→反转」陷阱",
    "zigzag": "干脆利落的三段调整（锯齿形）",
    "flat": "横着震荡的三段调整（平台形）",
    "triangle": "越走越窄的收敛横盘（三角形）",
    "combination": "时间较长的来回拉锯横盘",
    "unresolved": "暂时看不清规则形状",
}

DEGREE_ZH: dict[str, str] = {
    "daily_minor": "超短期小波段（管未来 1 天）",
    "daily_intermediate": "短期日线波段（管未来 1 周）",
    "daily_major": "中大波段（衔接 1 周到 1 个月）",
    "weekly_primary": "长期周线大趋势（管未来 1 个月）",
}

EXT_STAGE_ZH: dict[int, str] = {
    0: "安全：目前没发现「涨过头→假突破→急跌」这种见顶/见底陷阱",
    1: "留意：最后这波（第 5 浪）拉得特别长，已经有点走过头",
    2: "警惕：走过头后已经回头走了一波（A 浪），留意后面会不会假拉新高/新低",
    3: "高危警报！刚出现「回落后又假突破」（不规则 B 浪），严防马上掉头大跌/大涨",
    4: "已经拐头！假突破结束，正在往第 5 浪起点方向加速掉头",
}

VOL_STATUS_ZH: dict[str, str] = {
    "shrinking": "成交量变小但价格创新高/新低（人气跟不上，很像假突破陷阱）",
    "expanding": "成交量明显放大突破（真金白银进场，更像真突破，不太像假动作）",
    "neutral": "成交量和平时差不多，没有明显冷热异常",
    "unavailable": "最新一天的成交量交易所还没同步过来，本次先不看成交量，不会误判成缩量",
}


def _clean_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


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


def _signal_label(p_up: float) -> tuple[str, str]:
    edge = abs(p_up - 0.5)
    if edge < 0.03:
        return "五五开，先观望", "neutral"
    if edge < 0.05:
        return ("轻度偏涨（谨慎参考）" if p_up >= 0.5 else "轻度偏跌（谨慎参考）"), "moderate"
    if edge < 0.08:
        return ("偏看涨（信号较明确）" if p_up >= 0.5 else "偏看跌（信号较明确）"), "moderate"
    return ("明确看涨（把握相对大）" if p_up >= 0.5 else "明确看跌（把握相对大）"), "high"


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
        # Start channel at its true structural first anchor (Pivot 0 for 0-2||1, Pivot 1 for 1-3||2, Pivot 2 for 2-4||3)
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

    # Check if an upcoming Fib/Lucas window or Stage 3/4 extension alert implies a mid-horizon inflection
    inflect_price: float | None = None
    ext = count.extension_alert
    if ext.active and ext.stage in (3, 4) and math.isfinite(ext.ext_subwave2_coord):
        sub2 = (math.exp(ext.ext_subwave2_coord) if is_weekly else ext.ext_subwave2_coord) * price_scale
        inflect_price = float(np.clip(sub2, lo_b, hi_b))
    elif count.upcoming_time_windows:
        for off, _ in count.upcoming_time_windows:
            day_off = off * 5 if is_weekly else off
            if 0 < day_off < max_off:
                # Mild overshoot/pullback inflection at the Fib/Lucas time window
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
    """Build concise, mathematically consistent IF-THEN wave strategy playbooks and turning-point checklist."""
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

        # Strictly decouple settlement target_date from optional Fib/Lucas rhythm windows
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

        # Safe directional levels strictly ordered relative to close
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
    # Exclude the current ongoing episode so only previously completed/matured episodes count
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


def prune_wave_forecasts(
    project: Project,
    *,
    keep: int | None = 60,
    protect_ids: set[str] | None = None,
) -> list[str]:
    """Prune old ``artifacts/wave-forecasts`` folders while preserving ``latest`` and ``keep`` newest runs."""
    if keep is None or int(keep) <= 0:
        return []
    wf_root = project.artifacts / "wave-forecasts"
    if not wf_root.is_dir():
        return []

    protected: set[str] = set(protect_ids or ())
    latest_link = wf_root / "latest"
    if latest_link.is_symlink():
        try:
            protected.add(latest_link.resolve().name)
        except OSError:
            pass

    candidates: list[tuple[float, Path]] = []
    for entry in wf_root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            if (entry / "chart.html").is_file():
                mtime = (entry / "chart.html").stat().st_mtime
            elif (entry / "seal.json").is_file():
                mtime = (entry / "seal.json").stat().st_mtime
            else:
                mtime = entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        candidates.append((mtime, entry))

    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    kept_names = {entry.name for _m, entry in candidates[: int(keep)]} | protected
    pruned: list[str] = []
    for _m, entry in candidates:
        if entry.name not in kept_names:
            shutil.rmtree(entry, ignore_errors=True)
            pruned.append(entry.name)
    return sorted(pruned)


def forecast_wave(
    project: Project,
    as_of: str = "latest",
    *,
    market_override: pd.DataFrame | None = None,
    sync_first: bool | None = None,
    offline_context: bool = False,
    run_backtest: bool = True,
    training_sessions: int = TRAINING_SESSIONS,
    calibration_sessions: int = CALIBRATION_SESSIONS,
    holdout_sessions: int = HOLDOUT_SESSIONS,
    context_dir: Path | str | None = None,
    retain_forecasts: int | None = 60,
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    context_provider: ContextDataProvider | None = None,
    provider_dir: Path | str | None = None,
    write_sidecar_files: bool = False,
) -> dict[str, Any]:
    """Generate 1-day, 1-week (5d), and 1-month (21d) Elliott Wave forecasts, report, and HTML/SVG chart.

    Executes ``pre_forecast_sync`` as a Stage-0 prerequisite by default (``sync_first=None``)
    so live ``as_of='latest'`` runs and under-covered historical ``as_of`` dates always
    synchronize market and external context data before forecasting. Pass ``sync_first=False``
    (CLI ``--no-sync``) to disable automatic network synchronization explicitly.
    """
    sync_info = pre_forecast_sync(
        project,
        as_of=as_of,
        enabled=sync_first,
        offline_context=offline_context,
        market_override=market_override,
        provider=provider,
        context_provider=context_provider,
        provider_dir=provider_dir,
    )

    if market_override is not None:
        full_market = market_override.reset_index(drop=True)
        market_sha = None
    else:
        from violet_nas_preview_gen.cli import load_market

        market_path = load_market(project)
        full_market = pd.read_parquet(market_path).reset_index(drop=True)
        market_sha = digest(market_path)

    today = exchange_today()
    requested = today if as_of == "latest" else as_of
    dt_date.fromisoformat(requested)
    if market_override is None and requested > today:
        raise ValueError("Requested analysis date has not occurred")

    market = full_market[full_market["date"] <= requested].reset_index(drop=True)
    if market.empty:
        raise ValueError("No market bars available at requested date")
    validate_market_timeline(market, require_monotonic_avail=True, allow_nat_avail=False)

    effective_date = str(market["date"].iloc[-1])
    if as_of == "latest" and market_override is None:
        check_market_staleness(project, effective_date, allow_missing_snapshot=True)
    anchor_close = float(market["close"].iloc[-1])
    anchor_index_close = float(market["index_close"].iloc[-1])
    price_scale = anchor_close / anchor_index_close

    # 1. Context resolution, freshness gate, and causal multi-degree swings & wave counts as of effective_date
    context_mode = "standard"
    context_warning: str | None = None
    if offline_context:
        resolved_ctx: Path | None = project.artifacts / ".offline-empty-context"
        context_mode = "offline_pure_nq"
        context_warning = "离线纯量价降级模式：已显式关闭外部期权/宏观风向标，自动切换至纳指纯量价+波浪模型（nq_pure_wave）。"
    else:
        lock_fn = getattr(_feat_mod, "lock_wave_context_snapshot", resolve_wave_context_dir)
        resolved_ctx = lock_fn(project, context_dir)
        if as_of == "latest" and market_override is None:
            from ..nq_context import check_context_freshness

            freshness = check_context_freshness(market, resolved_ctx)
            if not freshness["fresh"]:
                raise ValueError(
                    f"External NQ context data missing or stale "
                    f"(missing={freshness['missing_sources']}, stale={list(freshness['stale_sources'])}). "
                    f"Run './scripts/sync_nq.sh' (or pass '--sync'), or pass '--offline-context' "
                    f"to degrade explicitly to pure-NQ mode."
                )

    engine, snaps = run_swings(market)
    analyses: dict[str, DegreeAnalysis] = analyze_snapshot(snaps, ordinary_control=False)
    base_features = build_wave_features(market, ordinary_control=False)
    features = build_enriched_wave_features(market, context_dir=resolved_ctx, base_wave=base_features)
    if not bool(features["eligible"].iloc[-1]):
        raise ValueError("Latest bar lacks >= 252 continuous verified contract sessions")
    peer_cache = build_peer_panel_cache(market, horizons=WAVE_HORIZONS, context_dir=resolved_ctx)

    # 2. Future CME target trading dates (+1..+25 sessions) and calendar/lag diagnostics
    future_dates, calendar_source = _future_trading_dates(project, effective_date, count=25)
    calendar_fallback_warning = (
        "交易日历回退提示：未命中 CME 节假日日历元数据，未来到期日按工作日估算，节假日前后请留意实际结算顺延。"
        if calendar_source == "business_day_fallback"
        else None
    )
    latest_completed = ((sync_info or {}).get("session_status") or {}).get("latest_completed_session")
    upstream_lag_warning = (
        f"刚收盘场次（{latest_completed}）上游行情尚在结算宽限期内未入库，本次预判仍基于上一完结场次（{effective_date}）收盘价。"
        if (
            as_of == "latest"
            and market_override is None
            and latest_completed
            and str(latest_completed) > effective_date
        )
        else None
    )

    # 3. Cached or fresh 27-year historical accuracy verification
    backtest_result: dict[str, Any] | None = None
    if run_backtest:
        backtest_result = backtest_wave(
            project,
            market,
            market_sha256=(
                market_sha
                if len(market) == len(full_market) and effective_date == str(full_market["date"].iloc[-1])
                else None
            ),
            as_of=effective_date,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            holdout_sessions=holdout_sessions,
            context_dir=resolved_ctx,
            promote_latest=(as_of == "latest" and market_override is None),
        )

    # 4. Fit exact same causal models as backtest_wave strictly on matured data up to effective_date
    degree_for_horizon = {
        1: ("daily_minor", "daily_intermediate"),
        5: ("daily_intermediate", "daily_minor"),
        21: ("weekly_primary", "daily_major"),
    }
    step_offsets_map = {
        1: (1,),
        5: (1, 3, 5),
        21: (5, 10, 15, 21),
    }

    horizons_out: dict[str, Any] = {}
    last_feat = features.iloc[-1]
    di_primary = analyses["daily_intermediate"].primary

    for h in WAVE_HORIZONS:
        chosen_arm = "nq_macro_wave"
        bt_h: dict[str, Any] | None = None
        if backtest_result is not None:
            bt_h = backtest_result["summary"]["horizons"][str(h)]
            chosen_arm = bt_h["selected_wave_arm"]
        if offline_context and chosen_arm == "nq_macro_wave":
            chosen_arm = "nq_pure_wave"

        sched_fn = getattr(_bt_mod, "predict_scheduled_wave_horizon", None)
        if sched_fn is not None:
            pred_wave = sched_fn(
                market,
                features,
                h,
                chosen_arm,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                fit_intervals=True,
                peer_cache=peer_cache,
                context_dir=resolved_ctx,
                aci_checkpoints=(
                    backtest_result.get("aci_checkpoints") if backtest_result is not None else None
                ),
            )
            pred_freq = sched_fn(
                market,
                features,
                h,
                "frequency",
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                fit_intervals=False,
            )
        else:
            fitted_wave = fit_wave_arm(
                market,
                features,
                h,
                chosen_arm,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                fit_intervals=True,
                _peer_cache=peer_cache,
                context_dir=resolved_ctx,
            )
            fitted_freq = fit_wave_arm(
                market,
                features,
                h,
                "frequency",
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                fit_intervals=False,
            )
            live_aci = (
                warm_nq_aci_for_live_origin(
                    market,
                    features,
                    h,
                    chosen_arm,
                    training_sessions=training_sessions,
                    calibration_sessions=calibration_sessions,
                    peer_cache=peer_cache,
                    context_dir=resolved_ctx,
                )
                if chosen_arm in NQ_WAVE_ARMS
                else None
            )
            pred_wave = predict_wave_arm(fitted_wave, last_feat, anchor_close, aci=live_aci)
            pred_freq = predict_wave_arm(fitted_freq, last_feat, anchor_close)

        direction_median_conflict = bool(pred_wave.get("direction_median_conflict", False))
        sig_zh, sig_tier = (
            ("方向与中轴分歧，先观望", "neutral")
            if direction_median_conflict
            else _signal_label(pred_wave["p_up"])
        )
        primary_deg, secondary_deg = degree_for_horizon[h]
        active_count = analyses[primary_deg].primary
        if active_count.phase == "unresolved":
            active_count = analyses[secondary_deg].primary
        is_wk = primary_deg == "weekly_primary" and active_count.degree == "weekly_primary"

        path = _project_wave_path(
            active_count,
            anchor_close,
            price_scale,
            pred_wave["q10_price"],
            pred_wave["q50_price"],
            pred_wave["q90_price"],
            pred_wave["p_up"],
            step_offsets_map[h],
            effective_date,
            future_dates,
            is_weekly=is_wk,
        )
        analogs = _historical_analogs(market, features, di_primary.phase, di_primary.direction, h)

        bt_compact = None
        barrier_verified: bool | None = None
        selective_verified: bool | None = None
        dev_qualified = (
            bool(bt_h["dev_qualified"])
            if (bt_h is not None and bt_h.get("dev_qualified") is not None)
            else None
        )
        bar_ho: dict[str, Any] = {}
        if bt_h is not None:
            ho_w = bt_h["holdout"][chosen_arm]
            ho_u = bt_h["holdout"]["always_up"]
            ho_f = bt_h["holdout"]["frequency"]
            dev_w = bt_h["development"][chosen_arm]
            holdout_verified = bool(
                ho_w.get("brier") is not None
                and ho_f.get("brier") is not None
                and ho_w["brier"] < ho_f["brier"]
                and ho_w.get("accuracy", 0.0) > ho_u.get("accuracy", 0.0)
            )
            bar_ho = ho_w.get("downside_barrier") or ho_w.get("barrier") or {}
            bar_auc = bar_ho.get("roc_auc")
            bar_br = bar_ho.get("brier")
            bar_base = bar_ho.get("baseline_brier")
            if bar_base is None:
                bar_base = bar_ho.get("base_brier")
            if (
                bar_auc is not None
                and bar_br is not None
                and bar_base is not None
                and math.isfinite(float(bar_auc))
                and math.isfinite(float(bar_br))
                and math.isfinite(float(bar_base))
            ):
                barrier_verified = bool(float(bar_auc) >= 0.55 and float(bar_br) < float(bar_base))
            else:
                barrier_verified = False
            sel50 = ((ho_w.get("selective") or {}).get("buckets") or {}).get("50%") or {}
            sel_gain = sel50.get("gain_vs_always_up")
            if sel_gain is not None and math.isfinite(float(sel_gain)):
                selective_verified = bool(float(sel_gain) > 0.0)
            else:
                selective_verified = False
        else:
            holdout_verified = False
        honesty_note = (
            "实话实说：在过去 2 年真题闭卷测试里，这个周期的波浪判断确实比「闭眼一直猜涨」更准、更稳，可以重点参考。"
            if holdout_verified
            else "实话实说：如果天天都按它猜涨跌，近 2 年整体成绩还没稳定跑赢「闭眼一直猜涨」；所以别把涨跌概率当必中秘籍，重点看它的「到期收盘范围」「剧本切换边界」，以及把握较大的少数日子。"
        )
        if bt_h is not None:
            bt_compact = {
                "selected_arm": chosen_arm,
                "selected_arm_zh": ARM_LABELS_ZH[chosen_arm],
                "dev_qualified": dev_qualified,
                "holdout_verified": holdout_verified,
                "dev_accuracy": _clean_float(dev_w.get("accuracy")),
                "dev_down_recall": _clean_float(dev_w.get("down_recall")),
                "holdout_accuracy": _clean_float(ho_w.get("accuracy")),
                "holdout_always_up_accuracy": _clean_float(ho_u.get("accuracy")),
                "holdout_frequency_accuracy": _clean_float(ho_f.get("accuracy")),
                "holdout_down_recall": _clean_float(ho_w.get("down_recall")),
                "holdout_brier": _clean_float(ho_w.get("brier")),
                "holdout_frequency_brier": _clean_float(ho_f.get("brier")),
                "holdout_interval_coverage_80": _clean_float((ho_w.get("interval") or {}).get("coverage")),
                "holdout_path_low_coverage_90": _clean_float((ho_w.get("interval") or {}).get("path_low_coverage")),
                "holdout_path_low_coverage_80": _clean_float((ho_w.get("interval") or {}).get("path_low_coverage")),
                "holdout_barrier_precision": _clean_float(bar_ho.get("high_risk_precision")),
            }

        target_date = future_dates[h - 1]
        horizons_out[str(h)] = {
            "horizon": h,
            "label": HORIZON_LABELS_ZH[h],
            "target_date": target_date,
            "anchor_degree": active_count.degree,
            "anchor_degree_zh": DEGREE_ZH.get(active_count.degree, active_count.degree),
            "model_arm": chosen_arm,
            "model_arm_zh": ARM_LABELS_ZH[chosen_arm],
            "dev_qualified": dev_qualified,
            "direction_median_conflict": direction_median_conflict,
            "signal_zh": sig_zh,
            "signal_tier": sig_tier,
            "p_up": _clean_float(pred_wave["p_up"]),
            "p_down": _clean_float(pred_wave["p_down"]),
            "frequency_p_up": _clean_float(pred_freq["p_up"]),
            "meta_confidence": _clean_float(pred_wave.get("meta_confidence")),
            "meta_q50": _clean_float(pred_wave.get("meta_q50")),
            "meta_q70": _clean_float(pred_wave.get("meta_q70")),
            "meta_rank_tier": pred_wave.get("meta_rank_tier"),
            "confidence_tier": pred_wave.get("confidence_tier"),
            "selective_action": pred_wave.get("selective_action"),
            "p_downside_breach": _clean_float(pred_wave.get("p_downside_breach")),
            "barrier_stop_return": _clean_float(pred_wave.get("barrier_stop_return")),
            "barrier_stop_price": _clean_float(pred_wave.get("barrier_stop_price")),
            "barrier_target_mode": pred_wave.get("barrier_target_mode"),
            "barrier_moderate_threshold": _clean_float(pred_wave.get("barrier_moderate_threshold")),
            "barrier_elevated_threshold": _clean_float(pred_wave.get("barrier_elevated_threshold")),
            "barrier_cal_precision": _clean_float(pred_wave.get("barrier_cal_precision")),
            "barrier_verified": barrier_verified,
            "selective_verified": selective_verified,
            "q10_price": _clean_float(pred_wave["q10_price"]),
            "q50_price": _clean_float(pred_wave["q50_price"]),
            "q90_price": _clean_float(pred_wave["q90_price"]),
            "q10_return": _clean_float(pred_wave["q10_return"]),
            "q50_return": _clean_float(pred_wave["q50_return"]),
            "q90_return": _clean_float(pred_wave["q90_return"]),
            "path_low_q20_return": _clean_float(pred_wave.get("path_low_q20_return")),
            "path_low_q20_price": _clean_float(pred_wave.get("path_low_q20_price")),
            "invalidation_raw_price": _clean_float(active_count.invalidation_raw_price),
            "invalidation_reason": active_count.invalidation_reason,
            "target_zone_raw": (
                [_clean_float(active_count.target_zone_raw[0]), _clean_float(active_count.target_zone_raw[1])]
                if active_count.target_zone_raw is not None
                else None
            ),
            "projected_path": path,
            "historical_analogs": analogs,
            "backtest": bt_compact,
            "honesty_note": honesty_note,
            "fit_date": pred_wave["fit_date"],
            "latest_label_date": pred_wave["latest_label_date"],
        }

    # 5. Serialize all 4 degrees + highest-severity 5th-wave extension radar
    degrees_out: dict[str, Any] = {}
    top_radar: dict[str, Any] | None = None
    for deg_name in ("daily_minor", "daily_intermediate", "daily_major", "weekly_primary"):
        ana = analyses[deg_name]
        is_wk = deg_name == "weekly_primary"
        cur_idx = snaps[deg_name].bar_index
        pri = _serialize_count(ana.primary, price_scale, cur_idx, future_dates, is_weekly=is_wk)
        alt = (
            _serialize_count(ana.alternate, price_scale, cur_idx, future_dates, is_weekly=is_wk)
            if ana.alternate is not None
            else None
        )
        degrees_out[deg_name] = {
            "degree": deg_name,
            "degree_zh": DEGREE_ZH[deg_name],
            "timeframe": ana.timeframe,
            "log_scale": ana.log_scale,
            "live_direction": int(ana.live.direction),
            "live_extreme_date": ana.live.extreme_date,
            "live_extreme_raw_price": _clean_float(ana.live.extreme_index_price * price_scale)
            if math.isfinite(ana.live.extreme_index_price)
            else None,
            "live_pullback_atr": _clean_float(ana.live.pullback_atr),
            "primary": pri,
            "alternate": alt,
        }
        ext_d = pri["extension_alert"]
        if top_radar is None or ext_d["stage"] > top_radar["stage"]:
            top_radar = {**ext_d, "source_degree": deg_name, "source_degree_zh": DEGREE_ZH[deg_name]}

    latest_vol = float(market["volume"].iloc[-1]) if pd.notna(market["volume"].iloc[-1]) else 0.0
    volume_warning = (
        "最新这一天的成交量交易所还没同步过来（显示为 0），系统已自动跳过成交量判断，不会误报成缩量。"
        if latest_vol <= 0.0
        else None
    )

    run_id = uuid.uuid4().hex[:16]
    out_dir = project.artifacts / "wave-forecasts" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "id": run_id,
        "created_at": now(),
        "requested_as_of": as_of,
        "effective_date": effective_date,
        "contract": str(market["contract"].iloc[-1]) if "contract" in market.columns else None,
        "anchor_close": _clean_float(anchor_close),
        "anchor_index_close": _clean_float(anchor_index_close),
        "price_scale": _clean_float(price_scale),
        "latest_volume": _clean_float(latest_vol),
        "volume_warning": volume_warning,
        "calendar_source": calendar_source,
        "calendar_fallback_warning": calendar_fallback_warning,
        "upstream_lag_warning": upstream_lag_warning,
        "wave_code_sha256": wave_code_digest(),
        "context_fingerprint": _context_fingerprint(resolved_ctx),
        "context_mode": context_mode,
        "context_warning": context_warning,
        "market_sha256": market_sha,
        "sync_info": sync_info,
        "horizons": horizons_out,
        "degrees": degrees_out,
        "fifth_extension_radar": top_radar,
        "strategy_playbooks": None,
        "turning_point_checklist": None,
        "backtest_summary": backtest_result["summary"] if backtest_result is not None else None,
        "backtest_event_stats": backtest_result["event_stats"] if backtest_result is not None else None,
        "backtest_report_path": backtest_result["report_path"] if backtest_result is not None else None,
    }

    playbooks, checklist = _build_strategy_playbooks(anchor_close, horizons_out, degrees_out)
    payload["strategy_playbooks"] = playbooks
    payload["turning_point_checklist"] = checklist

    if as_of == "latest" and market_override is None:
        ledger_status = record_live_forecast(project, payload)
    else:
        ledger_status = {"recorded": False, "reason": "historical_or_override_run"}
    ledger_summary = reconcile_forward_ledger(project, market, as_of_date=effective_date)
    payload["ledger_record_status"] = ledger_status
    payload["forward_ledger_summary"] = ledger_summary

    chart_path = out_dir / "chart.html"
    payload["output_dir"] = str(out_dir)
    payload["chart_path"] = str(chart_path)
    payload["report_path"] = None
    payload["json_path"] = None

    weekly_df = engine.weekly.completed_weeks_frame(include_live=True)
    chart_html = render_html_chart(payload, market, weekly_df)
    chart_path.write_text(chart_html, encoding="utf-8")

    if write_sidecar_files:
        report_md = render_markdown(payload)
        report_path = out_dir / "report.md"
        json_path = out_dir / "forecast.json"
        report_path.write_text(report_md, encoding="utf-8")
        payload["report_path"] = str(report_path)
        payload["json_path"] = str(json_path)
        write_json(json_path, payload)
        write_json(
            out_dir / "seal.json",
            {
                "sealed_at": now(),
                "files": {
                    "forecast.json": digest(json_path),
                    "report.md": digest(report_path),
                    "chart.html": digest(chart_path),
                },
            },
        )
    if as_of == "latest" and market_override is None:
        _promote_wave_symlink(project.artifacts / "wave-forecasts", run_id)
    prune_wave_forecasts(project, keep=retain_forecasts, protect_ids={run_id})
    prune_wave_studies(project, keep=20)
    return payload
