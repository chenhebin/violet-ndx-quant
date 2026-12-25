"""Zero-dependency offline Inspira UI Profitability & Virtual Paper Portfolio Workbench renderer.

Exports self-contained CSS (`.sim-*` namespaced), vanilla ES6 JS (IIFE-wrapped),
header ShimmerPill HTML, and the full interactive workbench section with
server-rendered dual-deck SVG equity + underwater drawdown charts.
"""

from __future__ import annotations

import html
import json
import math
from typing import Any

_DEFAULT_INITIAL_CAPITAL: float = 100_000.0
_DEFAULT_FEATURED_ID: str = "long_only_risk_managed"
_DEFAULT_STRATEGY_ORDER: tuple[str, ...] = (
    "long_only_risk_managed",
    "vol_target_cta",
    "card_discipline",
    "benchmark_bh",
)
_DEFAULT_STRATEGY_META: dict[str, dict[str, Any]] = {
    "long_only_risk_managed": {
        "id": "long_only_risk_managed",
        "label_zh": "方案 A · 顺势跟涨+破位防雷 ★",
        "short_zh": "方案A·顺势防雷",
        "featured": True,
        "color": "#34d399",
        "description_zh": "只买涨不买跌：顺着 1 周看涨信号拿仓位，遇 1 日大跌警报减到半仓躲大坑，止损放在盘中防插针位外侧。",
    },
    "vol_target_cta": {
        "id": "vol_target_cta",
        "label_zh": "方案 B · 按波动大小自动控仓",
        "short_zh": "方案B·按波动控仓",
        "featured": False,
        "color": "#38bdf8",
        "description_zh": "行情平稳时多拿、剧烈震荡时自动缩仓，明确看跌时可轻仓做空对冲，小波动少折腾省手续费。",
    },
    "card_discipline": {
        "id": "card_discipline",
        "label_zh": "方案 C · 照着预测卡片档位做",
        "short_zh": "方案C·照卡片做",
        "featured": False,
        "color": "#fbbf24",
        "description_zh": "一比一照着预测卡片底部的仓位档位与止损参考来操作。",
    },
    "benchmark_bh": {
        "id": "benchmark_bh",
        "label_zh": "对照基准 · 一直满仓死拿不动",
        "short_zh": "对照·一直死拿",
        "featured": False,
        "color": "#94a3b8",
        "description_zh": "第一天开盘全仓买进后一直死拿不动，同样实扣买进手续费滑点与每季度期货换合约成本。",
    },
}

_REGIME_YEAR_LABELS: dict[str, str] = {
    "2008": "2008 金融海啸暴跌",
    "2020": "2020 疫情熔断深V",
    "2022": "2022 暴力加息熊市",
    "2025": "2025 真题第1年",
    "2026": "2026 真题震荡市",
}

_ACTION_LABELS_ZH: dict[str, tuple[str, str]] = {
    "open_long": ("开多建仓", "bull"),
    "add_long": ("顺势加仓", "bull"),
    "trim_long": ("降仓防守", "warn"),
    "open_short": ("开空对冲", "bear"),
    "reverse_long": ("反手转多", "bull"),
    "reverse_short": ("反手转空", "bear"),
    "rebalance": ("调仓再平衡", "info"),
    "reduce": ("降仓防守", "warn"),
    "margin_reduce": ("保证金强减", "warn"),
    "hold": ("维持持仓", "neutral"),
    "flat": ("空仓观望", "neutral"),
    "stay_flat": ("空仓观望", "neutral"),
    "close_flat": ("清仓离场", "warn"),
    "stop_exit": ("盘中止损", "bear"),
    "intraday_stop_flat": ("盘中止损", "bear"),
    "gap_stop": ("跳空止损", "bear"),
    "gap_stop_flat": ("跳空止损", "bear"),
    "roll": ("合约展期", "info"),
}


# ---------------------------------------------------------------------------
# Numeric coercion, formatting, and safe JSON embedding
# ---------------------------------------------------------------------------


def _f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return 0.0 if abs(num) < 1e-12 else num


def _i(value: Any, default: int = 0) -> int:
    num = _f(value)
    if num is None:
        return default
    return int(round(num))


def _sanitize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return str(obj)


def _safe_embed_json(obj: Any) -> str:
    raw = json.dumps(_sanitize_for_json(obj), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "\\u003c!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _fmt_usd(value: Any, *, signed: bool = False, digits: int = 0) -> str:
    num = _f(value)
    if num is None:
        return "—"
    if signed:
        sign = "+" if num > 0 else ("-" if num < 0 else "+")
        return f"{sign}${abs(num):,.{digits}f}"
    if num < 0:
        return f"-${abs(num):,.{digits}f}"
    return f"${num:,.{digits}f}"


def _fmt_compact_usd(value: Any) -> str:
    num = _f(value)
    if num is None:
        return "—"
    a = abs(num)
    prefix = "-$" if num < 0 else "$"
    if a >= 1_000_000:
        return f"{prefix}{a / 1_000_000:.2f}M"
    if a >= 10_000:
        return f"{prefix}{a / 1_000:.0f}k"
    if a >= 1_000:
        return f"{prefix}{a / 1_000:.1f}k"
    return f"{prefix}{a:,.0f}"


def _fmt_pct(value: Any, *, digits: int = 1, signed: bool = False) -> str:
    num = _f(value)
    if num is None:
        return "—"
    pct = num * 100.0
    if abs(pct) < 1e-9:
        pct = 0.0
    if signed:
        return f"{pct:+.{digits}f}%"
    return f"{pct:.{digits}f}%"


def _fmt_dd(value: Any, *, digits: int = 1) -> str:
    num = _f(value)
    if num is None:
        return "—"
    dd = -abs(num) if num != 0.0 else 0.0
    return f"{dd * 100.0:.{digits}f}%"


def _fmt_ratio(value: Any, *, digits: int = 2) -> str:
    num = _f(value)
    if num is None:
        return "—"
    return f"{num:.{digits}f}"


def _fmt_price(value: Any) -> str:
    num = _f(value)
    if num is None:
        return "—"
    return f"{num:,.2f}"


def _tone_of(value: Any) -> str:
    num = _f(value)
    if num is None or abs(num) < 1e-12:
        return "neutral"
    return "bull" if num > 0 else "bear"


def _stance_tone(label: str, weight: float | None) -> str:
    if any(k in label for k in ("止损", "空仓", "防守", "避险", "做空", "看空")):
        return "bear" if (weight is not None and weight < 0) else "warn"
    if any(k in label for k in ("半仓", "轻仓", "观望", "谨慎", "减仓")):
        return "warn"
    if weight is not None:
        if weight > 0.05:
            return "bull"
        if weight < -0.05:
            return "bear"
        return "neutral"
    return "info"


# ---------------------------------------------------------------------------
# Payload resolvers (resilient to missing/partial keys)
# ---------------------------------------------------------------------------


def _resolve_strategy_order(sim_summary: dict[str, Any] | None) -> list[str]:
    if isinstance(sim_summary, dict):
        raw = sim_summary.get("strategy_order")
        if isinstance(raw, (list, tuple)) and raw:
            return [str(s) for s in raw if s]
    return list(_DEFAULT_STRATEGY_ORDER)


def _resolve_strategy_meta(sim_summary: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {k: dict(v) for k, v in _DEFAULT_STRATEGY_META.items()}
    if isinstance(sim_summary, dict) and isinstance(sim_summary.get("strategy_meta"), dict):
        for sid, meta in sim_summary["strategy_meta"].items():
            if isinstance(meta, dict):
                base = dict(merged.get(str(sid), {"id": str(sid), "short_zh": str(sid), "label_zh": str(sid), "color": "#cbd5e1"}))
                base.update(meta)
                merged[str(sid)] = base
    return merged


def _resolve_featured_id(sim_summary: dict[str, Any] | None) -> str:
    if isinstance(sim_summary, dict) and sim_summary.get("featured_strategy_id"):
        return str(sim_summary["featured_strategy_id"])
    return _DEFAULT_FEATURED_ID


def _resolve_cost_block(by_cost: Any, cost_key: str) -> dict[str, Any]:
    if not isinstance(by_cost, dict) or not by_cost:
        return {}
    candidates = [cost_key]
    num = _f(cost_key)
    if num is not None:
        candidates.extend([f"{num:.1f}", f"{num:g}", f"{num:.2f}"])
    for cand in candidates:
        if cand in by_cost and isinstance(by_cost[cand], dict):
            return by_cost[cand]
    first = next(iter(by_cost.values()))
    return first if isinstance(first, dict) else {}


def _resolve_split_block(
    sim_summary: dict[str, Any] | None,
    profile_key: str = "qqq_1x",
    cost_key: str = "1.0",
    split_key: str = "holdout",
) -> dict[str, Any]:
    if not isinstance(sim_summary, dict):
        return {}
    profiles = sim_summary.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        return {}
    prof = profiles.get(profile_key)
    if not isinstance(prof, dict):
        prof = next((v for v in profiles.values() if isinstance(v, dict)), None)
    if not isinstance(prof, dict):
        return {}
    cost_entry = _resolve_cost_block(prof.get("by_cost"), cost_key)
    splits = cost_entry.get("splits") if isinstance(cost_entry, dict) else None
    if not isinstance(splits, dict) or not splits:
        return {}
    sp = splits.get(split_key)
    if isinstance(sp, dict):
        return sp
    for fallback in ("holdout", "full", "development"):
        if isinstance(splits.get(fallback), dict):
            return splits[fallback]
    first = next(iter(splits.values()))
    return first if isinstance(first, dict) else {}


def _resolve_paper_track(paper_portfolio: dict[str, Any] | None, profile_key: str = "qqq_1x") -> dict[str, Any]:
    if not isinstance(paper_portfolio, dict):
        return {}
    tracks = paper_portfolio.get("tracks")
    if not isinstance(tracks, dict) or not tracks:
        return {}
    tr = tracks.get(profile_key)
    if isinstance(tr, dict):
        return tr
    first = next((v for v in tracks.values() if isinstance(v, dict)), None)
    return first if isinstance(first, dict) else {}


def _compute_drawdown_series(equity_vals: list[float | None]) -> list[float | None]:
    out: list[float | None] = []
    peak = 0.0
    for v in equity_vals:
        fv = _f(v)
        if fv is None or fv <= 0.0:
            out.append(None)
            continue
        if fv > peak:
            peak = fv
        dd = (fv / peak - 1.0) if peak > 0.0 else 0.0
        out.append(min(0.0, dd))
    return out


# ---------------------------------------------------------------------------
# Server-rendered dual-deck SVG builder (Equity + Underwater Drawdown)
# ---------------------------------------------------------------------------


def _decimate_indices(n: int, max_points: int = 800) -> list[int]:
    if n <= max_points or max_points < 4:
        return list(range(n))
    step = (n - 1) / float(max_points - 1)
    idxs = sorted({0, n - 1, *(int(round(i * step)) for i in range(max_points))})
    return [i for i in idxs if 0 <= i < n]


def _build_path_d(xs: list[float], ys: list[float | None]) -> str:
    cmds: list[str] = []
    pen_down = False
    for x, y in zip(xs, ys):
        if y is None or not (math.isfinite(x) and math.isfinite(y)):
            pen_down = False
            continue
        cmd = "L" if pen_down else "M"
        cmds.append(f"{cmd}{x:.1f},{y:.1f}")
        pen_down = True
    return " ".join(cmds)


def _build_area_d(xs: list[float], ys: list[float | None], base_y: float) -> str:
    segments: list[str] = []
    cur: list[tuple[float, float]] = []

    def _flush() -> None:
        if len(cur) >= 2:
            pts = " ".join(f"{'M' if idx == 0 else 'L'}{x:.1f},{y:.1f}" for idx, (x, y) in enumerate(cur))
            segments.append(f"{pts} L{cur[-1][0]:.1f},{base_y:.1f} L{cur[0][0]:.1f},{base_y:.1f} Z")
        cur.clear()

    for x, y in zip(xs, ys):
        if y is None or not (math.isfinite(x) and math.isfinite(y)):
            _flush()
        else:
            cur.append((x, y))
    _flush()
    return " ".join(segments)


def _separate_pill_ys(items: list[dict[str, Any]], *, min_gap: float, y_min: float, y_max: float) -> list[dict[str, Any]]:
    ordered = sorted(items, key=lambda d: float(d["true_y"]))
    placed: list[dict[str, Any]] = []
    for item in ordered:
        y = max(y_min, min(y_max, float(item["true_y"])))
        if placed and y - placed[-1]["draw_y"] < min_gap:
            y = placed[-1]["draw_y"] + min_gap
        placed.append({**item, "draw_y": y})
    if placed and placed[-1]["draw_y"] > y_max:
        overflow = placed[-1]["draw_y"] - y_max
        placed[-1]["draw_y"] -= overflow
        for idx in range(len(placed) - 2, -1, -1):
            if placed[idx + 1]["draw_y"] - placed[idx]["draw_y"] < min_gap:
                placed[idx]["draw_y"] = placed[idx + 1]["draw_y"] - min_gap
        if placed[0]["draw_y"] < y_min:
            placed[0]["draw_y"] = y_min
            for idx in range(1, len(placed)):
                placed[idx]["draw_y"] = min(y_max, max(placed[idx]["draw_y"], placed[idx - 1]["draw_y"] + min_gap))
    return placed


def _render_paper_empty_state() -> str:
    return (
        '<div class="sim-empty-chart" data-role="sim-paper-empty">'
        '<div class="sim-empty-badge">每日跟单虚拟账本 · 等待首日开盘结账</div>'
        '<div class="sim-empty-title">虚拟净值曲线将在累计 2 个已成交交易日后自动绘制</div>'
        '<p class="sim-empty-desc">系统已为你准备好 $100,000 起步的虚拟跟单账户，每次盘后跑完预测会自动记下明天的买卖计划；'
        "等第二天真实开盘价出来并扣完手续费和滑点差价后，这里就会自动画出「照着做 vs 一直死拿」的赚钱对比图。</p>"
        "</div>"
    )


def _render_dual_deck_svg(
    *,
    dates: list[str],
    series_list: list[dict[str, Any]],
    initial_capital: float = _DEFAULT_INITIAL_CAPITAL,
    log_scale: bool = False,
) -> str:
    """Render initial viewBox="0 0 1120 390" dual-deck Equity + Underwater Drawdown SVG."""
    w, h = 1120.0, 390.0
    pl, pr = 78.0, 94.0
    plot_w = w - pl - pr
    y_eq_top, y_eq_bot = 18.0, 242.0
    y_dd_top, y_dd_bot = 268.0, 362.0

    n = len(dates)
    if n < 2 or not series_list:
        return _render_paper_empty_state()

    idxs = _decimate_indices(n, max_points=760)
    xs = [pl + (idx / float(max(n - 1, 1))) * plot_w for idx in idxs]

    all_eq: list[float] = []
    all_dd: list[float] = []
    for s in series_list:
        eq_arr = s.get("equity") or []
        dd_arr = s.get("drawdown") or []
        for idx in idxs:
            ev = _f(eq_arr[idx]) if idx < len(eq_arr) else None
            if ev is not None and ev > 0.0:
                all_eq.append(ev)
            dv = _f(dd_arr[idx]) if idx < len(dd_arr) else None
            if dv is not None:
                all_dd.append(min(0.0, -abs(dv) if dv > 0.0 else dv))

    if not all_eq:
        return _render_paper_empty_state()

    if log_scale:
        eq_min_raw = max(1.0, min(all_eq + [initial_capital]))
        eq_max_raw = max(eq_min_raw * 1.05, max(all_eq + [initial_capital]))
        l_min = math.log(eq_min_raw)
        l_max = math.log(eq_max_raw)
        pad = max(0.04, (l_max - l_min) * 0.08)
        lo_s, hi_s = l_min - pad, l_max + pad

        def y_eq_of(val: float | None) -> float | None:
            fv = _f(val)
            if fv is None or fv <= 0.0:
                return None
            ratio = (math.log(max(fv, 1.0)) - lo_s) / max(hi_s - lo_s, 1e-9)
            return y_eq_bot - max(0.0, min(1.0, ratio)) * (y_eq_bot - y_eq_top)

        eq_ticks = [math.exp(lo_s + (hi_s - lo_s) * k / 4.0) for k in range(5)]
    else:
        eq_min_raw = min(all_eq + [initial_capital])
        eq_max_raw = max(all_eq + [initial_capital])
        span = max(eq_max_raw - eq_min_raw, max(initial_capital * 0.04, 1.0))
        lo_e = max(0.0, eq_min_raw - span * 0.08)
        hi_e = eq_max_raw + span * 0.09

        def y_eq_of(val: float | None) -> float | None:
            fv = _f(val)
            if fv is None:
                return None
            ratio = (fv - lo_e) / max(hi_e - lo_e, 1e-9)
            return y_eq_bot - max(0.0, min(1.0, ratio)) * (y_eq_bot - y_eq_top)

        eq_ticks = [lo_e + (hi_e - lo_e) * k / 4.0 for k in range(5)]

    dd_floor = min(-0.05, min(all_dd) * 1.12 if all_dd else -0.10)
    dd_floor = max(-1.0, dd_floor)

    def y_dd_of(val: float | None) -> float | None:
        fv = _f(val)
        if fv is None:
            return None
        dd_v = -abs(fv) if fv > 0.0 else fv
        dd_v = max(dd_floor, min(0.0, dd_v))
        ratio = dd_v / min(dd_floor, -1e-6)
        return y_dd_top + max(0.0, min(1.0, ratio)) * (y_dd_bot - y_dd_top)

    elems: list[str] = [
        "<defs>",
        '<linearGradient id="sim-eq-grad" x1="0" y1="0" x2="0" y2="1">',
        '<stop offset="0%" stop-color="#34d399" stop-opacity="0.24"/>',
        '<stop offset="100%" stop-color="#34d399" stop-opacity="0.01"/>',
        "</linearGradient>",
        '<linearGradient id="sim-dd-bh-grad" x1="0" y1="0" x2="0" y2="1">',
        '<stop offset="0%" stop-color="#fb7185" stop-opacity="0.04"/>',
        '<stop offset="100%" stop-color="#fb7185" stop-opacity="0.22"/>',
        "</linearGradient>",
        '<linearGradient id="sim-dd-feat-grad" x1="0" y1="0" x2="0" y2="1">',
        '<stop offset="0%" stop-color="#34d399" stop-opacity="0.04"/>',
        '<stop offset="100%" stop-color="#34d399" stop-opacity="0.24"/>',
        "</linearGradient>",
        "</defs>",
        # Upper & lower deck frames
        f'<rect x="{pl:.1f}" y="{y_eq_top:.1f}" width="{plot_w:.1f}" height="{y_eq_bot - y_eq_top:.1f}" '
        f'rx="8" fill="rgba(15,23,42,0.46)" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>',
        f'<rect x="{pl:.1f}" y="{y_dd_top:.1f}" width="{plot_w:.1f}" height="{y_dd_bot - y_dd_top:.1f}" '
        f'rx="8" fill="rgba(15,23,42,0.40)" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>',
    ]

    # Upper deck grid & Y labels
    for tv in eq_ticks:
        yt = y_eq_of(tv)
        if yt is None:
            continue
        elems.append(
            f'<line x1="{pl:.1f}" y1="{yt:.1f}" x2="{w - pr:.1f}" y2="{yt:.1f}" '
            f'stroke="rgba(148,163,184,0.10)" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{pl - 8:.1f}" y="{yt + 3.5:.1f}" fill="#94a3b8" font-size="10.5" '
            f'text-anchor="end" class="mono">{html.escape(_fmt_compact_usd(tv))}</text>'
        )

    # $100,000 initial capital baseline (label right-aligned so it never overlaps left curve start)
    y_base = y_eq_of(initial_capital)
    if y_base is not None and y_eq_top <= y_base <= y_eq_bot:
        elems.append(
            f'<line x1="{pl:.1f}" y1="{y_base:.1f}" x2="{w - pr:.1f}" y2="{y_base:.1f}" '
            f'stroke="rgba(148,163,184,0.42)" stroke-dasharray="4,4" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{w - pr - 8:.1f}" y="{max(y_eq_top + 12, y_base - 5):.1f}" fill="#94a3b8" '
            f'font-size="10" text-anchor="end" opacity="0.82">{html.escape(_fmt_compact_usd(initial_capital))} 起步本金线</text>'
        )

    # Lower deck grid & Y labels
    dd_ticks = [0.0, dd_floor * 0.5, dd_floor]
    for dv in dd_ticks:
        yd = y_dd_of(dv)
        if yd is None:
            continue
        elems.append(
            f'<line x1="{pl:.1f}" y1="{yd:.1f}" x2="{w - pr:.1f}" y2="{yd:.1f}" '
            f'stroke="rgba(148,163,184,0.10)" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{pl - 8:.1f}" y="{yd + 3.5:.1f}" fill="#94a3b8" font-size="10.5" '
            f'text-anchor="end" class="mono">{dv * 100.0:.0f}%</text>'
        )

    # Deck captions
    scale_tag = "按翻倍比例看" if log_scale else "普通金额刻度"
    elems.append(
        f'<text x="{pl + 8:.1f}" y="{y_eq_top + 13:.1f}" fill="#cbd5e1" font-size="10.5" '
        f'font-weight="600" opacity="0.88">账上总资产走势（{scale_tag}）</text>'
    )
    elems.append(
        f'<text x="{pl + 8:.1f}" y="{y_dd_top - 7:.1f}" fill="#94a3b8" font-size="10.5" '
        f'font-weight="600">半路从最高点回吐了多少 %（坑越浅越抗跌）</text>'
    )

    # X-axis vertical guides & date labels
    n_xticks = min(6, max(2, n))
    for k in range(n_xticks):
        di = int(round(k * (n - 1) / float(max(n_xticks - 1, 1))))
        xd = pl + (di / float(max(n - 1, 1))) * plot_w
        if 0 < k < n_xticks - 1:
            elems.append(
                f'<line x1="{xd:.1f}" y1="{y_eq_top:.1f}" x2="{xd:.1f}" y2="{y_eq_bot:.1f}" '
                f'stroke="rgba(148,163,184,0.06)" stroke-width="1"/>'
            )
            elems.append(
                f'<line x1="{xd:.1f}" y1="{y_dd_top:.1f}" x2="{xd:.1f}" y2="{y_dd_bot:.1f}" '
                f'stroke="rgba(148,163,184,0.06)" stroke-width="1"/>'
            )
        dt_lbl = str(dates[di])[:10]
        anchor = "start" if k == 0 else ("end" if k == n_xticks - 1 else "middle")
        elems.append(
            f'<text x="{xd:.1f}" y="{h - 9:.1f}" fill="#94a3b8" font-size="10.5" '
            f'text-anchor="{anchor}" class="mono">{html.escape(dt_lbl)}</text>'
        )

    # Draw non-featured first, featured last on top
    ordered_series = sorted(series_list, key=lambda s: (1 if s.get("featured") else 0))

    # Drawdown fills first (benchmark rose, featured emerald)
    for s in ordered_series:
        dd_arr = s.get("drawdown") or []
        ys_dd = [y_dd_of(dd_arr[idx]) if idx < len(dd_arr) else None for idx in idxs]
        if s.get("dashed"):
            area_d = _build_area_d(xs, ys_dd, y_dd_top)
            if area_d:
                elems.append(f'<path d="{area_d}" fill="url(#sim-dd-bh-grad)" stroke="none"/>')
        elif s.get("featured"):
            area_d = _build_area_d(xs, ys_dd, y_dd_top)
            if area_d:
                elems.append(f'<path d="{area_d}" fill="url(#sim-dd-feat-grad)" stroke="none"/>')

    right_pills: list[dict[str, Any]] = []
    for s in ordered_series:
        color = str(s.get("color") or "#34d399")
        is_feat = bool(s.get("featured"))
        is_dashed = bool(s.get("dashed"))
        eq_arr = s.get("equity") or []
        dd_arr = s.get("drawdown") or []
        ys_eq = [y_eq_of(eq_arr[idx]) if idx < len(eq_arr) else None for idx in idxs]
        ys_dd = [y_dd_of(dd_arr[idx]) if idx < len(dd_arr) else None for idx in idxs]

        if is_feat:
            eq_area = _build_area_d(xs, ys_eq, y_eq_bot)
            if eq_area:
                elems.append(f'<path d="{eq_area}" fill="url(#sim-eq-grad)" stroke="none"/>')

        eq_d = _build_path_d(xs, ys_eq)
        dash_attr = ' stroke-dasharray="5,4"' if is_dashed else ""
        sw = "2.4" if is_feat else ("1.6" if is_dashed else "1.8")
        op = "0.98" if is_feat else ("0.82" if is_dashed else "0.88")
        if eq_d:
            elems.append(
                f'<path d="{eq_d}" fill="none" stroke="{html.escape(color)}" '
                f'stroke-width="{sw}"{dash_attr} opacity="{op}" stroke-linejoin="round" stroke-linecap="round"/>'
            )

        dd_d = _build_path_d(xs, ys_dd)
        if dd_d:
            dd_sw = "1.9" if is_feat else "1.35"
            elems.append(
                f'<path d="{dd_d}" fill="none" stroke="{html.escape(color)}" '
                f'stroke-width="{dd_sw}"{dash_attr} opacity="{op}" stroke-linejoin="round" stroke-linecap="round"/>'
            )

        # Last valid equity pill on right axis
        last_val = None
        last_y = None
        for idx in reversed(idxs):
            if idx < len(eq_arr):
                fv = _f(eq_arr[idx])
                if fv is not None:
                    last_val = fv
                    last_y = y_eq_of(fv)
                    break
        if last_val is not None and last_y is not None:
            right_pills.append(
                {
                    "true_y": last_y,
                    "text": _fmt_compact_usd(last_val),
                    "color": color,
                    "featured": is_feat,
                }
            )

    placed_pills = _separate_pill_ys(right_pills, min_gap=20.0, y_min=y_eq_top + 10.0, y_max=y_eq_bot - 10.0)
    pill_w = pr - 12.0
    for pill in placed_pills:
        ty = float(pill["true_y"])
        dy = float(pill["draw_y"])
        col = html.escape(str(pill["color"]))
        if abs(dy - ty) > 1.5:
            elems.append(
                f'<line x1="{w - pr:.1f}" y1="{ty:.1f}" x2="{w - pr + 6:.1f}" y2="{dy:.1f}" '
                f'stroke="{col}" stroke-width="1" opacity="0.65"/>'
            )
        bg = "rgba(6, 78, 59, 0.85)" if pill["featured"] else "rgba(15, 23, 42, 0.90)"
        elems.append(
            f'<rect x="{w - pr + 6:.1f}" y="{dy - 9:.1f}" width="{pill_w:.1f}" height="18" rx="4" '
            f'fill="{bg}" stroke="{col}" stroke-width="0.9"/>'
        )
        elems.append(
            f'<text x="{w - pr + 6 + pill_w / 2.0:.1f}" y="{dy + 3.5:.1f}" fill="#f8fafc" '
            f'font-size="10" font-weight="600" text-anchor="middle" class="mono">{html.escape(str(pill["text"]))}</text>'
        )

    # Crosshair + hover markers + full-height hit overlay
    elems.append(
        f'<line id="sim-equity-svg-xhair" x1="0" y1="{y_eq_top:.1f}" x2="0" y2="{y_dd_bot:.1f}" '
        f'stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1" visibility="hidden"/>'
    )
    elems.append('<g id="sim-equity-svg-dots"></g>')
    elems.append(
        f'<rect id="sim-equity-svg-hit" x="{pl:.1f}" y="{y_eq_top:.1f}" width="{plot_w:.1f}" '
        f'height="{y_dd_bot - y_eq_top:.1f}" fill="transparent" style="cursor:crosshair"/>'
    )

    return (
        f'<svg id="sim-equity-svg" viewBox="0 0 {int(w)} {int(h)}" width="100%" '
        f'role="img" aria-label="模拟净值与水下回撤双层走势图">{"".join(elems)}</svg>'
    )


# ---------------------------------------------------------------------------
# Public Component 1: Header ShimmerPill
# ---------------------------------------------------------------------------


def render_sim_header_pill(
    sim_summary: dict[str, Any] | None,
    paper_portfolio: dict[str, Any] | None,
) -> str:
    """Render the clickable header ShimmerPill anchor linking to #sim-profitability-workbench."""
    if sim_summary is None and paper_portfolio is None:
        return ""

    if isinstance(paper_portfolio, dict) and paper_portfolio.get("has_settled_fills"):
        track = _resolve_paper_track(paper_portfolio, "qqq_1x")
        init_cap = _f(paper_portfolio.get("initial_capital_usd")) or _DEFAULT_INITIAL_CAPITAL
        equity = _f(track.get("equity_usd"))
        if equity is None:
            equity = init_cap
        ret = _f(track.get("total_return"))
        if ret is None:
            ret = (equity / init_cap - 1.0) if init_cap > 0 else 0.0
        fills_n = _i(paper_portfolio.get("settled_fills_count"), 0)
        tone = _tone_of(ret)
        label = f"模拟账户：{_fmt_usd(equity)} ({_fmt_pct(ret, digits=2, signed=True)}) · 已成交 {fills_n} 笔"
        return (
            f'<a href="#sim-profitability-workbench" class="shimmer-pill sim-hdr-pill" data-role="sim-pill">'
            f'<span class="dot-tone tone-bg-{tone}"></span>'
            f'<span class="mono">{html.escape(label)}</span>'
            f"</a>"
        )

    if isinstance(sim_summary, dict) and sim_summary:
        feat_id = _resolve_featured_id(sim_summary)
        split = _resolve_split_block(sim_summary, "qqq_1x", "1.0", "holdout")
        strats = split.get("strategies") if isinstance(split, dict) else None
        feat = strats.get(feat_id) if isinstance(strats, dict) else None
        if not isinstance(feat, dict) and isinstance(strats, dict) and strats:
            feat = next((v for v in strats.values() if isinstance(v, dict)), None)
        init_cap = _f(sim_summary.get("initial_capital_usd")) or _DEFAULT_INITIAL_CAPITAL
        equity = _f((feat or {}).get("ending_equity_usd"))
        ret = _f((feat or {}).get("total_return"))
        if equity is None:
            equity = init_cap * (1.0 + (ret or 0.0))
        if ret is None:
            ret = (equity / init_cap - 1.0) if init_cap > 0 else 0.0
        tone = _tone_of(ret)
        label = f"近2年模拟：{_fmt_usd(equity)} ({_fmt_pct(ret, digits=1, signed=True)})"
        return (
            f'<a href="#sim-profitability-workbench" class="shimmer-pill sim-hdr-pill" data-role="sim-pill">'
            f'<span class="dot-tone tone-bg-{tone}"></span>'
            f'<span class="mono">{html.escape(label)}</span>'
            f"</a>"
        )

    if isinstance(paper_portfolio, dict):
        track = _resolve_paper_track(paper_portfolio, "qqq_1x")
        init_cap = _f(paper_portfolio.get("initial_capital_usd")) or _DEFAULT_INITIAL_CAPITAL
        equity = _f(track.get("equity_usd")) or init_cap
        label = f"模拟账户：{_fmt_usd(equity)} · 待首笔成交"
        return (
            f'<a href="#sim-profitability-workbench" class="shimmer-pill sim-hdr-pill" data-role="sim-pill">'
            f'<span class="dot-tone tone-bg-info"></span>'
            f'<span class="mono">{html.escape(label)}</span>'
            f"</a>"
        )

    return ""


# ---------------------------------------------------------------------------
# Sub-component builders for render_sim_workbench_section
# ---------------------------------------------------------------------------


def _render_controls_html(
    default_profile: str,
    default_split: str,
    default_cost: str,
    sim_summary: dict[str, Any] | None = None,
    paper_portfolio: dict[str, Any] | None = None,
) -> str:
    def _btn(attr: str, val: str, text: str, active: bool) -> str:
        cls = "sim-tab-btn active" if active else "sim-tab-btn"
        sel = "true" if active else "false"
        return (
            f'<button type="button" role="tab" class="{cls}" aria-selected="{sel}" '
            f'{attr}="{html.escape(val)}">{html.escape(text)}</button>'
        )

    profile_tabs = "".join(
        [
            _btn("data-sim-profile", "qqq_1x", "普通1倍买指数 ($100k)", default_profile == "qqq_1x"),
            _btn("data-sim-profile", "mnq_futures", "微型期货 MNQ ($2/点)", default_profile == "mnq_futures"),
        ]
    )
    split_tabs = "".join(
        [
            _btn("data-sim-split", "holdout", "近2年真题实测（最准）", default_split == "holdout"),
            _btn("data-sim-split", "development", "前18年历史老账", default_split == "development"),
            _btn("data-sim-split", "full", "20年完整长跑", default_split == "full"),
            _btn("data-sim-split", "custom", "自选时间段算账", default_split == "custom"),
            _btn("data-sim-split", "paper", "每日跟单虚拟账本", default_split == "paper"),
        ]
    )
    cost_tabs = "".join(
        [
            _btn("data-sim-cost", "1.0", "正常扣费 (1倍)", default_cost == "1.0"),
            _btn("data-sim-cost", "2.0", "从严双倍扣 (2倍)", default_cost == "2.0"),
            _btn("data-sim-cost", "3.0", "极端三倍扣 (3倍)", default_cost == "3.0"),
        ]
    )
    cost_muted = " is-muted" if default_split == "paper" else ""

    min_dt = str((sim_summary or {}).get("data_start") or "")
    max_dt = str((sim_summary or {}).get("data_end") or "")
    sp_def = _resolve_split_block(sim_summary, default_profile, default_cost, default_split) if sim_summary else {}
    cur_start = str((sp_def or {}).get("start_date") or min_dt or "")
    cur_end = str((sp_def or {}).get("end_date") or max_dt or "")
    init_cap = int(
        round(
            _f((sim_summary or {}).get("initial_capital_usd"))
            or _f((paper_portfolio or {}).get("initial_capital_usd"))
            or _DEFAULT_INITIAL_CAPITAL
        )
    )
    min_attr = f' min="{html.escape(min_dt)}"' if min_dt else ""
    max_attr = f' max="{html.escape(max_dt)}"' if max_dt else ""

    quick_btns = "".join(
        f'<button type="button" class="sim-quick-btn" data-sim-quick="{k}">{lbl}</button>'
        for k, lbl in (
            ("1m", "近1个月"),
            ("3m", "近3个月"),
            ("6m", "近半年"),
            ("1y", "近1年"),
            ("ytd", "今年以来"),
            ("2022", "2022大熊市"),
            ("2020", "2020疫情深V"),
            ("reset", "恢复近2年默认"),
        )
    )

    return (
        '<div class="sim-controls" data-role="sim-controls">'
        '<div class="sim-ctrl-group">'
        '<span class="sim-ctrl-lbl">怎么买</span>'
        f'<div class="sim-tabs" role="tablist" aria-label="账户买法切换">{profile_tabs}</div>'
        "</div>"
        '<div class="sim-ctrl-group">'
        '<span class="sim-ctrl-lbl">看哪段账</span>'
        f'<div class="sim-tabs" role="tablist" aria-label="时间段切换">{split_tabs}</div>'
        '<button type="button" class="sim-toggle-btn" aria-pressed="false" data-sim-log-toggle="1">按翻倍比例看图</button>'
        "</div>"
        f'<div class="sim-ctrl-group sim-cost-group{cost_muted}" data-role="sim-cost-group">'
        '<span class="sim-ctrl-lbl">手续费滑点</span>'
        f'<div class="sim-tabs" role="tablist" aria-label="扣费标准切换">{cost_tabs}</div>'
        "</div>"
        '<div class="sim-range-calc" data-role="sim-custom-range-bar">'
        '<div class="sim-range-inputs">'
        '<span class="sim-ctrl-lbl">手动选日期算利润</span>'
        '<label class="sim-input-pill"><span>从</span>'
        f'<input type="date" class="sim-date-input mono" data-role="sim-start-date" value="{html.escape(cur_start)}"{min_attr}{max_attr}>'
        "</label>"
        '<label class="sim-input-pill"><span>到</span>'
        f'<input type="date" class="sim-date-input mono" data-role="sim-end-date" value="{html.escape(cur_end)}"{min_attr}{max_attr}>'
        "</label>"
        '<label class="sim-input-pill"><span>投入本金 $</span>'
        f'<input type="number" class="sim-cap-input mono" data-role="sim-custom-capital" min="100" step="10000" value="{init_cap}">'
        "</label>"
        '<button type="button" class="sim-calc-apply-btn" data-role="sim-apply-range">立即算账</button>'
        "</div>"
        f'<div class="sim-quick-bar" aria-label="快捷时间区间">{quick_btns}</div>'
        "</div>"
        "</div>"
    )


def _render_range_profit_strip_html(
    sim_summary: dict[str, Any] | None,
    profile_key: str,
    split_key: str,
    cost_key: str,
) -> str:
    """Render side-by-side plain-Chinese dollar profit comparison across all 4 strategies for the active range."""
    if not isinstance(sim_summary, dict) or not sim_summary.get("profiles"):
        return '<div class="sim-range-profit-strip" data-role="sim-range-profit-strip" hidden></div>'
    split = _resolve_split_block(sim_summary, profile_key, cost_key, "holdout" if split_key == "paper" else split_key)
    strats = split.get("strategies") if isinstance(split.get("strategies"), dict) else {}
    order = _resolve_strategy_order(sim_summary)
    meta = _resolve_strategy_meta(sim_summary)
    init_cap = _f(sim_summary.get("initial_capital_usd")) or _DEFAULT_INITIAL_CAPITAL
    feat_id = _resolve_featured_id(sim_summary)
    s_dt = html.escape(str(split.get("start_date") or "—"))
    e_dt = html.escape(str(split.get("end_date") or "—"))
    sess = _i(split.get("sessions"), 0)

    tiles: list[str] = []
    for sid in order:
        st = strats.get(sid) if isinstance(strats, dict) else None
        if not isinstance(st, dict):
            continue
        sm = meta.get(sid) or {}
        short = html.escape(str(sm.get("short_zh") or sid))
        col = html.escape(str(sm.get("color") or "#94a3b8"))
        is_sel = sid == feat_id
        sel_cls = " is-selected" if is_sel else ""
        sel_badge = '<span class="sim-sel-tag">当前查看</span>' if is_sel else ""
        eq = _f(st.get("ending_equity_usd"))
        pnl = _f(st.get("net_profit_usd"))
        if pnl is None and eq is not None:
            pnl = eq - init_cap
        ret = _f(st.get("total_return"))
        dd = _f(st.get("max_drawdown"))
        tone = _tone_of(pnl)
        verb = "净赚 " if (pnl is not None and pnl >= 0) else "净亏 "
        pnl_abs_txt = _fmt_usd(abs(pnl) if pnl is not None else None)
        tiles.append(
            f'<div class="sim-profit-tile{sel_cls}" role="button" tabindex="0" '
            f'aria-pressed="{"true" if is_sel else "false"}" style="--tile-accent:{col}" '
            f'data-sim-profit-tile="{html.escape(sid)}" data-sim-select-strategy="{html.escape(sid)}">'
            f'<div class="sim-profit-tile-head">'
            f'<span class="sim-tile-name"><i class="sim-tip-dot" style="background:{col}"></i><b>{short}</b>{sel_badge}</span>'
            f'<span class="sim-help-q" data-sim-tip-sid="{html.escape(sid)}" aria-label="方案详解">?</span>'
            f"</div>"
            f'<div class="sim-profit-tile-val mono sim-tone-{tone}">{verb}{html.escape(pnl_abs_txt)} ({html.escape(_fmt_pct(ret, digits=1, signed=True))})</div>'
            f'<div class="sim-profit-tile-sub mono">期末 {html.escape(_fmt_usd(eq))} · 最大坑 {html.escape(_fmt_dd(dd, digits=1))}</div>'
            "</div>"
        )
    return (
        '<div class="sim-range-profit-strip" data-role="sim-range-profit-strip">'
        '<div class="sim-range-profit-head" data-role="sim-range-profit-head">'
        f'<span>所选时间段算账结果：<b class="mono">{s_dt} → {e_dt}</b>（共 {sess} 个交易日 · 投入本金 <b class="mono">{html.escape(_fmt_usd(init_cap))}</b>）</span>'
        '<span class="sim-scheme-tip-hint">👆 点击任意方案卡片，下方 4 张详细账单与曲线立即同步切换 · 悬停「?」看方案大白话解释</span>'
        "</div>"
        f'<div class="sim-range-profit-grid" data-role="sim-range-profit-grid">{"".join(tiles)}</div>'
        "</div>"
    )


def _render_order_beam_html(paper_portfolio: dict[str, Any] | None, profile_key: str) -> str:
    pp = paper_portfolio if isinstance(paper_portfolio, dict) else {}
    track = _resolve_paper_track(pp, profile_key)
    init_cap = _f(pp.get("initial_capital_usd")) or _DEFAULT_INITIAL_CAPITAL
    equity = _f(track.get("equity_usd"))
    if equity is None:
        equity = init_cap
    cash = _f(track.get("cash_usd"))
    if cash is None:
        cash = equity
    net_pnl = _f(track.get("net_profit_usd"))
    if net_pnl is None:
        net_pnl = equity - init_cap
    tot_ret = _f(track.get("total_return"))
    if tot_ret is None:
        tot_ret = (equity / init_cap - 1.0) if init_cap > 0 else 0.0
    cur_w = _f(track.get("current_weight")) or 0.0
    cur_c = _i(track.get("current_contracts"), 0)
    margin_usd = _f(track.get("margin_used_usd")) or 0.0
    dd_pct = _f(track.get("drawdown_pct")) or 0.0
    fills_n = _i(pp.get("settled_fills_count"), 0)
    has_settled = bool(pp.get("has_settled_fills")) and fills_n > 0

    status_badge = (
        f'<span class="sim-pill sim-pill-bull">已核销成交 {fills_n} 笔</span>'
        if has_settled
        else '<span class="sim-pill sim-pill-info">待首笔实盘运行自动建账</span>'
    )
    ret_tone = _tone_of(tot_ret)
    track_label = "微型期货 MNQ ($2/点)" if profile_key == "mnq_futures" else "普通1倍买指数 ($100k)"
    if profile_key == "mnq_futures":
        pos_meta = (
            f"当前拿着 <b>{cur_c} 手 MNQ</b>（约占 {_fmt_pct(cur_w, digits=0)} 仓位） · "
            f"押的保证金 <b>{_fmt_usd(margin_usd)}</b> · 离最高点回落 {_fmt_dd(dd_pct, digits=2)}"
        )
    else:
        pos_meta = (
            f"当前拿着 <b>{_fmt_pct(cur_w, digits=0)} 仓位</b> · "
            f"账上闲钱 <b>{_fmt_usd(cash)}</b> · 离最高点回落 {_fmt_dd(dd_pct, digits=2)}"
        )

    pending = track.get("pending_order") if isinstance(track.get("pending_order"), dict) else None
    if pending:
        sig_date = html.escape(str(pending.get("signal_date") or "最新收盘"))
        sealed = bool(pending.get("sealed", pp.get("pending_order_sealed")))
        seal_pill = (
            '<span class="sim-pill sim-pill-bull">已锁定记账</span>'
            if sealed
            else '<span class="sim-pill sim-pill-warn">历史复盘预演</span>'
        )
        t_weight = _f(pending.get("target_weight"))
        t_contracts = _i(pending.get("target_contracts_est"), 0)
        stop_px = _f(pending.get("stop_price_raw"))
        stance_zh = str(pending.get("stance_label_zh") or "待信号确认")
        s_tone = _stance_tone(stance_zh, t_weight)
        reason_zh = str(pending.get("reason_zh") or "按今天收盘信号，等明天开盘价一出来就自动照此执行。")

        target_txt = _fmt_pct(t_weight, digits=0) if t_weight is not None else "—"
        if profile_key == "mnq_futures":
            target_txt = f"{target_txt} · 约买 {t_contracts} 手 MNQ"
        stop_txt = _fmt_price(stop_px) if stop_px is not None else "空仓休息（无需止损）"

        order_body = (
            '<div class="sim-beam-head">'
            '<span class="sim-beam-kicker">下个开盘日操作参考</span>'
            '<span class="sim-help-q" data-sim-tip-sid="__next_open_help__" aria-label="说明">?</span>'
            f'<span class="sim-beam-date mono">基于 {sig_date} 收盘算出</span>'
            f"{seal_pill}"
            f'<span class="sim-pill sim-pill-{s_tone}">{html.escape(stance_zh)}</span>'
            "</div>"
            '<div class="sim-beam-metrics">'
            f'<span>下个开盘建议仓位 <b class="mono">{html.escape(target_txt)}</b></span>'
            f'<span>盘中保命止损线（防插针） <b class="mono sim-tone-warn">{html.escape(stop_txt)}</b></span>'
            "</div>"
            f'<div class="sim-beam-reason">{html.escape(reason_zh)}</div>'
        )
    else:
        order_body = (
            '<div class="sim-beam-head">'
            '<span class="sim-beam-kicker">下个开盘日操作参考</span>'
            '<span class="sim-help-q" data-sim-tip-sid="__next_open_help__" aria-label="说明">?</span>'
            '<span class="sim-pill sim-pill-neutral">待出信号</span>'
            "</div>"
            '<div class="sim-beam-reason">还没生成下个开盘日的买卖参考；每次收盘跑完预测后会自动在这里记下建议仓位和保命止损价。</div>'
        )

    return (
        '<div class="sim-order-beam" data-role="sim-order-beam">'
        '<div class="sim-order-beam-inner">'
        '<div class="sim-beam-col sim-beam-acct">'
        '<div class="sim-beam-head">'
        '<span class="sim-beam-kicker">从今往后每日跟单虚拟存折</span>'
        '<span class="sim-help-q" data-sim-tip-sid="__next_open_help__" aria-label="说明">?</span>'
        f'<span class="sim-beam-track">{html.escape(track_label)}</span>'
        f"{status_badge}"
        "</div>"
        '<div class="sim-beam-balance">'
        f'<span class="sim-balance-val mono">{html.escape(_fmt_usd(equity))}</span>'
        f'<span class="sim-balance-ret mono sim-tone-{ret_tone}">'
        f"{html.escape(_fmt_pct(tot_ret, digits=2, signed=True))} ({html.escape(_fmt_usd(net_pnl, signed=True))})"
        "</span>"
        "</div>"
        f'<div class="sim-beam-sub mono">{pos_meta}</div>'
        "</div>"
        f'<div class="sim-beam-col sim-beam-order">{order_body}</div>'
        "</div>"
        "</div>"
    )


def _render_kpi_grid_html(
    sim_summary: dict[str, Any] | None,
    paper_portfolio: dict[str, Any] | None,
    profile_key: str,
    split_key: str,
    cost_key: str,
) -> str:
    feat_id = _resolve_featured_id(sim_summary)
    meta = _resolve_strategy_meta(sim_summary)
    feat_short = str((meta.get(feat_id) or {}).get("short_zh") or "策略A·顺势防雷")
    init_cap = _f((sim_summary or {}).get("initial_capital_usd")) or _f((paper_portfolio or {}).get("initial_capital_usd")) or _DEFAULT_INITIAL_CAPITAL

    if split_key == "paper":
        track = _resolve_paper_track(paper_portfolio, profile_key)
        eq = _f(track.get("equity_usd")) or init_cap
        ret = _f(track.get("total_return"))
        if ret is None:
            ret = (eq / init_cap - 1.0) if init_cap > 0 else 0.0
        net_pnl = _f(track.get("net_profit_usd"))
        if net_pnl is None:
            net_pnl = eq - init_cap
        max_dd = _f(track.get("max_drawdown"))
        cur_dd = _f(track.get("drawdown_pct"))
        costs = _f(track.get("total_costs_usd")) or 0.0
        win_rate = _f(track.get("win_rate"))
        fills_n = _i((paper_portfolio or {}).get("settled_fills_count"), 0)

        c1_val = _fmt_usd(eq)
        c1_pill = _fmt_pct(ret, digits=2, signed=True)
        c1_tone = _tone_of(ret)
        c1_sub = f"净赚亏 {_fmt_usd(net_pnl, signed=True)} · 起步本金 {_fmt_usd(init_cap)}"

        c2_val = f"赚钱天数 {_fmt_pct(win_rate, digits=1)}" if win_rate is not None else "攒够天数后算分"
        c2_pill = f"已记账 {fills_n} 笔"
        c2_sub = "每天按第二天真实开盘价自动结账，一天天攒出真成绩"

        c3_val = f"最多回吐 {_fmt_dd(max_dd if max_dd is not None else cur_dd, digits=2)}"
        c3_pill = f"眼下回落 {_fmt_dd(cur_dd, digits=2)}"
        c3_sub = "实时盯住盘中保命止损线与账户回血进度"

        drag = (costs / init_cap) if init_cap > 0 else 0.0
        c4_val = f"共扣费 {_fmt_usd(costs, digits=2)}"
        c4_pill = f"占本金 {_fmt_pct(drag, digits=2)}"
        c4_sub = "按真实券商手续费、滑点差价和换合约费实扣"
        span_note = f"{feat_short} · 每日跟单虚拟账本"
    else:
        split = _resolve_split_block(sim_summary, profile_key, cost_key, split_key)
        strats = split.get("strategies") if isinstance(split.get("strategies"), dict) else {}
        st = strats.get(feat_id) if isinstance(strats, dict) else None
        if not isinstance(st, dict) and isinstance(strats, dict) and strats:
            st = next((v for v in strats.values() if isinstance(v, dict)), {})
        st = st or {}
        bh = strats.get("benchmark_bh") if isinstance(strats, dict) else {}
        bh = bh if isinstance(bh, dict) else {}

        eq = _f(st.get("ending_equity_usd"))
        ret = _f(st.get("total_return"))
        cagr = _f(st.get("cagr"))
        active_cagr = _f(st.get("active_cagr_vs_bh"))
        sharpe = _f(st.get("sharpe"))
        sortino = _f(st.get("sortino"))
        calmar = _f(st.get("calmar"))
        win_rate = _f(st.get("win_rate"))
        pf = _f(st.get("profit_factor"))
        max_dd = _f(st.get("max_drawdown"))
        bh_dd = _f(bh.get("max_drawdown"))
        uw_days = _i(st.get("max_underwater_days"), 0)
        stop_cnt = _i(st.get("stop_triggers"), 0)
        gap_cnt = _i(st.get("gap_stops"), 0)
        costs = _f(st.get("total_costs_usd"))
        cost_drag = _f(st.get("cost_drag_pct"))
        turnover = _f(st.get("annual_turnover"))
        avg_exp = _f(st.get("avg_exposure"))

        c1_val = _fmt_usd(eq)
        c1_pill = _fmt_pct(ret, digits=1, signed=True)
        c1_tone = _tone_of(ret)
        c1_sub = f"平均每年赚 {_fmt_pct(cagr, digits=1, signed=True)} · 比一直死拿每年 {_fmt_pct(active_cagr, digits=1, signed=True)}"

        c2_val = f"夏普分 {_fmt_ratio(sharpe)}"
        c2_pill = f"抗跌分 {_fmt_ratio(sortino)}"
        c2_sub = f"收益回撤比 {_fmt_ratio(calmar)} · 赚钱天数 {_fmt_pct(win_rate, digits=1)} · 赚亏比 {_fmt_ratio(pf)}"

        c3_val = f"最多回吐 {_fmt_dd(max_dd, digits=1)}"
        c3_pill = f"死拿得跌 {_fmt_dd(bh_dd, digits=1)}"
        gap_tail = f"（跳空 {gap_cnt} 次）" if gap_cnt > 0 else ""
        c3_sub = f"最久熬了 {uw_days} 个交易日回本 · 保命止损救了 {stop_cnt} 次{gap_tail}"

        c4_val = f"共扣费 {_fmt_usd(costs)}"
        c4_pill = f"占本金 {_fmt_pct(cost_drag, digits=2)}"
        turn_s = f"{turnover:.1f}趟" if turnover is not None else "—"
        exp_tail = f" · 平均每天用 {_fmt_pct(avg_exp, digits=0)} 仓位" if avg_exp is not None else ""
        c4_sub = f"一年大约倒手 {turn_s}{exp_tail}"

        s_dt = split.get("start_date") or ""
        e_dt = split.get("end_date") or ""
        sess = _i(split.get("sessions"), 0)
        span_note = f"{feat_short} · {s_dt} ~ {e_dt}（共 {sess} 个交易日）" if s_dt and e_dt else feat_short

    return (
        '<div class="sim-kpi-grid" data-role="sim-kpi-grid">'
        # Card 1
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="equity">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">最后账上剩多少钱</span>'
        f'<span class="sim-pill sim-pill-{c1_tone} mono" data-sim-kpi="total_return">{html.escape(c1_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono" data-sim-kpi="equity">{html.escape(c1_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="equity_sub">{html.escape(c1_sub)}</div>'
        f'<div class="sim-kpi-foot" data-sim-kpi="span_note">{html.escape(span_note)}</div>'
        "</article>"
        # Card 2
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="ratios">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">赚得稳不稳（性价比）</span>'
        f'<span class="sim-pill sim-pill-info mono" data-sim-kpi="sortino">{html.escape(c2_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono" data-sim-kpi="sharpe">{html.escape(c2_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="ratio_sub">{html.escape(c2_sub)}</div>'
        '<div class="sim-kpi-foot">分数越高代表不用坐大过山车也能赚到钱</div>'
        "</article>"
        # Card 3
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="drawdown">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">最惨时最多跌多少</span>'
        f'<span class="sim-pill sim-pill-neutral mono" data-sim-kpi="bh_dd">{html.escape(c3_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono sim-tone-warn" data-sim-kpi="max_dd">{html.escape(c3_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="dd_sub">{html.escape(c3_sub)}</div>'
        '<div class="sim-kpi-foot">半路从账户最高点往下摔的最大坑（坑越浅越拿得住）</div>'
        "</article>"
        # Card 4
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="costs">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">一共交了多少过路费</span>'
        f'<span class="sim-pill sim-pill-warn mono" data-sim-kpi="cost_drag">{html.escape(c4_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono" data-sim-kpi="costs">{html.escape(c4_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="cost_sub">{html.escape(c4_sub)}</div>'
        '<div class="sim-kpi-foot">包含券商佣金 + 买卖滑点差价 + 每季度期货换合约费</div>'
        "</article>"
        "</div>"
    )


def _render_dual_chart_block_html(
    sim_summary: dict[str, Any] | None,
    paper_portfolio: dict[str, Any] | None,
    profile_key: str,
    split_key: str,
    cost_key: str,
) -> str:
    order = _resolve_strategy_order(sim_summary)
    meta = _resolve_strategy_meta(sim_summary)
    feat_id = _resolve_featured_id(sim_summary)
    init_cap = _f((sim_summary or {}).get("initial_capital_usd")) or _f((paper_portfolio or {}).get("initial_capital_usd")) or _DEFAULT_INITIAL_CAPITAL

    legend_btns: list[str] = []
    for sid in order:
        sm = meta.get(sid) or {}
        col = str(sm.get("color") or "#94a3b8")
        short = str(sm.get("short_zh") or sid)
        is_feat = sid == feat_id or bool(sm.get("featured"))
        is_dashed = sid == "benchmark_bh"
        star = " ★" if is_feat and "★" not in short else ""
        swatch_cls = "sim-swatch sim-swatch-dashed" if is_dashed else "sim-swatch"
        legend_btns.append(
            f'<button type="button" class="sim-legend-btn active" aria-pressed="true" '
            f'data-sim-strategy="{html.escape(sid)}" data-sim-tip-sid="{html.escape(sid)}">'
            f'<span class="{swatch_cls}" style="--sim-sw:{html.escape(col)}"></span>'
            f"<span>{html.escape(short + star)}</span>"
            f'<span class="sim-help-q">?</span>'
            f"</button>"
        )

    dates: list[str] = []
    series_list: list[dict[str, Any]] = []
    if split_key == "paper":
        track = _resolve_paper_track(paper_portfolio, profile_key)
        curves = track.get("curves") if isinstance(track.get("curves"), dict) else {}
        dates = [str(d) for d in (curves.get("dates") or [])]
        eq = curves.get("equity") or []
        dd = curves.get("drawdown") or _compute_drawdown_series(eq)
        bh_eq = curves.get("benchmark_equity") or []
        bh_dd = curves.get("benchmark_drawdown") or _compute_drawdown_series(bh_eq)
        if len(dates) >= 2:
            series_list.append(
                {
                    "id": feat_id,
                    "short_zh": "策略A·实盘虚拟账户",
                    "color": "#34d399",
                    "featured": True,
                    "dashed": False,
                    "equity": eq,
                    "drawdown": dd,
                }
            )
            if len(bh_eq) >= 2:
                series_list.append(
                    {
                        "id": "benchmark_bh",
                        "short_zh": "基准·买入持有",
                        "color": "#94a3b8",
                        "featured": False,
                        "dashed": True,
                        "equity": bh_eq,
                        "drawdown": bh_dd,
                    }
                )
    else:
        split = _resolve_split_block(sim_summary, profile_key, cost_key, split_key)
        curves = split.get("curves") if isinstance(split.get("curves"), dict) else {}
        dates = [str(d) for d in (curves.get("dates") or [])]
        strat_curves = curves.get("strategies") if isinstance(curves.get("strategies"), dict) else {}
        for sid in order:
            sc = strat_curves.get(sid)
            if not isinstance(sc, dict):
                continue
            sm = meta.get(sid) or {}
            eq = sc.get("equity") or []
            dd = sc.get("drawdown") or _compute_drawdown_series(eq)
            series_list.append(
                {
                    "id": sid,
                    "short_zh": str(sm.get("short_zh") or sid),
                    "color": str(sm.get("color") or "#94a3b8"),
                    "featured": sid == feat_id or bool(sm.get("featured")),
                    "dashed": sid == "benchmark_bh",
                    "equity": eq,
                    "drawdown": dd,
                }
            )

    svg_html = _render_dual_deck_svg(
        dates=dates,
        series_list=series_list,
        initial_capital=init_cap,
        log_scale=False,
    )

    return (
        '<div class="sim-chart-card" data-role="sim-dual-chart">'
        '<div class="sim-legend-bar" data-role="sim-legend">'
        f'<div class="sim-legend-items">{"".join(legend_btns)}</div>'
        '<span class="sim-legend-hint">点按钮可隐藏/显示某条线 · 鼠标移到图上看当天剩多少钱、最多回吐多少</span>'
        "</div>"
        f'<div class="sim-chart-stage" id="sim-chart-stage">{svg_html}</div>'
        "</div>"
    )


def _render_yearly_table_rows(
    sim_summary: dict[str, Any] | None,
    profile_key: str,
    cost_key: str,
    split_key: str,
    order: list[str],
) -> str:
    effective_split = "holdout" if split_key == "paper" else split_key
    split = _resolve_split_block(sim_summary, profile_key, cost_key, effective_split)
    yearly = split.get("yearly") if isinstance(split.get("yearly"), list) else []
    if not yearly:
        colspan = 2 + len(order)
        return f'<tr><td colspan="{colspan}" class="sim-empty-td">当前窗口暂无分年度归因数据。</td></tr>'

    rows: list[str] = []
    for entry in yearly:
        if not isinstance(entry, dict):
            continue
        yr = str(entry.get("year") or "—")
        sess = _i(entry.get("sessions"), 0)
        is_focus = bool(entry.get("is_regime_focus")) or yr in _REGIME_YEAR_LABELS
        badge_txt = _REGIME_YEAR_LABELS.get(yr, "焦点行情" if is_focus else "")
        badge_html = f'<span class="sim-regime-badge">{html.escape(badge_txt)}</span>' if badge_txt else ""
        row_cls = ' class="sim-regime-row"' if is_focus else ""
        s_map = entry.get("strategies") if isinstance(entry.get("strategies"), dict) else {}

        cells = [
            f'<td class="mono sim-yr-cell"><b>{html.escape(yr)}</b>{badge_html}</td>',
            f'<td class="mono sim-muted-td">{sess}</td>',
        ]
        for sid in order:
            st = s_map.get(sid) if isinstance(s_map, dict) else None
            if not isinstance(st, dict):
                cells.append('<td class="mono sim-muted-td">—</td>')
                continue
            r_val = _f(st.get("return"))
            dd_val = _f(st.get("max_drawdown"))
            tone = _tone_of(r_val)
            cells.append(
                f'<td class="mono">'
                f'<span class="sim-tone-{tone}">{html.escape(_fmt_pct(r_val, digits=1, signed=True))}</span>'
                f'<span class="sim-cell-dd">最大坑 {html.escape(_fmt_dd(dd_val, digits=1))}</span>'
                f"</td>"
            )
        rows.append(f"<tr{row_cls}>{''.join(cells)}</tr>")
    return "".join(rows)


def _render_fills_table_rows(paper_portfolio: dict[str, Any] | None, profile_key: str) -> str:
    track = _resolve_paper_track(paper_portfolio, profile_key)
    fills = track.get("recent_fills") if isinstance(track.get("recent_fills"), list) else []
    if not fills:
        return (
            '<tr><td colspan="9" class="sim-empty-td">'
            "暂无已核销实盘虚拟成交 — 首个次日开盘撮合完成后将自动记录于此。"
            "</td></tr>"
        )

    latest = sorted(
        (f for f in fills if isinstance(f, dict)),
        key=lambda item: str(item.get("exec_date") or ""),
        reverse=True,
    )[:10]
    rows: list[str] = []
    for item in latest:
        exec_dt = html.escape(str(item.get("exec_date") or "—"))
        sig_dt = html.escape(str(item.get("signal_date") or "—"))
        raw_act = str(item.get("action") or "hold")
        act_lbl, act_tone = _ACTION_LABELS_ZH.get(raw_act, (raw_act, "neutral"))
        if item.get("gap_stop"):
            act_lbl, act_tone = "跳空止损", "bear"
        elif item.get("stop_triggered"):
            act_lbl, act_tone = "盘中止损", "bear"

        open_px = _f(item.get("exec_open_raw") if "exec_open_raw" in item else item.get("open_price"))
        close_px = _f(item.get("exec_close_raw") if "exec_close_raw" in item else item.get("close_price"))
        px_txt = f"{_fmt_price(open_px)} / {_fmt_price(close_px)}"

        if profile_key == "mnq_futures":
            p_c = _i(item.get("prev_contracts"), 0)
            e_c = _i(item.get("end_contracts", item.get("open_contracts")), 0)
            e_w = _f(item.get("end_weight"))
            pos_txt = f"{p_c}手 → {e_c}手" + (f" ({_fmt_pct(e_w, digits=0)})" if e_w is not None else "")
        else:
            p_w = _f(item.get("prev_weight"))
            e_w = _f(item.get("end_weight", item.get("open_target_weight")))
            pos_txt = f"{_fmt_pct(p_w, digits=0)} → {_fmt_pct(e_w, digits=0)}"

        cost_v = _f(item.get("total_cost_usd"))
        pnl_v = _f(item.get("net_pnl_usd"))
        pnl_tone = _tone_of(pnl_v)
        st_after = item.get("state_after") if isinstance(item.get("state_after"), dict) else {}
        eq_after = _f(item.get("ending_equity_usd") if "ending_equity_usd" in item else st_after.get("equity_usd"))
        note = html.escape(str(item.get("note_zh") or "—"))

        rows.append(
            "<tr>"
            f'<td class="mono">{exec_dt}</td>'
            f'<td class="mono sim-muted-td">{sig_dt}</td>'
            f'<td><span class="sim-pill sim-pill-{act_tone}">{html.escape(act_lbl)}</span></td>'
            f'<td class="mono">{html.escape(px_txt)}</td>'
            f'<td class="mono">{html.escape(pos_txt)}</td>'
            f'<td class="mono sim-muted-td">{html.escape(_fmt_usd(cost_v, digits=2))}</td>'
            f'<td class="mono sim-tone-{pnl_tone}">{html.escape(_fmt_usd(pnl_v, signed=True, digits=2))}</td>'
            f'<td class="mono"><b>{html.escape(_fmt_usd(eq_after, digits=0))}</b></td>'
            f'<td class="sim-note-td">{note}</td>'
            "</tr>"
        )
    return "".join(rows)


def _render_attribution_drawer_html(
    sim_summary: dict[str, Any] | None,
    paper_portfolio: dict[str, Any] | None,
    profile_key: str,
    split_key: str,
    cost_key: str,
) -> str:
    order = _resolve_strategy_order(sim_summary)
    meta = _resolve_strategy_meta(sim_summary)
    yearly_headers = "".join(
        f'<th data-sim-tip-sid="{html.escape(sid)}" style="cursor:help">'
        f'<span class="sim-th-dot" style="background:{html.escape(str((meta.get(sid) or {}).get("color") or "#94a3b8"))}"></span>'
        f'{html.escape(str((meta.get(sid) or {}).get("short_zh") or sid))} <span class="sim-help-q">?</span></th>'
        for sid in order
    )
    yearly_rows = _render_yearly_table_rows(sim_summary, profile_key, cost_key, split_key, order)
    fills_rows = _render_fills_table_rows(paper_portfolio, profile_key)

    fills_n = _i((paper_portfolio or {}).get("settled_fills_count"), 0)
    eff_split = _resolve_split_block(sim_summary, profile_key, cost_key, "holdout" if split_key == "paper" else split_key)
    yr_count = len(eff_split.get("yearly") or []) if isinstance(eff_split, dict) else 0

    return (
        '<details class="sim-drawer" data-role="sim-attribution-drawer">'
        "<summary>"
        '<span class="sim-drawer-title">每一年赚多少跌多少（含 2008 / 2020 / 2022 大暴跌考验） · 最近 10 笔虚拟买卖账单</span>'
        f'<span class="sim-drawer-meta mono" data-role="sim-drawer-meta">'
        f"共 {yr_count} 年明细 · 实盘虚拟成交 {fills_n} 笔"
        "</span>"
        "</summary>"
        '<div class="sim-drawer-body">'
        '<div class="sim-subsec">'
        '<div class="sim-subsec-head">'
        "<h3>每一年分别赚多少、最多跌多少</h3>"
        '<span class="sim-subsec-hint">一眼看清牛市跟不跟得上、遇到金融危机和加息熊市能不能少亏钱</span>'
        "</div>"
        '<div class="sim-tbl-wrap">'
        '<table class="sim-tbl" data-role="sim-yearly-table">'
        f"<thead><tr><th>年份 / 当年行情</th><th>交易日</th>{yearly_headers}</tr></thead>"
        f'<tbody id="sim-yearly-tbody">{yearly_rows}</tbody>'
        "</table>"
        "</div>"
        "</div>"
        '<div class="sim-subsec">'
        '<div class="sim-subsec-head">'
        "<h3>最近 10 笔虚拟账户买卖账单</h3>"
        '<span class="sim-subsec-hint">每天预测完自动记下明天计划，第二天开盘价一出来就自动按真行情结账</span>'
        "</div>"
        '<div class="sim-tbl-wrap">'
        '<table class="sim-tbl" data-role="sim-fills-table">'
        "<thead><tr>"
        "<th>成交日</th><th>信号日</th><th>当天动作</th><th>开 / 收盘价</th>"
        "<th>仓位变化</th><th>扣的手续费差价</th><th>当天净赚亏</th><th>收盘账上总钱数</th><th>大白话说明</th>"
        "</tr></thead>"
        f'<tbody id="sim-fills-tbody">{fills_rows}</tbody>'
        "</table>"
        "</div>"
        "</div>"
        '<p class="sim-footnote">'
        "算账铁律（绝不注水）：一律按今天收盘出信号、明天开盘价才成交；期货每季度换合约产生的假跳空已全部剔除；前 18 年老账与近 2 年真题严格分开单算。所有结果仅供模拟参考，不构成投资建议。"
        "</p>"
        "</div>"
        "</details>"
    )


# ---------------------------------------------------------------------------
# Public Component 2: Full Workbench Section
# ---------------------------------------------------------------------------


def render_sim_workbench_section(
    sim_summary: dict[str, Any] | None,
    paper_portfolio: dict[str, Any] | None,
) -> str:
    """Render the complete offline Profitability & Virtual Paper Portfolio Workbench section."""
    if sim_summary is None and paper_portfolio is None:
        return ""

    default_profile = "qqq_1x"
    default_split = "holdout" if isinstance(sim_summary, dict) and sim_summary.get("profiles") else "paper"
    default_cost = "1.0"

    study_span = ""
    if isinstance(sim_summary, dict) and sim_summary.get("data_start") and sim_summary.get("data_end"):
        dev_n = _i(sim_summary.get("dev_sessions"), 0)
        ho_n = _i(sim_summary.get("holdout_sessions"), 0)
        study_span = (
            f'<span class="sim-pill sim-pill-info mono">'
            f'{html.escape(str(sim_summary["data_start"]))} ~ {html.escape(str(sim_summary["data_end"]))}'
            f" · 已追平最新完结日（前18年老账 {dev_n}天 / 近2年真题 {ho_n}天）</span>"
        )

    embedded_payload = {
        "sim_summary": sim_summary,
        "paper_portfolio": paper_portfolio,
        "default_state": {
            "profile": default_profile,
            "split": default_split,
            "cost": default_cost,
            "log_scale": False,
        },
    }
    safe_json = _safe_embed_json(embedded_payload)

    controls_html = _render_controls_html(default_profile, default_split, default_cost, sim_summary, paper_portfolio)
    range_profit_html = _render_range_profit_strip_html(sim_summary, default_profile, default_split, default_cost)
    order_beam_html = _render_order_beam_html(paper_portfolio, default_profile)
    kpi_grid_html = _render_kpi_grid_html(sim_summary, paper_portfolio, default_profile, default_split, default_cost)
    dual_chart_html = _render_dual_chart_block_html(sim_summary, paper_portfolio, default_profile, default_split, default_cost)
    drawer_html = _render_attribution_drawer_html(sim_summary, paper_portfolio, default_profile, default_split, default_cost)

    return (
        '<section id="sim-profitability-workbench" class="glass-panel sim-workbench" '
        'aria-label="模拟盈利能力与虚拟账户工作台" data-role="sim-workbench">'
        '<div class="sim-sec-head">'
        "<div>"
        '<div class="sim-title-row">'
        "<h2>假如拿 10 万美金照着做，能赚多少钱？（模拟账本工作台）</h2>"
        f"{study_span}"
        "</div>"
        '<p class="sim-sec-sub">严格按「今天收盘出信号 → 明天开盘价才买进卖出」老实记账，每次买卖的手续费、滑点差价、每季度期货换合约费全都扣干净了，支持普通 1 倍买指数和微型期货双账本随时切换。</p>'
        "</div>"
        "</div>"
        f"{controls_html}"
        f"{range_profit_html}"
        f"{kpi_grid_html}"
        f"{dual_chart_html}"
        f"{order_beam_html}"
        f"{drawer_html}"
        '<div id="sim-tooltip" class="sim-tooltip" role="status" aria-live="polite"></div>'
        f'<script type="application/json" id="sim-workbench-data" data-role="sim-json">{safe_json}</script>'
        "</section>"
    )


# ---------------------------------------------------------------------------
# Self-contained Inspira UI CSS (.sim-* namespaced, 100% offline)
# ---------------------------------------------------------------------------

SIM_WORKBENCH_CSS: str = """
  @keyframes simBorderBeamSpin {
    from { transform: translate(-50%, -50%) rotate(0deg); }
    to { transform: translate(-50%, -50%) rotate(360deg); }
  }
  @keyframes simShimmerSweep {
    0% { background-position: -180% 0; }
    100% { background-position: 180% 0; }
  }
  .sim-hdr-pill {
    text-decoration: none;
    cursor: pointer;
    transition: border-color 0.2s ease, transform 0.2s ease, color 0.2s ease;
  }
  .sim-hdr-pill:hover {
    border-color: rgba(52, 211, 153, 0.45);
    color: #f8fafc;
    transform: translateY(-1px);
  }
  .sim-workbench {
    position: relative;
    background: var(--surface, rgba(10, 17, 32, 0.78));
    border: 1px solid var(--border, rgba(148, 163, 184, 0.14));
    border-radius: 18px;
    padding: 22px 24px 20px;
    margin-bottom: 18px;
    backdrop-filter: blur(14px);
    color: var(--text, #f1f5f9);
  }
  .sim-sec-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 14px;
  }
  .sim-title-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px 10px;
  }
  .sim-workbench h2 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #f8fafc;
  }
  .sim-sec-sub {
    margin: 4px 0 0;
    font-size: 12px;
    color: var(--muted, #94a3b8);
    line-height: 1.45;
  }
  .sim-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.24);
    white-space: nowrap;
  }
  .sim-pill-bull {
    color: #a7f3d0;
    background: rgba(16, 185, 129, 0.14);
    border-color: rgba(52, 211, 153, 0.35);
  }
  .sim-pill-bear {
    color: #fecdd3;
    background: rgba(244, 63, 94, 0.14);
    border-color: rgba(251, 113, 133, 0.36);
  }
  .sim-pill-warn {
    color: #fde68a;
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(251, 191, 36, 0.35);
  }
  .sim-pill-info {
    color: #bae6fd;
    background: rgba(56, 189, 248, 0.14);
    border-color: rgba(56, 189, 248, 0.35);
  }
  .sim-pill-neutral {
    color: #cbd5e1;
    background: rgba(148, 163, 184, 0.12);
    border-color: rgba(148, 163, 184, 0.26);
  }
  .sim-tone-bull { color: var(--bull, #34d399); }
  .sim-tone-bear { color: var(--bear, #fb7185); }
  .sim-tone-warn { color: var(--warn, #fbbf24); }
  .sim-tone-info { color: var(--info, #38bdf8); }
  .sim-tone-neutral { color: #cbd5e1; }
  /* Component A: AnimatedTabs Control Matrix */
  .sim-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 14px;
    margin-bottom: 14px;
    padding: 10px 12px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.56);
    border: 1px solid rgba(148, 163, 184, 0.12);
  }
  .sim-ctrl-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
  }
  .sim-ctrl-group.is-muted {
    opacity: 0.45;
  }
  .sim-ctrl-lbl {
    font-size: 11px;
    font-weight: 600;
    color: var(--dim, #64748b);
    letter-spacing: 0.02em;
  }
  .sim-tabs {
    display: inline-flex;
    flex-wrap: wrap;
    padding: 3px;
    border-radius: 10px;
    background: rgba(6, 11, 23, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.14);
    gap: 3px;
  }
  .sim-tab-btn {
    border: none;
    background: transparent;
    color: var(--muted, #94a3b8);
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 7px;
    cursor: pointer;
    transition: color 0.18s ease, background 0.22s ease, box-shadow 0.22s ease, transform 0.15s ease;
  }
  .sim-tab-btn:hover { color: #f8fafc; }
  .sim-tab-btn.active {
    color: #f8fafc;
    background: linear-gradient(135deg, rgba(52, 211, 153, 0.22), rgba(56, 189, 248, 0.26));
    box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.42), 0 4px 12px -6px rgba(34, 211, 238, 0.5);
  }
  .sim-toggle-btn {
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(15, 23, 42, 0.72);
    color: var(--muted, #94a3b8);
    font-size: 11.5px;
    font-weight: 600;
    padding: 6px 10px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.2s ease;
  }
  .sim-toggle-btn:hover { color: #f8fafc; border-color: rgba(56, 189, 248, 0.4); }
  .sim-toggle-btn.active {
    color: #67e8f9;
    background: rgba(34, 211, 238, 0.14);
    border-color: rgba(34, 211, 238, 0.45);
  }
  .sim-range-calc {
    width: 100%;
    padding-top: 9px;
    margin-top: 2px;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px 12px;
  }
  .sim-range-inputs {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
  }
  .sim-input-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 8px;
    border-radius: 8px;
    background: rgba(6, 11, 23, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.20);
    font-size: 11.5px;
    color: var(--muted, #94a3b8);
  }
  .sim-input-pill:focus-within {
    border-color: rgba(56, 189, 248, 0.55);
  }
  .sim-date-input,
  .sim-cap-input {
    background: transparent;
    border: 0;
    color: #f8fafc;
    font-size: 12px;
    outline: none;
    color-scheme: dark;
  }
  .sim-cap-input { width: 86px; }
  .sim-calc-apply-btn {
    border: 1px solid rgba(52, 211, 153, 0.42);
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.22), rgba(56, 189, 248, 0.22));
    color: #ecfdf5;
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.18s ease;
  }
  .sim-calc-apply-btn:hover {
    border-color: rgba(52, 211, 153, 0.72);
    transform: translateY(-1px);
  }
  .sim-quick-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
  }
  .sim-quick-btn {
    border: 1px solid rgba(148, 163, 184, 0.18);
    background: rgba(15, 23, 42, 0.65);
    color: #cbd5e1;
    font-size: 11px;
    padding: 4px 8px;
    border-radius: 999px;
    cursor: pointer;
    transition: all 0.16s ease;
  }
  .sim-quick-btn:hover,
  .sim-quick-btn.active {
    color: #bae6fd;
    border-color: rgba(56, 189, 248, 0.48);
    background: rgba(14, 116, 144, 0.25);
  }
  .sim-range-profit-strip {
    border-radius: 12px;
    padding: 10px 13px;
    margin-bottom: 14px;
    background: rgba(10, 19, 36, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.18);
  }
  .sim-range-profit-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px 10px;
    font-size: 12px;
    color: #cbd5e1;
    margin-bottom: 8px;
  }
  .sim-range-profit-head b { color: #f8fafc; }
  .sim-range-warn { color: #fde68a; font-size: 11.5px; }
  .sim-range-profit-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 880px) {
    .sim-range-profit-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .sim-scheme-tip-hint {
    font-size: 11.5px;
    color: #7dd3fc;
  }
  .sim-profit-tile {
    padding: 11px 14px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    display: flex;
    flex-direction: column;
    gap: 5px;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.18s ease, transform 0.18s ease, background 0.18s ease, box-shadow 0.18s ease;
  }
  .sim-profit-tile:hover {
    border-color: rgba(56, 189, 248, 0.48);
    background: rgba(15, 27, 48, 0.90);
    transform: translateY(-1px);
  }
  .sim-profit-tile.is-selected {
    border-color: var(--tile-accent, #34d399);
    background: linear-gradient(145deg, rgba(15, 29, 52, 0.95), rgba(10, 20, 38, 0.92));
    box-shadow: 0 0 0 1px var(--tile-accent, #34d399), 0 10px 24px -14px rgba(56, 189, 248, 0.55);
  }
  .sim-sel-tag {
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 999px;
    color: #030712;
    background: var(--tile-accent, #34d399);
    margin-left: 2px;
  }
  .sim-profit-tile-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 12px;
    color: #e2e8f0;
  }
  .sim-tile-name {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .sim-profit-tile-val {
    font-size: 15px;
    font-weight: 700;
  }
  .sim-profit-tile-sub {
    font-size: 11.5px;
    color: var(--muted, #94a3b8);
  }
  .sim-help-q {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    color: #bae6fd;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.36);
    flex: none;
  }
  .sim-scheme-tip {
    max-width: 390px;
    line-height: 1.55;
  }
  .sim-scheme-tip-title {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 13px;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 6px;
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  }
  .sim-scheme-tip-one {
    font-size: 12px;
    color: #a7f3d0;
    margin-bottom: 6px;
    font-weight: 600;
  }
  .sim-scheme-tip-list {
    margin: 0 0 6px;
    padding-left: 16px;
    font-size: 11.5px;
    color: #e2e8f0;
  }
  .sim-scheme-tip-list li { margin-bottom: 3px; }
  .sim-scheme-tip-fit {
    font-size: 11px;
    color: #93c5fd;
    background: rgba(30, 58, 138, 0.28);
    border-radius: 6px;
    padding: 4px 8px;
  }
  /* Component B: BorderBeam Virtual Account & Next-Open Order Strip */
  .sim-order-beam {
    position: relative;
    border-radius: 14px;
    padding: 1.5px;
    overflow: hidden;
    background: rgba(56, 189, 248, 0.16);
    margin-bottom: 14px;
    box-shadow: 0 10px 28px -18px rgba(56, 189, 248, 0.45);
  }
  .sim-order-beam::before {
    content: "";
    position: absolute;
    top: 50%;
    left: 50%;
    width: 240%;
    aspect-ratio: 1 / 1;
    background: conic-gradient(
      from 0deg,
      transparent 0deg 255deg,
      rgba(52, 211, 153, 0.78) 292deg,
      rgba(56, 189, 248, 0.92) 326deg,
      rgba(129, 140, 248, 0.85) 348deg,
      transparent 360deg
    );
    animation: simBorderBeamSpin 7.5s linear infinite;
    pointer-events: none;
  }
  .sim-order-beam-inner {
    position: relative;
    z-index: 1;
    border-radius: 12.5px;
    background: linear-gradient(135deg, rgba(7, 13, 27, 0.96), rgba(11, 20, 38, 0.94));
    padding: 13px 16px;
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr);
    gap: 12px 18px;
    align-items: center;
  }
  .sim-beam-col {
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  .sim-beam-order {
    padding-left: 16px;
    border-left: 1px solid rgba(148, 163, 184, 0.14);
  }
  .sim-beam-head {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px 8px;
  }
  .sim-beam-kicker {
    font-size: 12px;
    font-weight: 700;
    color: #f8fafc;
  }
  .sim-beam-track,
  .sim-beam-date {
    font-size: 11px;
    color: var(--muted, #94a3b8);
  }
  .sim-beam-balance {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 6px 10px;
  }
  .sim-balance-val {
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
  }
  .sim-balance-ret {
    font-size: 12.5px;
    font-weight: 600;
  }
  .sim-beam-sub {
    font-size: 11.5px;
    color: var(--muted, #94a3b8);
    line-height: 1.45;
  }
  .sim-beam-sub b { color: #e2e8f0; }
  .sim-beam-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    font-size: 12px;
    color: var(--muted, #94a3b8);
  }
  .sim-beam-metrics b { color: #f8fafc; font-weight: 700; }
  .sim-beam-reason {
    font-size: 11.5px;
    color: #cbd5e1;
    line-height: 1.45;
  }
  /* Component C: 4-Card BentoGrid + CardSpotlight */
  .sim-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 15px;
    margin-bottom: 16px;
  }
  .sim-kpi-card {
    position: relative;
    overflow: hidden;
    border-radius: 15px;
    background: rgba(15, 23, 42, 0.68);
    border: 1px solid rgba(148, 163, 184, 0.15);
    padding: 15px 17px 14px;
    display: flex;
    flex-direction: column;
    gap: 7px;
    transition: border-color 0.22s ease, transform 0.22s ease;
  }
  .sim-kpi-card:hover {
    border-color: rgba(56, 189, 248, 0.36);
    transform: translateY(-1px);
  }
  .sim-spotlight-card::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: inherit;
    opacity: 0;
    transition: opacity 0.26s ease;
    background: radial-gradient(
      260px circle at var(--sim-mx, 50%) var(--sim-my, 50%),
      rgba(52, 211, 153, 0.13),
      rgba(56, 189, 248, 0.06) 42%,
      transparent 68%
    );
  }
  .sim-spotlight-card:hover::after { opacity: 1; }
  .sim-kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px 8px;
    min-width: 0;
  }
  .sim-kpi-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted, #94a3b8);
    min-width: 0;
  }
  .sim-kpi-val {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    line-height: 1.2;
  }
  .sim-kpi-sub {
    font-size: 11.5px;
    color: #cbd5e1;
    line-height: 1.45;
  }
  .sim-kpi-foot {
    margin-top: auto;
    padding-top: 6px;
    border-top: 1px solid rgba(148, 163, 184, 0.09);
    font-size: 10.5px;
    color: var(--dim, #64748b);
  }
  /* Component D: Dual-Deck Chart */
  .sim-chart-card {
    border-radius: 14px;
    background: rgba(8, 14, 28, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.12);
    padding: 12px 14px 10px;
    margin-bottom: 14px;
  }
  .sim-legend-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px 12px;
    margin-bottom: 10px;
  }
  .sim-legend-items {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .sim-legend-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 9px;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    background: rgba(15, 23, 42, 0.72);
    color: #e2e8f0;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.18s ease, border-color 0.18s ease, background 0.18s ease;
  }
  .sim-legend-btn:hover { border-color: rgba(56, 189, 248, 0.42); }
  .sim-legend-btn:not(.active) {
    opacity: 0.42;
    background: rgba(15, 23, 42, 0.35);
    text-decoration: line-through;
  }
  .sim-swatch {
    width: 14px;
    height: 3px;
    border-radius: 2px;
    background: var(--sim-sw, #34d399);
    display: inline-block;
  }
  .sim-swatch-dashed {
    background: repeating-linear-gradient(
      90deg,
      var(--sim-sw, #94a3b8) 0 4px,
      transparent 4px 7px
    );
  }
  .sim-legend-hint {
    font-size: 11px;
    color: var(--dim, #64748b);
  }
  .sim-chart-stage {
    position: relative;
    width: 100%;
    min-height: 180px;
  }
  .sim-chart-stage svg {
    display: block;
    width: 100%;
    height: auto;
  }
  .sim-empty-chart {
    border-radius: 12px;
    border: 1px dashed rgba(56, 189, 248, 0.28);
    background: rgba(15, 23, 42, 0.52);
    padding: 34px 20px;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
  }
  .sim-empty-badge {
    font-size: 11px;
    font-weight: 600;
    color: #bae6fd;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 3px 10px;
    border-radius: 999px;
  }
  .sim-empty-title {
    font-size: 14px;
    font-weight: 700;
    color: #f8fafc;
  }
  .sim-empty-desc {
    max-width: 580px;
    margin: 0;
    font-size: 12px;
    color: var(--muted, #94a3b8);
    line-height: 1.55;
  }
  /* Component E: GlassAccordion Drawer & Tables */
  .sim-drawer {
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.14);
    background: rgba(10, 17, 32, 0.52);
    overflow: hidden;
  }
  .sim-drawer > summary {
    cursor: pointer;
    list-style: none;
    user-select: none;
    padding: 11px 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    color: #e2e8f0;
    font-size: 13px;
    font-weight: 600;
    transition: background 0.18s ease;
  }
  .sim-drawer > summary::-webkit-details-marker { display: none; }
  .sim-drawer > summary:hover { background: rgba(56, 189, 248, 0.06); }
  .sim-drawer-title::before {
    content: "▸";
    display: inline-block;
    margin-right: 7px;
    color: var(--info, #38bdf8);
    transition: transform 0.2s ease;
  }
  .sim-drawer[open] .sim-drawer-title::before { transform: rotate(90deg); }
  .sim-drawer-meta {
    font-size: 11.5px;
    font-weight: 500;
    color: var(--muted, #94a3b8);
  }
  .sim-drawer-body {
    padding: 6px 14px 14px;
    border-top: 1px solid rgba(148, 163, 184, 0.10);
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .sim-subsec-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 6px 12px;
    margin: 6px 0 8px;
  }
  .sim-subsec-head h3 {
    margin: 0;
    font-size: 13px;
    font-weight: 700;
    color: #f8fafc;
  }
  .sim-subsec-hint {
    font-size: 11px;
    color: var(--dim, #64748b);
  }
  .sim-tbl-wrap { overflow-x: auto; }
  .sim-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    line-height: 1.45;
  }
  .sim-tbl th {
    text-align: left;
    color: var(--muted, #94a3b8);
    font-size: 11px;
    font-weight: 600;
    padding: 7px 9px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.15);
    white-space: nowrap;
  }
  .sim-tbl td {
    padding: 7px 9px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    white-space: nowrap;
    color: #e2e8f0;
    vertical-align: middle;
  }
  .sim-tbl tr:last-child td { border-bottom: none; }
  .sim-th-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 2px;
    margin-right: 5px;
    vertical-align: middle;
  }
  .sim-regime-row {
    background: rgba(56, 189, 248, 0.06);
  }
  .sim-regime-badge {
    display: inline-block;
    margin-left: 6px;
    padding: 1px 6px;
    border-radius: 5px;
    font-family: inherit;
    font-size: 10px;
    font-weight: 600;
    color: #fde68a;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.30);
  }
  .sim-cell-dd {
    display: block;
    font-size: 10.5px;
    color: var(--dim, #64748b);
  }
  .sim-muted-td { color: var(--muted, #94a3b8) !important; }
  .sim-note-td {
    white-space: normal !important;
    min-width: 140px;
    max-width: 260px;
    font-size: 11.5px;
    color: #cbd5e1 !important;
  }
  .sim-empty-td {
    text-align: center;
    padding: 16px 10px !important;
    color: var(--muted, #94a3b8) !important;
    white-space: normal !important;
  }
  .sim-footnote {
    margin: 2px 0 0;
    padding-top: 8px;
    border-top: 1px solid rgba(148, 163, 184, 0.08);
    font-size: 11px;
    color: var(--dim, #64748b);
    line-height: 1.5;
  }
  /* Floating Glass Tooltip */
  .sim-tooltip {
    position: fixed;
    pointer-events: none;
    display: none;
    z-index: 100;
    background: rgba(6, 12, 24, 0.96);
    border: 1px solid rgba(56, 189, 248, 0.34);
    box-shadow: 0 16px 38px -12px rgba(0, 0, 0, 0.8);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 11.5px;
    line-height: 1.55;
    color: #f1f5f9;
    min-width: 210px;
    max-width: 400px;
    backdrop-filter: blur(12px);
  }
  .sim-tip-date {
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 4px;
    padding-bottom: 4px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
  }
  .sim-tip-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin-top: 3px;
  }
  .sim-tip-name {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    color: #cbd5e1;
  }
  .sim-tip-dot {
    width: 7px;
    height: 7px;
    border-radius: 2px;
    display: inline-block;
    flex: none;
  }
  @media (max-width: 980px) {
    .sim-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .sim-order-beam-inner { grid-template-columns: 1fr; }
    .sim-beam-order { padding-left: 0; padding-top: 10px; border-left: none; border-top: 1px solid rgba(148, 163, 184, 0.14); }
  }
  @media (max-width: 580px) {
    .sim-kpi-grid { grid-template-columns: 1fr; }
  }
"""


# ---------------------------------------------------------------------------
# Self-contained Vanilla ES6 Interactive Runtime (IIFE, 100% offline)
# ---------------------------------------------------------------------------

SIM_WORKBENCH_JS: str = """
(function() {
  'use strict';
  const root = document.getElementById('sim-profitability-workbench');
  const dataEl = document.getElementById('sim-workbench-data');
  if (!root || !dataEl) return;

  let PAYLOAD;
  try {
    PAYLOAD = JSON.parse(dataEl.textContent || '{}');
  } catch (_err) {
    return;
  }

  const SIM = PAYLOAD.sim_summary || null;
  const PAPER = PAYLOAD.paper_portfolio || null;
  const DEFAULT_STATE = PAYLOAD.default_state || {};

  const DEFAULT_ORDER = ['long_only_risk_managed', 'vol_target_cta', 'card_discipline', 'benchmark_bh'];
  const DEFAULT_META = {
    long_only_risk_managed: { short_zh: '方案A·顺势防雷', color: '#34d399', featured: true },
    vol_target_cta: { short_zh: '方案B·按波动控仓', color: '#38bdf8', featured: false },
    card_discipline: { short_zh: '方案C·照卡片做', color: '#fbbf24', featured: false },
    benchmark_bh: { short_zh: '对照·一直死拿', color: '#94a3b8', featured: false }
  };
  const SCHEME_TOOLTIPS = {
    long_only_risk_managed: {
      title: '方案 A · 顺势跟涨 + 破位防雷 ★（推荐主力方案）',
      color: '#34d399',
      one: '一句话讲明白：只买涨、不做空；平时跟着纳指慢牛赚钱，一旦嗅到大跌危险立刻砍半仓或清仓躲大坑。',
      bullets: [
        '看 1 周预测定底仓：高把握看涨拿 100% 满仓，普通偏涨拿 85% 仓，方向五五开留 65% 底仓防踏空，明确看跌直接 0% 空仓休息。',
        '防雷急刹车：只要 1 日或 1 周破位警报亮红灯，强制最高只留 50% 半仓（双红灯缩到 35%）。',
        '防插针保命止损：硬止损放在「1 周盘中防插针下沿」再往下留一点安全垫，防正常洗盘扫损，真大崩盘先保本金。'
      ],
      fit: '适合谁：平时买纳指 ETF（如 QQQ）或只做多期货、不想做空、但不想在熊市硬扛腰斩的人。'
    },
    vol_target_cta: {
      title: '方案 B · 按波动大小自动控仓（机构控回撤 / 可轻仓做空）',
      color: '#38bdf8',
      one: '一句话讲明白：行情越平稳越敢多拿，行情上蹿下跳就自动少买；确认走熊时还会最多拿半仓做空对冲。',
      bullets: [
        '看市场脾气下菜碟：根据最近 20 天真实波动大小自动缩放仓位，把账户全年震荡幅度按在 15% 左右。',
        '涨跌都能应对：看涨最多 100% 满仓；明确看跌时最多反手拿 -50% 空单（在下跌市也能回血）。',
        '省手续费忍手带：只要算出来的新仓位跟昨天相差不到 15%，就原地不动不折腾，省下买卖滑点手续费。'
      ],
      fit: '适合谁：最看重「曲线平稳、回撤坑浅」，且交易账户支持做空（比如做 MNQ 微型期货）的人。'
    },
    card_discipline: {
      title: '方案 C · 照着预测卡片档位做（傻瓜式一比一跟单）',
      color: '#fbbf24',
      one: '一句话讲明白：完全不用自己算比例，上方「未来 1 周」卡片底下写什么档位，第二天开盘就照买几成仓。',
      bullets: [
        '标准顺势多头档 → 100% 满仓；轻仓顺势试多档 → 65% 仓位；',
        '防雷降杠杆档 → 45% 仓位；区间档 / 观望档 → 25%～40% 轻底仓；',
        '防守减仓 / 高危防守档 → 0% 空仓看戏（同样带盘中防插针保命止损）。'
      ],
      fit: '适合谁：每天只看一眼上方预测卡片结论，想按固定几成仓位简单省心手动跟做的人。'
    },
    benchmark_bh: {
      title: '对照基准 · 一直满仓死拿不动（检验模型有没有用的尺子）',
      color: '#94a3b8',
      one: '一句话讲明白：第一天开盘 100% 全仓买进，之后不管遇到金融危机、疫情熔断还是加息熊市，闭眼死拿一天都不卖。',
      bullets: [
        '为什么要摆这条线：纳指长期慢牛，很多瞎折腾的策略最后还不如死拿。',
        '公平起跑线：同样扣除了首日买进成本与期货每季度换合约费用；拿它跟 A/B/C 一比，就能诚实看出模型到底有没有帮你少摔大坑、提高赚钱性价比。'
      ],
      fit: '怎么看对比：熊市/震荡市看 A/B/C 能不能比死拿少亏很多钱；牛市看能不能跟住大部分涨幅。'
    },
    __next_open_help__: {
      title: '什么是「下个开盘日操作参考」与「每日跟单虚拟存折」？',
      color: '#38bdf8',
      one: '一句话讲明白：这不是 A 股那个 T+1 限制！而是「盘后刚算完信号，下个开盘日一开盘该拿几成仓」的操作单。',
      bullets: [
        '为什么等下个开盘日才买？因为每天的预测是收盘后才算出来的（今天已经收盘关门了，没法穿越回今天收盘买），所以真实模拟跟单只能等下一个交易日开盘价成交。',
        '跟着你选的方案变：你在上方点击切换方案 A / 方案 B / 方案 C，这里也会同步切换成对应方案的下个开盘建议仓位和保命止损线。',
        '左边 10 万虚拟存折怎么记账？上面的大图算的是「过去 20 年历史老账」；而这一栏是专门从你第一次跑实盘预测那天起、往后每天按真开盘价一笔笔攒出来的未来真实跟单存折，绝不拿历史成绩充数。'
      ],
      fit: '日常用法：盘后看一眼这里的建议仓位与保命止损价，下个交易日开盘即可对照参考。'
    }
  };
  const REGIME_LABELS = {
    '2008': '2008 金融海啸暴跌',
    '2020': '2020 疫情熔断深V',
    '2022': '2022 暴力加息熊市',
    '2025': '2025 真题第1年',
    '2026': '2026 真题震荡市'
  };
  const ACTION_LABELS = {
    open_long: ['开多建仓', 'bull'],
    add_long: ['顺势加仓', 'bull'],
    trim_long: ['降仓防守', 'warn'],
    open_short: ['开空对冲', 'bear'],
    reverse_long: ['反手转多', 'bull'],
    reverse_short: ['反手转空', 'bear'],
    rebalance: ['调仓再平衡', 'info'],
    reduce: ['降仓防守', 'warn'],
    margin_reduce: ['保证金强减', 'warn'],
    hold: ['维持持仓', 'neutral'],
    flat: ['空仓观望', 'neutral'],
    stay_flat: ['空仓观望', 'neutral'],
    close_flat: ['清仓离场', 'warn'],
    stop_exit: ['盘中止损', 'bear'],
    intraday_stop_flat: ['盘中止损', 'bear'],
    gap_stop: ['跳空止损', 'bear'],
    gap_stop_flat: ['跳空止损', 'bear'],
    roll: ['合约展期', 'info']
  };

  const state = {
    profile: DEFAULT_STATE.profile || 'qqq_1x',
    split: DEFAULT_STATE.split || (SIM && SIM.profiles ? 'holdout' : 'paper'),
    cost: String(DEFAULT_STATE.cost || '1.0'),
    logScale: Boolean(DEFAULT_STATE.log_scale),
    selectedStrategy: (SIM && SIM.featured_strategy_id) ? SIM.featured_strategy_id : 'long_only_risk_managed',
    customStart: '',
    customEnd: '',
    customCap: null,
    quickKey: '',
    hidden: {}
  };

  const tooltip = document.getElementById('sim-tooltip');
  const stageEl = document.getElementById('sim-chart-stage');
  const reducedMotion = Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const tickerState = {};

  function num(v) {
    if (v === null || v === undefined || typeof v === 'boolean') return null;
    const n = Number(v);
    if (!Number.isFinite(n)) return null;
    return Math.abs(n) < 1e-12 ? 0 : n;
  }

  function esc(s) {
    return String(s === null || s === undefined ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmtUsd(v, signed, digits) {
    const n = num(v);
    if (n === null) return '—';
    const d = digits || 0;
    const absStr = Math.abs(n).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
    if (signed) return (n < 0 ? '-$' : '+$') + absStr;
    return (n < 0 ? '-$' : '$') + absStr;
  }

  function fmtCompactUsd(v) {
    const n = num(v);
    if (n === null) return '—';
    const a = Math.abs(n);
    const p = n < 0 ? '-$' : '$';
    if (a >= 1e6) return p + (a / 1e6).toFixed(2) + 'M';
    if (a >= 1e4) return p + Math.round(a / 1e3) + 'k';
    if (a >= 1e3) return p + (a / 1e3).toFixed(1) + 'k';
    return p + Math.round(a).toLocaleString('en-US');
  }

  function fmtPct(v, digits, signed) {
    const n = num(v);
    if (n === null) return '—';
    const d = digits === undefined ? 1 : digits;
    let p = n * 100;
    if (Math.abs(p) < 1e-9) p = 0;
    const sign = signed ? (p < 0 ? '' : '+') : '';
    return sign + p.toFixed(d) + '%';
  }

  function fmtDd(v, digits) {
    const n = num(v);
    if (n === null) return '—';
    const d = digits === undefined ? 1 : digits;
    const dd = n === 0 ? 0 : -Math.abs(n);
    return (dd * 100).toFixed(d) + '%';
  }

  function fmtRatio(v, digits) {
    const n = num(v);
    if (n === null) return '—';
    return n.toFixed(digits === undefined ? 2 : digits);
  }

  function fmtPrice(v) {
    const n = num(v);
    if (n === null) return '—';
    return n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function toneOf(v) {
    const n = num(v);
    if (n === null || n === 0) return 'neutral';
    return n > 0 ? 'bull' : 'bear';
  }

  function stanceTone(label, weight) {
    const s = String(label || '');
    if (s.indexOf('止损') >= 0 || s.indexOf('空仓') >= 0 || s.indexOf('防守') >= 0 || s.indexOf('避险') >= 0 || s.indexOf('做空') >= 0) {
      return (weight !== null && weight < 0) ? 'bear' : 'warn';
    }
    if (s.indexOf('半仓') >= 0 || s.indexOf('轻仓') >= 0 || s.indexOf('观望') >= 0 || s.indexOf('谨慎') >= 0) return 'warn';
    if (weight !== null) {
      if (weight > 0.05) return 'bull';
      if (weight < -0.05) return 'bear';
      return 'neutral';
    }
    return 'info';
  }

  function getStrategyOrder() {
    if (SIM && Array.isArray(SIM.strategy_order) && SIM.strategy_order.length) return SIM.strategy_order;
    return DEFAULT_ORDER;
  }

  function getStrategyMeta(sid) {
    const base = DEFAULT_META[sid] || { short_zh: sid, color: '#cbd5e1', featured: false };
    const over = (SIM && SIM.strategy_meta && SIM.strategy_meta[sid]) ? SIM.strategy_meta[sid] : {};
    return Object.assign({}, base, over);
  }

  function getFeaturedId() {
    if (state && state.selectedStrategy) return state.selectedStrategy;
    return (SIM && SIM.featured_strategy_id) ? SIM.featured_strategy_id : 'long_only_risk_managed';
  }

  function getBaseInitCap() {
    return num(SIM && SIM.initial_capital_usd) || num(PAPER && PAPER.initial_capital_usd) || 100000;
  }

  function getInitCap() {
    const c = num(state.customCap);
    return (c !== null && c >= 100) ? c : getBaseInitCap();
  }

  function getAvailableDailyDates() {
    if (SIM && Array.isArray(SIM.daily_dates) && SIM.daily_dates.length >= 2) return SIM.daily_dates;
    const spFull = resolveRawSplitBlock(state.profile, state.cost, 'full') || resolveRawSplitBlock(state.profile, state.cost, 'holdout');
    const cDates = spFull && spFull.curves && Array.isArray(spFull.curves.dates) ? spFull.curves.dates : [];
    return cDates;
  }

  function resolveCostBlock(byCost, costKey) {
    if (!byCost || typeof byCost !== 'object') return {};
    const cands = [costKey];
    const cn = num(costKey);
    if (cn !== null) cands.push(cn.toFixed(1), String(cn), cn.toFixed(2));
    for (let i = 0; i < cands.length; i++) {
      if (byCost[cands[i]] && typeof byCost[cands[i]] === 'object') return byCost[cands[i]];
    }
    const keys = Object.keys(byCost);
    return keys.length ? (byCost[keys[0]] || {}) : {};
  }

  function resolveRawSplitBlock(profileKey, costKey, splitKey) {
    if (!SIM || !SIM.profiles || typeof SIM.profiles !== 'object') return null;
    const pKeys = Object.keys(SIM.profiles);
    const prof = SIM.profiles[profileKey] || (pKeys.length ? SIM.profiles[pKeys[0]] : null);
    if (!prof || typeof prof !== 'object') return null;
    const cb = resolveCostBlock(prof.by_cost, costKey);
    const splits = cb && cb.splits ? cb.splits : null;
    if (!splits || typeof splits !== 'object') return null;
    if (splits[splitKey]) return splits[splitKey];
    const fallbacks = ['holdout', 'full', 'development'];
    for (let i = 0; i < fallbacks.length; i++) {
      if (splits[fallbacks[i]]) return splits[fallbacks[i]];
    }
    const sks = Object.keys(splits);
    return sks.length ? splits[sks[0]] : null;
  }

  function evaluateCustomDailySlice(profileKey, costKey, reqStart, reqEnd, capUsd) {
    if (!SIM || !SIM.profiles) return null;
    const pKeys = Object.keys(SIM.profiles);
    const prof = SIM.profiles[profileKey] || (pKeys.length ? SIM.profiles[pKeys[0]] : null);
    if (!prof) return null;
    const order = getStrategyOrder();
    const dSeries = prof.daily_series && typeof prof.daily_series === 'object' ? prof.daily_series : null;
    let dates = Array.isArray(SIM.daily_dates) ? SIM.daily_dates : [];
    let costMap = dSeries && dSeries.by_cost ? resolveCostBlock(dSeries.by_cost, costKey) : null;
    const actMap = (dSeries && dSeries.activity) ? dSeries.activity : {};

    // Fallback to curves if lightweight test fixture omits daily_series
    if (!dates.length || !costMap || !Object.keys(costMap).length) {
      const fb = resolveRawSplitBlock(profileKey, costKey, 'full') || resolveRawSplitBlock(profileKey, costKey, 'holdout');
      if (!fb || !fb.curves || !Array.isArray(fb.curves.dates) || fb.curves.dates.length < 2) return fb;
      dates = fb.curves.dates;
      costMap = {};
      order.forEach(function(sid) {
        const sc = fb.curves.strategies && fb.curves.strategies[sid];
        if (sc && Array.isArray(sc.equity)) costMap[sid] = { eq: sc.equity, cost_bps_cum: [] };
      });
    }

    const sReq = String(reqStart || dates[0]).trim();
    const eReq = String(reqEnd || dates[dates.length - 1]).trim();
    if (sReq > eReq) {
      return { error_zh: '开始日期（' + sReq + '）不能晚于结束日期（' + eReq + '），请重新选择。', strategies: {}, curves: { dates: [], strategies: {} }, yearly: [] };
    }
    let sIdx = -1;
    for (let i = 0; i < dates.length; i++) {
      if (dates[i] >= sReq) { sIdx = i; break; }
    }
    if (sIdx < 0) sIdx = dates.length - 1;
    let eIdx = -1;
    for (let i = dates.length - 1; i >= 0; i--) {
      if (dates[i] <= eReq) { eIdx = i; break; }
    }
    if (eIdx <= sIdx) {
      return { error_zh: '所选区间（' + sReq + ' ～ ' + eReq + '）内不足 1 个完整交易日，请拉宽起止日期。', strategies: {}, curves: { dates: [], strategies: {} }, yearly: [] };
    }

    const cap = (num(capUsd) !== null && num(capUsd) >= 100) ? num(capUsd) : getBaseInitCap();
    const sessions = eIdx - sIdx;
    const sliceDates = dates.slice(sIdx, eIdx + 1);
    const stratMetrics = {};
    const stratCurves = {};

    order.forEach(function(sid) {
      const sb = costMap[sid];
      if (!sb || !Array.isArray(sb.eq) || sb.eq.length <= eIdx) return;
      const baseEq = num(sb.eq[sIdx]);
      if (!baseEq || baseEq <= 0) return;
      const cbps = Array.isArray(sb.cost_bps_cum) ? sb.cost_bps_cum : [];
      const rebased = [];
      for (let i = sIdx; i <= eIdx; i++) {
        rebased.push(cap * ((num(sb.eq[i]) || baseEq) / baseEq));
      }

      const rets = [];
      const ddArr = [0];
      let totCost = 0, peak = cap, maxDd = 0, curUw = 0, maxUw = 0, gWin = 0, gLoss = 0, wins = 0;
      for (let k = 1; k < rebased.length; k++) {
        const pv = rebased[k - 1], cv = rebased[k];
        const r = pv > 0 ? (cv / pv - 1) : 0;
        rets.push(r);
        const dp = cv - pv;
        if (dp > 0) { wins++; gWin += dp; }
        else if (dp < 0) { gLoss += Math.abs(dp); }
        const gi = sIdx + k;
        if (cbps.length > gi) {
          const dBps = Math.max(0, (num(cbps[gi]) || 0) - (num(cbps[gi - 1]) || 0));
          totCost += pv * (dBps * 1e-4);
        }
        if (cv >= peak - 1e-9) {
          if (cv > peak) peak = cv;
          ddArr.push(0);
          curUw = 0;
        } else {
          const dv = peak > 0 ? (cv / peak - 1) : 0;
          ddArr.push(dv);
          curUw++;
          if (curUw > maxUw) maxUw = curUw;
          if (dv < maxDd) maxDd = dv;
        }
      }

      const endEq = rebased[rebased.length - 1];
      const netPnl = endEq - cap;
      const totRet = cap > 0 ? (endEq / cap - 1) : 0;
      const cagr = (cap > 0 && endEq > 0 && sessions > 0) ? (Math.pow(endEq / cap, 252 / sessions) - 1) : 0;
      const nR = rets.length;
      let meanR = 0;
      for (let k = 0; k < nR; k++) meanR += rets[k];
      meanR = nR > 0 ? (meanR / nR) : 0;
      let varR = 0, downSq = 0;
      for (let k = 0; k < nR; k++) {
        const diff = rets[k] - meanR;
        varR += diff * diff;
        if (rets[k] < 0) downSq += rets[k] * rets[k];
      }
      const stdR = nR > 1 ? Math.sqrt(varR / (nR - 1)) : 0;
      const downDev = nR > 0 ? Math.sqrt(downSq / nR) : 0;
      const sharpe = stdR > 1e-12 ? ((meanR / stdR) * Math.sqrt(252)) : 0;
      const sortino = downDev > 1e-12 ? ((meanR * Math.sqrt(252)) / downDev) : 0;
      const calmar = Math.abs(maxDd) > 1e-9 ? (cagr / Math.abs(maxDd)) : 0;
      const pf = gLoss > 1e-9 ? (gWin / gLoss) : (gWin > 0 ? 99 : 0);
      const wr = nR > 0 ? (wins / nR) : 0;

      const actS = actMap[sid] || {};
      const tCum = Array.isArray(actS.turn_cum) ? actS.turn_cum : [];
      const eCum = Array.isArray(actS.exp_cum) ? actS.exp_cum : [];
      const sIdxs = Array.isArray(actS.stop_idxs) ? actS.stop_idxs : [];
      const gIdxs = Array.isArray(actS.gap_idxs) ? actS.gap_idxs : [];
      const annTurn = (tCum.length > eIdx && sessions > 0) ? (((tCum[eIdx] - tCum[sIdx]) / sessions) * 252) : 0;
      const avgExp = (eCum.length > eIdx && sessions > 0) ? ((eCum[eIdx] - eCum[sIdx]) / sessions) : null;
      let stopsN = 0, gapsN = 0;
      for (let k = 0; k < sIdxs.length; k++) if (sIdxs[k] > sIdx && sIdxs[k] <= eIdx) stopsN++;
      for (let k = 0; k < gIdxs.length; k++) if (gIdxs[k] > sIdx && gIdxs[k] <= eIdx) gapsN++;

      stratMetrics[sid] = {
        ending_equity_usd: endEq,
        net_profit_usd: netPnl,
        total_return: totRet,
        cagr: cagr,
        active_cagr_vs_bh: 0,
        sharpe: sharpe,
        sortino: sortino,
        max_drawdown: maxDd,
        calmar: calmar,
        max_underwater_days: maxUw,
        annual_turnover: annTurn,
        total_costs_usd: totCost,
        cost_drag_pct: cap > 0 ? (totCost / cap) : 0,
        profit_factor: pf,
        win_rate: wr,
        stop_triggers: stopsN,
        gap_stops: gapsN,
        avg_exposure: avgExp
      };
      stratCurves[sid] = { equity: rebased, drawdown: ddArr };
    });

    const bhCagr = (stratMetrics.benchmark_bh && num(stratMetrics.benchmark_bh.cagr)) || 0;
    Object.keys(stratMetrics).forEach(function(sid) {
      stratMetrics[sid].active_cagr_vs_bh = stratMetrics[sid].cagr - bhCagr;
    });

    const fullRaw = resolveRawSplitBlock(profileKey, costKey, 'full');
    const allYearly = (fullRaw && Array.isArray(fullRaw.yearly)) ? fullRaw.yearly : [];
    const sYr = sliceDates[0].slice(0, 4), eYr = sliceDates[sliceDates.length - 1].slice(0, 4);
    const filtYearly = allYearly.filter(function(row) {
      const y = String((row && row.year) || '');
      return y >= sYr && y <= eYr;
    });

    return {
      is_custom: true,
      requested_start: sReq,
      requested_end: eReq,
      snapped: (sReq !== sliceDates[0] || eReq !== sliceDates[sliceDates.length - 1]),
      start_date: sliceDates[0],
      end_date: sliceDates[sliceDates.length - 1],
      sessions: sessions,
      initial_capital_usd: cap,
      strategies: stratMetrics,
      curves: { dates: sliceDates, strategies: stratCurves },
      yearly: filtYearly
    };
  }

  function resolveSplitBlock(profileKey, costKey, splitKey) {
    const baseCap = getBaseInitCap();
    const activeCap = getInitCap();
    const capChanged = Math.abs(activeCap - baseCap) > 0.5;
    if (splitKey === 'custom') {
      return evaluateCustomDailySlice(profileKey, costKey, state.customStart, state.customEnd, activeCap);
    }
    const raw = resolveRawSplitBlock(profileKey, costKey, splitKey);
    if (!raw) return null;
    const hasCurveDates = Boolean(raw.curves && Array.isArray(raw.curves.dates) && raw.curves.dates.length >= 2);
    if ((capChanged || !hasCurveDates) && raw.start_date && raw.end_date && SIM && Array.isArray(SIM.daily_dates) && SIM.daily_dates.length >= 2) {
      return evaluateCustomDailySlice(profileKey, costKey, raw.start_date, raw.end_date, activeCap) || raw;
    }
    return raw;
  }

  function resolvePaperTrack(profileKey) {
    if (!PAPER || !PAPER.tracks || typeof PAPER.tracks !== 'object') return {};
    if (PAPER.tracks[profileKey]) return PAPER.tracks[profileKey] || {};
    const ks = Object.keys(PAPER.tracks);
    return ks.length ? (PAPER.tracks[ks[0]] || {}) : {};
  }

  function computeDdFromEquity(arr) {
    const out = [];
    let peak = 0;
    for (let i = 0; i < (arr || []).length; i++) {
      const v = num(arr[i]);
      if (v === null || v <= 0) { out.push(null); continue; }
      if (v > peak) peak = v;
      out.push(peak > 0 ? Math.min(0, v / peak - 1) : 0);
    }
    return out;
  }

  function animateTicker(key, el, targetNum, formatter, fallbackText) {
    if (!el) return;
    const tVal = num(targetNum);
    if (tVal === null || reducedMotion) {
      el.textContent = tVal === null ? fallbackText : formatter(tVal);
      tickerState[key] = tVal;
      return;
    }
    const startVal = num(tickerState[key]);
    if (startVal === null || Math.abs(startVal - tVal) < 1e-9) {
      el.textContent = formatter(tVal);
      tickerState[key] = tVal;
      return;
    }
    const t0 = performance.now();
    const dur = 340;
    const token = (tickerState[key + '_tok'] || 0) + 1;
    tickerState[key + '_tok'] = token;
    function frame(now) {
      if (tickerState[key + '_tok'] !== token) return;
      const p = Math.min(1, (now - t0) / dur);
      const ease = 1 - Math.pow(1 - p, 3);
      const cur = startVal + (tVal - startVal) * ease;
      el.textContent = formatter(cur);
      if (p < 1) {
        requestAnimationFrame(frame);
      } else {
        el.textContent = formatter(tVal);
        tickerState[key] = tVal;
      }
    }
    requestAnimationFrame(frame);
  }

  function updateOrderBeam() {
    const beam = root.querySelector('[data-role="sim-order-beam"]');
    if (!beam) return;
    const track = resolvePaperTrack(state.profile);
    const initCap = getInitCap();
    const eq = num(track.equity_usd);
    const equity = eq !== null ? eq : initCap;
    const cashVal = num(track.cash_usd);
    const cash = cashVal !== null ? cashVal : equity;
    const pnlVal = num(track.net_profit_usd);
    const netPnl = pnlVal !== null ? pnlVal : (equity - initCap);
    const retVal = num(track.total_return);
    const totRet = retVal !== null ? retVal : (initCap > 0 ? equity / initCap - 1 : 0);
    const curW = num(track.current_weight) || 0;
    const curC = Math.round(num(track.current_contracts) || 0);
    const marginUsd = num(track.margin_used_usd) || 0;
    const ddPct = num(track.drawdown_pct) || 0;
    const fillsN = Math.round(num(PAPER && PAPER.settled_fills_count) || 0);
    const hasSettled = Boolean(PAPER && PAPER.has_settled_fills) && fillsN > 0;

    const statusBadge = hasSettled
      ? '<span class="sim-pill sim-pill-bull">已核销成交 ' + fillsN + ' 笔</span>'
      : '<span class="sim-pill sim-pill-info">待首笔实盘运行自动建账</span>';
    const trackLabel = state.profile === 'mnq_futures' ? '微型期货 MNQ ($2/点)' : '普通1倍买指数 ($100k)';
    const posMeta = state.profile === 'mnq_futures'
      ? '当前拿着 <b>' + curC + ' 手 MNQ</b>（约占 ' + fmtPct(curW, 0, false) + ' 仓位） · 押的保证金 <b>' + fmtUsd(marginUsd, false, 0) + '</b> · 离最高点回落 ' + fmtDd(ddPct, 2)
      : '当前拿着 <b>' + fmtPct(curW, 0, false) + ' 仓位</b> · 账上闲钱 <b>' + fmtUsd(cash, false, 0) + '</b> · 离最高点回落 ' + fmtDd(ddPct, 2);

    const selSid = getFeaturedId();
    const selMeta = getStrategyMeta(selSid);
    const byStrat = (track && track.pending_orders_by_strategy && typeof track.pending_orders_by_strategy === 'object')
      ? track.pending_orders_by_strategy
      : null;
    const pending = (byStrat && byStrat[selSid])
      ? byStrat[selSid]
      : ((track && track.pending_order && typeof track.pending_order === 'object') ? track.pending_order : null);
    let orderHtml;
    if (pending) {
      const sigDate = esc(pending.signal_date || '最新收盘');
      const sealed = Boolean(pending.sealed !== undefined ? pending.sealed : (PAPER && PAPER.pending_order_sealed));
      const sealPill = sealed
        ? '<span class="sim-pill sim-pill-bull">已锁定记账</span>'
        : '<span class="sim-pill sim-pill-warn">按所选方案预演</span>';
      const tw = num(pending.target_weight);
      const tc = Math.round(num(pending.target_contracts_est) || 0);
      const stopPx = num(pending.stop_price_raw);
      const stanceZh = String(pending.stance_label_zh || '待信号确认');
      const sTone = stanceTone(stanceZh, tw);
      let targetTxt = tw !== null ? fmtPct(tw, 0, false) : '—';
      if (state.profile === 'mnq_futures') targetTxt += ' · 约 ' + tc + ' 手 MNQ';
      const stopTxt = stopPx !== null ? fmtPrice(stopPx) : '不设止损 / 空仓';
      const reasonZh = esc(pending.reason_zh || '按最新收盘信号，在下一个交易日开盘价照此仓位执行。');
      orderHtml =
        '<div class="sim-beam-head">' +
          '<span class="sim-beam-kicker">下个开盘日操作参考</span>' +
          '<span class="sim-help-q" data-sim-tip-sid="__next_open_help__">?</span>' +
          '<span class="sim-pill sim-pill-info">' + esc(selMeta.short_zh || selSid) + '</span>' +
          '<span class="sim-beam-date mono">基于 ' + sigDate + ' 收盘</span>' +
          sealPill +
          '<span class="sim-pill sim-pill-' + sTone + '">' + esc(stanceZh) + '</span>' +
        '</div>' +
        '<div class="sim-beam-metrics">' +
          '<span>下个开盘建议仓位 <b class="mono">' + esc(targetTxt) + '</b></span>' +
          '<span>盘中保命止损线（防插针） <b class="mono sim-tone-warn">' + esc(stopTxt) + '</b></span>' +
        '</div>' +
        '<div class="sim-beam-reason">' + reasonZh + '</div>';
    } else {
      orderHtml =
        '<div class="sim-beam-head">' +
          '<span class="sim-beam-kicker">下个开盘日操作参考</span>' +
          '<span class="sim-help-q" data-sim-tip-sid="__next_open_help__">?</span>' +
          '<span class="sim-pill sim-pill-neutral">待出信号</span>' +
        '</div>' +
        '<div class="sim-beam-reason">还没生成下个开盘日的买卖参考；每次收盘跑完预测后会自动在这里记下建议仓位和保命止损价。</div>';
    }

    beam.innerHTML =
      '<div class="sim-order-beam-inner">' +
        '<div class="sim-beam-col sim-beam-acct">' +
          '<div class="sim-beam-head">' +
            '<span class="sim-beam-kicker">从今往后每日跟单虚拟存折</span>' +
            '<span class="sim-help-q" data-sim-tip-sid="__next_open_help__">?</span>' +
            '<span class="sim-beam-track">' + esc(trackLabel) + '</span>' +
            statusBadge +
          '</div>' +
          '<div class="sim-beam-balance">' +
            '<span class="sim-balance-val mono">' + esc(fmtUsd(equity, false, 0)) + '</span>' +
            '<span class="sim-balance-ret mono sim-tone-' + toneOf(totRet) + '">' +
              esc(fmtPct(totRet, 2, true)) + ' (' + esc(fmtUsd(netPnl, true, 0)) + ')' +
            '</span>' +
          '</div>' +
          '<div class="sim-beam-sub mono">' + posMeta + '</div>' +
        '</div>' +
        '<div class="sim-beam-col sim-beam-order">' + orderHtml + '</div>' +
      '</div>';
  }

  function setPillClass(el, tone) {
    if (!el) return;
    el.className = 'sim-pill sim-pill-' + tone + ' mono';
  }

  function updateKpis() {
    const featId = getFeaturedId();
    const featShort = getStrategyMeta(featId).short_zh || '策略A·顺势防雷';
    const initCap = getInitCap();

    const elEq = root.querySelector('[data-sim-kpi="equity"]');
    const elRet = root.querySelector('[data-sim-kpi="total_return"]');
    const elEqSub = root.querySelector('[data-sim-kpi="equity_sub"]');
    const elSpan = root.querySelector('[data-sim-kpi="span_note"]');
    const elSharpe = root.querySelector('[data-sim-kpi="sharpe"]');
    const elSortino = root.querySelector('[data-sim-kpi="sortino"]');
    const elRatioSub = root.querySelector('[data-sim-kpi="ratio_sub"]');
    const elMaxDd = root.querySelector('[data-sim-kpi="max_dd"]');
    const elBhDd = root.querySelector('[data-sim-kpi="bh_dd"]');
    const elDdSub = root.querySelector('[data-sim-kpi="dd_sub"]');
    const elCosts = root.querySelector('[data-sim-kpi="costs"]');
    const elDrag = root.querySelector('[data-sim-kpi="cost_drag"]');
    const elCostSub = root.querySelector('[data-sim-kpi="cost_sub"]');

    if (state.split === 'paper') {
      const tr = resolvePaperTrack(state.profile);
      const eq = num(tr.equity_usd) !== null ? num(tr.equity_usd) : initCap;
      const ret = num(tr.total_return) !== null ? num(tr.total_return) : (initCap > 0 ? eq / initCap - 1 : 0);
      const pnl = num(tr.net_profit_usd) !== null ? num(tr.net_profit_usd) : (eq - initCap);
      const maxDd = num(tr.max_drawdown);
      const curDd = num(tr.drawdown_pct);
      const costs = num(tr.total_costs_usd) || 0;
      const wr = num(tr.win_rate);
      const fillsN = Math.round(num(PAPER && PAPER.settled_fills_count) || 0);

      animateTicker('eq', elEq, eq, function(v) { return fmtUsd(v, false, 0); }, '—');
      setPillClass(elRet, toneOf(ret));
      if (elRet) elRet.textContent = fmtPct(ret, 2, true);
      if (elEqSub) elEqSub.textContent = '净赚亏 ' + fmtUsd(pnl, true, 0) + ' · 起步本金 ' + fmtUsd(initCap, false, 0);
      if (elSpan) elSpan.textContent = featShort + ' · 每日跟单虚拟账本';

      if (elSharpe) elSharpe.textContent = wr !== null ? ('赚钱天数 ' + fmtPct(wr, 1, false)) : '攒够天数后算分';
      if (elSortino) elSortino.textContent = '已记账 ' + fillsN + ' 笔';
      if (elRatioSub) elRatioSub.textContent = '每天按第二天真实开盘价自动结账，一天天攒出真成绩';

      const showDd = maxDd !== null ? maxDd : curDd;
      animateTicker('dd', elMaxDd, showDd !== null ? -Math.abs(showDd) : null, function(v) { return '最多回吐 ' + fmtDd(v, 2); }, '最多回吐 —');
      if (elBhDd) elBhDd.textContent = '眼下回落 ' + fmtDd(curDd, 2);
      if (elDdSub) elDdSub.textContent = '实时盯住盘中保命止损线与账户回血进度';

      animateTicker('cost', elCosts, costs, function(v) { return '共扣费 ' + fmtUsd(v, false, 2); }, '共扣费 —');
      if (elDrag) elDrag.textContent = '占本金 ' + fmtPct(initCap > 0 ? costs / initCap : 0, 2, false);
      if (elCostSub) elCostSub.textContent = '按真实券商手续费、滑点差价和换合约费实扣';
      return;
    }

    const sp = resolveSplitBlock(state.profile, state.cost, state.split);
    const strats = (sp && sp.strategies && typeof sp.strategies === 'object') ? sp.strategies : {};
    const st = strats[featId] || strats[Object.keys(strats)[0]] || {};
    const bh = strats.benchmark_bh || {};

    const eq = num(st.ending_equity_usd);
    const ret = num(st.total_return);
    const cagr = num(st.cagr);
    const actCagr = num(st.active_cagr_vs_bh);
    const sharpe = num(st.sharpe);
    const sortino = num(st.sortino);
    const calmar = num(st.calmar);
    const wr = num(st.win_rate);
    const pf = num(st.profit_factor);
    const maxDd = num(st.max_drawdown);
    const bhDd = num(bh.max_drawdown);
    const uw = Math.round(num(st.max_underwater_days) || 0);
    const stops = Math.round(num(st.stop_triggers) || 0);
    const gaps = Math.round(num(st.gap_stops) || 0);
    const costs = num(st.total_costs_usd);
    const drag = num(st.cost_drag_pct);
    const turn = num(st.annual_turnover);
    const avgExp = num(st.avg_exposure);

    animateTicker('eq', elEq, eq, function(v) { return fmtUsd(v, false, 0); }, '—');
    setPillClass(elRet, toneOf(ret));
    if (elRet) elRet.textContent = fmtPct(ret, 1, true);
    const pnlVal = num(st.net_profit_usd) !== null ? num(st.net_profit_usd) : (eq !== null ? (eq - initCap) : null);
    const pnlPrefix = pnlVal !== null ? ((pnlVal >= 0 ? '净赚 ' : '净亏 ') + fmtUsd(Math.abs(pnlVal), false, 0) + ' · ') : '';
    const sessCount = Math.round(num(sp && sp.sessions) || 0);
    if (elEqSub) {
      elEqSub.textContent = sessCount > 0 && sessCount < 45
        ? (pnlPrefix + '本金 ' + fmtUsd(initCap, false, 0) + '（短周期不强算年化）')
        : (pnlPrefix + '折合每年 ' + fmtPct(cagr, 1, true) + '（比死拿 ' + fmtPct(actCagr, 1, true) + '/年）');
    }
    if (elSpan) {
      const sess = Math.round(num(sp && sp.sessions) || 0);
      elSpan.textContent = (sp && sp.start_date && sp.end_date)
        ? (featShort + ' · ' + sp.start_date + ' ~ ' + sp.end_date + '（共 ' + sess + ' 个交易日）')
        : featShort;
    }

    animateTicker('sharpe', elSharpe, sharpe, function(v) { return '夏普分 ' + fmtRatio(v, 2); }, '夏普分 —');
    if (elSortino) elSortino.textContent = '抗跌分 ' + fmtRatio(sortino, 2);
    if (elRatioSub) elRatioSub.textContent = '收益回撤比 ' + fmtRatio(calmar, 2) + ' · 赚钱天数 ' + fmtPct(wr, 1, false) + ' · 赚亏比 ' + fmtRatio(pf, 2);

    animateTicker('dd', elMaxDd, maxDd !== null ? -Math.abs(maxDd) : null, function(v) { return '最多回吐 ' + fmtDd(v, 1); }, '最多回吐 —');
    if (elBhDd) elBhDd.textContent = '死拿得跌 ' + fmtDd(bhDd, 1);
    const gapTail = gaps > 0 ? ('（跳空 ' + gaps + ' 次）') : '';
    if (elDdSub) elDdSub.textContent = '最久熬了 ' + uw + ' 个交易日回本 · 保命止损救了 ' + stops + ' 次' + gapTail;

    animateTicker('cost', elCosts, costs, function(v) { return '共扣费 ' + fmtUsd(v, false, 0); }, '共扣费 —');
    if (elDrag) elDrag.textContent = '占本金 ' + fmtPct(drag, 2, false);
    const turnStr = turn !== null ? (turn.toFixed(1) + '趟') : '—';
    const expTail = avgExp !== null ? (' · 平均每天用 ' + fmtPct(avgExp, 0, false) + ' 仓位') : '';
    if (elCostSub) elCostSub.textContent = '一年大约倒手 ' + turnStr + expTail;
  }

  function decimateIndices(n, maxPts) {
    const out = [];
    if (n <= maxPts || maxPts < 4) {
      for (let i = 0; i < n; i++) out.push(i);
      return out;
    }
    const seen = {};
    const step = (n - 1) / (maxPts - 1);
    for (let k = 0; k < maxPts; k++) {
      const idx = Math.min(n - 1, Math.max(0, Math.round(k * step)));
      if (!seen[idx]) { seen[idx] = true; out.push(idx); }
    }
    if (!seen[n - 1]) out.push(n - 1);
    return out;
  }

  function buildPathD(xs, ys) {
    const parts = [];
    let down = false;
    for (let i = 0; i < xs.length; i++) {
      const y = ys[i];
      if (y === null || !Number.isFinite(y) || !Number.isFinite(xs[i])) {
        down = false;
        continue;
      }
      parts.push((down ? 'L' : 'M') + xs[i].toFixed(1) + ',' + y.toFixed(1));
      down = true;
    }
    return parts.join(' ');
  }

  function buildAreaD(xs, ys, baseY) {
    const segs = [];
    let cur = [];
    function flush() {
      if (cur.length >= 2) {
        const pts = cur.map(function(pt, idx) {
          return (idx === 0 ? 'M' : 'L') + pt[0].toFixed(1) + ',' + pt[1].toFixed(1);
        }).join(' ');
        segs.push(pts + ' L' + cur[cur.length - 1][0].toFixed(1) + ',' + baseY.toFixed(1) + ' L' + cur[0][0].toFixed(1) + ',' + baseY.toFixed(1) + ' Z');
      }
      cur = [];
    }
    for (let i = 0; i < xs.length; i++) {
      const y = ys[i];
      if (y === null || !Number.isFinite(y)) flush();
      else cur.push([xs[i], y]);
    }
    flush();
    return segs.join(' ');
  }

  function separatePills(items, minGap, yMin, yMax) {
    const sorted = items.slice().sort(function(a, b) { return a.trueY - b.trueY; });
    const placed = [];
    for (let i = 0; i < sorted.length; i++) {
      let y = Math.max(yMin, Math.min(yMax, sorted[i].trueY));
      if (placed.length && y - placed[placed.length - 1].drawY < minGap) {
        y = placed[placed.length - 1].drawY + minGap;
      }
      placed.push(Object.assign({}, sorted[i], { drawY: y }));
    }
    if (placed.length && placed[placed.length - 1].drawY > yMax) {
      placed[placed.length - 1].drawY = yMax;
      for (let i = placed.length - 2; i >= 0; i--) {
        if (placed[i + 1].drawY - placed[i].drawY < minGap) {
          placed[i].drawY = placed[i + 1].drawY - minGap;
        }
      }
      if (placed[0].drawY < yMin) {
        placed[0].drawY = yMin;
        for (let i = 1; i < placed.length; i++) {
          placed[i].drawY = Math.min(yMax, Math.max(placed[i].drawY, placed[i - 1].drawY + minGap));
        }
      }
    }
    return placed;
  }

  function collectActiveChartData() {
    const featId = getFeaturedId();
    const order = getStrategyOrder();
    if (state.split === 'paper') {
      const tr = resolvePaperTrack(state.profile);
      const curves = (tr && tr.curves && typeof tr.curves === 'object') ? tr.curves : {};
      const dates = Array.isArray(curves.dates) ? curves.dates : [];
      const series = [];
      if (dates.length >= 2) {
        const eq = Array.isArray(curves.equity) ? curves.equity : [];
        const dd = Array.isArray(curves.drawdown) ? curves.drawdown : computeDdFromEquity(eq);
        if (!state.hidden[featId]) {
          series.push({ id: featId, short_zh: '策略A·实盘虚拟账户', color: '#34d399', featured: true, dashed: false, equity: eq, drawdown: dd });
        }
        const bhEq = Array.isArray(curves.benchmark_equity) ? curves.benchmark_equity : [];
        if (bhEq.length >= 2 && !state.hidden.benchmark_bh) {
          const bhDd = Array.isArray(curves.benchmark_drawdown) ? curves.benchmark_drawdown : computeDdFromEquity(bhEq);
          series.push({ id: 'benchmark_bh', short_zh: '基准·买入持有', color: '#94a3b8', featured: false, dashed: true, equity: bhEq, drawdown: bhDd });
        }
      }
      return { dates: dates, series: series };
    }
    const sp = resolveSplitBlock(state.profile, state.cost, state.split);
    const curves = (sp && sp.curves && typeof sp.curves === 'object') ? sp.curves : {};
    const dates = Array.isArray(curves.dates) ? curves.dates : [];
    const stratCurves = (curves.strategies && typeof curves.strategies === 'object') ? curves.strategies : {};
    const series = [];
    for (let i = 0; i < order.length; i++) {
      const sid = order[i];
      if (state.hidden[sid]) continue;
      const sc = stratCurves[sid];
      if (!sc || !Array.isArray(sc.equity)) continue;
      const sm = getStrategyMeta(sid);
      series.push({
        id: sid,
        short_zh: sm.short_zh || sid,
        color: sm.color || '#94a3b8',
        featured: sid === featId,
        dashed: sid === 'benchmark_bh' && sid !== featId,
        equity: sc.equity,
        drawdown: Array.isArray(sc.drawdown) ? sc.drawdown : computeDdFromEquity(sc.equity)
      });
    }
    return { dates: dates, series: series };
  }

  let activeHoverCtx = null;

  function placeTooltip(e) {
    if (!tooltip) return;
    tooltip.style.display = 'block';
    const tw = tooltip.offsetWidth || 250;
    const th = tooltip.offsetHeight || 110;
    let lx = e.clientX + 14;
    if (lx + tw > window.innerWidth - 12) lx = Math.max(10, e.clientX - tw - 14);
    let ty = e.clientY - 18;
    if (ty + th > window.innerHeight - 10) ty = Math.max(10, window.innerHeight - th - 10);
    tooltip.style.left = lx + 'px';
    tooltip.style.top = Math.max(10, ty) + 'px';
  }

  function bindChartHover(ctx) {
    activeHoverCtx = ctx;
    const svg = document.getElementById('sim-equity-svg');
    const hit = document.getElementById('sim-equity-svg-hit');
    const xh = document.getElementById('sim-equity-svg-xhair');
    const dots = document.getElementById('sim-equity-svg-dots');
    if (!svg || !hit || !xh || !ctx || ctx.dates.length < 2) return;

    hit.addEventListener('mousemove', function(e) {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const vx = ((e.clientX - rect.left) / rect.width) * ctx.W;
      const ratio = (vx - ctx.PL) / ctx.plotW;
      const idx = Math.max(0, Math.min(ctx.dates.length - 1, Math.round(ratio * (ctx.dates.length - 1))));
      const xp = ctx.PL + (idx / Math.max(ctx.dates.length - 1, 1)) * ctx.plotW;
      xh.setAttribute('x1', xp.toFixed(1));
      xh.setAttribute('x2', xp.toFixed(1));
      xh.setAttribute('visibility', 'visible');

      const dotParts = [];
      let rowsHtml = '<div class="sim-tip-date mono">' + esc(String(ctx.dates[idx]).slice(0, 10)) + '</div>';
      for (let i = 0; i < ctx.series.length; i++) {
        const s = ctx.series[i];
        const ev = num(s.equity[idx]);
        const dv = num(s.drawdown[idx]);
        const ye = ctx.yEqOf(ev);
        const yd = ctx.yDdOf(dv);
        if (ye !== null) {
          dotParts.push('<circle cx="' + xp.toFixed(1) + '" cy="' + ye.toFixed(1) + '" r="3.4" fill="' + esc(s.color) + '" stroke="#030712" stroke-width="1"/>');
        }
        if (yd !== null) {
          dotParts.push('<circle cx="' + xp.toFixed(1) + '" cy="' + yd.toFixed(1) + '" r="2.6" fill="' + esc(s.color) + '" stroke="#030712" stroke-width="0.9"/>');
        }
        const cumRet = (ev !== null && ctx.initCap > 0) ? (ev / ctx.initCap - 1) : null;
        rowsHtml +=
          '<div class="sim-tip-row">' +
            '<span class="sim-tip-name"><i class="sim-tip-dot" style="background:' + esc(s.color) + '"></i>' + esc(s.short_zh) + '</span>' +
            '<span class="mono">' + esc(fmtUsd(ev, false, 0)) + ' <span class="sim-tone-' + toneOf(cumRet) + '">' + esc(fmtPct(cumRet, 1, true)) + '</span> · ' + esc(fmtDd(dv, 1)) + '</span>' +
          '</div>';
      }
      if (dots) dots.innerHTML = dotParts.join('');
      if (tooltip) {
        tooltip.innerHTML = rowsHtml;
        placeTooltip(e);
      }
    });

    hit.addEventListener('mouseleave', function() {
      xh.setAttribute('visibility', 'hidden');
      if (dots) dots.innerHTML = '';
      if (tooltip) tooltip.style.display = 'none';
    });
  }

  function renderChart() {
    if (!stageEl) return;
    const data = collectActiveChartData();
    const dates = data.dates;
    const seriesList = data.series;
    const initCap = getInitCap();

    if (dates.length < 2) {
      stageEl.innerHTML =
        '<div class="sim-empty-chart" data-role="sim-paper-empty">' +
          '<div class="sim-empty-badge">每日跟单虚拟账本 · 等待首日开盘结账</div>' +
          '<div class="sim-empty-title">虚拟净值曲线将在累计 2 个已成交交易日后自动绘制</div>' +
          '<p class="sim-empty-desc">系统已为你准备好 $100,000 起步的虚拟跟单账户，每次盘后跑完预测会自动记下明天的买卖计划；等第二天真实开盘价出来并扣完手续费和滑点差价后，这里就会自动画出「照着做 vs 一直死拿」的赚钱对比图。</p>' +
        '</div>';
      activeHoverCtx = null;
      return;
    }
    if (!seriesList.length) {
      stageEl.innerHTML =
        '<div class="sim-empty-chart">' +
          '<div class="sim-empty-title">请至少启用一条策略图例以显示曲线</div>' +
        '</div>';
      activeHoverCtx = null;
      return;
    }

    const W = 1120, H = 390, PL = 78, PR = 94, plotW = W - PL - PR;
    const yEqTop = 18, yEqBot = 242, yDdTop = 268, yDdBot = 362;
    const n = dates.length;
    const idxs = decimateIndices(n, 760);
    const xs = idxs.map(function(idx) { return PL + (idx / Math.max(n - 1, 1)) * plotW; });

    const allEq = [initCap];
    const allDd = [];
    for (let s = 0; s < seriesList.length; s++) {
      const eqA = seriesList[s].equity || [];
      const ddA = seriesList[s].drawdown || [];
      for (let k = 0; k < idxs.length; k++) {
        const ev = num(eqA[idxs[k]]);
        if (ev !== null && ev > 0) allEq.push(ev);
        const dv = num(ddA[idxs[k]]);
        if (dv !== null) allDd.push(Math.min(0, dv > 0 ? -Math.abs(dv) : dv));
      }
    }

    let yEqOf, eqTicks;
    if (state.logScale) {
      const minRaw = Math.max(1, Math.min.apply(null, allEq));
      const maxRaw = Math.max(minRaw * 1.05, Math.max.apply(null, allEq));
      const lMin = Math.log(minRaw), lMax = Math.log(maxRaw);
      const pad = Math.max(0.04, (lMax - lMin) * 0.08);
      const loS = lMin - pad, hiS = lMax + pad;
      yEqOf = function(v) {
        const fv = num(v);
        if (fv === null || fv <= 0) return null;
        const r = (Math.log(Math.max(fv, 1)) - loS) / Math.max(hiS - loS, 1e-9);
        return yEqBot - Math.max(0, Math.min(1, r)) * (yEqBot - yEqTop);
      };
      eqTicks = [0, 1, 2, 3, 4].map(function(k) { return Math.exp(loS + (hiS - loS) * k / 4); });
    } else {
      const minRaw = Math.min.apply(null, allEq);
      const maxRaw = Math.max.apply(null, allEq);
      const span = Math.max(maxRaw - minRaw, Math.max(initCap * 0.04, 1));
      const loE = Math.max(0, minRaw - span * 0.08);
      const hiE = maxRaw + span * 0.09;
      yEqOf = function(v) {
        const fv = num(v);
        if (fv === null) return null;
        const r = (fv - loE) / Math.max(hiE - loE, 1e-9);
        return yEqBot - Math.max(0, Math.min(1, r)) * (yEqBot - yEqTop);
      };
      eqTicks = [0, 1, 2, 3, 4].map(function(k) { return loE + (hiE - loE) * k / 4; });
    }

    const minDdVal = allDd.length ? Math.min.apply(null, allDd) * 1.12 : -0.10;
    const ddFloor = Math.max(-1, Math.min(-0.05, minDdVal));
    function yDdOf(v) {
      const fv = num(v);
      if (fv === null) return null;
      const d = Math.max(ddFloor, Math.min(0, fv > 0 ? -Math.abs(fv) : fv));
      const r = d / Math.min(ddFloor, -1e-6);
      return yDdTop + Math.max(0, Math.min(1, r)) * (yDdBot - yDdTop);
    }

    const featColor = (getStrategyMeta(getFeaturedId()).color) || '#34d399';
    const elems = [
      '<defs>',
      '<linearGradient id="sim-eq-grad" x1="0" y1="0" x2="0" y2="1">',
      '<stop offset="0%" stop-color="' + esc(featColor) + '" stop-opacity="0.24"/>',
      '<stop offset="100%" stop-color="' + esc(featColor) + '" stop-opacity="0.01"/>',
      '</linearGradient>',
      '<linearGradient id="sim-dd-bh-grad" x1="0" y1="0" x2="0" y2="1">',
      '<stop offset="0%" stop-color="#fb7185" stop-opacity="0.04"/>',
      '<stop offset="100%" stop-color="#fb7185" stop-opacity="0.22"/>',
      '</linearGradient>',
      '<linearGradient id="sim-dd-feat-grad" x1="0" y1="0" x2="0" y2="1">',
      '<stop offset="0%" stop-color="' + esc(featColor) + '" stop-opacity="0.04"/>',
      '<stop offset="100%" stop-color="' + esc(featColor) + '" stop-opacity="0.24"/>',
      '</linearGradient>',
      '</defs>',
      '<rect x="' + PL + '" y="' + yEqTop + '" width="' + plotW + '" height="' + (yEqBot - yEqTop) + '" rx="8" fill="rgba(15,23,42,0.46)" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>',
      '<rect x="' + PL + '" y="' + yDdTop + '" width="' + plotW + '" height="' + (yDdBot - yDdTop) + '" rx="8" fill="rgba(15,23,42,0.40)" stroke="rgba(148,163,184,0.12)" stroke-width="1"/>'
    ];

    eqTicks.forEach(function(tv) {
      const yt = yEqOf(tv);
      if (yt === null) return;
      elems.push('<line x1="' + PL + '" y1="' + yt.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yt.toFixed(1) + '" stroke="rgba(148,163,184,0.10)" stroke-width="1"/>');
      elems.push('<text x="' + (PL - 8) + '" y="' + (yt + 3.5).toFixed(1) + '" fill="#94a3b8" font-size="10.5" text-anchor="end" class="mono">' + esc(fmtCompactUsd(tv)) + '</text>');
    });

    const yBase = yEqOf(initCap);
    if (yBase !== null && yBase >= yEqTop && yBase <= yEqBot) {
      elems.push('<line x1="' + PL + '" y1="' + yBase.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yBase.toFixed(1) + '" stroke="rgba(148,163,184,0.42)" stroke-dasharray="4,4" stroke-width="1"/>');
      elems.push('<text x="' + (W - PR - 8) + '" y="' + Math.max(yEqTop + 12, yBase - 5).toFixed(1) + '" fill="#94a3b8" font-size="10" text-anchor="end" opacity="0.82">' + esc(fmtCompactUsd(initCap)) + ' 起步本金线</text>');
    }

    [0, ddFloor * 0.5, ddFloor].forEach(function(dv) {
      const yd = yDdOf(dv);
      if (yd === null) return;
      elems.push('<line x1="' + PL + '" y1="' + yd.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yd.toFixed(1) + '" stroke="rgba(148,163,184,0.10)" stroke-width="1"/>');
      elems.push('<text x="' + (PL - 8) + '" y="' + (yd + 3.5).toFixed(1) + '" fill="#94a3b8" font-size="10.5" text-anchor="end" class="mono">' + Math.round(dv * 100) + '%</text>');
    });

    elems.push('<text x="' + (PL + 8) + '" y="' + (yEqTop + 13) + '" fill="#cbd5e1" font-size="10.5" font-weight="600" opacity="0.88">账上总资产走势（' + (state.logScale ? '按翻倍比例看' : '普通金额刻度') + '）</text>');
    elems.push('<text x="' + (PL + 8) + '" y="' + (yDdTop - 7) + '" fill="#94a3b8" font-size="10.5" font-weight="600">半路从最高点回吐了多少 %（坑越浅越抗跌）</text>');

    const nX = Math.min(6, Math.max(2, n));
    for (let k = 0; k < nX; k++) {
      const di = Math.round(k * (n - 1) / Math.max(nX - 1, 1));
      const xd = PL + (di / Math.max(n - 1, 1)) * plotW;
      if (k > 0 && k < nX - 1) {
        elems.push('<line x1="' + xd.toFixed(1) + '" y1="' + yEqTop + '" x2="' + xd.toFixed(1) + '" y2="' + yEqBot + '" stroke="rgba(148,163,184,0.06)" stroke-width="1"/>');
        elems.push('<line x1="' + xd.toFixed(1) + '" y1="' + yDdTop + '" x2="' + xd.toFixed(1) + '" y2="' + yDdBot + '" stroke="rgba(148,163,184,0.06)" stroke-width="1"/>');
      }
      const anchor = k === 0 ? 'start' : (k === nX - 1 ? 'end' : 'middle');
      elems.push('<text x="' + xd.toFixed(1) + '" y="' + (H - 9) + '" fill="#94a3b8" font-size="10.5" text-anchor="' + anchor + '" class="mono">' + esc(String(dates[di]).slice(0, 10)) + '</text>');
    }

    const ordered = seriesList.slice().sort(function(a, b) { return (a.featured ? 1 : 0) - (b.featured ? 1 : 0); });
    ordered.forEach(function(s) {
      const ysDd = idxs.map(function(i) { return yDdOf(s.drawdown[i]); });
      if (s.dashed) {
        const aD = buildAreaD(xs, ysDd, yDdTop);
        if (aD) elems.push('<path d="' + aD + '" fill="url(#sim-dd-bh-grad)" stroke="none"/>');
      } else if (s.featured) {
        const aD = buildAreaD(xs, ysDd, yDdTop);
        if (aD) elems.push('<path d="' + aD + '" fill="url(#sim-dd-feat-grad)" stroke="none"/>');
      }
    });

    const pills = [];
    ordered.forEach(function(s) {
      const ysEq = idxs.map(function(i) { return yEqOf(s.equity[i]); });
      const ysDd = idxs.map(function(i) { return yDdOf(s.drawdown[i]); });
      if (s.featured) {
        const eqA = buildAreaD(xs, ysEq, yEqBot);
        if (eqA) elems.push('<path d="' + eqA + '" fill="url(#sim-eq-grad)" stroke="none"/>');
      }
      const dash = s.dashed ? ' stroke-dasharray="5,4"' : '';
      const sw = s.featured ? '2.4' : (s.dashed ? '1.6' : '1.8');
      const op = s.featured ? '0.98' : (s.dashed ? '0.82' : '0.88');
      const eqD = buildPathD(xs, ysEq);
      if (eqD) elems.push('<path d="' + eqD + '" fill="none" stroke="' + esc(s.color) + '" stroke-width="' + sw + '"' + dash + ' opacity="' + op + '" stroke-linejoin="round" stroke-linecap="round"/>');
      const ddD = buildPathD(xs, ysDd);
      if (ddD) elems.push('<path d="' + ddD + '" fill="none" stroke="' + esc(s.color) + '" stroke-width="' + (s.featured ? '1.9' : '1.35') + '"' + dash + ' opacity="' + op + '" stroke-linejoin="round" stroke-linecap="round"/>');

      for (let k = idxs.length - 1; k >= 0; k--) {
        const lv = num(s.equity[idxs[k]]);
        if (lv !== null) {
          const ly = yEqOf(lv);
          if (ly !== null) pills.push({ trueY: ly, text: fmtCompactUsd(lv), color: s.color, featured: s.featured });
          break;
        }
      }
    });

    const placed = separatePills(pills, 20, yEqTop + 10, yEqBot - 10);
    const pillW = PR - 12;
    placed.forEach(function(p) {
      if (Math.abs(p.drawY - p.trueY) > 1.5) {
        elems.push('<line x1="' + (W - PR) + '" y1="' + p.trueY.toFixed(1) + '" x2="' + (W - PR + 6) + '" y2="' + p.drawY.toFixed(1) + '" stroke="' + esc(p.color) + '" stroke-width="1" opacity="0.65"/>');
      }
      const bg = p.featured ? 'rgba(6, 78, 59, 0.85)' : 'rgba(15, 23, 42, 0.90)';
      elems.push('<rect x="' + (W - PR + 6) + '" y="' + (p.drawY - 9).toFixed(1) + '" width="' + pillW + '" height="18" rx="4" fill="' + bg + '" stroke="' + esc(p.color) + '" stroke-width="0.9"/>');
      elems.push('<text x="' + (W - PR + 6 + pillW / 2).toFixed(1) + '" y="' + (p.drawY + 3.5).toFixed(1) + '" fill="#f8fafc" font-size="10" font-weight="600" text-anchor="middle" class="mono">' + esc(p.text) + '</text>');
    });

    elems.push('<line id="sim-equity-svg-xhair" x1="0" y1="' + yEqTop + '" x2="0" y2="' + yDdBot + '" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1" visibility="hidden"/>');
    elems.push('<g id="sim-equity-svg-dots"></g>');
    elems.push('<rect id="sim-equity-svg-hit" x="' + PL + '" y="' + yEqTop + '" width="' + plotW + '" height="' + (yDdBot - yEqTop) + '" fill="transparent" style="cursor:crosshair"/>');

    stageEl.innerHTML = '<svg id="sim-equity-svg" viewBox="0 0 ' + W + ' ' + H + '" width="100%" role="img" aria-label="模拟净值与水下回撤双层走势图">' + elems.join('') + '</svg>';
    bindChartHover({ W: W, PL: PL, plotW: plotW, dates: dates, series: seriesList, initCap: initCap, yEqOf: yEqOf, yDdOf: yDdOf });
  }

  function updateTables() {
    const order = getStrategyOrder();
    const yBody = document.getElementById('sim-yearly-tbody');
    const effSplitKey = state.split === 'paper' ? 'holdout' : state.split;
    const sp = resolveSplitBlock(state.profile, state.cost, effSplitKey);
    const yearly = (sp && Array.isArray(sp.yearly)) ? sp.yearly : [];

    if (yBody) {
      if (!yearly.length) {
        yBody.innerHTML = '<tr><td colspan="' + (2 + order.length) + '" class="sim-empty-td">当前窗口暂无分年度归因数据。</td></tr>';
      } else {
        yBody.innerHTML = yearly.map(function(row) {
          const yr = String(row.year || '—');
          const sess = Math.round(num(row.sessions) || 0);
          const focus = Boolean(row.is_regime_focus) || Boolean(REGIME_LABELS[yr]);
          const badge = REGIME_LABELS[yr] || (focus ? '焦点行情' : '');
          const bHtml = badge ? ('<span class="sim-regime-badge">' + esc(badge) + '</span>') : '';
          const sm = (row.strategies && typeof row.strategies === 'object') ? row.strategies : {};
          let tds = '<td class="mono sim-yr-cell"><b>' + esc(yr) + '</b>' + bHtml + '</td><td class="mono sim-muted-td">' + sess + '</td>';
          order.forEach(function(sid) {
            const st = sm[sid];
            if (!st) { tds += '<td class="mono sim-muted-td">—</td>'; return; }
            const rv = num(st.return);
            const dv = num(st.max_drawdown);
            tds += '<td class="mono"><span class="sim-tone-' + toneOf(rv) + '">' + esc(fmtPct(rv, 1, true)) + '</span><span class="sim-cell-dd">最大坑 ' + esc(fmtDd(dv, 1)) + '</span></td>';
          });
          return '<tr' + (focus ? ' class="sim-regime-row"' : '') + '>' + tds + '</tr>';
        }).join('');
      }
    }

    const fBody = document.getElementById('sim-fills-tbody');
    if (fBody) {
      const tr = resolvePaperTrack(state.profile);
      const fills = Array.isArray(tr.recent_fills) ? tr.recent_fills : [];
      if (!fills.length) {
        fBody.innerHTML = '<tr><td colspan="9" class="sim-empty-td">暂无已核销实盘虚拟成交 — 首个次日开盘撮合完成后将自动记录于此。</td></tr>';
      } else {
        const latest = fills.slice().sort(function(a, b) {
          return String((b && b.exec_date) || '').localeCompare(String((a && a.exec_date) || ''));
        }).slice(0, 10);
        fBody.innerHTML = latest.map(function(item) {
          const rawAct = String(item.action || 'hold');
          let pair = ACTION_LABELS[rawAct] || [rawAct, 'neutral'];
          if (item.gap_stop) pair = ['跳空止损', 'bear'];
          else if (item.stop_triggered) pair = ['盘中止损', 'bear'];
          const op = num(item.exec_open_raw !== undefined ? item.exec_open_raw : item.open_price);
          const cp = num(item.exec_close_raw !== undefined ? item.exec_close_raw : item.close_price);
          let posTxt;
          if (state.profile === 'mnq_futures') {
            const pc = Math.round(num(item.prev_contracts) || 0);
            const ec = Math.round(num(item.end_contracts !== undefined ? item.end_contracts : item.open_contracts) || 0);
            const ew = num(item.end_weight);
            posTxt = pc + '手 → ' + ec + '手' + (ew !== null ? (' (' + fmtPct(ew, 0, false) + ')') : '');
          } else {
            posTxt = fmtPct(item.prev_weight, 0, false) + ' → ' + fmtPct(item.end_weight !== undefined ? item.end_weight : item.open_target_weight, 0, false);
          }
          const eqAfter = item.ending_equity_usd !== undefined ? item.ending_equity_usd : (item.state_after && item.state_after.equity_usd);
          const pnl = num(item.net_pnl_usd);
          return '<tr>' +
            '<td class="mono">' + esc(item.exec_date || '—') + '</td>' +
            '<td class="mono sim-muted-td">' + esc(item.signal_date || '—') + '</td>' +
            '<td><span class="sim-pill sim-pill-' + pair[1] + '">' + esc(pair[0]) + '</span></td>' +
            '<td class="mono">' + esc(fmtPrice(op) + ' / ' + fmtPrice(cp)) + '</td>' +
            '<td class="mono">' + esc(posTxt) + '</td>' +
            '<td class="mono sim-muted-td">' + esc(fmtUsd(item.total_cost_usd, false, 2)) + '</td>' +
            '<td class="mono sim-tone-' + toneOf(pnl) + '">' + esc(fmtUsd(pnl, true, 2)) + '</td>' +
            '<td class="mono"><b>' + esc(fmtUsd(eqAfter, false, 0)) + '</b></td>' +
            '<td class="sim-note-td">' + esc(item.note_zh || '—') + '</td>' +
          '</tr>';
        }).join('');
      }
    }

    const metaEl = root.querySelector('[data-role="sim-drawer-meta"]');
    if (metaEl) {
      const fn = Math.round(num(PAPER && PAPER.settled_fills_count) || 0);
      metaEl.textContent = '共 ' + yearly.length + ' 年明细 · 实盘虚拟成交 ' + fn + ' 笔';
    }
  }

  function updateRangeProfitStrip() {
    const strip = root.querySelector('[data-role="sim-range-profit-strip"]');
    if (!strip) return;
    if (!SIM || !SIM.profiles || state.split === 'paper') {
      strip.hidden = true;
      return;
    }
    strip.hidden = false;
    const sp = resolveSplitBlock(state.profile, state.cost, state.split);
    const headEl = strip.querySelector('[data-role="sim-range-profit-head"]');
    const gridEl = strip.querySelector('[data-role="sim-range-profit-grid"]');
    if (!sp || sp.error_zh) {
      if (headEl) headEl.innerHTML = '<span class="sim-range-warn">⚠️ ' + esc((sp && sp.error_zh) || '暂无该区间交易数据') + '</span>';
      if (gridEl) gridEl.innerHTML = '';
      return;
    }
    const cap = getInitCap();
    const snapHint = sp.snapped ? ' <span class="sim-range-warn">（非交易日已自动对齐最近开盘日）</span>' : '';
    if (headEl) {
      headEl.innerHTML =
        '<span>所选时间段算账结果：<b class="mono">' + esc(sp.start_date) + ' → ' + esc(sp.end_date) +
        '</b>（共 <b>' + Math.round(num(sp.sessions) || 0) + '</b> 个交易日 · 投入本金 <b class="mono">' + esc(fmtUsd(cap, false, 0)) + '</b>）' + snapHint + '</span>';
    }
    if (gridEl) {
      const order = getStrategyOrder();
      const strats = sp.strategies || {};
      const selSid = getFeaturedId();
      gridEl.innerHTML = order.map(function(sid) {
        const st = strats[sid];
        if (!st) return '';
        const sm = getStrategyMeta(sid);
        const col = sm.color || '#94a3b8';
        const isSel = sid === selSid;
        const selCls = isSel ? ' is-selected' : '';
        const selBadge = isSel ? '<span class="sim-sel-tag">当前查看</span>' : '';
        const eq = num(st.ending_equity_usd);
        const pnl = num(st.net_profit_usd) !== null ? num(st.net_profit_usd) : (eq !== null ? eq - cap : null);
        const ret = num(st.total_return);
        const dd = num(st.max_drawdown);
        const verb = (pnl !== null && pnl < 0) ? '净亏 ' : '净赚 ';
        return (
          '<div class="sim-profit-tile' + selCls + '" role="button" tabindex="0" aria-pressed="' + (isSel ? 'true' : 'false') + '" style="--tile-accent:' + esc(col) + '" data-sim-profit-tile="' + esc(sid) + '" data-sim-select-strategy="' + esc(sid) + '">' +
            '<div class="sim-profit-tile-head"><span class="sim-tile-name"><i class="sim-tip-dot" style="background:' + esc(col) + '"></i><b>' + esc(sm.short_zh || sid) + '</b>' + selBadge + '</span><span class="sim-help-q" data-sim-tip-sid="' + esc(sid) + '">?</span></div>' +
            '<div class="sim-profit-tile-val mono sim-tone-' + toneOf(pnl) + '">' + verb + esc(fmtUsd(pnl !== null ? Math.abs(pnl) : null, false, 0)) + ' (' + esc(fmtPct(ret, 1, true)) + ')</div>' +
            '<div class="sim-profit-tile-sub mono">期末 ' + esc(fmtUsd(eq, false, 0)) + ' · 最大坑 ' + esc(fmtDd(dd, 1)) + '</div>' +
          '</div>'
        );
      }).join('');
      gridEl.querySelectorAll('[data-sim-select-strategy]').forEach(function(tile) {
        tile.addEventListener('click', function() {
          const sid = tile.getAttribute('data-sim-select-strategy');
          if (!sid) return;
          state.selectedStrategy = sid;
          state.hidden[sid] = false;
          root.querySelectorAll('[data-sim-strategy="' + sid + '"]').forEach(function(b) {
            b.classList.add('active');
            b.setAttribute('aria-pressed', 'true');
          });
          refreshAll();
        });
        tile.addEventListener('keydown', function(ev) {
          if (ev.key === 'Enter' || ev.key === ' ') {
            ev.preventDefault();
            tile.click();
          }
        });
      });
    }
    bindSchemeTooltips();
  }

  function renderSchemeTooltipHtml(sid) {
    const info = SCHEME_TOOLTIPS[sid];
    if (!info) return '';
    const items = (info.bullets || []).map(function(b) { return '<li>' + esc(b) + '</li>'; }).join('');
    return (
      '<div class="sim-scheme-tip">' +
        '<div class="sim-scheme-tip-title"><i class="sim-tip-dot" style="background:' + esc(info.color) + '"></i><span>' + esc(info.title) + '</span></div>' +
        '<div class="sim-scheme-tip-one">' + esc(info.one) + '</div>' +
        '<ul class="sim-scheme-tip-list">' + items + '</ul>' +
        '<div class="sim-scheme-tip-fit">' + esc(info.fit) + '</div>' +
      '</div>'
    );
  }

  function bindSchemeTooltips() {
    if (!tooltip) return;
    root.querySelectorAll('[data-sim-tip-sid]').forEach(function(el) {
      if (el.getAttribute('data-tip-bound') === '1') return;
      el.setAttribute('data-tip-bound', '1');
      el.addEventListener('mouseenter', function(e) {
        const sid = el.getAttribute('data-sim-tip-sid');
        const htmlContent = renderSchemeTooltipHtml(sid);
        if (!htmlContent) return;
        tooltip.innerHTML = htmlContent;
        placeTooltip(e);
      });
      el.addEventListener('mousemove', function(e) {
        if (tooltip.style.display === 'block') placeTooltip(e);
      });
      el.addEventListener('mouseleave', function() {
        tooltip.style.display = 'none';
      });
    });
  }

  function syncDateInputsFromSplit() {
    const sInput = root.querySelector('[data-role="sim-start-date"]');
    const eInput = root.querySelector('[data-role="sim-end-date"]');
    if (!sInput || !eInput) return;
    if (state.split === 'custom') {
      if (state.customStart) sInput.value = state.customStart;
      if (state.customEnd) eInput.value = state.customEnd;
      return;
    }
    if (state.split === 'paper') return;
    const raw = resolveRawSplitBlock(state.profile, state.cost, state.split);
    if (raw && raw.start_date && raw.end_date) {
      sInput.value = raw.start_date;
      eInput.value = raw.end_date;
      state.customStart = raw.start_date;
      state.customEnd = raw.end_date;
    }
  }

  function syncControlStates() {
    root.querySelectorAll('[data-sim-profile]').forEach(function(btn) {
      const act = btn.getAttribute('data-sim-profile') === state.profile;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-selected', act ? 'true' : 'false');
    });
    root.querySelectorAll('[data-sim-split]').forEach(function(btn) {
      const act = btn.getAttribute('data-sim-split') === state.split;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-selected', act ? 'true' : 'false');
    });
    root.querySelectorAll('[data-sim-cost]').forEach(function(btn) {
      const act = btn.getAttribute('data-sim-cost') === state.cost;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-selected', act ? 'true' : 'false');
    });
    root.querySelectorAll('[data-sim-quick]').forEach(function(btn) {
      btn.classList.toggle('active', state.split === 'custom' && btn.getAttribute('data-sim-quick') === state.quickKey);
    });
    const logBtn = root.querySelector('[data-sim-log-toggle]');
    if (logBtn) {
      logBtn.classList.toggle('active', state.logScale);
      logBtn.setAttribute('aria-pressed', state.logScale ? 'true' : 'false');
    }
    const costGrp = root.querySelector('[data-role="sim-cost-group"]');
    if (costGrp) costGrp.classList.toggle('is-muted', state.split === 'paper');
    const calcBar = root.querySelector('[data-role="sim-custom-range-bar"]');
    if (calcBar) calcBar.style.display = (state.split === 'paper' || !SIM || !SIM.profiles) ? 'none' : '';
  }

  function refreshAll() {
    syncControlStates();
    syncDateInputsFromSplit();
    updateRangeProfitStrip();
    updateOrderBeam();
    updateKpis();
    renderChart();
    updateTables();
    bindSchemeTooltips();
  }

  // Bind spotlight mousemove
  root.querySelectorAll('.sim-spotlight-card').forEach(function(card) {
    card.addEventListener('mousemove', function(e) {
      const r = card.getBoundingClientRect();
      card.style.setProperty('--sim-mx', (e.clientX - r.left) + 'px');
      card.style.setProperty('--sim-my', (e.clientY - r.top) + 'px');
    });
  });

  // Bind tab controls
  root.querySelectorAll('[data-sim-profile]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const v = btn.getAttribute('data-sim-profile');
      if (v && v !== state.profile) { state.profile = v; refreshAll(); }
    });
  });
  root.querySelectorAll('[data-sim-split]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const v = btn.getAttribute('data-sim-split');
      if (!v) return;
      if (v !== 'custom') state.quickKey = '';
      if (v === 'custom' && (!state.customStart || !state.customEnd)) {
        const sIn = root.querySelector('[data-role="sim-start-date"]');
        const eIn = root.querySelector('[data-role="sim-end-date"]');
        state.customStart = (sIn && sIn.value) || '';
        state.customEnd = (eIn && eIn.value) || '';
      }
      if (v !== state.split) { state.split = v; refreshAll(); }
    });
  });

  function applyManualRangeFromInputs() {
    const sIn = root.querySelector('[data-role="sim-start-date"]');
    const eIn = root.querySelector('[data-role="sim-end-date"]');
    const cIn = root.querySelector('[data-role="sim-custom-capital"]');
    if (cIn) {
      const cv = num(cIn.value);
      state.customCap = (cv !== null && cv >= 100) ? cv : getBaseInitCap();
    }
    if (sIn && eIn && sIn.value && eIn.value) {
      state.customStart = sIn.value;
      state.customEnd = eIn.value;
      state.split = 'custom';
    }
    refreshAll();
  }

  const sDateInput = root.querySelector('[data-role="sim-start-date"]');
  const eDateInput = root.querySelector('[data-role="sim-end-date"]');
  const capInput = root.querySelector('[data-role="sim-custom-capital"]');
  const applyBtn = root.querySelector('[data-role="sim-apply-range"]');
  if (sDateInput) sDateInput.addEventListener('change', function() { state.quickKey = ''; applyManualRangeFromInputs(); });
  if (eDateInput) eDateInput.addEventListener('change', function() { state.quickKey = ''; applyManualRangeFromInputs(); });
  if (capInput) capInput.addEventListener('change', function() {
    const cv = num(capInput.value);
    state.customCap = (cv !== null && cv >= 100) ? cv : getBaseInitCap();
    refreshAll();
  });
  if (applyBtn) applyBtn.addEventListener('click', function() { applyManualRangeFromInputs(); });

  root.querySelectorAll('[data-sim-quick]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const qk = btn.getAttribute('data-sim-quick');
      if (!qk) return;
      if (qk === 'reset') {
        state.quickKey = '';
        state.customCap = getBaseInitCap();
        if (capInput) capInput.value = String(Math.round(state.customCap));
        state.split = 'holdout';
        refreshAll();
        return;
      }
      const dates = getAvailableDailyDates();
      if (dates.length < 2) return;
      const lastIdx = dates.length - 1;
      const endDt = dates[lastIdx];
      let sDt = dates[0], eDt = endDt;
      if (qk === '1m') sDt = dates[Math.max(0, lastIdx - 21)];
      else if (qk === '3m') sDt = dates[Math.max(0, lastIdx - 63)];
      else if (qk === '6m') sDt = dates[Math.max(0, lastIdx - 126)];
      else if (qk === '1y') sDt = dates[Math.max(0, lastIdx - 252)];
      else if (qk === 'ytd') sDt = endDt.slice(0, 4) + '-01-01';
      else if (qk === '2022') { sDt = '2022-01-01'; eDt = '2022-12-31'; }
      else if (qk === '2020') { sDt = '2020-01-01'; eDt = '2020-12-31'; }
      state.quickKey = qk;
      state.customStart = sDt;
      state.customEnd = eDt;
      state.split = 'custom';
      refreshAll();
    });
  });
  root.querySelectorAll('[data-sim-cost]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const v = btn.getAttribute('data-sim-cost');
      if (v && v !== state.cost) { state.cost = v; refreshAll(); }
    });
  });
  const logToggle = root.querySelector('[data-sim-log-toggle]');
  if (logToggle) {
    logToggle.addEventListener('click', function() {
      state.logScale = !state.logScale;
      syncControlStates();
      renderChart();
    });
  }
  root.querySelectorAll('[data-sim-strategy]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const sid = btn.getAttribute('data-sim-strategy');
      if (!sid) return;
      state.hidden[sid] = !state.hidden[sid];
      const active = !state.hidden[sid];
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      renderChart();
    });
  });

  // Initial hydrate (binds hover on server-rendered SVG & syncs initial ticker cache)
  refreshAll();
})();
"""


def compact_sim_summary_for_audit(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow payload copy omitting bulky nested curve arrays duplicated in #sim-workbench-data."""
    sim = payload.get("simulation_summary")
    if not isinstance(sim, dict) or not isinstance(sim.get("profiles"), dict):
        return payload
    compact_profiles: dict[str, Any] = {}
    for p_key, p_val in sim["profiles"].items():
        if not isinstance(p_val, dict):
            compact_profiles[p_key] = p_val
            continue
        by_cost_out: dict[str, Any] = {}
        for c_key, c_val in (p_val.get("by_cost") or {}).items():
            if not isinstance(c_val, dict):
                by_cost_out[c_key] = c_val
                continue
            splits_out: dict[str, Any] = {}
            for s_key, s_val in (c_val.get("splits") or {}).items():
                if isinstance(s_val, dict):
                    splits_out[s_key] = {k: v for k, v in s_val.items() if k != "curves"}
                else:
                    splits_out[s_key] = s_val
            by_cost_out[c_key] = {**c_val, "splits": splits_out}
        compact_profiles[p_key] = {
            **{k: v for k, v in p_val.items() if k != "daily_series"},
            "by_cost": by_cost_out,
        }
    compact_sim = {k: v for k, v in sim.items() if k != "daily_dates"}
    compact_sim["profiles"] = compact_profiles
    return {**payload, "simulation_summary": compact_sim}


def format_sim_terminal_line(
    sim_summary: dict[str, Any] | None,
    paper_portfolio: dict[str, Any] | None,
) -> str:
    """Format a concise 1-line terminal summary of virtual portfolio & 2y Holdout simulated PnL."""
    parts: list[str] = []
    if isinstance(sim_summary, dict):
        ho = (
            ((((sim_summary.get("profiles") or {}).get("qqq_1x") or {}).get("by_cost") or {}).get("1.0") or {})
            .get("splits", {})
            .get("holdout", {})
            .get("strategies", {})
        )
        feat_id = str(sim_summary.get("featured_strategy_id") or "long_only_risk_managed")
        st = ho.get(feat_id)
        bh = ho.get("benchmark_bh")
        if isinstance(st, dict) and isinstance(bh, dict):
            parts.append(
                f"近2年闭卷模拟($100k): 策略A ${float(st.get('ending_equity_usd', 100000)):,.0f} "
                f"(Sharpe {float(st.get('sharpe', 0)):.2f}, 回撤 {float(st.get('max_drawdown', 0))*100:.1f}%) "
                f"vs 买入持有(Sharpe {float(bh.get('sharpe', 0)):.2f}, 回撤 {float(bh.get('max_drawdown', 0))*100:.1f}%)"
            )
    if isinstance(paper_portfolio, dict):
        q_trk = (paper_portfolio.get("tracks") or {}).get("qqq_1x") or {}
        po = q_trk.get("pending_order")
        if isinstance(po, dict):
            stop_s = f", 止损 {float(po['stop_price_raw']):,.0f}" if po.get("stop_price_raw") else ""
            parts.append(
                f"次日虚拟计划: {po.get('stance_label_zh', '观望')} (目标仓位 {float(po.get('target_weight', 0))*100:.0f}%{stop_s})"
            )
    return ("💰 " + " ｜ ".join(parts)) if parts else ""


__all__ = [
    "SIM_EMBED_HOST_CSS",
    "SIM_EMBED_PARENT_RESIZE_JS",
    "SIM_STANDALONE_PAGE_CSS",
    "SIM_WORKBENCH_CSS",
    "SIM_WORKBENCH_JS",
    "compact_sim_summary_for_audit",
    "format_sim_terminal_line",
    "render_embedded_sim_iframe_host",
    "render_sim_header_pill",
    "render_sim_workbench_section",
    "render_standalone_sim_html",
]


SIM_STANDALONE_PAGE_CSS = """
  :root {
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
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    min-height: 100%;
    background-color: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  body::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
      radial-gradient(ellipse 75% 42% at 50% -8%, rgba(52, 211, 153, 0.14), transparent 68%),
      radial-gradient(ellipse 45% 32% at 86% 6%, rgba(56, 189, 248, 0.13), transparent 70%),
      radial-gradient(rgba(148, 163, 184, 0.12) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 24px 24px;
  }
  .sim-page-wrap {
    position: relative;
    z-index: 1;
    width: 100%;
    max-width: min(97vw, 1920px);
    margin: 0 auto;
    padding: clamp(18px, 1.8vw, 30px) clamp(16px, 2.2vw, 36px) 40px;
  }
  .mono {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }
  @keyframes borderBeamSpin {
    from { transform: translate(-50%, -50%) rotate(0deg); }
    to { transform: translate(-50%, -50%) rotate(360deg); }
  }
  @keyframes shimmerSweep {
    0% { background-position: -180% 0; }
    100% { background-position: 180% 0; }
  }
  @keyframes pulseRing {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.45); }
    50% { box-shadow: 0 0 0 5px rgba(52, 211, 153, 0); }
  }
  .glass-panel {
    position: relative;
    border-radius: 18px;
    padding: 18px 20px;
    margin-bottom: 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: 0 18px 42px rgba(2, 6, 23, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    backdrop-filter: blur(14px);
  }
  .shimmer-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    color: #cbd5e1;
    text-decoration: none;
    border: 1px solid rgba(148, 163, 184, 0.20);
    background: linear-gradient(110deg, rgba(15, 23, 42, 0.88) 40%, rgba(56, 189, 248, 0.16) 50%, rgba(15, 23, 42, 0.88) 60%);
    background-size: 220% 100%;
    animation: shimmerSweep 6s linear infinite;
    backdrop-filter: blur(10px);
  }
  .dot-tone { width: 8px; height: 8px; border-radius: 999px; display: inline-block; flex: none; }
  .tone-bg-bull { background: var(--bull); }
  .tone-bg-bear { background: var(--bear); }
  .tone-bg-warn { background: var(--warn); }
  .tone-bg-info { background: var(--info); }
  .sim-page-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px 16px;
    margin-bottom: 16px;
  }
  .sim-page-title {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
  }
  .sim-page-title h1 {
    margin: 0;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.015em;
    background: linear-gradient(120deg, #f8fafc 15%, #a7f3d0 65%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .sim-page-sub { font-size: 13px; color: var(--muted); }
  .sim-page-pills { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  html.is-embedded, html.is-embedded body {
    background: transparent !important;
    min-height: 0 !important;
    overflow: hidden !important;
  }
  html.is-embedded body::before { display: none !important; }
  html.is-embedded .sim-page-wrap {
    max-width: none !important;
    padding: 0 !important;
    margin: 0 !important;
  }
  html.is-embedded .sim-page-hdr { display: none !important; }
  html.is-embedded .sim-workbench { margin-bottom: 0 !important; }
"""

SIM_EMBED_AUTO_RESIZE_JS = """
(function() {
  if (!document.documentElement.classList.contains('is-embedded') || !window.parent) return;
  const wrap = document.querySelector('.sim-page-wrap') || document.body;
  let lastH = 0;
  function postHeight() {
    const h = Math.ceil(wrap.getBoundingClientRect().height) + 4;
    if (h > 120 && Math.abs(h - lastH) >= 2) {
      lastH = h;
      try {
        window.parent.postMessage({ type: 'violet-nas-sim-height', height: h }, '*');
      } catch (_e) {}
    }
  }
  postHeight();
  requestAnimationFrame(postHeight);
  setTimeout(postHeight, 90);
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(postHeight).observe(wrap);
  }
  window.addEventListener('load', postHeight);
  window.addEventListener('resize', postHeight);
  document.querySelectorAll('details').forEach(function(d) {
    d.addEventListener('toggle', function() { requestAnimationFrame(postHeight); });
  });
})();
"""

SIM_EMBED_HOST_CSS = """
  .sim-embed-host {
    position: relative;
    margin-bottom: 16px;
  }
  .sim-embed-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px 12px;
    margin-bottom: 8px;
    padding: 0 4px;
    font-size: 12px;
    color: var(--muted);
  }
  .sim-embed-tag {
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .sim-open-standalone {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 12px;
    color: #bae6fd;
    text-decoration: none;
    border: 1px solid rgba(56, 189, 248, 0.28);
    background: rgba(15, 23, 42, 0.72);
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .sim-open-standalone:hover {
    border-color: rgba(56, 189, 248, 0.58);
    background: rgba(14, 116, 144, 0.24);
  }
  .sim-embed-iframe {
    width: 100%;
    min-height: 780px;
    border: 0;
    display: block;
    background: transparent;
    border-radius: 18px;
  }
"""

SIM_EMBED_PARENT_RESIZE_JS = """
(function() {
  window.addEventListener('message', function(ev) {
    const d = ev && ev.data;
    if (!d || d.type !== 'violet-nas-sim-height') return;
    const frame = document.getElementById('sim-workbench-iframe');
    const h = Number(d.height);
    if (frame && Number.isFinite(h) && h >= 200 && h <= 9000) {
      frame.style.height = Math.ceil(h) + 'px';
    }
  });
})();
"""


def render_standalone_sim_html(
    sim_summary: dict[str, Any] | None,
    paper_portfolio: dict[str, Any] | None,
    *,
    effective_date: str = "",
    anchor_close: float | None = None,
    contract: str = "NQ1!",
    sim_id: str = "",
) -> str:
    """Render standalone single-file HTML 1 (`sim.html`) for `violet-nas wave-sim`."""
    section_html = render_sim_workbench_section(sim_summary, paper_portfolio)
    pill_html = render_sim_header_pill(sim_summary, paper_portfolio)
    eff_txt = html.escape(str(effective_date or "latest"))
    close_part = f" 收盘 {_fmt_price(anchor_close)}" if _f(anchor_close) is not None else ""
    study_id = str((sim_summary or {}).get("study_id") or "")
    study_part = f" · 回测研究 {html.escape(study_id)}" if study_id else ""
    meta_blob = _safe_embed_json(
        {
            "schema": "violet-nas-sim-standalone-v1",
            "sim_id": str(sim_id or ""),
            "effective_date": str(effective_date or ""),
            "anchor_close": _f(anchor_close),
            "contract": str(contract or "NQ1!"),
            "study_id": study_id or None,
        }
    )
    return (
        f"<!DOCTYPE html>\n"
        f'<html lang="zh-CN" data-sim-id="{html.escape(str(sim_id or ""))}">\n'
        f"<head>\n"
        f'<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>纳指 100（NQ1!）10 万美金模拟账本工作台 — {eff_txt}</title>\n"
        f"<script>(function(){{try{{if(window.self!==window.top)document.documentElement.classList.add('is-embedded');}}catch(_e){{document.documentElement.classList.add('is-embedded');}}}})();</script>\n"
        f"<style>{SIM_STANDALONE_PAGE_CSS}\n{SIM_WORKBENCH_CSS}</style>\n"
        f"</head>\n"
        f"<body>\n"
        f'<div class="sim-page-wrap">\n'
        f'  <header class="sim-page-hdr" data-role="sim-standalone-header">\n'
        f'    <div class="sim-page-title">\n'
        f"      <h1>纳指 100 模拟账本：拿 10 万美金照着做能赚多少？</h1>\n"
        f'      <span class="sim-page-sub mono">{eff_txt}{html.escape(close_part)} · {html.escape(str(contract or "NQ1!"))}{study_part}</span>\n'
        f"    </div>\n"
        f'    <div class="sim-page-pills">\n'
        f'      <span class="shimmer-pill"><span class="dot-tone tone-bg-info"></span>起步本金 $100,000（普通1倍买指数 + 微型期货双账本）</span>\n'
        f"      {pill_html}\n"
        f"    </div>\n"
        f"  </header>\n"
        f"  {section_html}\n"
        f"</div>\n"
        f'<script type="application/json" id="sim-standalone-meta" data-role="sim-standalone-meta">{meta_blob}</script>\n'
        f"<script>{SIM_WORKBENCH_JS}\n{SIM_EMBED_AUTO_RESIZE_JS}</script>\n"
        f"</body>\n"
        f"</html>\n"
    )


def render_embedded_sim_iframe_host(
    sim_html: str,
    *,
    sim_id: str = "",
    relative_sim_href: str | None = None,
) -> str:
    """Embed standalone HTML 1 (`sim.html`) inside HTML 2 (`chart.html`) via seamless auto-height iframe."""
    if not sim_html or not sim_html.strip():
        return ""
    sim_id_esc = html.escape(str(sim_id or ""))
    href_val = relative_sim_href or (f"../../wave-sims/{sim_id}/sim.html" if sim_id else "")
    href_esc = html.escape(href_val, quote=True)
    link_html = (
        f'<a class="sim-open-standalone" href="{href_esc}" target="_blank" rel="noopener" '
        f'data-role="sim-standalone-link">↗ 单独全屏打开虚拟账本 (sim.html)</a>'
        if href_val
        else ""
    )
    escaped_srcdoc = html.escape(sim_html, quote=True)
    return (
        f'<section id="sim-profitability-workbench" class="sim-embed-host" '
        f'aria-label="内嵌模拟盈利与虚拟账户工作台" data-role="sim-workbench" '
        f'data-sim-id="{sim_id_esc}" data-sim-html-path="{href_esc}">'
        f'<div class="sim-embed-bar">'
        f'<span class="sim-embed-tag"><span class="dot-tone tone-bg-bull"></span>'
        f"10 万美金模拟账本工作台（由独立命令 <code>violet-nas wave-sim</code> 生成并自动内嵌到此处）</span>"
        f"{link_html}"
        f"</div>"
        f'<iframe id="sim-workbench-iframe" class="sim-embed-iframe" data-role="sim-embed-frame" '
        f'title="纳指 100 模拟盈利与虚拟账户工作台" '
        f'sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox" '
        f'scrolling="no" srcdoc="{escaped_srcdoc}"></iframe>'
        f"</section>"
    )
