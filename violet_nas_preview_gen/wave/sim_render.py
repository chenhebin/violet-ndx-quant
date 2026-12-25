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
        "label_zh": "策略 A · 顺势防雷多头 ★",
        "short_zh": "策略A·顺势防雷",
        "featured": True,
        "color": "#34d399",
        "description_zh": "仅做多 [0, 1x]，依 1 周概率顺势持仓，高危破位警报降半仓防雷，硬止损置于防插针下沿外侧。",
    },
    "vol_target_cta": {
        "id": "vol_target_cta",
        "label_zh": "策略 B · 波动率目标 CTA",
        "short_zh": "策略B·波动率CTA",
        "featured": False,
        "color": "#38bdf8",
        "description_zh": "非对称波动率目标 [-0.5x, +1.0x]，动态波动率缩放叠加免调仓缓冲带抑制换手损耗。",
    },
    "card_discipline": {
        "id": "card_discipline",
        "label_zh": "策略 C · 卡片档位纪律",
        "short_zh": "策略C·卡片纪律",
        "featured": False,
        "color": "#fbbf24",
        "description_zh": "1:1 机械执行预测卡片底部离散仓位档位与止损参考。",
    },
    "benchmark_bh": {
        "id": "benchmark_bh",
        "label_zh": "基准 · 1x 买入持有",
        "short_zh": "基准·买入持有",
        "featured": False,
        "color": "#94a3b8",
        "description_zh": "首日开盘建仓 1.0x 长期持有，同等实扣手续费、滑点与季度展期摩擦。",
    },
}

_REGIME_YEAR_LABELS: dict[str, str] = {
    "2008": "2008 金融危机",
    "2020": "2020 疫情熔断",
    "2022": "2022 暴力加息熊市",
    "2025": "2025 闭卷焦点",
    "2026": "2026 最新实证",
}

_ACTION_LABELS_ZH: dict[str, tuple[str, str]] = {
    "open_long": ("开多建仓", "bull"),
    "add_long": ("顺势加仓", "bull"),
    "open_short": ("开空对冲", "bear"),
    "rebalance": ("调仓再平衡", "info"),
    "reduce": ("降仓防守", "warn"),
    "hold": ("维持持仓", "neutral"),
    "flat": ("空仓观望", "neutral"),
    "close_flat": ("清仓离场", "warn"),
    "stop_exit": ("盘中止损", "bear"),
    "gap_stop": ("跳空止损", "bear"),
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
        '<div class="sim-empty-badge">实盘虚拟账本 · 等待首日撮合</div>'
        '<div class="sim-empty-title">虚拟净值曲线将在累计 2 个已成交交易日后自动绘制</div>'
        '<p class="sim-empty-desc">系统已按 $100,000 初始本金初始化双轨虚拟账户，并在每个交易日盘后封存次日开盘计划；'
        "次日开盘价真实成交并扣除滑点、手续费及展期成本后，此处将实时呈现虚拟账户 vs 买入持有的双层净值与水下回撤对比曲线。</p>"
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

    # $100,000 initial capital baseline
    y_base = y_eq_of(initial_capital)
    if y_base is not None and y_eq_top <= y_base <= y_eq_bot:
        elems.append(
            f'<line x1="{pl:.1f}" y1="{y_base:.1f}" x2="{w - pr:.1f}" y2="{y_base:.1f}" '
            f'stroke="rgba(148,163,184,0.42)" stroke-dasharray="4,4" stroke-width="1"/>'
        )
        elems.append(
            f'<text x="{pl + 8:.1f}" y="{max(y_eq_top + 12, y_base - 5):.1f}" fill="#94a3b8" '
            f'font-size="10" opacity="0.85">{html.escape(_fmt_compact_usd(initial_capital))} 初始本金</text>'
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
    scale_tag = "对数坐标" if log_scale else "线性坐标"
    elems.append(
        f'<text x="{pl + 8:.1f}" y="{y_eq_top + 13:.1f}" fill="#cbd5e1" font-size="10.5" '
        f'font-weight="600" opacity="0.88">模拟净值曲线（{scale_tag}）</text>'
    )
    elems.append(
        f'<text x="{pl + 8:.1f}" y="{y_dd_top - 7:.1f}" fill="#94a3b8" font-size="10.5" '
        f'font-weight="600">水下回撤 (Underwater Drawdown %)</text>'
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


def _render_controls_html(default_profile: str, default_split: str, default_cost: str) -> str:
    def _btn(attr: str, val: str, text: str, active: bool) -> str:
        cls = "sim-tab-btn active" if active else "sim-tab-btn"
        sel = "true" if active else "false"
        return (
            f'<button type="button" role="tab" class="{cls}" aria-selected="{sel}" '
            f'{attr}="{html.escape(val)}">{html.escape(text)}</button>'
        )

    profile_tabs = "".join(
        [
            _btn("data-sim-profile", "qqq_1x", "归一化 1x ($100k)", default_profile == "qqq_1x"),
            _btn("data-sim-profile", "mnq_futures", "MNQ 微型期货 ($2/点)", default_profile == "mnq_futures"),
        ]
    )
    split_tabs = "".join(
        [
            _btn("data-sim-split", "holdout", "近2年闭卷 (Holdout)", default_split == "holdout"),
            _btn("data-sim-split", "development", "18年开发期 (Dev)", default_split == "development"),
            _btn("data-sim-split", "full", "20年全周期", default_split == "full"),
            _btn("data-sim-split", "paper", "实盘虚拟账本", default_split == "paper"),
        ]
    )
    cost_tabs = "".join(
        [
            _btn("data-sim-cost", "1.0", "1x 基准摩擦", default_cost == "1.0"),
            _btn("data-sim-cost", "2.0", "2x 严苛滑点", default_cost == "2.0"),
            _btn("data-sim-cost", "3.0", "3x 极端冲击", default_cost == "3.0"),
        ]
    )
    cost_muted = " is-muted" if default_split == "paper" else ""
    return (
        '<div class="sim-controls" data-role="sim-controls">'
        '<div class="sim-ctrl-group">'
        '<span class="sim-ctrl-lbl">账户轨道</span>'
        f'<div class="sim-tabs" role="tablist" aria-label="账户轨道切换">{profile_tabs}</div>'
        "</div>"
        '<div class="sim-ctrl-group">'
        '<span class="sim-ctrl-lbl">检验窗口</span>'
        f'<div class="sim-tabs" role="tablist" aria-label="检验窗口切换">{split_tabs}</div>'
        '<button type="button" class="sim-toggle-btn" aria-pressed="false" data-sim-log-toggle="1">对数净值</button>'
        "</div>"
        f'<div class="sim-ctrl-group sim-cost-group{cost_muted}" data-role="sim-cost-group">'
        '<span class="sim-ctrl-lbl">摩擦压力</span>'
        f'<div class="sim-tabs" role="tablist" aria-label="摩擦压力切换">{cost_tabs}</div>'
        "</div>"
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
    track_label = "MNQ 微型期货 ($2/点)" if profile_key == "mnq_futures" else "归一化 1x ($100k)"
    if profile_key == "mnq_futures":
        pos_meta = (
            f"当前持仓 <b>{cur_c} 手 MNQ</b>（仓位 {_fmt_pct(cur_w, digits=0)}） · "
            f"保证金占用 <b>{_fmt_usd(margin_usd)}</b> · 水下回撤 {_fmt_dd(dd_pct, digits=2)}"
        )
    else:
        pos_meta = (
            f"当前仓位 <b>{_fmt_pct(cur_w, digits=0)}</b> · "
            f"可用现金 <b>{_fmt_usd(cash)}</b> · 水下回撤 {_fmt_dd(dd_pct, digits=2)}"
        )

    pending = track.get("pending_order") if isinstance(track.get("pending_order"), dict) else None
    if pending:
        sig_date = html.escape(str(pending.get("signal_date") or "最新收盘"))
        sealed = bool(pending.get("sealed", pp.get("pending_order_sealed")))
        seal_pill = (
            '<span class="sim-pill sim-pill-bull">已封存锁定</span>'
            if sealed
            else '<span class="sim-pill sim-pill-warn">盘后预演</span>'
        )
        t_weight = _f(pending.get("target_weight"))
        t_contracts = _i(pending.get("target_contracts_est"), 0)
        stop_px = _f(pending.get("stop_price_raw"))
        stance_zh = str(pending.get("stance_label_zh") or "待信号确认")
        s_tone = _stance_tone(stance_zh, t_weight)
        reason_zh = str(pending.get("reason_zh") or "按盘后模型信号于次日开盘价因果撮合。")

        target_txt = _fmt_pct(t_weight, digits=0) if t_weight is not None else "—"
        if profile_key == "mnq_futures":
            target_txt = f"{target_txt} · 预估 {t_contracts} 手 MNQ"
        stop_txt = _fmt_price(stop_px) if stop_px is not None else "无止损 / 空仓"

        order_body = (
            '<div class="sim-beam-head">'
            '<span class="sim-beam-kicker">T+1 开盘计划</span>'
            f'<span class="sim-beam-date mono">信号日 {sig_date}</span>'
            f"{seal_pill}"
            f'<span class="sim-pill sim-pill-{s_tone}">{html.escape(stance_zh)}</span>'
            "</div>"
            '<div class="sim-beam-metrics">'
            f'<span>目标仓位 <b class="mono">{html.escape(target_txt)}</b></span>'
            f'<span>盘中防插针硬止损 <b class="mono sim-tone-warn">{html.escape(stop_txt)}</b></span>'
            "</div>"
            f'<div class="sim-beam-reason">{html.escape(reason_zh)}</div>'
        )
    else:
        order_body = (
            '<div class="sim-beam-head">'
            '<span class="sim-beam-kicker">T+1 开盘计划</span>'
            '<span class="sim-pill sim-pill-neutral">待信号生成</span>'
            "</div>"
            '<div class="sim-beam-reason">尚未生成次日开盘委托计划；每次盘后预测运行完成后将自动封存目标仓位与防插针硬止损价。</div>'
        )

    return (
        '<div class="sim-order-beam" data-role="sim-order-beam">'
        '<div class="sim-order-beam-inner">'
        '<div class="sim-beam-col sim-beam-acct">'
        '<div class="sim-beam-head">'
        '<span class="sim-beam-kicker">虚拟实盘账户</span>'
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
        c1_sub = f"净盈亏 {_fmt_usd(net_pnl, signed=True)} · 初始本金 {_fmt_usd(init_cap)}"

        c2_val = f"胜率 {_fmt_pct(win_rate, digits=1)}" if win_rate is not None else "待累积样本"
        c2_pill = f"已核销 {fills_n} 笔"
        c2_sub = "实盘虚拟账本随每日次日开盘撮合持续累积统计"

        c3_val = f"MaxDD {_fmt_dd(max_dd if max_dd is not None else cur_dd, digits=2)}"
        c3_pill = f"当前回撤 {_fmt_dd(cur_dd, digits=2)}"
        c3_sub = "实时追踪盘中防插针硬止损与回撤修复"

        drag = (costs / init_cap) if init_cap > 0 else 0.0
        c4_val = f"总摩擦 {_fmt_usd(costs, digits=2)}"
        c4_pill = f"成本拖累 {_fmt_pct(drag, digits=2)}"
        c4_sub = "按 1x 真实手续费、滑点与展期成本实扣"
        span_note = f"{feat_short} · 实盘虚拟账本"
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
        c1_sub = f"CAGR {_fmt_pct(cagr, digits=1, signed=True)} · 超额年化 vs 买入持有 {_fmt_pct(active_cagr, digits=1, signed=True)}"

        c2_val = f"Sharpe {_fmt_ratio(sharpe)}"
        c2_pill = f"Sortino {_fmt_ratio(sortino)}"
        c2_sub = f"Calmar {_fmt_ratio(calmar)} · 胜率 {_fmt_pct(win_rate, digits=1)} · 盈亏比 {_fmt_ratio(pf)}"

        c3_val = f"MaxDD {_fmt_dd(max_dd, digits=1)}"
        c3_pill = f"vs 基准 {_fmt_dd(bh_dd, digits=1)}"
        gap_tail = f"（跳空 {gap_cnt} 次）" if gap_cnt > 0 else ""
        c3_sub = f"最长水下 {uw_days} 交易日 · 防插针止损触发 {stop_cnt} 次{gap_tail}"

        c4_val = f"总摩擦 {_fmt_usd(costs)}"
        c4_pill = f"成本拖累 {_fmt_pct(cost_drag, digits=2)}"
        turn_s = f"{turnover:.1f}x" if turnover is not None else "—"
        exp_tail = f" · 平均仓位 {_fmt_pct(avg_exp, digits=0)}" if avg_exp is not None else ""
        c4_sub = f"年化换手 {turn_s} · 含季度展期成本{exp_tail}"

        s_dt = split.get("start_date") or ""
        e_dt = split.get("end_date") or ""
        sess = _i(split.get("sessions"), 0)
        span_note = f"{feat_short} · {s_dt} ~ {e_dt}（{sess} 交易日）" if s_dt and e_dt else feat_short

    return (
        '<div class="sim-kpi-grid" data-role="sim-kpi-grid">'
        # Card 1
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="equity">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">期末模拟净值</span>'
        f'<span class="sim-pill sim-pill-{c1_tone} mono" data-sim-kpi="total_return">{html.escape(c1_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono" data-sim-kpi="equity">{html.escape(c1_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="equity_sub">{html.escape(c1_sub)}</div>'
        f'<div class="sim-kpi-foot" data-sim-kpi="span_note">{html.escape(span_note)}</div>'
        "</article>"
        # Card 2
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="ratios">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">夏普 / 索提诺比率</span>'
        f'<span class="sim-pill sim-pill-info mono" data-sim-kpi="sortino">{html.escape(c2_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono" data-sim-kpi="sharpe">{html.escape(c2_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="ratio_sub">{html.escape(c2_sub)}</div>'
        '<div class="sim-kpi-foot">扣除全部交易摩擦后的净收益风险比</div>'
        "</article>"
        # Card 3
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="drawdown">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">最大回撤与修复期</span>'
        f'<span class="sim-pill sim-pill-neutral mono" data-sim-kpi="bh_dd">{html.escape(c3_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono sim-tone-warn" data-sim-kpi="max_dd">{html.escape(c3_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="dd_sub">{html.escape(c3_sub)}</div>'
        '<div class="sim-kpi-foot">防插针硬止损与高危破位降仓护盾</div>'
        "</article>"
        # Card 4
        '<article class="sim-kpi-card sim-spotlight-card" data-sim-card="costs">'
        '<div class="sim-kpi-top">'
        '<span class="sim-kpi-label">真实摩擦成本损耗</span>'
        f'<span class="sim-pill sim-pill-warn mono" data-sim-kpi="cost_drag">{html.escape(c4_pill)}</span>'
        "</div>"
        f'<div class="sim-kpi-val mono" data-sim-kpi="costs">{html.escape(c4_val)}</div>'
        f'<div class="sim-kpi-sub" data-sim-kpi="cost_sub">{html.escape(c4_sub)}</div>'
        '<div class="sim-kpi-foot">手续费 + 波动率滑点 + 季度合约展期</div>'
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
            f'data-sim-strategy="{html.escape(sid)}">'
            f'<span class="{swatch_cls}" style="--sim-sw:{html.escape(col)}"></span>'
            f"<span>{html.escape(short + star)}</span>"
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
        '<span class="sim-legend-hint">点击图例显隐策略 · 悬停画布联动查看净值与水下回撤</span>'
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
                f'<span class="sim-cell-dd">DD {html.escape(_fmt_dd(dd_val, digits=1))}</span>'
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

    latest = list(reversed(fills[-10:]))
    rows: list[str] = []
    for item in latest:
        if not isinstance(item, dict):
            continue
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
        f'<th><span class="sim-th-dot" style="background:{html.escape(str((meta.get(sid) or {}).get("color") or "#94a3b8"))}"></span>'
        f'{html.escape(str((meta.get(sid) or {}).get("short_zh") or sid))}</th>'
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
        '<span class="sim-drawer-title">历年与极端行情归因 · 虚拟账户成交明细</span>'
        f'<span class="sim-drawer-meta mono" data-role="sim-drawer-meta">'
        f"年度归因 {yr_count} 年 · 实盘虚拟成交 {fills_n} 笔"
        "</span>"
        "</summary>"
        '<div class="sim-drawer-body">'
        '<div class="sim-subsec">'
        '<div class="sim-subsec-head">'
        "<h3>历年与极端行情归因表</h3>"
        '<span class="sim-subsec-hint">对比 4 条策略年度净收益与最大回撤（随轨道与摩擦压力实时刷新）</span>'
        "</div>"
        '<div class="sim-tbl-wrap">'
        '<table class="sim-tbl" data-role="sim-yearly-table">'
        f"<thead><tr><th>年份 / 行情特征</th><th>交易日</th>{yearly_headers}</tr></thead>"
        f'<tbody id="sim-yearly-tbody">{yearly_rows}</tbody>'
        "</table>"
        "</div>"
        "</div>"
        '<div class="sim-subsec">'
        '<div class="sim-subsec-head">'
        "<h3>最近 10 笔虚拟账户成交明细表</h3>"
        '<span class="sim-subsec-hint">展示当前所选账户轨道的最新实盘虚拟核销记录</span>'
        "</div>"
        '<div class="sim-tbl-wrap">'
        '<table class="sim-tbl" data-role="sim-fills-table">'
        "<thead><tr>"
        "<th>成交日</th><th>信号日</th><th>动作</th><th>开 / 收盘价</th>"
        "<th>仓位变化</th><th>摩擦成本</th><th>当日净盈亏</th><th>期末净值</th><th>备注</th>"
        "</tr></thead>"
        f'<tbody id="sim-fills-tbody">{fills_rows}</tbody>'
        "</table>"
        "</div>"
        "</div>"
        '<p class="sim-footnote">'
        "次日开盘价因果撮合 · 剔除季度展期基差跳空 · 18年开发期与近2年闭卷期严格隔离 · 模拟测算仅供参考，不构成投资建议"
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
            f" · Dev {dev_n}d / Holdout {ho_n}d</span>"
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

    controls_html = _render_controls_html(default_profile, default_split, default_cost)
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
        "<h2>模拟盈利能力与虚拟账户工作台</h2>"
        f"{study_span}"
        "</div>"
        '<p class="sim-sec-sub">按次日开盘价因果撮合，实扣手续费、波动率滑点与季度展期摩擦；支持 1x 净值与 MNQ 微型期货双轨切换。</p>'
        "</div>"
        "</div>"
        f"{controls_html}"
        f"{order_beam_html}"
        f"{kpi_grid_html}"
        f"{dual_chart_html}"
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
    border-radius: 16px;
    padding: 18px 18px 16px;
    margin-bottom: 16px;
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
    gap: 12px;
    margin-bottom: 14px;
  }
  .sim-kpi-card {
    position: relative;
    overflow: hidden;
    border-radius: 14px;
    background: rgba(15, 23, 42, 0.64);
    border: 1px solid rgba(148, 163, 184, 0.13);
    padding: 13px 14px 12px;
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
    gap: 6px;
  }
  .sim-kpi-label {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted, #94a3b8);
  }
  .sim-kpi-val {
    font-size: 20px;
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
    max-width: 310px;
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
    long_only_risk_managed: { short_zh: '策略A·顺势防雷', color: '#34d399', featured: true },
    vol_target_cta: { short_zh: '策略B·波动率CTA', color: '#38bdf8', featured: false },
    card_discipline: { short_zh: '策略C·卡片纪律', color: '#fbbf24', featured: false },
    benchmark_bh: { short_zh: '基准·买入持有', color: '#94a3b8', featured: false }
  };
  const REGIME_LABELS = {
    '2008': '2008 金融危机',
    '2020': '2020 疫情熔断',
    '2022': '2022 暴力加息熊市',
    '2025': '2025 闭卷焦点',
    '2026': '2026 最新实证'
  };
  const ACTION_LABELS = {
    open_long: ['开多建仓', 'bull'],
    add_long: ['顺势加仓', 'bull'],
    open_short: ['开空对冲', 'bear'],
    rebalance: ['调仓再平衡', 'info'],
    reduce: ['降仓防守', 'warn'],
    hold: ['维持持仓', 'neutral'],
    flat: ['空仓观望', 'neutral'],
    close_flat: ['清仓离场', 'warn'],
    stop_exit: ['盘中止损', 'bear'],
    gap_stop: ['跳空止损', 'bear'],
    roll: ['合约展期', 'info']
  };

  const state = {
    profile: DEFAULT_STATE.profile || 'qqq_1x',
    split: DEFAULT_STATE.split || (SIM && SIM.profiles ? 'holdout' : 'paper'),
    cost: String(DEFAULT_STATE.cost || '1.0'),
    logScale: Boolean(DEFAULT_STATE.log_scale),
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
    return (SIM && SIM.featured_strategy_id) ? SIM.featured_strategy_id : 'long_only_risk_managed';
  }

  function getInitCap() {
    return num(SIM && SIM.initial_capital_usd) || num(PAPER && PAPER.initial_capital_usd) || 100000;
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

  function resolveSplitBlock(profileKey, costKey, splitKey) {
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
    const trackLabel = state.profile === 'mnq_futures' ? 'MNQ 微型期货 ($2/点)' : '归一化 1x ($100k)';
    const posMeta = state.profile === 'mnq_futures'
      ? '当前持仓 <b>' + curC + ' 手 MNQ</b>（仓位 ' + fmtPct(curW, 0, false) + '） · 保证金占用 <b>' + fmtUsd(marginUsd, false, 0) + '</b> · 水下回撤 ' + fmtDd(ddPct, 2)
      : '当前仓位 <b>' + fmtPct(curW, 0, false) + '</b> · 可用现金 <b>' + fmtUsd(cash, false, 0) + '</b> · 水下回撤 ' + fmtDd(ddPct, 2);

    const pending = (track && track.pending_order && typeof track.pending_order === 'object') ? track.pending_order : null;
    let orderHtml;
    if (pending) {
      const sigDate = esc(pending.signal_date || '最新收盘');
      const sealed = Boolean(pending.sealed !== undefined ? pending.sealed : (PAPER && PAPER.pending_order_sealed));
      const sealPill = sealed
        ? '<span class="sim-pill sim-pill-bull">已封存锁定</span>'
        : '<span class="sim-pill sim-pill-warn">盘后预演</span>';
      const tw = num(pending.target_weight);
      const tc = Math.round(num(pending.target_contracts_est) || 0);
      const stopPx = num(pending.stop_price_raw);
      const stanceZh = String(pending.stance_label_zh || '待信号确认');
      const sTone = stanceTone(stanceZh, tw);
      let targetTxt = tw !== null ? fmtPct(tw, 0, false) : '—';
      if (state.profile === 'mnq_futures') targetTxt += ' · 预估 ' + tc + ' 手 MNQ';
      const stopTxt = stopPx !== null ? fmtPrice(stopPx) : '无止损 / 空仓';
      const reasonZh = esc(pending.reason_zh || '按盘后模型信号于次日开盘价因果撮合。');
      orderHtml =
        '<div class="sim-beam-head">' +
          '<span class="sim-beam-kicker">T+1 开盘计划</span>' +
          '<span class="sim-beam-date mono">信号日 ' + sigDate + '</span>' +
          sealPill +
          '<span class="sim-pill sim-pill-' + sTone + '">' + esc(stanceZh) + '</span>' +
        '</div>' +
        '<div class="sim-beam-metrics">' +
          '<span>目标仓位 <b class="mono">' + esc(targetTxt) + '</b></span>' +
          '<span>盘中防插针硬止损 <b class="mono sim-tone-warn">' + esc(stopTxt) + '</b></span>' +
        '</div>' +
        '<div class="sim-beam-reason">' + reasonZh + '</div>';
    } else {
      orderHtml =
        '<div class="sim-beam-head">' +
          '<span class="sim-beam-kicker">T+1 开盘计划</span>' +
          '<span class="sim-pill sim-pill-neutral">待信号生成</span>' +
        '</div>' +
        '<div class="sim-beam-reason">尚未生成次日开盘委托计划；每次盘后预测运行完成后将自动封存目标仓位与防插针硬止损价。</div>';
    }

    beam.innerHTML =
      '<div class="sim-order-beam-inner">' +
        '<div class="sim-beam-col sim-beam-acct">' +
          '<div class="sim-beam-head">' +
            '<span class="sim-beam-kicker">虚拟实盘账户</span>' +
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
      if (elEqSub) elEqSub.textContent = '净盈亏 ' + fmtUsd(pnl, true, 0) + ' · 初始本金 ' + fmtUsd(initCap, false, 0);
      if (elSpan) elSpan.textContent = featShort + ' · 实盘虚拟账本';

      if (elSharpe) elSharpe.textContent = wr !== null ? ('胜率 ' + fmtPct(wr, 1, false)) : '待累积样本';
      if (elSortino) elSortino.textContent = '已核销 ' + fillsN + ' 笔';
      if (elRatioSub) elRatioSub.textContent = '实盘虚拟账本随每日次日开盘撮合持续累积统计';

      const showDd = maxDd !== null ? maxDd : curDd;
      animateTicker('dd', elMaxDd, showDd !== null ? -Math.abs(showDd) : null, function(v) { return 'MaxDD ' + fmtDd(v, 2); }, 'MaxDD —');
      if (elBhDd) elBhDd.textContent = '当前回撤 ' + fmtDd(curDd, 2);
      if (elDdSub) elDdSub.textContent = '实时追踪盘中防插针硬止损与回撤修复';

      animateTicker('cost', elCosts, costs, function(v) { return '总摩擦 ' + fmtUsd(v, false, 2); }, '总摩擦 —');
      if (elDrag) elDrag.textContent = '成本拖累 ' + fmtPct(initCap > 0 ? costs / initCap : 0, 2, false);
      if (elCostSub) elCostSub.textContent = '按 1x 真实手续费、滑点与展期成本实扣';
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
    if (elEqSub) elEqSub.textContent = 'CAGR ' + fmtPct(cagr, 1, true) + ' · 超额年化 vs 买入持有 ' + fmtPct(actCagr, 1, true);
    if (elSpan) {
      const sess = Math.round(num(sp && sp.sessions) || 0);
      elSpan.textContent = (sp && sp.start_date && sp.end_date)
        ? (featShort + ' · ' + sp.start_date + ' ~ ' + sp.end_date + '（' + sess + ' 交易日）')
        : featShort;
    }

    animateTicker('sharpe', elSharpe, sharpe, function(v) { return 'Sharpe ' + fmtRatio(v, 2); }, 'Sharpe —');
    if (elSortino) elSortino.textContent = 'Sortino ' + fmtRatio(sortino, 2);
    if (elRatioSub) elRatioSub.textContent = 'Calmar ' + fmtRatio(calmar, 2) + ' · 胜率 ' + fmtPct(wr, 1, false) + ' · 盈亏比 ' + fmtRatio(pf, 2);

    animateTicker('dd', elMaxDd, maxDd !== null ? -Math.abs(maxDd) : null, function(v) { return 'MaxDD ' + fmtDd(v, 1); }, 'MaxDD —');
    if (elBhDd) elBhDd.textContent = 'vs 基准 ' + fmtDd(bhDd, 1);
    const gapTail = gaps > 0 ? ('（跳空 ' + gaps + ' 次）') : '';
    if (elDdSub) elDdSub.textContent = '最长水下 ' + uw + ' 交易日 · 防插针止损触发 ' + stops + ' 次' + gapTail;

    animateTicker('cost', elCosts, costs, function(v) { return '总摩擦 ' + fmtUsd(v, false, 0); }, '总摩擦 —');
    if (elDrag) elDrag.textContent = '成本拖累 ' + fmtPct(drag, 2, false);
    const turnStr = turn !== null ? (turn.toFixed(1) + 'x') : '—';
    const expTail = avgExp !== null ? (' · 平均仓位 ' + fmtPct(avgExp, 0, false)) : '';
    if (elCostSub) elCostSub.textContent = '年化换手 ' + turnStr + ' · 含季度展期成本' + expTail;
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
        featured: sid === featId || Boolean(sm.featured),
        dashed: sid === 'benchmark_bh',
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
          '<div class="sim-empty-badge">实盘虚拟账本 · 等待首日撮合</div>' +
          '<div class="sim-empty-title">虚拟净值曲线将在累计 2 个已成交交易日后自动绘制</div>' +
          '<p class="sim-empty-desc">系统已按 $100,000 初始本金初始化双轨虚拟账户，并在每个交易日盘后封存次日开盘计划；次日开盘价真实成交并扣除滑点、手续费及展期成本后，此处将实时呈现虚拟账户 vs 买入持有的双层净值与水下回撤对比曲线。</p>' +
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

    const elems = [
      '<defs>',
      '<linearGradient id="sim-eq-grad" x1="0" y1="0" x2="0" y2="1">',
      '<stop offset="0%" stop-color="#34d399" stop-opacity="0.24"/>',
      '<stop offset="100%" stop-color="#34d399" stop-opacity="0.01"/>',
      '</linearGradient>',
      '<linearGradient id="sim-dd-bh-grad" x1="0" y1="0" x2="0" y2="1">',
      '<stop offset="0%" stop-color="#fb7185" stop-opacity="0.04"/>',
      '<stop offset="100%" stop-color="#fb7185" stop-opacity="0.22"/>',
      '</linearGradient>',
      '<linearGradient id="sim-dd-feat-grad" x1="0" y1="0" x2="0" y2="1">',
      '<stop offset="0%" stop-color="#34d399" stop-opacity="0.04"/>',
      '<stop offset="100%" stop-color="#34d399" stop-opacity="0.24"/>',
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
      elems.push('<text x="' + (PL + 8) + '" y="' + Math.max(yEqTop + 12, yBase - 5).toFixed(1) + '" fill="#94a3b8" font-size="10" opacity="0.85">' + esc(fmtCompactUsd(initCap)) + ' 初始本金</text>');
    }

    [0, ddFloor * 0.5, ddFloor].forEach(function(dv) {
      const yd = yDdOf(dv);
      if (yd === null) return;
      elems.push('<line x1="' + PL + '" y1="' + yd.toFixed(1) + '" x2="' + (W - PR) + '" y2="' + yd.toFixed(1) + '" stroke="rgba(148,163,184,0.10)" stroke-width="1"/>');
      elems.push('<text x="' + (PL - 8) + '" y="' + (yd + 3.5).toFixed(1) + '" fill="#94a3b8" font-size="10.5" text-anchor="end" class="mono">' + Math.round(dv * 100) + '%</text>');
    });

    elems.push('<text x="' + (PL + 8) + '" y="' + (yEqTop + 13) + '" fill="#cbd5e1" font-size="10.5" font-weight="600" opacity="0.88">模拟净值曲线（' + (state.logScale ? '对数坐标' : '线性坐标') + '）</text>');
    elems.push('<text x="' + (PL + 8) + '" y="' + (yDdTop - 7) + '" fill="#94a3b8" font-size="10.5" font-weight="600">水下回撤 (Underwater Drawdown %)</text>');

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
            tds += '<td class="mono"><span class="sim-tone-' + toneOf(rv) + '">' + esc(fmtPct(rv, 1, true)) + '</span><span class="sim-cell-dd">DD ' + esc(fmtDd(dv, 1)) + '</span></td>';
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
        const latest = fills.slice(-10).reverse();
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
      metaEl.textContent = '年度归因 ' + yearly.length + ' 年 · 实盘虚拟成交 ' + fn + ' 笔';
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
    const logBtn = root.querySelector('[data-sim-log-toggle]');
    if (logBtn) {
      logBtn.classList.toggle('active', state.logScale);
      logBtn.setAttribute('aria-pressed', state.logScale ? 'true' : 'false');
    }
    const costGrp = root.querySelector('[data-role="sim-cost-group"]');
    if (costGrp) costGrp.classList.toggle('is-muted', state.split === 'paper');
  }

  function refreshAll() {
    syncControlStates();
    updateOrderBeam();
    updateKpis();
    renderChart();
    updateTables();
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
      if (v && v !== state.split) { state.split = v; refreshAll(); }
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
        compact_profiles[p_key] = {**p_val, "by_cost": by_cost_out}
    return {**payload, "simulation_summary": {**sim, "profiles": compact_profiles}}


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
    "SIM_WORKBENCH_CSS",
    "SIM_WORKBENCH_JS",
    "compact_sim_summary_for_audit",
    "format_sim_terminal_line",
    "render_sim_header_pill",
    "render_sim_workbench_section",
]
