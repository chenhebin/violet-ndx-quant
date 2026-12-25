"""Pure SVG geometry, exact parallel-channel rails, label collision avoidance, and panel rendering."""

from __future__ import annotations

import html
import math
from typing import Any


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
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    if ys[-1] > y_max:
        ys[-1] = y_max
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - min_gap)
        if ys[0] < y_min:
            if len(ys) > 1:
                step = (y_max - y_min) / float(len(ys) - 1)
                ys = [y_min + i * step for i in range(len(ys))]
            else:
                ys = [0.5 * (y_min + y_max)]
    return [{**it, "draw_y": ry} for it, ry in zip(ordered, ys)]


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
    del wave_alternate
    W, H = 1160, 440
    PL, PR, PT, PB = 76, 128, 44, 46
    plot_w = W - PL - PR
    plot_h = H - PT - PB

    n_hist = len(bars)
    total_x = max(n_hist + future_count, 10)

    def x_of(idx: float) -> float:
        return PL + (idx / max(total_x - 1, 1)) * plot_w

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
    elems.append(
        f'<defs><clipPath id="{panel_id}-clip"><rect x="{PL}" y="{PT}" width="{plot_w}" height="{plot_h}"/></clipPath></defs>'
    )
    elems.append(f'<rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#070d1a" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>')
    elems.append(f'<text x="{PL}" y="27" fill="#f1f5f9" font-size="14.5" font-weight="600">{html.escape(title)}</text>')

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

    date_to_x = {b["date"]: idx for idx, b in enumerate(bars)}
    bar_idx_to_x = {int(b["bar_index"]): idx for idx, b in enumerate(bars) if b.get("bar_index") is not None}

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
            for a_idx in anchor_piv_indices:
                if 0 <= a_idx < len(pivs) and pivs[a_idx].get("raw_price") is not None:
                    ax_i = _resolve_pivot_x(pivs[a_idx], bars, date_to_x, bar_idx_to_x)
                    if ax_i is not None:
                        elems.append(
                            f'<circle cx="{x_of(ax_i):.1f}" cy="{y_of(pivs[a_idx]["raw_price"]):.1f}" '
                            f'r="6.2" fill="none" stroke="#38bdf8" stroke-width="1.2" opacity="0.85"/>'
                        )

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

                best_tag: tuple[float, float, float] | None = None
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
        elems.append(f'<circle cx="{xw:.1f}" cy="{yw - 3.5:.1f}" r="2.2" fill="#fbbf24" opacity="0.95"/>')
        elems.append(
            f'<rect x="{cx - pill_w / 2.0:.1f}" y="{yw - 10.5:.1f}" width="{pill_w:.1f}" height="13.5" '
            f'rx="3" fill="#070d1a" fill-opacity="0.88" stroke="#fbbf24" stroke-opacity="0.42" stroke-width="0.7"/>'
        )
        elems.append(
            f'<text x="{cx:.1f}" y="{yw - 0.5:.1f}" fill="#fde68a" font-size="9.2" text-anchor="middle">{html.escape(w_lbl)}</text>'
        )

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

    right_labels: list[dict[str, Any]] = []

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

    if support_stop_price is not None and math.isfinite(support_stop_price) and p_min * 0.90 <= support_stop_price <= p_max * 1.10:
        ys = y_of(support_stop_price)
        elems.append(
            f'<line x1="{split_x:.1f}" y1="{ys:.1f}" x2="{W - PR}" y2="{ys:.1f}" stroke="#f59e0b" stroke-dasharray="4,3" stroke-width="1.35" opacity="0.9"/>'
        )
        right_labels.append(
            {"true_y": ys, "text": f"支撑轨 {support_stop_price:,.0f}", "bg": "#78350f", "fg": "#fde68a", "stroke": "#f59e0b", "priority": 3}
        )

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

    elems.append(f'<line id="{panel_id}-xhair" x1="0" y1="{PT}" x2="0" y2="{H - PB}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1" visibility="hidden"/>')
    elems.append(
        f'<rect id="{panel_id}-hit" x="{PL}" y="{PT}" width="{plot_w}" height="{plot_h}" fill="transparent" style="cursor:crosshair"/>'
    )

    return f'<svg id="{panel_id}" viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">{"".join(elems)}</svg>'


__all__ = [
    "_build_svg_panel",
    "_eval_channel_rails_exact",
    "_layout_right_labels",
    "_resolve_pivot_x",
]
