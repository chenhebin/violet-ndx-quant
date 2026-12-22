"""Multi-origin live and completed Elliott Wave parser with anchored Fib/Lucas targets."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .rules import (
    NO_EXTENSION,
    ExtensionAlert,
    ParallelChannel,
    classify_corrective,
    detect_wave5_terminals,
    evaluate_fifth_extension,
    fit_progressive_channel,
    impulse_core,
    impulse_prefix_valid,
    ratio_distance,
    ratio_sets,
    time_distance,
)
from .swings import DegreeSnapshot, LiveLeg, WavePivot

MAX_ORIGINS_LOOKBACK = 14
TIMED_PHASES = frozenset(
    {"in_w2", "in_w4", "in_w5", "abc_b", "abc_c", "post_ext_a", "post_ext_b_live", "post_ext_c"}
)


@dataclass(frozen=True)
class WaveCount:
    degree: str
    pattern: str  # "impulse" | "post_extension" | "zigzag" | "flat" | "triangle" | "combination" | "unresolved"
    phase: str
    direction: int  # primary impulse / parent direction (+1 up, -1 down, 0 unresolved)
    active_leg_direction: int  # direction of currently unfolding wave (+1 / -1 / 0)
    pivots: tuple[WavePivot, ...]
    labels: tuple[str, ...]
    channel: ParallelChannel | None
    extension_alert: ExtensionAlert
    invalidation_index_price: float | None
    invalidation_raw_price: float | None
    invalidation_reason: str
    target_zone_index: tuple[float, float] | None
    target_zone_raw: tuple[float, float] | None
    anchored_retracement_dist: float
    anchored_extension_dist: float
    anchored_fib_time_dist: float
    anchored_lucas_time_dist: float
    upcoming_time_windows: tuple[tuple[int, str], ...]
    alternation_expectation: str  # "expect_shallow_sideways_w4" | "expect_sharp_deep_w4" | "none"
    alternation_gap: float
    wave_5_terminal: str  # "none" | "ending_diagonal" | "truncated_fifth"
    overlap_ratio: float
    episode_id: str
    score: float


@dataclass(frozen=True)
class DegreeAnalysis:
    degree: str
    timeframe: str
    log_scale: bool
    primary: WaveCount
    alternate: WaveCount | None
    extension_alert: ExtensionAlert
    live: LiveLeg
    pivots: tuple[WavePivot, ...]


def _coord_to_index(coord: float, log_scale: bool) -> float:
    return math.exp(coord) if log_scale else coord


def _to_raw(index_price: float | None, price_scale: float) -> float | None:
    if index_price is None or not (math.isfinite(index_price) and math.isfinite(price_scale) and price_scale > 0.0):
        return None
    return index_price * price_scale


def _upcoming_windows(
    elapsed: int,
    fib_times: Sequence[float],
    lucas_times: Sequence[float],
    max_ahead: int = 25,
) -> tuple[tuple[int, str], ...]:
    hits: dict[int, list[str]] = {}
    for seq, label in ((fib_times, "Fib"), (lucas_times, "Lucas")):
        for num in seq:
            offset = int(round(num)) - elapsed
            if 1 <= offset <= max_ahead:
                hits.setdefault(offset, []).append(f"{label}({int(round(num))})")
    return tuple((off, "+".join(tags)) for off, tags in sorted(hits.items()))


def _virtual_live_pivot(snap: DegreeSnapshot) -> WavePivot | None:
    live = snap.live
    if live.direction == 0 or not math.isfinite(live.extreme_price):
        return None
    use_extreme = live.pullback_atr < 0.50
    coord = live.extreme_price if use_extreme else live.current_price
    idx_p = live.extreme_index_price if use_extreme else live.current_index_price
    raw_p = live.extreme_raw_price if use_extreme else live.current_raw_price
    bar_i = live.extreme_index if use_extreme else snap.bar_index
    day_i = live.extreme_daily_index if use_extreme else snap.daily_index
    dt = live.extreme_date if use_extreme else ""
    kind = "high" if live.direction == 1 else "low"
    if not (math.isfinite(coord) and math.isfinite(idx_p)):
        return None
    return WavePivot(
        index=bar_i,
        daily_index=day_i,
        confirmed_at=snap.bar_index,
        confirmed_daily_index=snap.daily_index,
        date=dt,
        confirmed_date=dt,
        price=coord,
        index_price=idx_p,
        raw_price=raw_p,
        kind=kind,
        volume_peak=live.leg_volume_mean,
        volume_mean=live.leg_volume_mean,
    )


def _subwave_agreement(
    pivots: Sequence[WavePivot],
    finer_pivots: Sequence[WavePivot],
) -> float:
    if len(pivots) < 2 or not finer_pivots:
        return 0.5
    earliest_finer = finer_pivots[0].daily_index
    checked = 0
    matched = 0
    for leg_idx in range(len(pivots) - 1):
        left, right = pivots[leg_idx], pivots[leg_idx + 1]
        if earliest_finer > left.daily_index:
            continue
        count = sum(left.daily_index < fp.daily_index <= right.daily_index for fp in finer_pivots)
        checked += 1
        # Motive legs (0, 2, 4) expect >= 3-5 finer pivots; corrective legs (1, 3) expect >= 2-3
        needed = 3 if leg_idx % 2 == 0 else 2
        if count >= needed:
            matched += 1
    return matched / checked if checked else 0.5


def _score_candidate(
    recency_coverage: float,
    overlap_ratio: float,
    violation_penalty: float,
    ratio_dist: float,
    channel: ParallelChannel | None,
    subwave_fit: float,
) -> float:
    rule_clean = max(0.0, 1.0 - 0.30 * min(overlap_ratio, 1.0) - violation_penalty)
    ratio_fit = math.exp(-2.0 * min(ratio_dist, 3.0)) if math.isfinite(ratio_dist) else 0.4
    if channel is not None and channel.valid and math.isfinite(channel.channel_position):
        ch_fit = 1.0 if -0.20 <= channel.channel_position <= 1.30 else 0.40
    else:
        ch_fit = 0.40
    score = (
        0.30 * max(0.0, min(1.0, recency_coverage))
        + 0.25 * rule_clean
        + 0.20 * ratio_fit
        + 0.15 * ch_fit
        + 0.10 * max(0.0, min(1.0, subwave_fit))
    )
    return float(max(0.0, min(1.0, score)))


def _unresolved_count(degree: str) -> WaveCount:
    return WaveCount(
        degree=degree,
        pattern="unresolved",
        phase="unresolved",
        direction=0,
        active_leg_direction=0,
        pivots=(),
        labels=(),
        channel=None,
        extension_alert=NO_EXTENSION,
        invalidation_index_price=None,
        invalidation_raw_price=None,
        invalidation_reason="目前还在来回晃悠，还没走出清晰的波浪节奏，暂时没有固定看错止损线",
        target_zone_index=None,
        target_zone_raw=None,
        anchored_retracement_dist=1.0,
        anchored_extension_dist=1.0,
        anchored_fib_time_dist=10.0,
        anchored_lucas_time_dist=10.0,
        upcoming_time_windows=(),
        alternation_expectation="none",
        alternation_gap=0.0,
        wave_5_terminal="none",
        overlap_ratio=0.0,
        episode_id="unresolved",
        score=0.0,
    )


def parse_degree_state(
    snap: DegreeSnapshot,
    finer_pivots: Sequence[WavePivot],
    *,
    ordinary_control: bool = False,
) -> DegreeAnalysis:
    """Enumerate all valid live and completed wave counts for one degree and rank Top-2."""
    pivots = snap.pivots
    if len(pivots) < 2 or not math.isfinite(snap.current_index_close) or snap.current_index_close <= 0.0:
        unresolved = _unresolved_count(snap.degree)
        return DegreeAnalysis(
            degree=snap.degree,
            timeframe=snap.timeframe,
            log_scale=snap.log_scale,
            primary=unresolved,
            alternate=None,
            extension_alert=NO_EXTENSION,
            live=snap.live,
            pivots=pivots,
        )

    ret_refs, ext_refs, fib_refs, lucas_refs = ratio_sets(ordinary_control)
    price_scale = snap.current_raw_close / snap.current_index_close
    log_scale = snap.log_scale
    recent = pivots[-MAX_ORIGINS_LOOKBACK:]
    n_recent = len(recent)
    live_pt = _virtual_live_pivot(snap)
    cur_t = float(snap.bar_index)
    cur_p = snap.current_close_coord

    candidates: list[WaveCount] = []
    best_ext_alert: ExtensionAlert = NO_EXTENSION

    def _register_ext(alert: ExtensionAlert) -> None:
        nonlocal best_ext_alert
        if alert.active and (alert.stage > best_ext_alert.stage or (alert.stage == best_ext_alert.stage and abs(alert.signed_risk) > abs(best_ext_alert.signed_risk))):
            best_ext_alert = alert

    # 1. Enumerate in-progress and completed impulse counts + post-5th-extension A-B-C counts
    for origin_pos in range(n_recent - 1):
        tail = recent[origin_pos:]
        tail_len = len(tail)

        # Case A: Post-5th-wave extension A-B-C (6 confirmed pivots + 0, 1, or 2 following confirmed pivots)
        if tail_len in (6, 7, 8):
            w6 = tail[:6]
            following = tail[6:]
            ext_alert = evaluate_fifth_extension(
                w6,
                following,
                snap.live,
                snap.current_high_coord,
                snap.current_low_coord,
                cur_p,
                snap.current_atr,
                finer_pivots,
                log_scale=log_scale,
                w5_is_live=False,
            )
            _register_ext(ext_alert)
            if ext_alert.active and ext_alert.stage >= 2:
                d = ext_alert.direction
                pts = tuple(tail) + ((live_pt,) if live_pt is not None else ())
                base_labels = ["0", "1", "2", "3", "4", "5"]
                if len(following) == 0:
                    labels = tuple(base_labels + (["A*"] if live_pt is not None else []))
                    active_dir = -d if ext_alert.stage == 2 else d
                elif len(following) == 1:
                    labels = tuple(base_labels + ["A"] + (["B*"] if live_pt is not None else []))
                    active_dir = d if ext_alert.stage == 3 else -d
                else:
                    labels = tuple(base_labels + ["A", "B"] + (["C*"] if live_pt is not None else []))
                    active_dir = -d

                anchors = [(float(pv.index), pv.price) for pv in w6[:5]]
                ch = fit_progressive_channel("2-4||3", d, anchors, cur_t, cur_p, log_scale=log_scale)
                w5_len = abs(w6[5].price - w6[4].price)
                ret_dist = ratio_distance(ext_alert.a_retrace_frac, ret_refs)
                elapsed_leg = max(1, snap.bar_index - tail[-1].index)
                fib_d = time_distance(elapsed_leg, fib_refs)
                luc_d = time_distance(elapsed_leg, lucas_refs)
                up_win = _upcoming_windows(elapsed_leg, fib_refs, lucas_refs)

                if ext_alert.stage == 2:
                    tgt_lo = _coord_to_index(ext_alert.ext_subwave2_coord, log_scale)
                    tgt_hi = _coord_to_index(w6[4].price + 0.50 * (w6[5].price - w6[4].price), log_scale)
                    inv_idx = _coord_to_index(w6[5].price, log_scale)
                    inv_reason = f"如果重新冲过前面第5浪最高/最低点（{_to_raw(inv_idx, price_scale):,.2f}），就要警惕变成「假突破陷阱」（B浪）"
                elif ext_alert.stage == 3:
                    tgt_lo = _coord_to_index(ext_alert.ext_subwave2_coord, log_scale)
                    tgt_hi = _coord_to_index(ext_alert.w4_origin_coord, log_scale)
                    atr_buf = snap.current_atr if math.isfinite(snap.current_atr) and snap.current_atr > 0 else 0.02 * w5_len
                    inv_idx = _coord_to_index(w6[5].price + d * atr_buf, log_scale)
                    inv_reason = f"只有放量稳稳冲过 {_to_raw(inv_idx, price_scale):,.2f}，这次「假突破反转」警报才算解除"
                else:
                    tgt_lo = _coord_to_index(ext_alert.w4_origin_coord, log_scale)
                    tgt_hi = _coord_to_index(ext_alert.ext_subwave2_coord, log_scale)
                    b_ref = following[1].price if len(following) >= 2 else max(w6[5].price, cur_p) if d == 1 else min(w6[5].price, cur_p)
                    inv_idx = _coord_to_index(b_ref, log_scale)
                    inv_reason = f"如果重新反抽超过刚才的拐点（{_to_raw(inv_idx, price_scale):,.2f}），说明这波急转走势不算数了（失效）"

                tz_idx = (min(tgt_lo, tgt_hi), max(tgt_lo, tgt_hi))
                tz_raw = (tz_idx[0] * price_scale, tz_idx[1] * price_scale)
                _, _, ov = impulse_core([pv.price for pv in w6])
                sub_fit = _subwave_agreement(w6, finer_pivots)
                stage_bonus = 0.08 if ext_alert.stage in (3, 4) else 0.04
                sc = min(1.0, _score_candidate(tail_len / 8.0, ov, 0.0, ret_dist, ch, sub_fit) + stage_bonus)
                candidates.append(
                    WaveCount(
                        degree=snap.degree,
                        pattern="post_extension",
                        phase=ext_alert.stage_name,
                        direction=d,
                        active_leg_direction=active_dir,
                        pivots=pts,
                        labels=labels,
                        channel=ch,
                        extension_alert=ext_alert,
                        invalidation_index_price=inv_idx,
                        invalidation_raw_price=_to_raw(inv_idx, price_scale),
                        invalidation_reason=inv_reason,
                        target_zone_index=tz_idx,
                        target_zone_raw=tz_raw,
                        anchored_retracement_dist=ret_dist,
                        anchored_extension_dist=1.0,
                        anchored_fib_time_dist=fib_d,
                        anchored_lucas_time_dist=luc_d,
                        upcoming_time_windows=up_win,
                        alternation_expectation="none",
                        alternation_gap=0.0,
                        wave_5_terminal="none",
                        overlap_ratio=ov,
                        episode_id=f"{w6[0].date}:{d}:{ext_alert.stage_name}",
                        score=sc,
                    )
                )

        # Case B: In-progress impulse using tail (2..5 confirmed pivots) + live_pt -> length 3..6
        if live_pt is not None and 2 <= tail_len <= 5:
            seq = tuple(tail) + (live_pt,)
            prices = [pv.price for pv in seq]
            ok, d, ov = impulse_prefix_valid(prices)
            if ok and d != 0:
                n_pts = len(seq)
                p0, p1 = prices[0], prices[1]
                w1 = abs(p1 - p0)
                anchors = [(float(pv.index), pv.price) for pv in seq]
                elapsed_leg = max(1, snap.bar_index - tail[-1].index)
                ret_dist = 1.0
                ext_dist = 1.0
                fib_d = 10.0
                luc_d = 10.0
                up_win: tuple[tuple[int, str], ...] = ()
                alt_exp = "none"
                alt_gap = 0.0
                w5_term = "none"
                ext_alert = NO_EXTENSION
                ch: ParallelChannel | None = None

                if n_pts == 3:
                    phase = "in_w2"
                    labels = ("0", "1", "2*")
                    active_dir = -d
                    retrace = abs(prices[2] - p1) / max(w1, 1e-12)
                    ret_dist = ratio_distance(retrace, ret_refs)
                    fib_d = time_distance(elapsed_leg, fib_refs)
                    luc_d = time_distance(elapsed_leg, lucas_refs)
                    up_win = _upcoming_windows(elapsed_leg, fib_refs, lucas_refs)
                    inv_idx = _coord_to_index(p0, log_scale)
                    inv_reason = f"不能跌破/涨破这轮起点（{_to_raw(inv_idx, price_scale):,.2f}）；一旦破了，这套数浪立刻失效"
                    r_hi = 0.763 if retrace > 0.618 else 0.618
                    t_a = _coord_to_index(p1 - d * 0.382 * w1, log_scale)
                    t_b = _coord_to_index(p1 - d * r_hi * w1, log_scale)
                    tz_idx = (min(t_a, t_b), max(t_a, t_b))
                    ch = fit_progressive_channel("0-2||1", d, anchors, cur_t, cur_p, log_scale=log_scale)
                elif n_pts == 4:
                    phase = "in_w3"
                    labels = ("0", "1", "2", "3*")
                    active_dir = d
                    p2 = prices[2]
                    ch = fit_progressive_channel("0-2||1", d, anchors[:3], cur_t, cur_p, log_scale=log_scale)
                    ext_ratio = abs(prices[3] - p2) / max(w1, 1e-12)
                    ext_dist = ratio_distance(ext_ratio, ext_refs)
                    inv_idx = _coord_to_index(p2, log_scale)
                    inv_reason = f"不能跌破/涨破前面回调终点（{_to_raw(inv_idx, price_scale):,.2f}）；一旦破了，主升/主跌判断失效"
                    t_a = _coord_to_index(p2 + d * 1.000 * w1, log_scale)
                    t_b = _coord_to_index(p2 + d * 1.618 * w1, log_scale)
                    tz_idx = (min(t_a, t_b), max(t_a, t_b))
                elif n_pts == 5:
                    phase = "in_w4"
                    labels = ("0", "1", "2", "3", "4*")
                    active_dir = -d
                    p2, p3, p4 = prices[2], prices[3], prices[4]
                    w3 = abs(p3 - p2)
                    depth2 = abs(p2 - p1) / max(w1, 1e-12)
                    depth4 = abs(p4 - p3) / max(w3, 1e-12)
                    alt_gap = depth4 - depth2
                    ch = fit_progressive_channel("1-3||2", d, anchors[:4], cur_t, cur_p, log_scale=log_scale)
                    ret_dist = ratio_distance(depth4, ret_refs)
                    fib_d = time_distance(elapsed_leg, fib_refs)
                    luc_d = time_distance(elapsed_leg, lucas_refs)
                    up_win = _upcoming_windows(elapsed_leg, fib_refs, lucas_refs)
                    inv_idx = _coord_to_index(p0, log_scale)
                    p1_raw = _to_raw(_coord_to_index(p1, log_scale), price_scale)
                    inv_reason = (
                        f"不能涨破/跌破这轮行情起点（{_to_raw(inv_idx, price_scale):,.2f}），一旦破了整套判断失效"
                        f"（就算中途碰到 {p1_raw:,.2f} 附近也不算立刻失效，只是说明当前走势偏弱）"
                    )
                    if depth2 >= 0.50:
                        alt_exp = "expect_shallow_sideways_w4"
                        t_a = _coord_to_index(p3 - d * 0.236 * w3, log_scale)
                        t_b = _coord_to_index(p3 - d * 0.382 * w3, log_scale)
                    else:
                        alt_exp = "expect_sharp_deep_w4"
                        t_a = _coord_to_index(p3 - d * 0.382 * w3, log_scale)
                        t_b = _coord_to_index(p3 - d * 0.618 * w3, log_scale)
                    tz_idx = (min(t_a, t_b), max(t_a, t_b))
                else:  # n_pts == 6 -> in_w5
                    phase = "in_w5"
                    labels = ("0", "1", "2", "3", "4", "5*")
                    active_dir = d
                    p2, p3, p4, p5 = prices[2], prices[3], prices[4], prices[5]
                    w3 = abs(p3 - p2)
                    w5 = abs(p5 - p4)
                    depth2 = abs(p2 - p1) / max(w1, 1e-12)
                    depth4 = abs(p4 - p3) / max(w3, 1e-12)
                    alt_gap = depth4 - depth2
                    prog = w5 / max(w1, 1e-12)
                    ch = fit_progressive_channel(
                        "2-4||3", d, anchors[:5], cur_t, cur_p,
                        log_scale=log_scale, in_wave5=True, progress_ratio=prog,
                    )
                    ext_ratio = w5 / max(w1, 1e-12)
                    ext_dist = min(
                        ratio_distance(ext_ratio, ext_refs),
                        ratio_distance(w5 / max(abs(p3 - p0), 1e-12), (0.618, 1.000, 1.382)),
                    )
                    fib_d = time_distance(elapsed_leg, fib_refs)
                    luc_d = time_distance(elapsed_leg, lucas_refs)
                    up_win = _upcoming_windows(elapsed_leg, fib_refs, lucas_refs)
                    w5_term = detect_wave5_terminals(anchors, d, snap.live.pullback_atr)
                    ext_alert = evaluate_fifth_extension(
                        seq, (), snap.live, snap.current_high_coord, snap.current_low_coord,
                        cur_p, snap.current_atr, finer_pivots, log_scale=log_scale,
                        w5_is_live=True, channel_throw_over=ch.throw_over if ch else 0.0,
                    )
                    _register_ext(ext_alert)
                    inv_idx = _coord_to_index(p4, log_scale)
                    inv_reason = f"不能跌破/涨破上一波休整终点（{_to_raw(inv_idx, price_scale):,.2f}）；一旦破了，说明最后这波冲刺提前结束（判断失效）"
                    t_a = _coord_to_index(p4 + d * 1.000 * w1, log_scale)
                    t_b = _coord_to_index(p4 + d * 1.382 * abs(p3 - p0), log_scale)
                    if ch is not None and ch.valid:
                        _, ch_tgt = ch.eval_index_prices(cur_t + (1.0 if log_scale else 5.0))
                        # Anchor upper/lower range cleanly around W1 equality and 2-4||3 channel
                        t_b = ch_tgt if (d * (ch_tgt - _coord_to_index(p4, log_scale)) > 0.0) else t_b
                    tz_idx = (min(t_a, t_b), max(t_a, t_b))

                tz_raw = (tz_idx[0] * price_scale, tz_idx[1] * price_scale)
                key_dist = ret_dist if phase in ("in_w2", "in_w4") else ext_dist
                sub_fit = _subwave_agreement(tail, finer_pivots)
                sc = _score_candidate(n_pts / 6.0, ov, 0.0, key_dist, ch, sub_fit)
                candidates.append(
                    WaveCount(
                        degree=snap.degree,
                        pattern="impulse",
                        phase=phase,
                        direction=d,
                        active_leg_direction=active_dir,
                        pivots=seq,
                        labels=labels,
                        channel=ch,
                        extension_alert=ext_alert,
                        invalidation_index_price=inv_idx,
                        invalidation_raw_price=_to_raw(inv_idx, price_scale),
                        invalidation_reason=inv_reason,
                        target_zone_index=tz_idx,
                        target_zone_raw=tz_raw,
                        anchored_retracement_dist=ret_dist,
                        anchored_extension_dist=ext_dist,
                        anchored_fib_time_dist=fib_d,
                        anchored_lucas_time_dist=luc_d,
                        upcoming_time_windows=up_win,
                        alternation_expectation=alt_exp,
                        alternation_gap=alt_gap,
                        wave_5_terminal=w5_term,
                        overlap_ratio=ov,
                        episode_id=f"{seq[0].date}:{d}:{phase}",
                        score=sc,
                    )
                )

    # 2. Standalone 4-type corrective candidates (zigzag, flat, triangle, combination)
    pts_with_live = tuple(recent) + ((live_pt,) if live_pt is not None else ())
    if len(pts_with_live) >= 4:
        coords_all = [(float(pv.index), pv.price) for pv in pts_with_live]
        corr = classify_corrective(coords_all, snap.current_atr)
        if corr.kind != "none":
            if corr.kind in ("zigzag", "flat"):
                used = pts_with_live[-4:]
                labels = ("0", "A", "B", "C*") if live_pt is not None else ("0", "A", "B", "C")
                phase = "abc_c"
                p0, p1, p2 = used[0].price, used[1].price, used[2].price
                a_len = abs(p1 - p0)
                t_a = _coord_to_index(p2 + corr.direction * 1.000 * a_len, log_scale)
                t_b = _coord_to_index(p2 + corr.direction * 1.382 * a_len, log_scale)
                tz_idx = (min(t_a, t_b), max(t_a, t_b))
                inv_idx = _coord_to_index(p2, log_scale)
                inv_reason = f"一旦反方向冲过上一个折返点（{_to_raw(inv_idx, price_scale):,.2f}），说明这轮三段调整已经结束（原判断失效）"
                ret_dist = ratio_distance(corr.ratio_b, ret_refs)
                ext_dist = ratio_distance(corr.ratio_c, ext_refs)
                elapsed_leg = max(1, snap.bar_index - used[-2].index)
                fib_d = time_distance(elapsed_leg, fib_refs)
                luc_d = time_distance(elapsed_leg, lucas_refs)
                up_win = _upcoming_windows(elapsed_leg, fib_refs, lucas_refs)
                active_dir = corr.direction
            elif corr.kind == "triangle":
                used = pts_with_live[-6:]
                labels = ("0", "A", "B", "C", "D", "E*") if live_pt is not None else ("0", "A", "B", "C", "D", "E")
                phase = "triangle_d_e"
                hi = max(pv.index_price for pv in used[-4:])
                lo = min(pv.index_price for pv in used[-4:])
                tz_idx = (lo, hi)
                inv_idx = lo if corr.direction == 1 else hi
                inv_reason = f"一旦有效冲破收口边界（{_to_raw(inv_idx, price_scale):,.2f}），横盘结束、行情会选方向（横盘判断失效）"
                ret_dist = ratio_distance(corr.ratio_b, ret_refs)
                ext_dist = 1.0
                elapsed_leg = max(1, snap.bar_index - used[-2].index)
                fib_d = time_distance(elapsed_leg, fib_refs)
                luc_d = time_distance(elapsed_leg, lucas_refs)
                up_win = _upcoming_windows(elapsed_leg, fib_refs, lucas_refs)
                active_dir = -corr.direction
            else:  # combination
                used = pts_with_live[-min(len(pts_with_live), 8):]
                labels = tuple(f"X{k}" for k in range(len(used)))
                phase = "combination_range"
                hi = max(pv.index_price for pv in used)
                lo = min(pv.index_price for pv in used)
                tz_idx = (lo, hi)
                inv_idx = lo if corr.direction == 1 else hi
                inv_reason = f"脱离横盘联合震荡箱体边界 ({_to_raw(inv_idx, price_scale):,.2f}) 确认新趋势启动"
                ret_dist = 1.0
                ext_dist = 1.0
                fib_d = 10.0
                luc_d = 10.0
                up_win = ()
                active_dir = corr.direction

            tz_raw = (tz_idx[0] * price_scale, tz_idx[1] * price_scale)
            sc = _score_candidate(0.75, 0.0, 0.05, min(ret_dist, ext_dist), None, 0.5)
            candidates.append(
                WaveCount(
                    degree=snap.degree,
                    pattern=corr.kind,
                    phase=phase,
                    direction=-corr.direction,  # parent trend opposite to corrective direction
                    active_leg_direction=active_dir,
                    pivots=used,
                    labels=labels,
                    channel=None,
                    extension_alert=NO_EXTENSION,
                    invalidation_index_price=inv_idx,
                    invalidation_raw_price=_to_raw(inv_idx, price_scale),
                    invalidation_reason=inv_reason,
                    target_zone_index=tz_idx,
                    target_zone_raw=tz_raw,
                    anchored_retracement_dist=ret_dist,
                    anchored_extension_dist=ext_dist,
                    anchored_fib_time_dist=fib_d,
                    anchored_lucas_time_dist=luc_d,
                    upcoming_time_windows=up_win,
                    alternation_expectation="none",
                    alternation_gap=0.0,
                    wave_5_terminal="none",
                    overlap_ratio=0.0,
                    episode_id=f"{used[0].date}:{corr.direction}:{corr.kind}",
                    score=sc,
                )
            )

    # Also add live ABC-B candidate when latest 3 pivots form a clean retracement of prior swing
    if live_pt is not None and len(recent) >= 2:
        p_a0, p_a1 = recent[-2], recent[-1]
        a_move = p_a1.price - p_a0.price
        b_move = live_pt.price - p_a1.price
        if a_move != 0.0 and a_move * b_move < 0.0:
            a_dir = 1 if a_move > 0 else -1
            b_ratio = abs(b_move) / max(abs(a_move), 1e-12)
            if 0.20 <= b_ratio <= 1.382:
                ret_dist = ratio_distance(b_ratio, ret_refs)
                elapsed_leg = max(1, snap.bar_index - p_a1.index)
                fib_d = time_distance(elapsed_leg, fib_refs)
                luc_d = time_distance(elapsed_leg, lucas_refs)
                up_win = _upcoming_windows(elapsed_leg, fib_refs, lucas_refs)
                t_a = _coord_to_index(p_a1.price - a_dir * 0.500 * abs(a_move), log_scale)
                t_b = _coord_to_index(p_a1.price - a_dir * 0.618 * abs(a_move), log_scale)
                tz_idx = (min(t_a, t_b), max(t_a, t_b))
                tz_raw = (tz_idx[0] * price_scale, tz_idx[1] * price_scale)
                inv_idx = _coord_to_index(p_a0.price, log_scale)
                inv_reason = f"一旦把前面整段涨跌幅完全收复（{_to_raw(inv_idx, price_scale):,.2f}），说明不是反弹而是新趋势启动（原判断失效）"
                sc = _score_candidate(0.55, 0.0, 0.05, ret_dist, None, 0.5)
                candidates.append(
                    WaveCount(
                        degree=snap.degree,
                        pattern="zigzag" if b_ratio < 0.90 else "flat",
                        phase="abc_b",
                        direction=-a_dir,
                        active_leg_direction=-a_dir,
                        pivots=(p_a0, p_a1, live_pt),
                        labels=("0", "A", "B*"),
                        channel=None,
                        extension_alert=NO_EXTENSION,
                        invalidation_index_price=inv_idx,
                        invalidation_raw_price=_to_raw(inv_idx, price_scale),
                        invalidation_reason=inv_reason,
                        target_zone_index=tz_idx,
                        target_zone_raw=tz_raw,
                        anchored_retracement_dist=ret_dist,
                        anchored_extension_dist=1.0,
                        anchored_fib_time_dist=fib_d,
                        anchored_lucas_time_dist=luc_d,
                        upcoming_time_windows=up_win,
                        alternation_expectation="none",
                        alternation_gap=0.0,
                        wave_5_terminal="none",
                        overlap_ratio=0.0,
                        episode_id=f"{p_a0.date}:{a_dir}:abc_b",
                        score=sc,
                    )
                )

    if not candidates:
        unresolved = _unresolved_count(snap.degree)
        return DegreeAnalysis(
            degree=snap.degree,
            timeframe=snap.timeframe,
            log_scale=snap.log_scale,
            primary=unresolved,
            alternate=None,
            extension_alert=best_ext_alert,
            live=snap.live,
            pivots=pivots,
        )

    # Deterministic ranking: highest score, then more pivots, then more recent origin
    candidates.sort(
        key=lambda c: (c.score, len(c.pivots), c.pivots[0].daily_index if c.pivots else -1, c.phase),
        reverse=True,
    )
    primary = candidates[0]
    alternate = next(
        (c for c in candidates[1:] if (c.phase, c.active_leg_direction, c.pattern) != (primary.phase, primary.active_leg_direction, primary.pattern)),
        None,
    )
    final_ext = primary.extension_alert if primary.extension_alert.active else best_ext_alert
    return DegreeAnalysis(
        degree=snap.degree,
        timeframe=snap.timeframe,
        log_scale=snap.log_scale,
        primary=primary,
        alternate=alternate,
        extension_alert=final_ext,
        live=snap.live,
        pivots=pivots,
    )


def analyze_snapshot(
    snapshots: dict[str, DegreeSnapshot],
    *,
    ordinary_control: bool = False,
) -> dict[str, DegreeAnalysis]:
    """Parse all 4 degrees with cross-degree finer pivots supplied for W5 subwave checks."""
    finer_map = {
        "daily_minor": (),
        "daily_intermediate": snapshots["daily_minor"].pivots,
        "daily_major": snapshots["daily_intermediate"].pivots,
        "weekly_primary": snapshots["daily_major"].pivots,
    }
    return {
        degree: parse_degree_state(snapshots[degree], finer_map[degree], ordinary_control=ordinary_control)
        for degree in ("daily_minor", "daily_intermediate", "daily_major", "weekly_primary")
    }
