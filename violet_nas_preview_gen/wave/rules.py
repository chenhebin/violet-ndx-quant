"""1938 Elliott & Blogger 7-step rule primitives, parallel channels, and 5th-wave extension state machine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .swings import LiveLeg, WavePivot

# Faithful constants from references/IMG_3743.PNG, IMG_3744.PNG, and references/manifest.json
RETRACEMENT_RATIOS: tuple[float, ...] = (0.236, 0.382, 0.500, 0.618, 0.763)
EXTENSION_RATIOS: tuple[float, ...] = (1.000, 1.382, 1.500, 1.618)
FIB_TIMES: tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144)
LUCAS_TIMES: tuple[int, ...] = (1, 3, 4, 7, 11, 18, 29, 47, 76)

ORDINARY_RETRACEMENTS: tuple[float, ...] = tuple(
    float(v) for v in np.linspace(min(RETRACEMENT_RATIOS), max(RETRACEMENT_RATIOS), len(RETRACEMENT_RATIOS))
)
ORDINARY_EXTENSIONS: tuple[float, ...] = tuple(
    float(v) for v in np.linspace(min(EXTENSION_RATIOS), max(EXTENSION_RATIOS), len(EXTENSION_RATIOS))
)
ORDINARY_FIB_TIMES: tuple[float, ...] = tuple(
    float(v) for v in np.linspace(min(FIB_TIMES), max(FIB_TIMES), len(FIB_TIMES))
)
ORDINARY_LUCAS_TIMES: tuple[float, ...] = tuple(
    float(v) for v in np.linspace(min(LUCAS_TIMES), max(LUCAS_TIMES), len(LUCAS_TIMES))
)


def ratio_distance(value: float, reference: Sequence[float]) -> float:
    if not math.isfinite(value):
        return 1.0
    return min(abs(value - ref) for ref in reference)


def time_distance(elapsed: int, reference: Sequence[float]) -> float:
    if elapsed <= 0:
        return 10.0
    return min(abs(float(elapsed) - float(ref)) for ref in reference)


def ratio_sets(ordinary_control: bool = False) -> tuple[Sequence[float], Sequence[float], Sequence[float], Sequence[float]]:
    if ordinary_control:
        return ORDINARY_RETRACEMENTS, ORDINARY_EXTENSIONS, ORDINARY_FIB_TIMES, ORDINARY_LUCAS_TIMES
    return RETRACEMENT_RATIOS, EXTENSION_RATIOS, FIB_TIMES, LUCAS_TIMES


@dataclass(frozen=True)
class ParallelChannel:
    stage: str  # "0-2||1" | "1-3||2" | "2-4||3"
    direction: int
    log_scale: bool
    slope: float
    base_anchor_t: float
    base_anchor_p: float
    target_anchor_t: float
    target_anchor_p: float
    alt_target_anchor_t: float | None
    alt_target_anchor_p: float | None
    valid: bool
    channel_position: float
    throw_over: float
    channel_breakdown: float
    channel_shortfall: float

    def eval_coords(self, t: float) -> tuple[float, float]:
        base = self.base_anchor_p + self.slope * (t - self.base_anchor_t)
        target = self.target_anchor_p + self.slope * (t - self.target_anchor_t)
        return base, target

    def eval_index_prices(self, t: float) -> tuple[float, float]:
        base, target = self.eval_coords(t)
        if self.log_scale:
            return math.exp(base), math.exp(target)
        return base, target

    def eval_alt_index_price(self, t: float) -> float | None:
        if self.alt_target_anchor_t is None or self.alt_target_anchor_p is None:
            return None
        coord = self.alt_target_anchor_p + self.slope * (t - self.alt_target_anchor_t)
        return math.exp(coord) if self.log_scale else coord


def fit_progressive_channel(
    stage: str,
    direction: int,
    anchor_points: Sequence[tuple[float, float]],
    current_t: float,
    current_p: float,
    *,
    log_scale: bool = False,
    in_wave5: bool = False,
    progress_ratio: float = 0.0,
) -> ParallelChannel | None:
    """Fit exact Elliott 7-step parallel channel: 0-2||1, 1-3||2, or 2-4||3."""
    if direction not in (1, -1) or not math.isfinite(current_p):
        return None
    alt_t: float | None = None
    alt_p: float | None = None

    if stage == "0-2||1":
        if len(anchor_points) < 3:
            return None
        (t0, p0), (t1, p1), (t2, p2) = anchor_points[0], anchor_points[1], anchor_points[2]
        slope = (p2 - p0) / max(t2 - t0, 1.0)
        base_t, base_p = t0, p0
        target_t, target_p = t1, p1
    elif stage == "1-3||2":
        if len(anchor_points) < 4:
            return None
        (_, _), (t1, p1), (t2, p2), (t3, p3) = anchor_points[0], anchor_points[1], anchor_points[2], anchor_points[3]
        slope = (p3 - p1) / max(t3 - t1, 1.0)
        base_t, base_p = t2, p2
        target_t, target_p = t1, p1
    elif stage == "2-4||3":
        if len(anchor_points) < 5:
            return None
        (t0, p0), (t1, p1), (t2, p2), (t3, p3), (t4, p4) = (
            anchor_points[0], anchor_points[1], anchor_points[2], anchor_points[3], anchor_points[4]
        )
        slope = (p4 - p2) / max(t4 - t2, 1.0)
        base_t, base_p = t2, p2
        target_t, target_p = t3, p3
        # Per 1938 Ch. III: when Wave 3 is extreme (> 1.618 * W1), record parallel through Wave 1 too.
        w1 = abs(p1 - p0)
        w3 = abs(p3 - p2)
        if w1 > 1e-12 and w3 > 1.618 * w1:
            alt_t, alt_p = t1, p1
    else:
        return None

    base_now = base_p + slope * (current_t - base_t)
    target_now = target_p + slope * (current_t - target_t)
    width = direction * (target_now - base_now)
    if not math.isfinite(width) or width <= 1e-9:
        return ParallelChannel(
            stage=stage,
            direction=direction,
            log_scale=log_scale,
            slope=slope,
            base_anchor_t=base_t,
            base_anchor_p=base_p,
            target_anchor_t=target_t,
            target_anchor_p=target_p,
            alt_target_anchor_t=alt_t,
            alt_target_anchor_p=alt_p,
            valid=False,
            channel_position=math.nan,
            throw_over=0.0,
            channel_breakdown=0.0,
            channel_shortfall=0.0,
        )

    pos = direction * (current_p - base_now) / width
    throw_over = max(0.0, pos - 1.0)
    breakdown = max(0.0, -pos)
    shortfall = 1.0 if (in_wave5 and progress_ratio >= 0.60 and pos < 0.75) else 0.0
    return ParallelChannel(
        stage=stage,
        direction=direction,
        log_scale=log_scale,
        slope=slope,
        base_anchor_t=base_t,
        base_anchor_p=base_p,
        target_anchor_t=target_t,
        target_anchor_p=target_p,
        alt_target_anchor_t=alt_t,
        alt_target_anchor_p=alt_p,
        valid=True,
        channel_position=pos,
        throw_over=throw_over,
        channel_breakdown=breakdown,
        channel_shortfall=shortfall,
    )


def impulse_core(prices: Sequence[float]) -> tuple[bool, int, float]:
    """1938/Blogger 5-wave impulse check: W2 never breaches W0, W3 not shortest, 1/4 overlap allowed."""
    if len(prices) != 6:
        return False, 0, 0.0
    p0, p1, p2, p3, p4, p5 = prices
    l1 = p1 - p0
    if l1 == 0.0:
        return False, 0, 0.0
    d = 1 if l1 > 0.0 else -1
    # Alternating leg signs
    if d * (p2 - p1) >= 0.0 or d * (p3 - p2) <= 0.0 or d * (p4 - p3) >= 0.0 or d * (p5 - p4) <= 0.0:
        return False, d, 0.0
    s1 = d * (p1 - p0)
    s2 = d * (p2 - p0)
    s3 = d * (p3 - p0)
    s4 = d * (p4 - p0)
    s5 = d * (p5 - p0)
    w1 = abs(p1 - p0)
    w3 = abs(p3 - p2)
    w5 = abs(p5 - p4)
    # Hard rules: W2 >= W0, W4 >= W0, W3 not strictly shortest, W3 > W1, W5 > W3 (truncated handled separately)
    valid = (
        s2 >= 0.0
        and s4 >= 0.0
        and w3 >= min(w1, w5) * (1.0 - 1e-9)
        and s3 > s1
        and s5 > s3
    )
    overlap = max(0.0, s1 - s4) / max(w1, 1e-12)
    return bool(valid), d, float(overlap)


def impulse_prefix_valid(prices: Sequence[float]) -> tuple[bool, int, float]:
    """Validate an in-progress impulse prefix of length 3 (0-1-2), 4 (0-1-2-3), 5 (0-1-2-3-4), or 6."""
    n = len(prices)
    if n < 3 or n > 6:
        return False, 0, 0.0
    p0, p1, p2 = prices[0], prices[1], prices[2]
    l1 = p1 - p0
    if l1 == 0.0:
        return False, 0, 0.0
    d = 1 if l1 > 0.0 else -1
    if d * (p2 - p1) >= 0.0:
        return False, d, 0.0
    if d * (p2 - p0) < 0.0:
        return False, d, 0.0
    if n == 3:
        return True, d, 0.0

    p3 = prices[3]
    if d * (p3 - p2) <= 0.0:
        return False, d, 0.0
    if n == 4:
        return True, d, 0.0

    p4 = prices[4]
    if d * (p4 - p3) >= 0.0 or d * (p4 - p0) < 0.0:
        return False, d, 0.0
    # Need W3 to exceed W1 extreme once W4 begins
    if d * (p3 - p1) <= 0.0:
        return False, d, 0.0
    w1 = abs(p1 - p0)
    overlap = max(0.0, d * (p1 - p4)) / max(w1, 1e-12)
    if n == 5:
        return True, d, float(overlap)

    p5 = prices[5]
    if d * (p5 - p4) <= 0.0:
        return False, d, float(overlap)
    w3 = abs(p3 - p2)
    w5 = abs(p5 - p4)
    if w3 < min(w1, w5) * (1.0 - 1e-9):
        return False, d, float(overlap)
    return True, d, float(overlap)


def detect_wave5_terminals(
    points6: Sequence[tuple[float, float]],
    direction: int,
    live_pullback_atr: float,
) -> str:
    """Detect 1938 Ch. V Wave-5 terminals: ending diagonal or truncated fifth (failure)."""
    if len(points6) != 6 or direction not in (1, -1):
        return "none"
    (t0, p0), (t1, p1), (t2, p2), (t3, p3), (t4, p4), (t5, p5) = points6
    w1 = abs(p1 - p0)
    w3 = abs(p3 - p2)
    w5 = abs(p5 - p4)
    if w1 <= 1e-12 or w3 <= 1e-12:
        return "none"

    # Truncated fifth (failure): W5 fails to exceed W3 extreme while already reversing >= 0.8x ATR
    if (
        direction * (p5 - p4) > 0.0
        and direction * (p5 - p3) <= 0.0
        and w5 >= 0.382 * w3
        and live_pullback_atr >= 0.80
        and w3 >= min(w1, w5) * (1.0 - 1e-9)
    ):
        return "truncated_fifth"

    # Ending diagonal (converging 5-wave wedge): 1/4 overlap > 0, shrinking motive legs, converging rails
    overlap = direction * (p1 - p4)
    if overlap > 0.0 and w5 < w3 < w1 and direction * (p5 - p3) > 0.0:
        slope_13 = (p3 - p1) / max(t3 - t1, 1.0)
        slope_24 = (p4 - p2) / max(t4 - t2, 1.0)
        # Converging in trend direction: for uptrend slope_13 < slope_24 (both >= 0 or converging); mirror for down
        if direction * (slope_24 - slope_13) > 0.0:
            return "ending_diagonal"
    return "none"


@dataclass(frozen=True)
class CorrectiveClassification:
    kind: str  # "zigzag" | "flat" | "triangle" | "combination" | "none"
    subtype: str  # e.g., "regular_flat" | "irregular_flat" | "contracting_triangle" | ""
    direction: int  # direction of the correction itself (A-wave direction)
    ratio_b: float
    ratio_c: float
    efficiency: float


def classify_corrective(
    points: Sequence[tuple[float, float]],
    current_atr: float,
) -> CorrectiveClassification:
    """Classify all 4 blogger/1938 corrective types: zigzag, flat, triangle, combination."""
    n = len(points)
    if n < 4:
        return CorrectiveClassification("none", "", 0, math.nan, math.nan, math.nan)

    # 1. Combination (8-10 pivots, low directional efficiency, non-impulsive sideways chop)
    if n >= 8:
        seg = points[-min(n, 10):]
        prices = [p for _, p in seg]
        path = sum(abs(prices[k + 1] - prices[k]) for k in range(len(prices) - 1))
        disp = abs(prices[-1] - prices[0])
        eff = disp / max(path, 1e-12)
        if eff < 0.28:
            is_imp, _, _ = impulse_core(prices[-6:]) if len(prices) >= 6 else (False, 0, 0.0)
            if not is_imp:
                d = 1 if prices[-1] >= prices[0] else -1
                return CorrectiveClassification("combination", "sideways_wxy", d, math.nan, math.nan, eff)

    # 2. Horizontal / Barrier Triangle (6 alternating pivots -> 5 legs A-B-C-D-E)
    if n >= 6:
        seg6 = points[-6:]
        prices6 = [p for _, p in seg6]
        times6 = [t for t, _ in seg6]
        legs = [prices6[k + 1] - prices6[k] for k in range(5)]
        if all(legs[k] * legs[k + 1] < 0.0 for k in range(4)):
            abs_legs = [abs(x) for x in legs]
            # Each leg retraces at least 35% of prior leg (overlapping thrust)
            if all(abs_legs[k + 1] >= 0.35 * max(abs_legs[k], 1e-12) for k in range(4)):
                # Separate highs and lows
                even_higher = prices6[0] > prices6[1]
                highs = [(times6[k], prices6[k]) for k in (0, 2, 4)] if even_higher else [(times6[k], prices6[k]) for k in (1, 3, 5)]
                lows = [(times6[k], prices6[k]) for k in (1, 3, 5)] if even_higher else [(times6[k], prices6[k]) for k in (0, 2, 4)]
                slope_hi = (highs[-1][1] - highs[0][1]) / max(highs[-1][0] - highs[0][0], 1.0)
                slope_lo = (lows[-1][1] - lows[0][1]) / max(lows[-1][0] - lows[0][0], 1.0)
                t_end = times6[-1]
                ceil_end = highs[0][1] + slope_hi * (t_end - highs[0][0])
                floor_end = lows[0][1] + slope_lo * (t_end - lows[0][0])
                tol = 0.15 * (current_atr if math.isfinite(current_atr) and current_atr > 0 else 1e-6) / max(times6[-1] - times6[0], 1.0)
                contracting = slope_hi < 0.0 and slope_lo > 0.0
                barrier_top = abs(slope_hi) <= tol and slope_lo > 0.0
                barrier_bot = abs(slope_lo) <= tol and slope_hi < 0.0
                if ceil_end > floor_end and (contracting or barrier_top or barrier_bot):
                    d = 1 if legs[0] > 0 else -1
                    sub = "contracting_triangle" if contracting else "barrier_triangle"
                    return CorrectiveClassification("triangle", sub, d, abs_legs[1] / max(abs_legs[0], 1e-12), abs_legs[2] / max(abs_legs[0], 1e-12), math.nan)

    # 3. 3-leg ABC (Zigzag or Flat)
    seg4 = points[-4:]
    p0, p1, p2, p3 = seg4[0][1], seg4[1][1], seg4[2][1], seg4[3][1]
    a_leg = p1 - p0
    b_leg = p2 - p1
    c_leg = p3 - p2
    if a_leg != 0.0 and a_leg * b_leg < 0.0 and a_leg * c_leg > 0.0:
        d = 1 if a_leg > 0.0 else -1
        len_a = abs(a_leg)
        ratio_b = abs(b_leg) / max(len_a, 1e-12)
        ratio_c = abs(c_leg) / max(len_a, 1e-12)
        if ratio_b < 0.90 and ratio_c >= 0.50 and d * (p3 - p1) > 0.0:
            return CorrectiveClassification("zigzag", "abc_zigzag", d, ratio_b, ratio_c, math.nan)
        if 0.85 <= ratio_b <= 1.382 and 0.50 <= ratio_c <= 1.80:
            sub = "irregular_flat" if ratio_b > 1.0 else "regular_flat"
            return CorrectiveClassification("flat", sub, d, ratio_b, ratio_c, math.nan)

    return CorrectiveClassification("none", "", 0, math.nan, math.nan, math.nan)


@dataclass(frozen=True)
class ExtensionAlert:
    active: bool
    direction: int  # +1 bull 5th extension (top risk), -1 bear 5th extension (bottom rebound)
    stage: int  # 0=none, 1=extending_w5, 2=post_ext_a, 3=irregular_b_live, 4=post_ext_c
    stage_name: str
    signed_risk: float  # negative = bearish reversal risk, positive = bullish reversal potential
    w4_origin_coord: float
    w5_extreme_coord: float
    ext_subwave2_coord: float
    subwave2_source: str  # "finer_degree_subwave2" | "fib_382_fallback" | "none"
    subwaves_verified: bool
    subwave_count: int
    a_extreme_coord: float
    a_retrace_frac: float
    volume_ratio: float
    volume_status: str  # "shrinking" | "expanding" | "neutral" | "unavailable"
    volume_divergence: float  # +1.0 shrinking (irregular B warning), -1.0 expanding, 0.0 neutral, NaN unavailable


NO_EXTENSION = ExtensionAlert(
    active=False,
    direction=0,
    stage=0,
    stage_name="none",
    signed_risk=0.0,
    w4_origin_coord=math.nan,
    w5_extreme_coord=math.nan,
    ext_subwave2_coord=math.nan,
    subwave2_source="none",
    subwaves_verified=False,
    subwave_count=0,
    a_extreme_coord=math.nan,
    a_retrace_frac=0.0,
    volume_ratio=math.nan,
    volume_status="unavailable",
    volume_divergence=math.nan,
)


def _locate_ext_subwave2(
    w4_daily_index: int,
    w5_daily_index: int,
    p4_coord: float,
    p5_coord: float,
    direction: int,
    log_scale: bool,
    finer_pivots: Sequence[WavePivot],
) -> tuple[float, str, bool, int]:
    """Locate internal subwave-2 of an extended 5th wave using finer-degree pivots."""
    inside = [
        pv for pv in finer_pivots
        if w4_daily_index < pv.daily_index <= w5_daily_index
    ]
    count = len(inside)
    target_kind = "low" if direction == 1 else "high"
    first_kind = "high" if direction == 1 else "low"
    # Find first impulse subwave-1 followed by first pullback subwave-2 inside W5
    saw_sub1 = False
    for pv in inside:
        if not saw_sub1 and pv.kind == first_kind:
            saw_sub1 = True
        elif saw_sub1 and pv.kind == target_kind:
            coord = math.log(pv.index_price) if log_scale else pv.index_price
            # Sanity bound: internal subwave-2 must lie strictly between p4 and p5
            if direction * (coord - p4_coord) > 0.0 and direction * (p5_coord - coord) > 0.0:
                return coord, "finer_degree_subwave2", count >= 3, count
    fallback = p4_coord + 0.382 * (p5_coord - p4_coord)
    return fallback, "fib_382_fallback", count >= 3, count


def _volume_divergence_check(live_vol: float, ref_vol: float) -> tuple[float, str, float]:
    """1938 Ch. V: shrinking volume on new extreme flags irregular B top vs expanding volume extension."""
    if not (math.isfinite(live_vol) and live_vol > 0.0 and math.isfinite(ref_vol) and ref_vol > 0.0):
        return math.nan, "unavailable", math.nan
    ratio = live_vol / ref_vol
    if ratio < 0.85:
        return ratio, "shrinking", 1.0
    if ratio > 1.15:
        return ratio, "expanding", -1.0
    return ratio, "neutral", 0.0


def evaluate_fifth_extension(
    w0_to_w5: Sequence[WavePivot],
    following_pivots: Sequence[WavePivot],
    live: LiveLeg,
    current_high_coord: float,
    current_low_coord: float,
    current_close_coord: float,
    current_atr: float,
    finer_pivots: Sequence[WavePivot],
    *,
    log_scale: bool = False,
    w5_is_live: bool = False,
    channel_throw_over: float = 0.0,
) -> ExtensionAlert:
    """Signed, real-time 4-stage 5th-wave extension & irregular A-B-C top/bottom state machine."""
    if len(w0_to_w5) != 6:
        return NO_EXTENSION
    prices = [pv.price for pv in w0_to_w5]
    valid, d, _ = impulse_core(prices)
    if not valid or d == 0:
        return NO_EXTENSION

    p0, p1, p2, p3, p4, p5 = prices
    w1 = abs(p1 - p0)
    w3 = abs(p3 - p2)
    w5 = abs(p5 - p4)
    w03 = abs(p3 - p0)
    if w5 <= 1e-12:
        return NO_EXTENSION

    # Blogger / 1938 extension criterion: W5 > max(W1, W3) OR W5 >= 1.382 * (W0->W3)
    if not (w5 > max(w1, w3) or w5 >= 1.382 * max(w03, 1e-12)):
        return NO_EXTENSION

    sub2_coord, sub2_src, sub_verified, sub_count = _locate_ext_subwave2(
        w0_to_w5[4].daily_index,
        w0_to_w5[5].daily_index,
        p4,
        p5,
        d,
        log_scale,
        finer_pivots,
    )
    # Reference volume from W5 / W3 pivot legs
    ref_vols = [pv.volume_mean for pv in (w0_to_w5[3], w0_to_w5[5]) if math.isfinite(pv.volume_mean) and pv.volume_mean > 0.0]
    ref_vol = max(ref_vols) if ref_vols else math.nan

    # Stage 1: live 5th wave still extending (not yet confirmed reversed)
    if w5_is_live:
        pb = live.pullback_atr if live.direction == d else 0.0
        if pb >= 1.0:
            # Early live pullback off extending W5 peak -> Stage 2 (A retrace forming in real time)
            a_ext = current_low_coord if d == 1 else current_high_coord
            a_frac = max(0.0, d * (p5 - a_ext) / w5)
            return ExtensionAlert(
                active=True,
                direction=d,
                stage=2,
                stage_name="post_ext_a",
                signed_risk=-d * 0.35,
                w4_origin_coord=p4,
                w5_extreme_coord=p5,
                ext_subwave2_coord=sub2_coord,
                subwave2_source=sub2_src,
                subwaves_verified=sub_verified,
                subwave_count=sub_count,
                a_extreme_coord=a_ext,
                a_retrace_frac=a_frac,
                volume_ratio=math.nan,
                volume_status="unavailable",
                volume_divergence=math.nan,
            )
        weight = 0.25 if channel_throw_over > 0.0 else 0.10
        return ExtensionAlert(
            active=True,
            direction=d,
            stage=1,
            stage_name="extending_w5",
            signed_risk=-d * weight,
            w4_origin_coord=p4,
            w5_extreme_coord=p5,
            ext_subwave2_coord=sub2_coord,
            subwave2_source=sub2_src,
            subwaves_verified=sub_verified,
            subwave_count=sub_count,
            a_extreme_coord=math.nan,
            a_retrace_frac=0.0,
            volume_ratio=math.nan,
            volume_status="unavailable",
            volume_divergence=math.nan,
        )

    # Completed W5 followed by 0, 1, or 2 confirmed pivots + live price action
    bar_in_dir = current_high_coord if d == 1 else current_low_coord
    bar_against_dir = current_low_coord if d == 1 else current_high_coord

    if len(following_pivots) == 0:
        # Currently in A pullback after confirmed W5 peak
        a_ext = live.extreme_price if live.direction == -d and math.isfinite(live.extreme_price) else bar_against_dir
        a_frac = max(0.0, d * (p5 - a_ext) / w5)
        # Real-time check: if already pulled back >= 20% and live bar immediately spikes past p5 -> Stage 3
        if a_frac >= 0.20 and math.isfinite(bar_in_dir) and d * (bar_in_dir - p5) > 0.0:
            v_ratio, v_status, v_div = _volume_divergence_check(live.leg_volume_mean, ref_vol)
            if math.isfinite(current_close_coord) and d * (current_close_coord - p5) < 0.0:
                return ExtensionAlert(
                    active=True, direction=d, stage=4, stage_name="post_ext_c",
                    signed_risk=-d * 1.0, w4_origin_coord=p4, w5_extreme_coord=p5,
                    ext_subwave2_coord=sub2_coord, subwave2_source=sub2_src,
                    subwaves_verified=sub_verified, subwave_count=sub_count,
                    a_extreme_coord=a_ext, a_retrace_frac=a_frac,
                    volume_ratio=v_ratio, volume_status=v_status, volume_divergence=v_div,
                )
            weight = 0.85 if (not math.isfinite(v_div) or v_div >= 0.0) else 0.45
            return ExtensionAlert(
                active=True, direction=d, stage=3, stage_name="irregular_b_live",
                signed_risk=-d * weight, w4_origin_coord=p4, w5_extreme_coord=p5,
                ext_subwave2_coord=sub2_coord, subwave2_source=sub2_src,
                subwaves_verified=sub_verified, subwave_count=sub_count,
                a_extreme_coord=a_ext, a_retrace_frac=a_frac,
                volume_ratio=v_ratio, volume_status=v_status, volume_divergence=v_div,
            )
        return ExtensionAlert(
            active=True, direction=d, stage=2, stage_name="post_ext_a",
            signed_risk=-d * 0.35, w4_origin_coord=p4, w5_extreme_coord=p5,
            ext_subwave2_coord=sub2_coord, subwave2_source=sub2_src,
            subwaves_verified=sub_verified, subwave_count=sub_count,
            a_extreme_coord=a_ext, a_retrace_frac=a_frac,
            volume_ratio=math.nan, volume_status="unavailable", volume_divergence=math.nan,
        )

    # At least 1 confirmed pivot after W5 -> A wave confirmed
    a_pivot = following_pivots[0]
    a_ext = a_pivot.price
    a_frac = max(0.0, d * (p5 - a_ext) / w5)
    if a_frac < 0.15:
        return NO_EXTENSION

    if len(following_pivots) == 1:
        # B wave is live (not yet confirmed reversed!). Check REAL-TIME breakout past W5 extreme!
        b_extreme = live.extreme_price if live.direction == d and math.isfinite(live.extreme_price) else bar_in_dir
        broke_w5 = (
            (math.isfinite(b_extreme) and d * (b_extreme - p5) > 0.0)
            or (math.isfinite(bar_in_dir) and d * (bar_in_dir - p5) > 0.0)
        )
        if broke_w5:
            v_ratio, v_status, v_div = _volume_divergence_check(live.leg_volume_mean, ref_vol)
            # If after piercing W5, close already falls back below W5 (or breaks A extreme) -> Stage 4 C breakdown!
            if math.isfinite(current_close_coord) and (
                d * (current_close_coord - p5) < 0.0 or d * (current_close_coord - a_ext) < 0.0
            ):
                return ExtensionAlert(
                    active=True, direction=d, stage=4, stage_name="post_ext_c",
                    signed_risk=-d * 1.0, w4_origin_coord=p4, w5_extreme_coord=p5,
                    ext_subwave2_coord=sub2_coord, subwave2_source=sub2_src,
                    subwaves_verified=sub_verified, subwave_count=sub_count,
                    a_extreme_coord=a_ext, a_retrace_frac=a_frac,
                    volume_ratio=v_ratio, volume_status=v_status, volume_divergence=v_div,
                )
            weight = 0.85 if (not math.isfinite(v_div) or v_div >= 0.0) else 0.45
            return ExtensionAlert(
                active=True, direction=d, stage=3, stage_name="irregular_b_live",
                signed_risk=-d * weight, w4_origin_coord=p4, w5_extreme_coord=p5,
                ext_subwave2_coord=sub2_coord, subwave2_source=sub2_src,
                subwaves_verified=sub_verified, subwave_count=sub_count,
                a_extreme_coord=a_ext, a_retrace_frac=a_frac,
                volume_ratio=v_ratio, volume_status=v_status, volume_divergence=v_div,
            )
        # Rebounding from A but has not yet exceeded W5 extreme -> still post_ext_a (watching for B breakout)
        return ExtensionAlert(
            active=True, direction=d, stage=2, stage_name="post_ext_a",
            signed_risk=-d * 0.35, w4_origin_coord=p4, w5_extreme_coord=p5,
            ext_subwave2_coord=sub2_coord, subwave2_source=sub2_src,
            subwaves_verified=sub_verified, subwave_count=sub_count,
            a_extreme_coord=a_ext, a_retrace_frac=a_frac,
            volume_ratio=math.nan, volume_status="unavailable", volume_divergence=math.nan,
        )

    # 2 confirmed pivots after W5 -> A and B both confirmed; now in C wave
    b_pivot = following_pivots[1]
    if d * (b_pivot.price - p5) > 0.0:
        v_ratio, v_status, v_div = _volume_divergence_check(b_pivot.volume_mean, ref_vol)
        # Active C wave until price reaches W4 origin (with small buffer)
        if math.isfinite(current_close_coord) and d * (current_close_coord - p4) > -0.25 * w5:
            return ExtensionAlert(
                active=True, direction=d, stage=4, stage_name="post_ext_c",
                signed_risk=-d * 1.0, w4_origin_coord=p4, w5_extreme_coord=p5,
                ext_subwave2_coord=sub2_coord, subwave2_source=sub2_src,
                subwaves_verified=sub_verified, subwave_count=sub_count,
                a_extreme_coord=a_ext, a_retrace_frac=a_frac,
                volume_ratio=v_ratio, volume_status=v_status, volume_divergence=v_div,
            )
    return NO_EXTENSION
