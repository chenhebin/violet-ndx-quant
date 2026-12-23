"""Causal features and online geometric hypotheses, designed in this project."""

from dataclasses import dataclass
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import compute_segmented_stress_prob
from .nq_context import (
    NQ_CONTEXT_FEATURES,
    PURE_NQ_EXTRA_FEATURES,
    build_nq_context_features,
    build_pure_nq_extra_features,
    get_lagged_implied_daily_vol,
)
from .project import ROOT

BASIC = ["return_1", "return_5", "return_20", "volatility_20", "atr_fraction",
         "volume_relative", "sma5_distance", "sma20_distance", "sma5_change",
         "trend_slope", "trend_change", "weekly_trend"]
GEOMETRY = ["leg_direction", "leg_atr", "leg_age", "retracement", "duration_ratio", "channel_position"]
WAVE = ["impulse_up", "impulse_down", "impulse_overlap", "wave2_violation", "wave3_shortest",
        "alternation", "extension", "abc_zigzag", "abc_flat", "triangle", "combination",
        "prefix_legs", "unresolved", "candidate_disagreement", "post_extension_retrace",
        "double_retracement", "subwave_agreement", "subwave_coverage"]
RATIOS = ["retracement_distance", "extension_distance", "fibonacci_time_distance", "lucas_time_distance"]
INTERACTIONS = ["retracement_trend", "extension_volatility", "wave_trend", "channel_volatility"]
DOWNSIDE = ["drawdown_atr20", "downside_volatility20", "negative_run", "failed_breakout20",
            "close_location", "down_frequency20"]
WEAK_STRUCTURE = ["lower_high_atr", "lower_low_atr", "rally_decay", "confirmation_age",
                  "confirmation_lag", "partial_bear", "partial_bull", "bear_breakdown",
                  "bull_breakout", "structure_ready"]
SCALES = (1.0, 2.0, 3.0)
SPECIAL = ((0.236, 0.382, 0.5, 0.618, 0.763), (1.0, 1.382, 1.5, 1.618),
           (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144), (1, 3, 4, 7, 11, 18, 29, 47, 76))
ORDINARY = tuple(tuple(np.linspace(min(values), max(values), len(values))) for values in SPECIAL)
DOWNSIDE_STRUCTURE = BASIC + DOWNSIDE + [f"s1_{name}" for name in WEAK_STRUCTURE]
CONTEXT = (
    BASIC
    + [f"s{index}_{name}" for index in range(3) for name in GEOMETRY]
    + [f"s{index}_{name}" for index in range(3) for name in WAVE]
    + [f"s{index}_{name}" for index in range(3) for name in RATIOS]
    + INTERACTIONS
)
NQ_ENHANCED_EXTRA: tuple[str, ...] = tuple(
    dict.fromkeys(PURE_NQ_EXTRA_FEATURES + ("jm_stress_prob",) + NQ_CONTEXT_FEATURES)
)
if any(column.startswith("diag_") for column in NQ_ENHANCED_EXTRA):
    raise AssertionError("NQ_ENHANCED_EXTRA must not contain diagnostic columns")


def feature_columns(group):
    if group == "nq_enhanced":
        return list(dict.fromkeys(CONTEXT + DOWNSIDE_STRUCTURE + list(NQ_ENHANCED_EXTRA)))
    result = list(BASIC)
    if group in {"downside", "downside_structure"}:
        return result + DOWNSIDE + ([f"s1_{name}" for name in WEAK_STRUCTURE] if group == "downside_structure" else [])
    if group == "basic":
        return result
    result += [f"s{index}_{name}" for index in range(3) for name in GEOMETRY]
    if group == "geometry":
        return result
    result += [f"s{index}_{name}" for index in range(3) for name in WAVE]
    if group == "wave":
        return result
    result += [f"s{index}_{name}" for index in range(3) for name in RATIOS]
    if group in {"ratios", "ordinary_control"}:
        return result
    if group != "context":
        raise ValueError(f"Unknown feature group {group}")
    return result + INTERACTIONS


@dataclass(frozen=True)
class Pivot:
    index: int
    confirmed_at: int
    price: float
    kind: str


class SwingTracker:
    """Confirm a turn only after reversal by a frozen ATR distance."""
    def __init__(self, multiplier):
        self.multiplier = multiplier
        self.pivots = deque(maxlen=32)
        self.direction = 0
        self.extreme = None
        self.low = None
        self.high = None

    def update(self, index, price, atr):
        if not np.isfinite(atr) or atr <= 0:
            return
        point = (index, price, atr)
        if self.low is None:
            self.low = self.high = self.extreme = point
            return
        if self.direction == 0:
            if price < self.low[1]:
                self.low = point
            if price > self.high[1]:
                self.high = point
            if price - self.low[1] >= self.multiplier * self.low[2]:
                self.pivots.append(Pivot(self.low[0], index, self.low[1], "low"))
                self.direction, self.extreme = 1, point
            elif self.high[1] - price >= self.multiplier * self.high[2]:
                self.pivots.append(Pivot(self.high[0], index, self.high[1], "high"))
                self.direction, self.extreme = -1, point
            return
        movement = self.direction * (price - self.extreme[1])
        if movement > 0:
            self.extreme = point
        elif -movement >= self.multiplier * self.extreme[2]:
            kind = "high" if self.direction == 1 else "low"
            self.pivots.append(Pivot(self.extreme[0], index, self.extreme[1], kind))
            self.direction *= -1
            self.extreme = point


def impulse_valid(prices):
    """One shared five-leg rule for impulse and post-extension candidates."""
    prices = np.asarray(prices, dtype=float)
    legs = np.diff(prices)
    lengths = np.abs(legs)
    signed = np.sign(legs[0]) * (prices - prices[0])
    return bool(signed[2] >= 0 and lengths[2] >= min(lengths[0], lengths[4])
                and signed[3] > signed[1] and signed[5] > signed[3])


def structure_values(pivots, index, price, atr):
    """Bounded, testable geometric candidates. Scores describe shape, not odds."""
    result = dict.fromkeys(GEOMETRY + WAVE, 0.0)
    result["unresolved"] = 1.0
    if not pivots:
        return result
    points = list(pivots)
    last = points[-1]
    result.update({"leg_direction": float(np.sign(price - last.price)),
                   "leg_atr": (price - last.price) / atr, "leg_age": float(index - last.index),
                   "prefix_legs": float(min(len(points) - 1, 5))})
    if len(points) < 2:
        return result
    previous = points[-2]
    previous_length = abs(last.price - previous.price)
    result["retracement"] = abs(price - last.price) / max(previous_length, 1e-12)
    result["duration_ratio"] = (index - last.index) / max(last.index - previous.index, 1)
    if len(points) >= 4:
        prices = np.array([point.price for point in points[-4:]])
        legs = np.diff(prices)
        lengths = np.abs(legs)
        same_direction = np.sign(legs[0]) == np.sign(legs[2])
        ratio_b = lengths[1] / max(lengths[0], 1e-12)
        ratio_c = lengths[2] / max(lengths[0], 1e-12)
        result["abc_zigzag"] = float(same_direction and ratio_b < 0.9 and ratio_c >= 0.5)
        result["abc_flat"] = float(same_direction and 0.9 <= ratio_b <= 1.3 and 0.5 <= ratio_c <= 1.8)
        result["extension"] = float(lengths.max() / max(np.median(lengths), 1e-12))
    if len(points) >= 6:
        recent = points[-6:]
        prices = np.array([point.price for point in recent])
        legs = np.diff(prices)
        lengths = np.abs(legs)
        direction = np.sign(legs[0])
        signed = direction * (prices - prices[0])
        wave2_invalid = signed[2] < 0
        wave3_shortest = lengths[2] < min(lengths[0], lengths[4])
        overlap = max(0.0, signed[1] - signed[4]) / max(lengths[0], 1e-12)
        impulse = impulse_valid(prices)
        result.update({"wave2_violation": float(wave2_invalid), "wave3_shortest": float(wave3_shortest),
                       "impulse_overlap": overlap, "impulse_up": float(impulse and direction > 0),
                       "impulse_down": float(impulse and direction < 0)})
        durations = np.diff([point.index for point in recent])
        depth2 = lengths[1] / max(lengths[0], 1e-12)
        depth4 = lengths[3] / max(lengths[2], 1e-12)
        result["alternation"] = abs(depth2 - depth4) + abs(np.log((durations[1] + 1) / (durations[3] + 1)))
        result["extension"] = float(max(lengths[::2]) / max(np.median(lengths[::2]), 1e-12))
        times = np.array([point.index for point in recent], dtype=float)
        upper = np.array([point.kind == "high" for point in recent])
        high_fit = np.polyfit(times[upper] - times[-1], prices[upper], 1)
        low_fit = np.polyfit(times[~upper] - times[-1], prices[~upper], 1)
        ceiling = np.polyval(high_fit, index - times[-1])
        floor = np.polyval(low_fit, index - times[-1])
        result["channel_position"] = float((price - floor) / max(ceiling - floor, atr * 0.1))
        result["triangle"] = float(high_fit[0] < 0 < low_fit[0] and ceiling > floor)
    if len(points) >= 10:
        prices = np.array([point.price for point in points[-10:]])
        displacement = abs(prices[-1] - prices[0])
        path = np.abs(np.diff(prices)).sum()
        result["combination"] = float(displacement / max(path, 1e-12) < 0.25)
    # Inspect already-confirmed 5-wave candidates followed by one or two turns.
    for following_legs in (1, 2):
        if len(points) < 6 + following_legs:
            continue
        recent = points[-6 - following_legs:]
        prices = np.array([point.price for point in recent])
        legs = np.diff(prices[:6])
        direction = np.sign(legs[0])
        lengths = np.abs(legs)
        signed = direction * (prices - prices[0])
        valid = impulse_valid(prices[:6])
        extended = lengths[4] > max(lengths[0], lengths[2])
        if valid and extended:
            result["post_extension_retrace"] = max(result["post_extension_retrace"], abs(prices[6] - prices[5]) / lengths[4])
            if following_legs == 2:
                result["double_retracement"] = float(direction * (prices[7] - prices[5]) > 0)
    recognized = sum(result[key] for key in ["impulse_up", "impulse_down", "abc_zigzag", "abc_flat", "triangle", "combination"])
    result["unresolved"] = float(recognized == 0)
    result["candidate_disagreement"] = float(max(0, recognized - 1))
    return result


def distance(value, reference):
    return float(min(abs(value - number) for number in reference))


def weakening_structure(pivots, index, price, atr):
    """Known turns only; symmetric partial structures never relabel prior days."""
    result = dict.fromkeys(WEAK_STRUCTURE, 0.0)
    points = list(pivots)
    if not points or not np.isfinite(atr) or atr <= 0:
        return result
    result["confirmation_age"] = float(index - points[-1].confirmed_at)
    result["confirmation_lag"] = float(points[-1].confirmed_at - points[-1].index)
    for kind, name in (("high", "lower_high_atr"), ("low", "lower_low_atr")):
        same = [p for p in points if p.kind == kind]
        if len(same) >= 2:
            result[name] = (same[-2].price - same[-1].price) / atr
    rallies = [right.price - left.price for left, right in zip(points, points[1:]) if right.price > left.price]
    if len(rallies) >= 2:
        result["rally_decay"] = (rallies[-2] - rallies[-1]) / max(rallies[-2], atr)
    if len(points) >= 3:
        a, b, c = points[-3:]
        result["structure_ready"] = 1.0
        bear = a.kind == "high" and c.kind == "high" and c.price < a.price
        bull = a.kind == "low" and c.kind == "low" and c.price > a.price
        result["partial_bear"], result["partial_bull"] = float(bear), float(bull)
        result["bear_breakdown"] = float(bear and price < b.price)
        result["bull_breakout"] = float(bull and price > b.price)
    return result


def build_features(market, ordinary_control=False, *, nq_enhanced=False, context_dir=None):
    """Each output row is invariant to changes in all later market rows."""
    if not market.empty and "date" in market.columns:
        from .calibration import validate_market_timeline

        validate_market_timeline(market, require_monotonic_avail=True, allow_nat_avail=True)
    if nq_enhanced and not all(
        col in market.columns for col in ("index_close", "index_high", "index_low", "segment", "valid_contract")
    ):
        market = market.copy()
        if "index_close" not in market.columns:
            market["index_close"] = market["close"]
        if "index_high" not in market.columns:
            market["index_high"] = market["high"]
        if "index_low" not in market.columns:
            market["index_low"] = market["low"]
        if "segment" not in market.columns:
            market["segment"] = 0
        if "valid_contract" not in market.columns:
            market["valid_contract"] = True
    market = market.reset_index(drop=True)
    output = pd.DataFrame(index=market.index)
    state_rows = []
    for _, section in market.groupby("segment", sort=False):
        close = section.index_close.astype(float)
        returns = close.pct_change(fill_method=None)
        previous = close.shift(1)
        true_range = pd.concat([section.index_high - section.index_low,
                                (section.index_high - previous).abs(), (section.index_low - previous).abs()], axis=1).max(axis=1)
        atr = true_range.rolling(14, min_periods=14).mean()
        base = pd.DataFrame(index=section.index)
        for horizon in (1, 5, 20):
            base[f"return_{horizon}"] = close.pct_change(horizon, fill_method=None)
        base["volatility_20"] = returns.rolling(20).std()
        base["atr_fraction"] = atr / close
        prior_high = section.index_high.rolling(20, min_periods=20).max().shift(1)
        base["drawdown_atr20"] = (section.index_high.rolling(20).max() - close) / atr
        base["downside_volatility20"] = np.sqrt(returns.clip(upper=0).pow(2).rolling(20).mean())
        negative = returns < 0
        base["negative_run"] = negative.groupby((~negative).cumsum()).cumsum().astype(float)
        base["failed_breakout20"] = ((section.index_high > prior_high) & (close < prior_high)).astype(float)
        base["close_location"] = (close - section.index_low) / (section.index_high - section.index_low).replace(0, np.nan)
        base["down_frequency20"] = negative.rolling(20).mean()
        base["volume_relative"] = section.volume / section.volume.rolling(20).mean().replace(0, np.nan)
        sma5, sma20 = close.rolling(5).mean(), close.rolling(20).mean()
        base["sma5_distance"] = close / sma5 - 1
        base["sma20_distance"] = close / sma20 - 1
        base["sma5_change"] = sma5.pct_change(5, fill_method=None)
        axis = np.arange(20, dtype=float) - 9.5
        base["trend_slope"] = np.log(close).rolling(20).apply(lambda values: np.dot(axis, values) / np.dot(axis, axis), raw=True)
        base["trend_change"] = base.trend_slope - base.trend_slope.shift(5)
        week = pd.to_datetime(section.date).dt.to_period("W-SUN")
        weekly_close = close.groupby(week).last()
        weekly_trend = weekly_close.pct_change(4, fill_method=None).shift(1)
        base["weekly_trend"] = week.map(weekly_trend).to_numpy()
        trackers = [SwingTracker(multiplier) for multiplier in SCALES]
        for local_index, (row_index, row) in enumerate(section.iterrows()):
            values = {}
            row_atr = atr.loc[row_index]
            for scale_index, tracker in enumerate(trackers):
                tracker.update(local_index, row.index_close, row_atr)
                pivot = tracker.pivots[-1] if tracker.pivots else None
                values[f"diag_s{scale_index}_pivot_date"] = section.date.iloc[pivot.index] if pivot else ""
                values[f"diag_s{scale_index}_confirmed_date"] = section.date.iloc[pivot.confirmed_at] if pivot else ""
                values[f"diag_s{scale_index}_confirmation_lag"] = pivot.confirmed_at - pivot.index if pivot else 0
                stats = structure_values(tracker.pivots, local_index, row.index_close, row_atr) if np.isfinite(row_atr) and row_atr > 0 else dict.fromkeys(GEOMETRY + WAVE, 0.0)
                stats.update(weakening_structure(tracker.pivots, local_index, row.index_close, row_atr))
                retracements, extensions, fibonacci, lucas = ORDINARY if ordinary_control else SPECIAL
                if scale_index and len(tracker.pivots) >= 6:
                    parent = list(tracker.pivots)[-6:]
                    children = list(trackers[scale_index - 1].pivots)
                    checked, matched = 0, 0
                    for leg, (left, right) in enumerate(zip(parent, parent[1:])):
                        if not children or children[0].index > left.index:
                            continue
                        count = sum(left.index < child.index <= right.index for child in children)
                        checked += 1
                        matched += count >= (5 if leg % 2 == 0 else 3)
                    stats["subwave_coverage"] = checked / 5
                    stats["subwave_agreement"] = matched / max(checked, 1)
                stats.update({"retracement_distance": distance(stats["retracement"], retracements),
                              "extension_distance": distance(stats["extension"], extensions),
                              "fibonacci_time_distance": distance(stats["leg_age"], fibonacci),
                              "lucas_time_distance": distance(stats["leg_age"], lucas)})
                values.update({f"s{scale_index}_{name}": value for name, value in stats.items()})
            values["index"] = row_index
            values["eligible"] = local_index >= 252 and bool(row.valid_contract)
            state_rows.append(values)
        for name in base:
            output.loc[section.index, name] = base[name]
    states = pd.DataFrame(state_rows).set_index("index")
    output = output.join(states)
    output["retracement_trend"] = output.s1_retracement * output.trend_slope
    output["extension_volatility"] = output.s1_extension * output.volatility_20
    output["wave_trend"] = (output.s1_impulse_up - output.s1_impulse_down) * output.weekly_trend
    output["channel_volatility"] = output.s1_channel_position * output.volatility_20
    if not nq_enhanced:
        return output.replace([np.inf, -np.inf], np.nan)
    pure_extra = build_pure_nq_extra_features(market)
    jm_stress = pd.Series(
        compute_segmented_stress_prob(market),
        index=market.index,
        dtype="float64",
        name="jm_stress_prob",
    )
    nq_ctx = build_nq_context_features(market, context_dir=context_dir)
    lag1_iv = pd.Series(
        get_lagged_implied_daily_vol(market, context_dir=context_dir),
        index=market.index,
        dtype="float64",
        name="nq_lag1_iv_daily",
    )
    extra = pd.concat([pure_extra, jm_stress, nq_ctx, lag1_iv], axis=1)
    extra_cols = [col for col in extra.columns if col not in output.columns]
    output = pd.concat([output, extra[extra_cols]], axis=1)
    return output.replace([np.inf, -np.inf], np.nan)


def resolve_project_context_dir(project=None, context_dir=None):
    """Resolve context directory hermetically per Project instance."""
    if context_dir is not None:
        return Path(context_dir)
    if project is not None and Path(project.root).resolve() != ROOT.resolve():
        return Path(project.data) / "context"
    return None


def build_features_for_config(market, config, *, context_dir=None, cache=None):
    """Build or reuse cached feature frame matching `config.group`."""
    is_ctrl = config.group == "ordinary_control"
    is_enh = config.group == "nq_enhanced"
    key = (is_ctrl, is_enh)
    if cache is not None and key in cache:
        return cache[key]
    frame = build_features(
        market,
        ordinary_control=is_ctrl,
        nq_enhanced=is_enh,
        context_dir=context_dir if is_enh else None,
    )
    if cache is not None:
        cache[key] = frame
    return frame


def matured_labels(market, horizon):
    """Caller must pass only the prefix available at its fit time."""
    current = market.index_close.astype(float)
    future = current.shift(-horizon)
    same_segment = market.segment.eq(market.segment.shift(-horizon))
    result = (future / current - 1).where(same_segment)
    return result
