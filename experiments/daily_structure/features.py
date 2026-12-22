"""Daily context and online Elliott-inspired hypotheses at existing ATR scales."""

import numpy as np
import pandas as pd

from violet_nas_preview_gen.features import BASIC, SCALES, SwingTracker, build_features

CONTEXT = [
    "close_location",
    "quiet_range",
    "gap_atr",
    "failed_high",
    "failed_low",
    "pullback_in_context",
    "rejection_in_volatility",
    "settlement_location_times_volume",
]
GEOMETRY = [
    "leg_progress",
    "leg_age",
    "leg_reversal",
    "previous_leg",
    "previous_duration",
    "high_change",
    "low_change",
    "channel_position",
    "confirmation_age",
    "confirmation_delay",
]
WAVE = [
    "up_pullback_origin_distance",
    "down_pullback_origin_distance",
    "up_impulse_terminal_distance",
    "down_impulse_terminal_distance",
    "up_candidate_conflict",
    "down_candidate_conflict",
    "up_pullback_with_context",
    "down_pullback_with_context",
]
FEATURE_SETS = {
    "basic": tuple(BASIC),
    "context": (*BASIC, *CONTEXT, *(f"{s}_{x}" for s in range(3) for x in GEOMETRY)),
}
FEATURE_SETS["wave"] = (
    *FEATURE_SETS["context"],
    *(f"{s}_{x}" for s in range(3) for x in WAVE),
)


def swing_state(tracker, index, price, atr, weekly):
    """Describe confirmed swings and the current leg as they exist at this close."""
    points = list(tracker.pivots)
    values = dict.fromkeys(GEOMETRY + WAVE, np.nan)
    for name in ("up_candidate_conflict", "down_candidate_conflict"):
        values[name] = 0.0
    if not points:
        return values
    last = points[-1]
    values.update(
        leg_progress=(price - last.price) / atr,
        leg_age=index - last.index,
        leg_reversal=(price - tracker.extreme[1]) / atr,
        confirmation_age=index - last.confirmed_at,
        confirmation_delay=last.confirmed_at - last.index,
    )
    if len(points) >= 2:
        previous = points[-2]
        values.update(
            previous_leg=(last.price - previous.price) / atr,
            previous_duration=last.index - previous.index,
        )
    bounds = {}
    for kind in ("high", "low"):
        same = [p for p in points if p.kind == kind]
        if len(same) >= 2:
            a, b = same[-2:]
            values[f"{kind}_change"] = (b.price - a.price) / atr
            bounds[kind] = b.price + (index - b.index) * (b.price - a.price) / (
                b.index - a.index
            )
    if len(bounds) == 2 and bounds["high"] > bounds["low"]:
        values["channel_position"] = (price - bounds["low"]) / (
            bounds["high"] - bounds["low"]
        )

    for sign, name in ((1, "up"), (-1, "down")):
        current_pullback = False
        # Two confirmed turns followed by a live pullback. The first turn
        # supplies the invalidation level; negative distance records a breach.
        if len(points) >= 2 and tracker.direction == -sign:
            distance = sign * (price - points[-2].price) / atr
            origin_gap = sign * (tracker.extreme[1] - points[-2].price) / atr
            values[f"{name}_pullback_origin_distance"] = origin_gap
            values[f"{name}_pullback_with_context"] = max(0.0, distance) * sign * weekly
            current_pullback = origin_gap > 0
        # A competing hypothesis uses a *confirmed* five-leg parent impulse.
        # Retain one correction leg so these hypotheses may coexist at one date.
        for correction_legs in (0, 1):
            count = 6 + correction_legs
            if len(points) < count:
                continue
            impulse = points[-count:][:6]
            signed = sign * (np.array([p.price for p in impulse]) - impulse[0].price)
            legs = np.diff(signed)
            if (
                legs[0] > 0
                and signed[2] >= 0
                and signed[3] > signed[1]
                and signed[5] > signed[3]
                and legs[2] >= min(legs[0], legs[4])
            ):
                terminal = impulse[-1]
                values[f"{name}_impulse_terminal_distance"] = (
                    sign * (terminal.price - price) / atr
                )
                values[f"{name}_candidate_conflict"] = float(
                    current_pullback and sign * (terminal.price - price) > 0
                )
                break
    return values


def daily_features(market):
    """All calculations use only observations available by the original cutoff."""
    market = market.reset_index(drop=True)
    base = build_features(market)
    rows = []
    for _, section in market.groupby("segment", sort=False):
        close = section.index_close
        atr = base.loc[section.index, "atr_fraction"] * close
        prior_high = section.index_high.rolling(20).max().shift()
        prior_low = section.index_low.rolling(20).min().shift()
        vol = base.loc[section.index, "volatility_20"]
        context = pd.DataFrame(
            {
                "close_location": 2 * base.loc[section.index, "close_location"] - 1,
                "quiet_range": (section.index_high - section.index_low) / atr,
                "gap_atr": (section.index_open - close.shift()) / atr,
                "failed_high": (
                    (section.index_high > prior_high) & (close < prior_high)
                ).astype(float),
                "failed_low": (
                    (section.index_low < prior_low) & (close > prior_low)
                ).astype(float),
            }
        )
        context["pullback_in_context"] = (
            base.loc[section.index, "return_5"]
            * base.loc[section.index, "weekly_trend"]
        )
        context["rejection_in_volatility"] = (
            context.failed_high - context.failed_low
        ) * vol
        context["settlement_location_times_volume"] = context.close_location * base.loc[
            section.index, "volume_relative"
        ].where(section.volume > 0)
        trackers = [SwingTracker(scale) for scale in SCALES]
        for offset, (i, price) in enumerate(close.items()):
            row = context.loc[i].to_dict()
            if np.isfinite(atr[i]) and atr[i] > 0:
                for s, tracker in enumerate(trackers):
                    tracker.update(offset, price, atr[i])
                    state = swing_state(
                        tracker, offset, price, atr[i], base.weekly_trend[i]
                    )
                    row.update({f"{s}_{name}": value for name, value in state.items()})
            rows.append((i, row))
    context = pd.DataFrame.from_dict(dict(rows), orient="index")
    return base[[*BASIC, "eligible"]].join(context).replace([np.inf, -np.inf], np.nan)
