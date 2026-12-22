"""Forecast trend continuation or reversal from a frozen sequence of observable states."""
import numpy as np
import pandas as pd

from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.option_vintages import align
from violet_nas_preview_gen.features import build_features, matured_labels

STAGES = ("prior", "trend", "price", "wave", "volume", "options")
FIELDS = STAGES[1:]
SKIP = "unresolved"
POOL = 63


def states(market, vintages):
    f = build_features(market)
    trend = np.sign(f.return_20)
    bull, bear = trend.gt(0), trend.lt(0)
    lower = market.groupby("segment").index_low.transform(lambda s: s.shift().rolling(5).min())
    upper = market.groupby("segment").index_high.transform(lambda s: s.shift().rolling(5).max())
    breach = (bull & market.index_close.lt(lower)) | (bear & market.index_close.gt(upper))
    pullback = trend.mul(f.return_5).lt(0)
    wave_turn = (bull & f.s1_partial_bear.eq(1)) | (bear & f.s1_partial_bull.eq(1))
    last_impulse = (bull & f.s1_impulse_up.eq(1)) | (bear & f.s1_impulse_down.eq(1))
    wave_turn |= last_impulse & trend.mul(f.s1_leg_direction).lt(0)
    wave_support = (bull & f.s1_bull_breakout.eq(1)) | (bear & f.s1_bear_breakdown.eq(1))
    ready = f.s1_structure_ready.eq(1) & (bull | bear)
    contrary = ready & wave_turn & ~wave_support
    confirms = ready & wave_support & ~wave_turn
    contested = (bull | bear) & (breach | pullback | contrary)
    counter_day = trend.mul(f.return_1).lt(0)
    opposite_close = trend.mul(f.close_location - .5).lt(0)
    volume_ok = contested & f.volume_relative.notna() & f.close_location.notna()
    volume_pressure = counter_day & opposite_close & f.volume_relative.ge(1.0)
    option = align(market, vintages)
    external = contested & option.relative_change.notna()
    return pd.DataFrame({
        "trend": np.select([bull, bear], ["rising", "falling"], default="flat"),
        "price": np.select([breach, pullback, bull | bear], ["breach", "pullback", "aligned"], default=SKIP),
        "wave": np.select([contrary, confirms], ["counter_structure", "support_breakout"], default=SKIP),
        "volume": np.select([volume_ok & volume_pressure, volume_ok], ["counter_pressure", "ordinary"], default=SKIP),
        "options": np.select([external & option.relative_change.gt(0), external],
                             ["relative_risk_rising", "relative_risk_other"], default=SKIP),
        "eligible": f.eligible, "atr_fraction": f.atr_fraction.clip(lower=.001),
        "option_vintage": option.vintage, "option_observation": option.observation,
        "option_available_from": option.usable_from,
    })


def branch_distributions(keys, outcomes, scale):
    """Each supported path specializes its parent's empirical return distribution."""
    order = np.argsort(np.log1p(outcomes) / scale)
    z = (np.log1p(outcomes) / scale)[order]
    keys = keys[order]
    result = {}
    weights = np.full(len(z), 1 / len(z))
    def record(path, weights, n):
        nonflat = weights[z != 0].sum()
        if nonflat <= 0:
            raise ValueError("No nonflat direction history")
        cdf = weights.cumsum()
        q = z[np.searchsorted(cdf.round(13), [.1, .5, .9])]
        probability = weights[z > 0].sum() / nonflat
        result[path] = (float(probability), q, n, weights)
    record((), weights, len(z))
    for depth in range(1, len(FIELDS) + 1):
        groups = {}
        for idx, row in enumerate(keys[:, :depth]):
            groups.setdefault(tuple(row), []).append(idx)
        for path, indices in groups.items():
            p, q, count, parent = result[path[:-1]]
            if path[-1] == SKIP:
                result[path] = (p, q, count, parent)
            else:
                n = len(indices)
                mass = parent * (POOL / (n + POOL))
                mass[indices] += 1 / (n + POOL)
                record(path, mass, n)
    return result


def forecast(market, vintages, h, anchor, start, end):
    if h not in (1, 5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid horizon or forecast origins")
    market = market.iloc[:end + 1].reset_index(drop=True)
    times = pd.to_datetime(market.available_at, utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Invalid origin times")
    f = states(market, vintages)
    if not f.eligible.iloc[start:end+1].all():
        raise ValueError("Ineligible origin")
    keys = f[list(FIELDS)].to_numpy()
    scale = f.atr_fraction.to_numpy() * np.sqrt(h)
    first_fit = anchor + (start-anchor)//CADENCE * CADENCE
    rows = []
    for fit in range(first_fit, end + 1, CADENCE):
        past = matured_labels(market.iloc[:fit+1], h).to_numpy()
        train = np.flatnonzero(f.eligible.iloc[:fit+1].to_numpy() & np.isfinite(past))[-WINDOW:]
        if len(train) != WINDOW or not np.isfinite(scale[train]).all():
            raise ValueError("Insufficient training history")
        book = branch_distributions(keys[train], past[train], scale[train])
        for j in range(max(start, fit), min(end+1, fit+CADENCE)):
            path = tuple(keys[j])
            row = dict(date=market.date.iat[j], available_at=market.available_at.iat[j],
                       fit_date=market.date.iat[fit], latest_label_at=market.available_at.iat[train[-1]+h],
                       return_scale=scale[j], **dict(zip(FIELDS, path)))
            for col in ("option_vintage", "option_observation", "option_available_from"):
                row[col] = f[col].iat[j]
            prefix = ()
            for depth, stage in enumerate(STAGES):
                requested = path[:depth]
                supported = requested in book
                if supported:
                    prefix = requested
                p, quantiles, n, _ = book[prefix]
                lo, mid, hi = np.expm1(quantiles * scale[j])
                rows.append(dict(**row, stage=stage, p_up=p, p_down=1-p, support=n,
                                 applied=bool(depth and supported and path[depth-1] != SKIP),
                                 p_continue=p if path[0] == "rising" else (1-p if path[0] == "falling" else np.nan),
                                 q10_return=lo, q50_return=mid, q90_return=hi))
    return pd.DataFrame(rows)

