"""Within-state duration correction for the original trend, price and wave return distribution."""
import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe
from experiments.shared_close import fit_effect, tilt
from violet_nas_preview_gen.features import matured_labels

BRANCH = ["trend", "price", "wave"]


def branch_age(states, segment):
    """Count consecutive eligible sessions in this exact branch, starting at one."""
    changed = (states[BRANCH].ne(states[BRANCH].shift()).any(axis=1) |
               segment.ne(segment.shift()) | ~states.eligible |
               ~states.eligible.shift(fill_value=False))
    return (states.groupby(changed.cumsum(), sort=False).cumcount() + 1).where(states.eligible)


def forecast(market, vintages, horizon, anchor, start, end):
    if horizon not in (1, 5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid horizon or prediction window")
    prefix = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(prefix.available_at, utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Invalid forecast times")
    states = trend_path.states(prefix, vintages)
    if not states.eligible.iloc[start:].all():
        raise ValueError("Ineligible prediction origin")
    age = branch_age(states, prefix.segment)
    duration = np.log(age.to_numpy(float))
    keys = states[BRANCH].to_numpy()
    groups = states[BRANCH].agg("/".join, axis=1).to_numpy()
    trends = states.trend.to_numpy()
    scale = states.atr_fraction.to_numpy() * np.sqrt(horizon)
    output = []
    first_fit = anchor + (start-anchor)//CADENCE * CADENCE
    for fit in range(first_fit, end+1, CADENCE):
        outcomes = matured_labels(prefix.iloc[:fit+1], horizon).to_numpy()
        train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(outcomes))[-WINDOW:]
        if len(train) != WINDOW:
            raise ValueError("Insufficient mature observations")
        effects = {}
        for trend in ("rising", "falling"):
            subset = train[trends[train] == trend]
            effects[trend] = fit_effect(groups[subset], duration[subset], outcomes[subset])
        # branch_distributions accepts any leading subset when its keys are padded.
        book_keys = np.full((len(train), len(trend_path.FIELDS)), trend_path.SKIP, dtype=object)
        book_keys[:, :len(BRANCH)] = keys[train]
        book = trend_path.branch_distributions(book_keys, outcomes[train], scale[train])
        z = np.sort(np.log1p(outcomes[train]) / scale[train])
        for i in range(max(fit, start), min(fit+CADENCE, end+1)):
            branch = tuple(keys[i])
            parent = next(branch[:d] for d in range(len(branch), -1, -1) if branch[:d] in book)
            base_prob, _, _, weights = book[parent]
            slope, centers = effects.get(trends[i], (0., {}))
            center = centers.get(groups[i])
            shift = 0. if center is None else slope * (duration[i]-center)
            p_up, _, bounds = describe(z, tilt(z, weights, shift), scale[i])
            output.append(dict(date=prefix.date.iat[i], available_at=prefix.available_at.iat[i],
                               fit_date=prefix.date.iat[fit], latest_label_at=prefix.available_at.iat[train[-1]+horizon],
                               trend=branch[0], price=branch[1], wave=branch[2], age=int(age.iat[i]),
                               duration_slope=slope, training_center=center, log_odds_change=shift,
                               parent_p_up=base_prob, p_up=p_up, p_down=1-p_up,
                               q10_return=bounds[0], q50_return=bounds[1], q90_return=bounds[2]))
    return pd.DataFrame(output)
