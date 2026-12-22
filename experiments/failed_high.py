"""Test one early-warning child of the existing rising/aligned price branch."""
import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from violet_nas_preview_gen.features import matured_labels


def failure_mask(market, states):
    prior = market.groupby("segment").index_high.transform(lambda high: high.shift().rolling(20).max())
    return (states.trend.eq("rising") & states.price.eq("aligned") &
            market.index_high.gt(prior) & market.index_close.lt(prior))


def revise(weights, selected):
    n = int(selected.sum())
    return (weights * trend_path.POOL + selected) / (trend_path.POOL + n)


def describe(z, weights, scale):
    nonflat = weights[z != 0].sum()
    if nonflat <= 0:
        raise ValueError("No directional outcomes")
    q = z[np.searchsorted(weights.cumsum().round(13), [.1, .5, .9])]
    return float(weights[z > 0].sum()/nonflat), float(weights[z <= -1].sum()/nonflat), np.expm1(q*scale)


def forecast(market, vintages, horizon, anchor, start, end):
    if horizon not in (1, 5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid forecast dates or horizon")
    market = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(market.available_at, utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Unordered origin times")
    features = trend_path.states(market, vintages)
    if not features.eligible.iloc[start:end+1].all():
        raise ValueError("Ineligible forecast origin")
    scale = features.atr_fraction.to_numpy() * np.sqrt(horizon)
    flagged = failure_mask(market, features).to_numpy()
    keys = features[list(trend_path.FIELDS)].to_numpy()
    rows = []
    first_fit = anchor + (start-anchor)//CADENCE*CADENCE
    for i in range(first_fit, end+1, CADENCE):
        past = matured_labels(market.iloc[:i+1], horizon).to_numpy()
        train = np.flatnonzero(features.eligible.iloc[:i+1].to_numpy() & np.isfinite(past))[-WINDOW:]
        if len(train) != WINDOW or not np.isfinite(scale[train]).all():
            raise ValueError("Insufficient training history")
        book = trend_path.branch_distributions(keys[train], past[train], scale[train])
        normalized = np.log1p(past[train]) / scale[train]
        order = np.argsort(normalized)
        z = normalized[order]
        history = train[order]
        train_keys = keys[history]
        history_flags = flagged[history]
        for j in range(max(i,start), min(i+CADENCE,end+1)):
            path = tuple(keys[j])
            terminal = next(path[:d] for d in range(len(path), -1, -1) if path[:d] in book)
            base = book[terminal][3]
            weights = base
            price_prefix = terminal[:2]
            core = book[price_prefix][3]
            warning_core = core
            used = bool(flagged[j] and history_flags.any())
            if used:
                # All flagged rows are rising/aligned. Blend into that exact parent
                # before replaying the unchanged auxiliary questions in their order.
                selected = history_flags.copy()
                warning_core = revise(core, selected)
                weights = warning_core
                for k in range(2, len(path)):
                    selected &= train_keys[:, k] == path[k]
                    if path[k] != trend_path.SKIP and selected.any():
                        weights = revise(weights, selected)
            prob, tail, bounds = describe(z, weights, scale[j])
            base_p, base_tail, base_bounds = describe(z, base, scale[j])
            row = dict(date=market.date.iat[j], fit_date=market.date.iat[i], available_at=market.available_at.iat[j],
                       latest_label_at=market.available_at.iat[train[-1]+horizon],
                       trigger=bool(flagged[j]), used=used, training_trigger_count=int(history_flags.sum()),
                       return_scale=scale[j], **dict(zip(trend_path.FIELDS, path)))
            for name, p, risk, q, core_weights in (("original",base_p,base_tail,base_bounds,core),
                                                 ("warning",prob,tail,bounds,warning_core)):
                core_p, core_risk, _ = describe(z, core_weights, scale[j])
                rows.append(dict(**row, arm=name, core_p_up=core_p, core_large_down=core_risk, p_up=p, p_down=1-p, p_large_down=risk,
                                 q10_return=q[0], q50_return=q[1], q90_return=q[2]))
    return pd.DataFrame(rows)

