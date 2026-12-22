"""Reweight historical paths by how far the origin settlement was from known support."""
import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe
from experiments.support_timing import observable, first_break
from violet_nas_preview_gen.features import matured_labels


def local_weights(base, distance, current):
    # Weighted normal-reference bandwidth; same rule at both horizons without a search.
    mean = np.dot(base,distance)
    variance = np.dot(base,(distance-mean)**2)
    effective_n = 1/np.dot(base,base)
    width = 1.06*np.sqrt(variance)*effective_n**(-.2)
    if width <= np.finfo(float).eps or not np.isfinite(width):
        return base.copy()
    exponent = -.5*((distance-current)/width)**2
    mass = base*np.exp(exponent-exponent.max())
    return mass/mass.sum()


def forecast(market, vintages, h, anchor, start, end):
    if h not in (1,5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid horizon or forecast range")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at,utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Invalid origin times")
    states = trend_path.states(m,vintages)
    if not states.eligible.iloc[start:].all():
        raise ValueError("Ineligible forecast origin")
    asof = observable(m)
    atr = states.atr_fraction.to_numpy()
    distance = asof.distance.to_numpy()/atr
    scale = atr*np.sqrt(h)
    keys = states[list(trend_path.FIELDS)].to_numpy(copy=True)
    keys[:,3:] = trend_path.SKIP
    rows = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE,end+1,CADENCE):
        prefix = m.iloc[:fit+1]
        y = matured_labels(prefix,h).to_numpy()
        event = first_break(prefix,asof.iloc[:fit+1],h).to_numpy()
        train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(y))[-WINDOW:]
        if len(train)!=WINDOW or not np.isfinite(distance[train]).all() or not np.isfinite(event[train]).all():
            raise ValueError("Missing mature joint training history")
        book = trend_path.branch_distributions(keys[train],y[train],scale[train])
        z = np.log1p(y[train])/scale[train]
        order = np.argsort(z)
        z = z[order]
        training_distance, crossed = distance[train][order], event[train][order]>=0
        for i in range(max(fit,start),min(end+1,fit+CADENCE)):
            branch = tuple(keys[i,:3])
            parent = next(branch[:d] for d in range(3,-1,-1) if branch[:d] in book)
            base_p, _, _, base = book[parent]
            weights = base
            matching = (training_distance<0) == (distance[i]<0)
            if np.isfinite(distance[i]) and matching.any() and np.any(z[matching]!=0):
                prior = base[matching]/base[matching].sum()
                weights = np.zeros_like(base)
                weights[matching] = local_weights(prior,training_distance[matching],distance[i])
            p, _, bounds = describe(z,weights,scale[i])
            # Crossing means by h including today. For a visible break its probability is one.
            # Event and endpoint probabilities use the same analog weights on intact starts.
            historical = (training_distance>=0) & (z!=0)
            by_h = given_hit = given_hold = None
            if distance[i]<0:
                by_h, given_hit = 1., 1-p
            elif np.isfinite(distance[i]):
                masses = weights*historical
                hit, hold = masses*crossed, masses*~crossed
                if masses.sum()>0:
                    by_h = float(hit.sum()/masses.sum())
                if hit.sum()>0:
                    given_hit = float(hit[z<0].sum()/hit.sum())
                if hold.sum()>0:
                    given_hold = float(hold[z<0].sum()/hold.sum())
            rows.append(dict(date=m.date.iat[i], available_at=m.available_at.iat[i], fit_date=m.date.iat[fit],
                latest_label_at=m.available_at.iat[train[-1]+h], trend=branch[0],price=branch[1],wave=branch[2],
                support_level=asof.support_level.iat[i],distance_atr=distance[i],parent_p_up=base_p,
                effective_paths=1/np.dot(weights,weights),p_break_nonflat=by_h,
                p_down_if_new_break=given_hit,p_down_if_holds=given_hold,
                p_up=p,p_down=1-p,q10_return=bounds[0],q50_return=bounds[1],q90_return=bounds[2]))
    return pd.DataFrame(rows)
