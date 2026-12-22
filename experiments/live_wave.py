"""Predict endpoints from the currently observable displacement inside a wave."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from experiments.daily_structure.model import CADENCE, WINDOW
from violet_nas_preview_gen.features import SwingTracker, matured_labels


def coordinates(market):
    coords = np.full((len(market), 3), np.nan)
    eligible = np.zeros(len(market), dtype=bool)
    for _, group in market.reset_index(drop=True).groupby("segment", sort=False):
        close = group.index_close
        prev = close.shift(1)
        ranges = pd.concat([group.index_high-group.index_low, (group.index_high-prev).abs(),
                            (group.index_low-prev).abs()], axis=1)
        atr = ranges.max(axis=1).rolling(14).mean()
        child, parent = SwingTracker(1.), SwingTracker(2.)
        for day, idx in enumerate(group.index):
            price = close.at[idx]
            eligible[idx] = day >= 252 and group.valid_contract.at[idx]
            for tracker in (child, parent):
                tracker.update(day, price, atr.at[idx])
            if child.direction and parent.direction and group.valid_contract.at[idx]:
                _, extreme, frozen_atr = child.extreme
                coords[idx] = parent.direction, child.direction, (price-extreme)/frozen_atr
    return coords, eligible


def fit_contrast(x, y):
    mean = x.mean(axis=0)
    if np.unique(y).size < 2:
        return mean, np.zeros(x.shape[1])
    model = LogisticRegression(C=1., tol=1e-9, max_iter=300).fit(x-mean, y)
    return mean, model.coef_[0]


def forecast(market, baseline, horizon, anchor, start, end):
    if horizon not in (1,5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid origin or horizon")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at, utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Invalid origin chronology")
    coords, eligible = coordinates(m)
    finite = np.isfinite(coords).all(axis=1)
    if not eligible[start:].all():
        raise ValueError("Ineligible origin in evaluation")
    base = baseline.set_index("date", verify_integrity=True)
    rows = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE, end+1, CADENCE):
        past = matured_labels(m.iloc[:fit+1], horizon).to_numpy()
        train = np.flatnonzero(eligible[:fit+1] & np.isfinite(past))[-WINDOW:]
        if len(train) != WINDOW:
            raise ValueError("Insufficient history")
        used = train[finite[train] & (past[train] != 0)]
        if not len(used):
            raise ValueError("No resolved wave history")
        models = [fit_contrast(coords[used, :k], past[used]>0) for k in (2,3)]
        for i in range(max(start,fit), min(end+1,fit+CADENCE)):
            date = m.date.iat[i]
            ref = base.loc[date]
            if ref.fit_date != m.date.iat[fit] or ref.available_at != m.available_at.iat[i] or not 0 < ref.p_up < 1:
                raise ValueError("Unaligned baseline")
            probs = []
            for mean, coef in models:
                change = (coords[i,:len(mean)]-mean) @ coef if finite[i] else 0.
                probs.append(float(expit(logit(ref.p_up)+change)))
            rows.append(dict(date=date, available_at=ref.available_at, fit_date=ref.fit_date,
                             latest_label_at=m.available_at.iat[used[-1]+horizon], frequency=ref.p_up,
                             direction_only=probs[0], p_up=probs[1], p_down=1-probs[1],
                             parent_direction=coords[i,0], child_direction=coords[i,1], distance=coords[i,2],
                             distance_coefficient=models[-1][1][-1]))
    return pd.DataFrame(rows)
