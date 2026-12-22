"""Follow a developing swing low without moving a later confirmation back in time."""
import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe, revise
from violet_nas_preview_gen.features import SCALES, SwingTracker, matured_labels


def low_trace(market):
    rows = []
    for _, part in market.groupby("segment", sort=False):
        close = part.index_close
        previous = close.shift()
        ranges = pd.concat([part.index_high-part.index_low, (part.index_high-previous).abs(),
                            (part.index_low-previous).abs()], axis=1)
        atr = ranges.max(axis=1).rolling(14).mean()
        tracker = SwingTracker(SCALES[1])
        dates = part.date.tolist()
        for i, (price, distance) in enumerate(zip(close, atr)):
            tracker.update(i, price, distance)
            last = next((p for p in reversed(tracker.pivots) if p.kind == "low"), None)
            row = dict(date=dates[i], low_date=dates[last.index] if last else None,
                       confirmed_date=dates[last.confirmed_at] if last else None,
                       low_confirmation_lag=last.confirmed_at-last.index if last else None,
                       confirmation_age=i-last.confirmed_at if last else None,
                       return_from_confirmed_low=price/last.price-1 if last else None,
                       candidate_date=None, return_from_candidate=None, low_phase=trend_path.SKIP)
            if tracker.direction == -1:
                idx, bottom, _ = tracker.extreme
                row.update(candidate_date=dates[idx], return_from_candidate=price/bottom-1,
                           low_phase="at_running_low" if price == bottom else "unconfirmed_bounce")
            elif tracker.direction == 1 and last:
                row["low_phase"] = "after_low_confirmation"
            rows.append(row)
    return pd.DataFrame(rows).set_index("date").loc[market.date].reset_index()


def forecast(market, vintages, h, anchor, start, end):
    if h not in (1,5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid horizon or forecast origin")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at, utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Unordered market origins")
    features = trend_path.states(m,vintages)
    if not features.eligible.iloc[start:].all():
        raise ValueError("Ineligible origin")
    trace = low_trace(m)
    keys = features[list(trend_path.FIELDS)].to_numpy()
    phases = trace.low_phase.to_numpy()
    scale = features.atr_fraction.to_numpy()*np.sqrt(h)
    output = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE,end+1,CADENCE):
        labels = matured_labels(m.iloc[:fit+1],h).to_numpy()
        train = np.flatnonzero(features.eligible.iloc[:fit+1] & np.isfinite(labels))[-WINDOW:]
        if len(train) != WINDOW:
            raise ValueError("Insufficient mature history")
        book = trend_path.branch_distributions(keys[train],labels[train],scale[train])
        z = np.log1p(labels[train])/scale[train]
        order = np.argsort(z)
        z, history = z[order], train[order]
        for j in range(max(fit,start),min(fit+CADENCE,end+1)):
            path = tuple(keys[j])
            leaf = next(path[:d] for d in range(len(path),-1,-1) if path[:d] in book)
            weights = book[leaf][3]
            n = 0
            if path[:2] == ("falling","aligned") and phases[j] != trend_path.SKIP and path[:3] in book:
                selected = (keys[history,:3] == path[:3]).all(axis=1) & (phases[history] == phases[j])
                n = int(selected.sum())
                if n:
                    weights = revise(book[path[:3]][3],selected)
                    for k in range(3,len(path)):
                        selected &= keys[history,k] == path[k]
                        if path[k] != trend_path.SKIP and selected.any():
                            weights = revise(weights,selected)
            prob, _, bounds = describe(z,weights,scale[j])
            output.append(dict(**trace.iloc[j].to_dict(), **dict(zip(trend_path.FIELDS,path)),
                               available_at=m.available_at.iat[j], latest_label_at=m.available_at.iat[train[-1]+h],
                               fit_date=m.date.iat[fit], phase_support=n, p_up=prob,p_down=1-prob,
                               q10_return=bounds[0],q50_return=bounds[1],q90_return=bounds[2]))
    return pd.DataFrame(output)
