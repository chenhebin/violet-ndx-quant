"""Compare NQ wave geometry using confirmed pivots and the live, unfinished leg."""
from collections import deque
from math import isqrt

import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe
from violet_nas_preview_gen.features import build_features, impulse_valid, matured_labels


def shape_vector(prices, positions):
    """Six signed log moves and six elapsed durations, equal unit-vector contributions."""
    movement = np.diff(np.log(prices))
    elapsed = np.diff(positions).astype(float)
    if len(movement)!=6 or len(elapsed)!=6 or (elapsed<=0).any():
        raise ValueError("Expected five confirmed legs followed by a live leg")
    return np.concatenate([movement/np.linalg.norm(movement),elapsed/np.linalg.norm(elapsed)])/np.sqrt(2)


def geometry(market, diagnostics):
    dates = market.date.to_numpy()
    index = pd.Index(dates)
    close = market.index_close.to_numpy()
    ready = diagnostics.diag_s1_confirmed_date.to_numpy()
    pivots = diagnostics.diag_s1_pivot_date.to_numpy()
    segments = market.segment.to_numpy()
    points = deque(maxlen=6)
    vectors = np.full((len(market),12),np.nan)
    discrete = np.full(len(market),trend_path.SKIP,dtype=object)
    episodes = np.full(len(market),-1)
    last = -1
    for i in range(len(market)):
        if i==0 or segments[i]!=segments[i-1] or not market.valid_contract.iat[i]:
            points.clear()
            last = -1
        if not market.valid_contract.iat[i]:
            continue
        if ready[i]==dates[i]:
            pivot = index.get_loc(pivots[i])
            if pivot>=i or segments[pivot]!=segments[i] or (points and pivot<=points[-1]):
                raise ValueError("Invalid confirmed pivot stream")
            points.append(pivot)
            last = i
        if len(points)==6:
            prior = close[list(points)]
            direction = "up" if prior[-1]>prior[-2] else "down"
            form = "impulse" if impulse_valid(prior) else "other"
            discrete[i] = direction+"_"+form
            episodes[i] = last
            vectors[i] = shape_vector(np.append(prior,close[i]),[*points,i])
    return discrete,episodes,vectors


def neighbors(query, vectors, episode, origins):
    """Pick at most one representative per episode. Origins are local indices into training arrays."""
    if not len(origins):
        return origins,origins
    similarity = vectors[origins]@query
    # Sort by decreasing similarity, then increasing origin index to break exact ties.
    best = origins[np.lexsort((origins,-similarity))]
    _, first = np.unique(episode[best],return_index=True)
    distinct = best[np.sort(first)]
    k = isqrt(len(distinct))
    # The control uses the last mature day from each of the k most recent episodes.
    by_time = np.sort(origins)[::-1]
    _, last = np.unique(episode[by_time],return_index=True)
    return distinct[:k],by_time[np.sort(last)[:k]]


def forecast(market, vintages, h, anchor, start, end):
    if h not in (1,5) or not 0<=anchor<=start<=end<len(market):
        raise ValueError("Invalid forecast window")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at,utc=True)
    if times.hasnans or not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Invalid origin times")
    states = trend_path.states(m,vintages)
    if not states.eligible.iloc[start:].all():
        raise ValueError("Ineligible origin")
    form,episode,vectors = geometry(m,build_features(m))
    keyframe = states[["trend","price"]].assign(form=form)
    groups = keyframe.agg("/".join,axis=1).to_numpy()
    keys = keyframe.assign(a=trend_path.SKIP,b=trend_path.SKIP).to_numpy()
    scale = states.atr_fraction.to_numpy()*np.sqrt(h)
    dates = m.date.to_numpy()
    rows = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE,end+1,CADENCE):
        y = matured_labels(m.iloc[:fit+1],h).to_numpy()
        train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(y))[-WINDOW:]
        if len(train)!=WINDOW or not np.isfinite(scale[train]).all():
            raise ValueError("Missing mature history")
        book = trend_path.branch_distributions(keys[train],y[train],scale[train])
        z = np.log1p(y[train])/scale[train]
        order = np.argsort(z)
        to_sorted = np.argsort(order)
        z = z[order]
        train_vectors,training_episode,training_group = vectors[train],episode[train],groups[train]
        for i in range(max(fit,start),min(end+1,fit+CADENCE)):
            path = tuple(keys[i,:3])
            branch = next(path[:d] for d in range(3,-1,-1) if path[:d] in book)
            base = book[branch][3]
            eligible = (training_group==groups[i]) & (training_episode>=0) & (training_episode!=episode[i])
            matched,recent = neighbors(vectors[i],train_vectors,training_episode,np.flatnonzero(eligible))
            origin = dict(date=dates[i],available_at=m.available_at.iat[i],fit_date=dates[fit],
                          latest_label_at=m.available_at.iat[train[-1]+h],trend=path[0],price=path[1],form=form[i],
                          confirmed_date=None if episode[i]<0 else dates[episode[i]],neighbors=len(matched),
                          price_p_up=book[branch[:2]][0])
            for arm, selected in (("discrete",np.empty(0,dtype=int)),("recent",recent),("shape",matched)):
                weights = base
                if len(selected):
                    weights = base*trend_path.POOL
                    weights[to_sorted[selected]] += 1.
                    weights /= trend_path.POOL+len(selected)
                p, _, q = describe(z,weights,scale[i])
                rows.append(dict(**origin,arm=arm,analog_dates=",".join(dates[train[selected]]),
                                 analog_up=int((y[train[selected]]>0).sum()),analog_down=int((y[train[selected]]<0).sum()),
                                 p_up=p,p_down=1-p,q10_return=q[0],q50_return=q[1],q90_return=q[2]))
    return pd.DataFrame(rows)
