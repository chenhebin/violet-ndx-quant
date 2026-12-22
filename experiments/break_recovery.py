"""Track each NQ support break at its original price for five subsequent settlements."""
import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe
from experiments.shared_close import fit_effect, tilt
from experiments.support_timing import observable
from violet_nas_preview_gen.features import matured_labels


def episodes(market):
    levels = observable(market)
    event = None
    rows = []
    for i, row in enumerate(market.itertuples(index=False)):
        valid = row.valid_contract and np.isfinite(row.index_close)
        if not valid or (event is not None and (event[2] != row.segment or i-event[0]>5)):
            event = None
        if valid and event is None and pd.notna(levels.visible.iat[i]) and levels.visible.iat[i]:
            event = (i, levels.support_level.iat[i], row.segment)
        age = None if event is None else i-event[0]
        level = np.nan if event is None else event[1]
        # Re-evaluate at each close: a recovered level can be lost again on the next day.
        below = float(row.index_close < level) if age is not None and age>0 else np.nan
        rows.append((None if event is None else market.date.iat[event[0]],level,age,below))
    return pd.DataFrame(rows,columns=["break_date","frozen_support","age","below"],index=market.index)


def forecast(market, vintages, h, anchor, start, end):
    if h not in (1,5) or not 0<=anchor<=start<=end<len(market):
        raise ValueError("Invalid horizon or forecast dates")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at,utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Invalid forecast times")
    states = trend_path.states(m,vintages)
    if not states.eligible.iloc[start:].all():
        raise ValueError("Ineligible origin")
    events = episodes(m)
    keyframe = states[["trend","price","wave"]].copy()
    keyframe["episode_age"] = events.age.fillna(-1).astype(int).astype(str).where(events.below.notna(),trend_path.SKIP)
    groups = keyframe.agg("/".join,axis=1).to_numpy()
    keys = keyframe.assign(padding=trend_path.SKIP).to_numpy()
    signal = events.below.to_numpy()
    scale = states.atr_fraction.to_numpy()*np.sqrt(h)
    rows = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE,end+1,CADENCE):
        y = matured_labels(m.iloc[:fit+1],h).to_numpy()
        train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(y))[-WINDOW:]
        if len(train)!=WINDOW or not np.isfinite(scale[train]).all():
            raise ValueError("Insufficient mature history")
        slope, centers = fit_effect(groups[train],signal[train],y[train])
        book = trend_path.branch_distributions(keys[train],y[train],scale[train])
        z = np.sort(np.log1p(y[train])/scale[train])
        for i in range(max(start,fit),min(end+1,fit+CADENCE)):
            path = tuple(keys[i,:4])
            parent = next(path[:d] for d in range(3,-1,-1) if path[:d] in book)
            age_p, quantiles, _, weights = book.get(path,book[parent])
            center = centers.get(groups[i],np.nan)
            applied = np.isfinite(signal[i]) and 0<center<1
            shift = slope*(signal[i]-center) if applied else 0.
            prob, _, bounds = describe(z,tilt(z,weights,shift),scale[i])
            age_bounds = np.expm1(quantiles*scale[i])
            rows.append(dict(date=m.date.iat[i],available_at=m.available_at.iat[i],fit_date=m.date.iat[fit],
                latest_label_at=m.available_at.iat[train[-1]+h],trend=path[0],price=path[1],wave=path[2],
                break_date=events.break_date.iat[i],frozen_support=events.frozen_support.iat[i],
                age=events.age.iat[i],below=signal[i],slope=slope,training_below_fraction=center,
                applied=applied,parent_p_up=book[parent][0],age_p_up=age_p,age_q10=age_bounds[0],
                age_q50=age_bounds[1],age_q90=age_bounds[2],p_up=prob,p_down=1-prob,
                q10_return=bounds[0],q50_return=bounds[1],q90_return=bounds[2]))
    return pd.DataFrame(rows)
