"""Lagged FINRA QQQ short-sale share as a candidate within the existing NQ wave branch."""
import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe
from experiments.shared_close import fit_effect, tilt
from violet_nas_preview_gen.features import matured_labels


def align(market, daily):
    if not all(f.date.is_unique and f.date.is_monotonic_increasing for f in (market, daily)):
        raise ValueError("Duplicate or unordered dates")
    ratios = daily.short_fraction
    if not ratios.between(0, 1).all():
        raise ValueError("Invalid short-sale share")
    # FINRA promises publication by 18:00 ET. A later file modification supersedes that bound.
    scheduled = pd.to_datetime(daily.date+" 18:00").dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    modified = pd.to_datetime(daily.last_modified, utc=True)
    usable = scheduled.where(modified.le(scheduled), modified)
    releases = pd.concat([usable.shift(n) for n in range(21)], axis=1)
    latest = releases.max(axis=1).where(releases.notna().all(axis=1))
    observations = pd.DataFrame(dict(source_date=daily.date, source_fraction=ratios,
        usable_from=latest, signal=(ratios-ratios.shift().rolling(20).mean())/.10))
    keys = market[["date","available_at"]].assign(source_date=market.date.shift())
    joined = keys.merge(observations, on="source_date", how="left", validate="many_to_one")
    cutoff = pd.to_datetime(joined.available_at, utc=True)
    joined["signal"] = joined.signal.where(joined.usable_from.le(cutoff))
    return joined


def forecast(market, vintages, daily, horizon, anchor, start, end):
    if horizon not in (1,5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid prediction window")
    market = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(market.available_at, utc=True)
    if not times.is_unique or not times.is_monotonic_increasing or times.hasnans:
        raise ValueError("Invalid prediction times")
    inputs = align(market, daily[daily.date.le(market.date.iat[-1])])
    states = trend_path.states(market, vintages)
    if not states.eligible.iloc[start:].all():
        raise ValueError("Ineligible origin")
    keys = states[list(trend_path.FIELDS)].to_numpy(copy=True)
    keys[:,3:] = trend_path.SKIP
    groups = states[["trend","price","wave"]].agg("/".join,axis=1).to_numpy()
    signal = inputs.signal.to_numpy()
    scale = states.atr_fraction.to_numpy()*np.sqrt(horizon)
    rows = []
    first_fit = anchor+(start-anchor)//CADENCE*CADENCE
    for fit in range(first_fit, end+1, CADENCE):
        past = matured_labels(market.iloc[:fit+1], horizon).to_numpy()
        train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(past))[-WINDOW:]
        if len(train) != WINDOW:
            raise ValueError("Missing mature training history")
        slope, means = fit_effect(groups[train],signal[train],past[train])
        supported = int((np.isfinite(signal[train]) & (past[train]!=0)).sum())
        book = trend_path.branch_distributions(keys[train],past[train],scale[train])
        z = np.sort(np.log1p(past[train])/scale[train])
        for i in range(max(fit,start),min(fit+CADENCE,end+1)):
            branch = tuple(keys[i,:3])
            parent = next(branch[:d] for d in range(3,-1,-1) if branch[:d] in book)
            parent_p, _, _, weights = book[parent]
            center = means.get(groups[i], np.nan)
            applied = np.isfinite(center) and np.isfinite(signal[i])
            shift = slope*(signal[i]-center) if applied else 0.
            p_up, _, quantiles = describe(z,tilt(z,weights,shift),scale[i])
            rows.append(dict(date=market.date.iat[i],available_at=market.available_at.iat[i],
                fit_date=market.date.iat[fit],latest_label_at=market.available_at.iat[train[-1]+horizon],
                trend=branch[0],price=branch[1],wave=branch[2],source_date=inputs.source_date.iat[i],
                source_usable_from=inputs.usable_from.iat[i],signal=signal[i],applied=applied,
                training_observations=supported,slope=slope,parent_p_up=parent_p,p_up=p_up,p_down=1-p_up,
                q10_return=quantiles[0],q50_return=quantiles[1],q90_return=quantiles[2]))
    return pd.DataFrame(rows)
