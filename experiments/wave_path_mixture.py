"""Forecast the five-session endpoint by averaging possible first-session directions."""
import numpy as np
import pandas as pd

from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.trend_path import POOL
from violet_nas_preview_gen.features import matured_labels


def path_probabilities(joint, first_up):
    """Rows and columns are down, exact flat, up. Condition on nonflat at the end."""
    if joint.shape != (3,3) or np.any(joint < 0) or not np.isclose(joint.sum(),1):
        raise ValueError("Invalid joint direction distribution")
    if not 0 <= first_up <= 1:
        raise ValueError("Invalid first-day probability")
    first = joint.sum(axis=1)
    transition = np.divide(joint, first[:,None], out=np.zeros_like(joint), where=first[:,None]>0)
    weights = np.array([(1-first[1])*(1-first_up), first[1], (1-first[1])*first_up])
    if np.any((weights > 1e-12) & (first == 0)):
        raise ValueError("Missing historical transition for a possible first direction")
    end = weights @ transition
    return float(end[2]/(end[0]+end[2]))


def forecast(market, first_day, anchor, start, end):
    if not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid origin")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at,utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Unordered market")
    schedule = first_day.set_index("date")
    if not schedule.index.is_unique:
        raise ValueError("Duplicate one-day forecast")
    groups = m.groupby("segment",sort=False)
    eligible = (groups.cumcount() >= 252) & m.valid_contract
    trend = np.sign(groups.index_close.pct_change(20,fill_method=None))
    recent = groups.index_close.pct_change(5,fill_method=None)
    lower = groups.index_low.transform(lambda x:x.shift().rolling(5).min())
    upper = groups.index_high.transform(lambda x:x.shift().rolling(5).max())
    breach = ((trend>0)&(m.index_close<lower)) | ((trend<0)&(m.index_close>upper))
    price = np.select([breach,trend*recent<0,trend!=0],["breach","pullback","aligned"],default="unresolved")
    rows = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE, end+1,CADENCE):
        prefix = m.iloc[:fit+1]
        daily = matured_labels(prefix,1).to_numpy()
        five = matured_labels(prefix,5).to_numpy()
        history = np.flatnonzero(eligible.iloc[:fit+1] & np.isfinite(five) & np.isfinite(daily))[-WINDOW:]
        if len(history)!=WINDOW:
            raise ValueError("Insufficient matured paired paths")
        signs = 3*(np.sign(daily[history]).astype(int)+1) + np.sign(five[history]).astype(int)+1
        parent = np.bincount(signs,minlength=9).reshape(3,3)/WINDOW
        for i in range(max(fit,start),min(end+1,fit+CADENCE)):
            one = schedule.loc[m.date.iat[i]]
            if (one.available_at != m.available_at.iat[i] or one.fit_date != m.date.iat[fit]
                    or not eligible.iat[i]):
                raise ValueError("Mismatched one-day origin")
            selected = (trend.to_numpy()[history] == trend.iat[i]) & (price[history] == price[i])
            counts = np.bincount(signs[selected],minlength=9).reshape(3,3)
            joint = (counts+POOL*parent)/(selected.sum()+POOL)
            first = joint.sum(axis=1)
            empirical_first = first[2]/(first[0]+first[2])
            direct = path_probabilities(joint,empirical_first)
            prob = path_probabilities(joint,one.wave)
            rows.append(dict(date=m.date.iat[i],available_at=one.available_at,fit_date=one.fit_date,
                             last_joint_label_at=m.available_at.iat[history[-1]+5],matched_paths=int(selected.sum()),
                             empirical_first=empirical_first, wave_first=one.wave,
                             conditional_up_after_down=joint[0,2]/joint[0].sum(),
                             conditional_up_after_up=joint[2,2]/joint[2].sum(),
                             direct=direct, frequency_first=path_probabilities(joint,one.frequency),
                             p_up=prob,p_down=1-prob))
    return pd.DataFrame(rows)
