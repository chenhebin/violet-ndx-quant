"""A common close-location effect on top of the registered trend/price distribution."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe
from violet_nas_preview_gen.features import matured_labels


def pressure(market):
    """Yesterday's high maps to -1, midpoint to 0, low to +1; beyond either end saturates."""
    bounds = market[["index_high","index_low"]].where(market.valid_contract,axis=0)
    previous = bounds.groupby(market.segment).shift()
    width = previous.index_high-previous.index_low
    return ((previous.index_high+previous.index_low-2*market.index_close)
            /width.where(width.gt(0))).clip(-1,1).where(market.valid_contract)


def fit_effect(groups, x, returns):
    keep = np.isfinite(x) & np.isfinite(returns) & (returns!=0)
    xs, ys, states = x[keep], returns[keep]<0, groups[keep]
    if not len(ys) or ys.min()==ys.max():
        return 0.,{}
    names, labels = np.unique(states,return_inverse=True)
    means = np.bincount(labels,weights=xs)/np.bincount(labels)
    centered = xs-means[labels]
    # All price states have their own intercept, and one common signed slope.
    design = np.column_stack((np.eye(len(names))[labels],centered))
    model = LogisticRegression(C=1.,fit_intercept=False,solver="lbfgs",tol=1e-9,max_iter=300)
    model.fit(design,ys)
    return float(model.coef_[0,-1]),dict(zip(names,means))


def tilt(z, weights, change):
    if change==0:
        return weights
    negative,positive = z<0,z>0
    down,up = weights[negative].sum(),weights[positive].sum()
    if min(down,up)<=0:
        return weights
    new = expit(logit(down/(up+down))+change)
    updated = weights.copy()
    updated[negative] *= new*(up+down)/down
    updated[positive] *= (1-new)*(up+down)/up
    return updated


def forecast(market, vintages, h, anchor, start, end):
    if h not in (1,5) or not 0<=anchor<=start<=end<len(market):
        raise ValueError("Invalid requested forecast range")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at,utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Unordered market")
    f = trend_path.states(m,vintages)
    if not f.eligible.iloc[start:].all():
        raise ValueError("Ineligible origin")
    keys = f[list(trend_path.FIELDS)].to_numpy(copy=True)
    keys[:,2:] = trend_path.SKIP
    groups = (f.trend+"/"+f.price).to_numpy()
    signal = pressure(m).to_numpy()
    scale = f.atr_fraction.to_numpy()*np.sqrt(h)
    rows = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE,end+1,CADENCE):
        past = matured_labels(m.iloc[:fit+1],h).to_numpy()
        train = np.flatnonzero(f.eligible.iloc[:fit+1] & np.isfinite(past))[-WINDOW:]
        if len(train)!=WINDOW:
            raise ValueError("Insufficient mature observations")
        slope,means = fit_effect(groups[train],signal[train],past[train])
        book = trend_path.branch_distributions(keys[train],past[train],scale[train])
        z = np.sort(np.log1p(past[train])/scale[train])
        for j in range(max(fit,start),min(end+1,fit+CADENCE)):
            price = tuple(keys[j,:2])
            parent = next(price[:n] for n in (2,1,0) if price[:n] in book)
            base = book[parent][3]
            mean = means.get(groups[j],np.nan)
            delta = slope*(signal[j]-mean) if np.isfinite(signal[j]) and np.isfinite(mean) else 0.
            prob,_,bounds = describe(z,tilt(z,base,delta),scale[j])
            rows.append(dict(date=m.date.iat[j],available_at=m.available_at.iat[j],fit_date=m.date.iat[fit],
                latest_label_at=m.available_at.iat[train[-1]+h],trend=price[0],price=price[1],
                pressure=signal[j],training_center=mean,slope=slope,log_odds_change=delta,
                parent_p_up=book[parent][0],p_up=prob,p_down=1-prob,
                q10_return=bounds[0],q50_return=bounds[1],q90_return=bounds[2]))
    return pd.DataFrame(rows)
