"""Is traded volume concentrated near high or low settlements of the active swing?"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from experiments.daily_structure.model import CADENCE, WINDOW
from violet_nas_preview_gen.features import build_features, matured_labels


def locations(market, diagnostic):
    dates = pd.Index(market.date)
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Unordered settlement dates")
    price = market.index_close.to_numpy()
    volume = market.volume.to_numpy(dtype=float)
    valid = market.valid_contract.to_numpy()
    contract = market.contract.to_numpy()
    segment = market.segment.to_numpy()
    pivot = dates.get_indexer(diagnostic.diag_s1_pivot_date)
    confirmed = dates.get_indexer(diagnostic.diag_s1_confirmed_date)
    result = np.full((len(market), 2), np.nan)
    for i, left in enumerate(pivot):
        if left < 0 or not valid[i] or segment[left] != segment[i]:
            continue
        if not left < confirmed[i] <= i:
            raise ValueError("Pivot unavailable on forecast date")
        days = slice(left, i+1)
        atr = diagnostic.atr_fraction.iat[i]*price[i]
        if not (atr > 0 and valid[days].all()):
            continue
        # The equal and weighted positions use the very same scaled closes.
        distance = (price[i]-price[days])/atr
        result[i, 0] = distance.mean()
        weights = volume[days]
        if ((contract[days] == contract[i]).all() and np.isfinite(weights).all()
                and (weights >= 0).all() and weights.sum() > 0):
            result[i, 1] = np.average(distance, weights=weights)
    return result


def design(background, distances):
    equal, weighted = distances.T
    common = np.asarray(background)
    return (np.column_stack((common, equal)), np.column_stack((common, weighted)),
            np.column_stack((common, equal, weighted-equal)))


def contrast(matrix, up):
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-10] = 1
    if np.unique(up).size == 1:
        return center, np.zeros_like(center)
    fitted = LogisticRegression(C=1., tol=1e-9, max_iter=300).fit((matrix-center)/scale, up)
    return center, fitted.coef_[0]/scale


def forecast(market, horizon, anchor, start, end):
    if horizon not in (1,5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid origin or horizon")
    m = market.iloc[:end+1].reset_index(drop=True)
    stamps = pd.to_datetime(m.available_at, utc=True)
    if stamps.hasnans or not stamps.is_unique or not stamps.is_monotonic_increasing:
        raise ValueError("Invalid as-of chronology")
    features = build_features(m)
    eligible = features.eligible.to_numpy(dtype=bool)
    if not eligible[start:].all():
        raise ValueError("Ineligible forecast origin")
    dist = locations(m, features)
    # The pivot kind is inferred on its confirmation date, then stays fixed.
    pivot = pd.Index(m.date).get_indexer(features.diag_s1_pivot_date)
    confirm = pd.Index(m.date).get_indexer(features.diag_s1_confirmed_date)
    price = m.index_close.to_numpy()
    ready = (pivot >= 0) & (confirm >= 0)
    orientation = np.full(len(m), np.nan)
    orientation[ready] = np.sign(price[confirm[ready]]-price[pivot[ready]])
    context = np.column_stack((np.sign(features.return_20), orientation))
    matrices = design(context, dist)
    supported = np.isfinite(matrices[-1]).all(axis=1)
    rows = []
    for fit in range(anchor+(start-anchor)//CADENCE*CADENCE, end+1, CADENCE):
        past = matured_labels(m.iloc[:fit+1], horizon).to_numpy()
        history = np.flatnonzero(eligible[:fit+1] & np.isfinite(past))[-WINDOW:]
        if len(history) != WINDOW:
            raise ValueError("Insufficient mature outcomes")
        calibration = past[history[-252:]]
        base = ((calibration > 0).sum()+1)/((calibration != 0).sum()+2)
        train = history[supported[history] & (past[history] != 0)]
        if not len(train):
            raise ValueError("No volume-supported training history")
        fits = [contrast(matrix[train], past[train]>0) for matrix in matrices]
        for i in range(max(fit,start), min(end+1,fit+CADENCE)):
            probs = []
            for matrix, (center, slopes) in zip(matrices, fits):
                if np.isfinite(matrix[i]).all():
                    prob = expit(logit(base)+(matrix[i]-center) @ slopes)
                else:
                    prob = probs[0] if probs else base
                probs.append(float(prob))
            rows.append(dict(date=m.date.iat[i], available_at=m.available_at.iat[i],
                             fit_date=m.date.iat[fit], last_label_at=m.available_at.iat[history[-1]+horizon],
                             pivot_date=features.diag_s1_pivot_date.iat[i],
                             confirmed_date=features.diag_s1_confirmed_date.iat[i],
                             origin_contract=m.contract.iat[i], volume_supported=supported[i],
                             equal_distance=dist[i,0], weighted_distance=dist[i,1], training_support=len(train),
                             frequency=base, equal=probs[0], weighted=probs[1], p_up=probs[2], p_down=1-probs[2]))
    return pd.DataFrame(rows)
