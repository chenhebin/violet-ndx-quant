"""Test daily price representations and the training target on the four-session leg."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments import endpoint_model as old
from experiments.daily_structure.model import CADENCE, WINDOW

ARMS = ("compact_logit", "daily_logit", "daily_tree", "daily_wave")


def expanded_price(market, compact, unit):
    """All OHLC windows end at issuance and stay inside a verified price segment."""
    close = np.log(market.index_close)
    opening = np.log(market.index_open)
    high, low = np.log(market.index_high), np.log(market.index_low)
    groups = market.segment
    change = close.groupby(groups).diff()

    def window(series, n, method):
        rolling = series.groupby(groups).rolling(n)
        return getattr(rolling, method)().droplevel(0).reindex(market.index)

    gap = opening - close.groupby(groups).shift()
    session = close - opening
    energy = window(change.pow(2), 20, "sum")
    path = window(change.abs(), 5, "sum")
    extra = pd.DataFrame({
        "gap5": window(gap, 5, "sum") / unit,
        "session5": window(session, 5, "sum") / unit,
        "efficiency5": window(change, 5, "sum").div(path.where(path > 0)).mask(path.eq(0), 0.),
        "negative_energy20": window(change.clip(upper=0).pow(2), 20, "sum")
                             .div(energy.where(energy > 0)).mask(energy.eq(0), .5),
        "distance_high20": (window(high, 20, "max")-close) / unit,
        "distance_low20": (close-window(low, 20, "min")) / unit,
        "range_change": window(high-low, 5, "mean").div(window(high-low, 20, "mean").replace(0,np.nan)),
    })
    return np.column_stack((compact, extra))


def reweight_path(one, remainder, p_up):
    """Change the nonflat remainder odds, keeping the paired paths and their flat mass."""
    positive, negative = remainder > 0, remainder < 0
    total_nonflat = (positive.sum()+negative.sum())/len(remainder)
    combined = one+remainder
    base = old.summarize(combined, 1)["p_up"]
    if not positive.any() or not negative.any():
        return base
    current = positive.mean()/total_nonflat
    if abs(p_up-current) < 1e-14:
        return base
    weights = np.full(len(remainder), 1./len(remainder))
    weights[positive] = total_nonflat*p_up/positive.sum()
    weights[negative] = total_nonflat*(1-p_up)/negative.sum()
    directional = weights[combined != 0].sum()
    return float(weights[combined > 0].sum()/directional) if directional else base


def wave_errors(keys, episodes, probabilities, labels, history):
    errors = np.full(len(labels), np.nan)
    valid = history[np.isfinite(probabilities[history]) & (labels[history] != 0)]
    errors[valid] = (labels[valid] > 0)-probabilities[valid]
    return old.wave_adjustments(keys, episodes, errors, history)


def forecast(market, anchor, start, end):
    """Same rolling schedule for all arms; both segments mature before the fit date."""
    if not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid dates")
    m = market.iloc[:end+1].reset_index(drop=True)
    dates = pd.Index(m.date)
    times = pd.to_datetime(m.available_at, utc=True, format="ISO8601")
    if (not dates.is_unique or not dates.is_monotonic_increasing or times.hasnans
            or not times.is_monotonic_increasing or not times.is_unique):
        raise ValueError("Unordered data")
    (first, _, compact), unit, eligible, keys, episodes = old.inputs(m)
    expanded = expanded_price(m, compact, unit)
    # Logit and tree comparisons share identical rows within each fit.
    usable = np.isfinite(expanded).all(axis=1)
    labels = old.outcomes(m, unit)
    centers = np.full((len(m),2),np.nan)
    issued_daily = np.full(len(m),np.nan)
    rows = []
    warm = anchor-min(old.WARMUP, anchor//CADENCE*CADENCE)
    with threadpool_limits(limits=1):
        for fit in range(warm, end+1, CADENCE):
            stop = min(fit+CADENCE, end+1)
            query = np.arange(fit,stop)
            indices = np.arange(fit+1)
            histories = [indices[(indices+h <= fit) & eligible[:fit+1] & np.isfinite(labels[:fit+1,k])][-WINDOW:]
                         for k,h in ((0,1),(2,5))]
            for col, (matrix, history) in enumerate(zip((first,compact),histories)):
                if len(history) < WINDOW:
                    continue
                complete = np.isfinite(matrix).all(axis=1)
                train = history[complete[history]]
                use = query[complete[query]]
                if len(train) >= 2 and len(use):
                    model = make_pipeline(StandardScaler(), Ridge(alpha=old.ALPHA))
                    model.fit(matrix[train],labels[train,2*col])
                    centers[use,col] = model.predict(matrix[use])

            history = histories[1]
            if len(history) < WINDOW:
                if stop > start:
                    raise ValueError("Insufficient original mature history")
                continue
            up = labels[history,2] > 0
            freq = (up[-old.RESIDUALS:].sum()+1)/(np.count_nonzero(labels[history[-old.RESIDUALS:],2])+2)
            train = history[usable[history] & (labels[history,2] != 0)]
            use = query[usable[query] & eligible[query]]
            probabilities = np.full((3,len(query)),float(freq))
            corr = wave_errors(keys,episodes,issued_daily,labels[:,2],history)
            y = labels[train,2] > 0
            fitted = bool(len(use) and len(np.unique(y)) == 2)
            if fitted:
                for j, matrix in enumerate((compact,expanded,expanded)):
                    if j == 2:
                        model = HistGradientBoostingClassifier(max_depth=2,min_samples_leaf=63,max_iter=50,
                                                               learning_rate=.05,l2_regularization=1.,early_stopping=False)
                    else:
                        model = make_pipeline(StandardScaler(),LogisticRegression(C=4/old.ALPHA,max_iter=400))
                    model.fit(matrix[train],y)
                    probabilities[j,use-fit] = model.predict_proba(matrix[use])[:,1]
            issued_daily[use] = probabilities[1,use-fit]
            if stop <= start:
                continue
            paired = history[np.isfinite(centers[history]).all(axis=1) & np.isfinite(labels[history,0])][-old.RESIDUALS:]
            error = labels[paired][:,[0,2]]-centers[paired]
            for i in range(max(fit,start),stop):
                flags = fitted and usable[i] and eligible[i]
                correction, episodes_used = corr.get(keys[i],(0.,0)) if flags else (0.,0)
                prob = probabilities[:,i-fit]
                adjusted = np.clip(prob[1]+correction,0.,1.)
                scale = unit[i] if np.isfinite(unit[i]) else unit[history[-1]]
                ready = len(error) == old.RESIDUALS and np.isfinite(centers[i]).all() and eligible[i]
                if ready:
                    one, rest = (centers[i]+error).T
                    endpoint = old.summarize(one+rest,scale)["p_up"]
                    remainder = old.summarize(rest,scale)["p_up"]
                else:
                    five = labels[history[-old.RESIDUALS:],1]
                    endpoint = old.summarize(five[np.isfinite(five)],scale,smooth=True)["p_up"]
                    remainder = float(freq)
                for arm,p in zip(ARMS,(*prob,adjusted)):
                    endpoint_p = reweight_path(one,rest,p) if ready else endpoint
                    rows.append(dict(date=m.date.iat[i],available_at=m.available_at.iat[i],fit_date=m.date.iat[fit],
                                     latest_label_at=m.available_at.iat[history[-1]+5],arm=arm,p_up=p,
                                     endpoint_p_up=endpoint_p,reproduced_split=endpoint,
                                     reproduced_remainder=remainder,path_ready=ready,
                                     fallback="" if flags else "daily_features_or_classes_unavailable",train_rows=len(train),
                                     wave_episodes=episodes_used if arm == "daily_wave" else 0,
                                     wave_shift=adjusted-prob[1] if arm == "daily_wave" else 0.))
    return pd.DataFrame(rows)
