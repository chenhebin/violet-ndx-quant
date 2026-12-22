"""Rolling price forecasts for the first session and the rest of the five-day path."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.nested_wave import child_phases
from experiments.wave_vectors import geometry
from violet_nas_preview_gen.features import build_features, matured_labels

RESIDUALS = 252
ALPHA = 126
MIN_EPISODES = 10
SHRINK = 63
WARMUP = CADENCE * 16
ARMS = {1: ("frequency_long", "direct"), 5: ("frequency_long", "direct", "split", "wave", "remainder_base", "remainder", "remainder_wave")}


def slope(values):
    x = np.arange(len(values), dtype=float)
    x -= x.mean()
    return (x @ values) / (x @ x)


def inputs(market):
    features = build_features(market)
    log_price = np.log(market.index_close.where(market.index_close > 0))
    groups = log_price.groupby(market.segment)
    unit = groups.diff().groupby(market.segment).transform(lambda v: v.rolling(20).std()).clip(lower=1e-4)
    move = {k: groups.diff(k)/unit for k in (1, 5, 20)}
    short = groups.transform(lambda v: v.rolling(5).apply(slope, raw=True))
    long = features.trend_slope
    first = pd.DataFrame({"r1": move[1], "r5": move[5], "close_location": features.close_location})
    rest = pd.DataFrame({"r5": move[5], "r20": move[20], "slope20": long/unit, "slope_change": (short-long)/unit})
    direct = pd.concat([first, rest.drop(columns="r5")], axis=1)

    forms, episodes, _ = geometry(market, features)
    phases, _, signs = child_phases(market, features, forms)
    trend = np.sign(move[20].fillna(0)).astype(int)
    price = np.sign(move[5].fillna(0)).astype(int)
    keys = list(zip(trend, price, forms, signs, phases))
    return (first.to_numpy(), direct.to_numpy(), rest.to_numpy()), unit.to_numpy(), features.eligible.to_numpy(bool), keys, episodes


def outcomes(market, unit):
    one = np.log1p(matured_labels(market, 1)).to_numpy()
    five = np.log1p(matured_labels(market, 5)).to_numpy()
    rest = np.log1p(matured_labels(market, 4).shift(-1)).to_numpy(copy=True)
    rest[~np.isfinite(one) | ~np.isfinite(five)] = np.nan
    return np.column_stack((one, five, rest))/unit[:, None]


def wave_adjustments(keys, episodes, residual, history):
    """Group already resolved errors; each distinct parent episode contributes once."""
    samples = {}
    for i in history:
        if keys[i][-1] >= 0 and episodes[i] >= 0 and np.isfinite(residual[i]):
            samples.setdefault(keys[i], {}).setdefault(episodes[i], []).append(residual[i])
    return {
        key: (sum(np.mean(errors) for errors in groups.values())/(len(groups)+SHRINK)
              if len(groups) >= MIN_EPISODES else 0., len(groups))
        for key, groups in samples.items()
    }


def summarize(draws, scale, *, smooth=False):
    draws = np.asarray(draws)
    nonflat = np.count_nonzero(draws)
    up = np.count_nonzero(draws > 0)
    p_up = (up+int(smooth))/(nonflat+2*int(smooth)) if nonflat else .5
    q10, q50, q90 = np.expm1(scale*np.quantile(draws, [.1, .5, .9], method="inverted_cdf"))
    return dict(p_up=p_up, p_down=1-p_up, p_flat=1-nonflat/len(draws), q10_return=q10,
                q50_return=q50, q90_return=q90)


def forecast(market, anchor, start, end):
    """Return each arm for each requested date. Single-date queries preserve the fit cadence."""
    if not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid research forecast range")
    m = market.iloc[:end+1].reset_index(drop=True)
    dates = pd.Index(m.date)
    times = pd.to_datetime(m.available_at, utc=True, format="ISO8601")
    if not dates.is_unique or not dates.is_monotonic_increasing or times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Unordered or duplicate market dates")
    design, unit, eligible, keys, episodes = inputs(m)
    labels = outcomes(m, unit)
    raw = np.full_like(labels, np.nan)
    wave = np.full(len(m), np.nan)
    finite = [np.isfinite(x).all(axis=1) for x in design]
    rows = []
    warm_start = anchor-min(WARMUP, anchor//CADENCE*CADENCE)
    with threadpool_limits(limits=1):
        for fit in range(warm_start, end+1, CADENCE):
            stop = min(fit+CADENCE, end+1)
            cutoff = np.arange(fit+1)
            histories = [cutoff[(cutoff+h <= fit) & eligible[:fit+1] & np.isfinite(labels[:fit+1,k])][-WINDOW:]
                         for k,h in enumerate((1,5,5))]
            # Use matured labels for each horizon and exclude incomplete feature rows.
            for k, (matrix, history) in enumerate(zip(design, histories)):
                if len(history) < WINDOW:
                    continue
                train = history[finite[k][history]]
                if len(train) < 2:
                    continue
                fitted = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))
                fitted.fit(matrix[train], labels[train,k])
                query = np.arange(fit, stop)
                valid = query[finite[k][query]]
                if len(valid):
                    raw[valid,k] = fitted.predict(matrix[valid])
            h1, h5, hrest = histories
            # Fit the wave correction on previously issued remainder predictions.
            residual = labels[:,2]-raw[:,2]
            corrections = wave_adjustments(keys, episodes, residual, hrest)
            for i in range(fit, stop):
                wave[i] = raw[i,2]+corrections.get(keys[i], (0., 0))[0]
            if stop <= start:
                continue
            if not len(h1) or not len(h5) or not len(hrest):
                raise ValueError("No mature history for frequency fallback")
            one = h1[np.isfinite(raw[h1,0])][-RESIDUALS:]
            direct = h5[np.isfinite(raw[h5,1])][-RESIDUALS:]
            joint = hrest[(np.isfinite(labels[hrest,0]) & np.isfinite(raw[hrest,0])
                           & np.isfinite(raw[hrest,2]) & np.isfinite(wave[hrest]))][-RESIDUALS:]
            one_error = labels[one,0]-raw[one,0]
            direct_error = labels[direct,1]-raw[direct,1]
            joint_one = labels[joint,0]-raw[joint,0]
            joint_rest = labels[joint,2]-raw[joint,2]
            joint_wave = labels[joint,2]-wave[joint]
            for i in range(max(start,fit), stop):
                scale = unit[i]
                reason = "" if eligible[i] and np.isfinite(scale) else "unavailable_origin_features"
                # Distribution fallback for dates where the current volatility scale is unavailable.
                scale = scale if np.isfinite(scale) and scale > 0 else unit[h1[-1]]
                horizon_base = {1: labels[h1[-RESIDUALS:],0], 5: labels[h5[-RESIDUALS:],1]}
                for h, arm, center, errors, latest in (
                    (1,"frequency_long",0.,labels[h1,0],h1[-1]),
                    (1,"direct",raw[i,0],one_error,one[-1] if len(one) else h1[-1]),
                    (5,"frequency_long",0.,labels[h5,1],h5[-1]),
                    (5,"direct",raw[i,1],direct_error,direct[-1] if len(direct) else h5[-1]),
                    (5,"split",raw[i,0]+raw[i,2],joint_one+joint_rest,joint[-1] if len(joint) else hrest[-1]),
                    (5,"wave",raw[i,0]+wave[i],joint_one+joint_wave,joint[-1] if len(joint) else hrest[-1]),
                    (5,"remainder_base",0.,labels[hrest[-RESIDUALS:],2],hrest[-1]),
                    (5,"remainder",raw[i,2],joint_rest,joint[-1] if len(joint) else hrest[-1]),
                    (5,"remainder_wave",wave[i],joint_wave,joint[-1] if len(joint) else hrest[-1]),
                ):
                    is_reference = arm in ("frequency_long", "remainder_base")
                    fallback = "" if is_reference else reason
                    if not is_reference and (not np.isfinite(center) or len(errors) < RESIDUALS):
                        fallback = fallback or "insufficient_resolved_forecast_errors"
                    if fallback:
                        draws = (labels[hrest[-RESIDUALS:],2] if arm.startswith("remainder") else horizon_base[h])
                        latest = h1[-1] if h == 1 else h5[-1]
                    else:
                        draws = center + errors
                    delta, support = corrections.get(keys[i], (0., 0))
                    # When the current wave is unresolved, use exactly the split forecast.
                    if arm in ("wave", "remainder_wave") and support < MIN_EPISODES and not fallback:
                        draws = center + (joint_one+joint_rest if arm == "wave" else joint_rest)
                    rows.append(dict(date=m.date.iat[i], available_at=m.available_at.iat[i], horizon=h,
                        arm=arm, fit_date=m.date.iat[fit],
                        latest_label_at=m.available_at.iat[max(latest, h1[-1] if h == 1 else h5[-1])+h], residual_count=len(draws),
                        fallback=fallback, wave_episodes=support, wave_log_return_shift=scale*delta
                        if arm in ("wave","remainder_wave") and not fallback else 0.,
                        **summarize(draws,scale,smooth=is_reference or bool(fallback))))
    return pd.DataFrame(rows)
