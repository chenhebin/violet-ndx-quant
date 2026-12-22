"""Forecast conditional direction and unconditional return quantiles from one distribution."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.daily_structure.model import CADENCE, WINDOW
from violet_nas_preview_gen.features import BASIC, build_features, matured_labels

RESIDUAL_WINDOW = 231
WARMUP = CADENCE * 12
ARMS = ("long_history", "recent_history", "basic_location", "signed_location")


def summarize(nonflat_draws, scale, flat_mass):
    """Nonflat component plus an atom at zero. Direction conditions on a nonzero move."""
    draws = np.asarray(nonflat_draws, dtype=float)
    if (not len(draws) or not np.isfinite(draws).all() or not np.isfinite(scale)
            or scale <= 0 or not 0 <= flat_mass < 1 or not np.any(draws != 0)):
        raise ValueError("Invalid return distribution")
    values = np.sort(np.append(draws, 0.0))
    mass = (1 - flat_mass) / len(draws)
    flat_index = np.searchsorted(values, 0.0)
    counts = np.arange(1, len(values) + 1)
    includes_flat = counts > flat_index
    cdf = (counts - includes_flat) * mass + includes_flat * flat_mass
    # Round CDF entries at floating-point precision for exact quantile ties.
    indices = np.searchsorted(cdf.round(14), [0.1, 0.5, 0.9])
    q10, q50, q90 = np.expm1(scale * values[indices])
    p_up = (draws > 0).sum() / np.count_nonzero(draws)
    return dict(p_up=p_up, p_down=1-p_up, p_flat=flat_mass+mass*(draws == 0).sum(),
                q10_return=q10, q50_return=q50, q90_return=q90)


def distribution_features(market):
    features = build_features(market)
    def rolling_energy(series):
        return series.rolling(20).sum()
    energy = features.return_1.pow(2)
    total = energy.groupby(market.segment).transform(rolling_energy)
    downside = energy.where(features.return_1 <= 0, 0).groupby(market.segment).transform(rolling_energy)
    features["signed_share"] = (2 * downside / total.where(total > 0) - 1).where(total != 0, 0)
    features["share_momentum"] = features.signed_share * features.return_5
    return features


def forecast(market, horizon, anchor, start, end):
    """A single requested date and a historical range share the same refit schedule."""
    if horizon not in (1, 5) or not WARMUP <= anchor <= start <= end < len(market):
        raise ValueError("Invalid forecast range or horizon")
    market = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(market.available_at, utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Invalid input availability order")
    features = distribution_features(market)
    if not features.eligible.iloc[start:end+1].all():
        raise ValueError("Ineligible origin in requested range")
    scale = features.atr_fraction.clip(lower=0.001).to_numpy() * np.sqrt(horizon)
    columns = {"basic_location": BASIC, "signed_location": [*BASIC, "signed_share", "share_momentum"]}
    centers = {arm: np.full(len(market), np.nan) for arm in columns}
    rows = []
    first_fit = anchor + (start-anchor) // CADENCE * CADENCE
    with threadpool_limits(limits=1):
        for i in range(first_fit-WARMUP, end+1, CADENCE):
            last = min(i+CADENCE, end+1)
            labels = matured_labels(market.iloc[:i+1], horizon).to_numpy()
            z = np.log1p(labels) / scale[:i+1]
            indices = np.flatnonzero(features.eligible.iloc[:i+1].to_numpy() & np.isfinite(z))[-WINDOW:]
            if len(indices) != WINDOW:
                raise ValueError("Insufficient mature history for distribution fit")
            nonflat = indices[z[indices] != 0]
            for arm, names in columns.items():
                model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                      StandardScaler(), Ridge(alpha=0.1*WINDOW))
                x = features.loc[:, names]
                model.fit(x.iloc[nonflat], z[nonflat])
                centers[arm][i:last] = model.predict(x.iloc[i:last])
            if last <= start:
                continue
            recent = indices[-RESIDUAL_WINDOW:]
            for arm in ARMS:
                pool = indices if arm == "long_history" else recent
                nz = pool[z[pool] != 0]
                flat = 1 - len(nz)/len(pool)
                residuals = z[nz].copy()
                if arm in centers:
                    residuals -= centers[arm][nz]
                    if not np.isfinite(residuals).all():
                        raise ValueError("Insufficient archived out-of-sample centers")
                for j in range(max(i, start), last):
                    location = centers[arm][j] if arm in centers else 0.0
                    rows.append(dict(arm=arm, date=market.date.iat[j],
                                     available_at=market.available_at.iat[j], fit_date=market.date.iat[i],
                                     latest_training_outcome_at=market.available_at.iat[indices[-1]+horizon],
                                     return_scale=scale[j], standardized_location=location, pool_size=len(pool),
                                     **summarize(location+residuals, scale[j], flat)))
    return pd.DataFrame(rows).sort_values(["arm", "date"]).reset_index(drop=True)

