"""Point-in-time rate alignment and paired NQ probability forecasts."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.daily_structure.model import CADENCE, SEED, WINDOW, Fit, fit_at
from experiments.rates.vintages import DATE_LIMIT_DAYS
from violet_nas_preview_gen.features import BASIC, build_features, matured_labels
from violet_nas_preview_gen.project import content_digest, frame_digest

RATE_COLUMNS = (
    "ust2y_percent",
    "ust2y_change_from_previous_month_pp",
    "ust2y_change_x_return5",
)


def align_rates(cutoffs, returns, vintages):
    """Select the latest eligible vintage. Require the exact prior month for changes."""
    rates = vintages.copy()
    rates["vintage"] = pd.to_datetime(rates.vintage)
    if (
        not rates.vintage.is_monotonic_increasing
        or not rates.vintage.is_unique
        or not rates.vintage.dt.is_month_end.all()
    ):
        raise ValueError("Expected unique ordered month-end vintages")
    published = (
        (rates.vintage + pd.Timedelta(days=1))
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
    )
    if not published.eq(
        pd.to_datetime(rates.available_at, utc=True, format="ISO8601")
    ).all():
        raise ValueError(
            "Vintage's availability disagrees with the conservative publication rule"
        )
    lookup = rates.set_index("vintage").rate_percent
    prior_month = rates.vintage - pd.offsets.MonthEnd(1)
    rates[RATE_COLUMNS[1]] = rates.rate_percent - prior_month.map(lookup)
    rates = rates.rename(columns={"rate_percent": RATE_COLUMNS[0]})
    rates["usable_from"] = published.astype("datetime64[ns, UTC]")
    cutoff = pd.to_datetime(cutoffs, utc=True, format="ISO8601").astype(
        "datetime64[ns, UTC]"
    )
    if (
        not cutoffs.index.equals(returns.index)
        or not cutoff.is_monotonic_increasing
        or cutoff.isna().any()
    ):
        raise ValueError("Misaligned or invalid forecast cutoffs")
    selected = pd.merge_asof(
        pd.DataFrame({"cutoff": cutoff.to_numpy()}),
        rates[["usable_from", "vintage", "latest_observation", *RATE_COLUMNS[:2]]],
        left_on="cutoff",
        right_on="usable_from",
        tolerance=pd.Timedelta(days=DATE_LIMIT_DAYS),
    ).set_axis(returns.index)
    selected[RATE_COLUMNS[2]] = selected[RATE_COLUMNS[1]] * returns
    return selected.drop(columns="cutoff")


def _fit_rates(market, features, horizon, base):
    y = matured_labels(market, horizon).to_numpy()
    indices = np.flatnonzero(features.eligible.to_numpy() & np.isfinite(y))[-WINDOW:]
    indices = indices[y[indices] != 0]
    cols = (*BASIC, *RATE_COLUMNS)
    x = features.iloc[indices].loc[:, cols]
    observed = x.loc[:, RATE_COLUMNS].notna().all(axis=1).to_numpy()
    if len(np.unique(y[indices][observed] > 0)) < 2:
        return None
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, random_state=SEED),
    )
    model.fit(x.to_numpy(float), y[indices] > 0)
    identity = content_digest(
        {"base": base.identity, "rate_feature_matrix": frame_digest(x)}
    )
    return Fit(
        model, cols, identity, base.date, base.training_end, base.outcome_available_at
    )


def forecast_pair(market, vintages, horizon, anchor, start, end):
    if not 0 <= anchor <= start <= end < len(market) or horizon not in (1, 5):
        raise ValueError("Invalid forecast origin or horizon")
    market = market.iloc[: end + 1].reset_index(drop=True)
    features = build_features(market)[[*BASIC, "eligible"]]
    features = features.join(
        align_rates(market.available_at, features.return_5, vintages)
    )
    supported = features.loc[:, RATE_COLUMNS].notna().all(axis=1).to_numpy()
    initial_fit = anchor + (start - anchor) // CADENCE * CADENCE
    records = []
    with threadpool_limits(limits=1):
        for i in range(initial_fit, end + 1, CADENCE):
            past, inputs = market.iloc[: i + 1], features.iloc[: i + 1]
            base = fit_at(past, inputs, horizon, "basic-logistic")
            augmented = _fit_rates(past, inputs, horizon, base)
            left, right = max(i, start), min(end + 1, i + CADENCE)
            sample, bars = features.iloc[left:right], market.iloc[left:right]
            if not sample.eligible.all():
                raise ValueError("Ineligible origin in frozen evaluation range")
            use = supported[left:right] & (augmented is not None)
            p_base = base.predict(sample)
            p_rates = p_base.copy()
            if use.any():
                p_rates[use] = augmented.predict(sample.loc[use])
            records.append(
                pd.DataFrame(
                    {
                        "date": bars.date,
                        "available_at": bars.available_at,
                        "horizon": horizon,
                        "contract": bars.contract,
                        "anchor_price": bars.close,
                        "fit_date": base.date,
                        "training_end": base.training_end,
                        "latest_training_outcome_at": base.outcome_available_at,
                        "rate_vintage": sample.vintage,
                        "rate_usable_from": sample.usable_from,
                        "rate_latest_observation": sample.latest_observation,
                        "rates_used": use,
                        "p_up_nq_only": p_base,
                        "p_up_rates": p_rates,
                        "model_id_nq_only": base.identity,
                        "model_id_rates": np.where(
                            use, augmented.identity, base.identity
                        )
                        if augmented
                        else base.identity,
                    }
                )
            )
    return pd.concat(records, ignore_index=True)
