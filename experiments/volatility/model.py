"""Fit and forecast the paired VIX and NQ-only models on a fixed schedule."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.daily_structure.model import CADENCE, SEED, WINDOW, Fit, fit_at
from violet_nas_preview_gen.features import BASIC, build_features, matured_labels
from violet_nas_preview_gen.project import content_digest, frame_digest

METHODOLOGY_START = "2003-09-22"
VIX_COLUMNS = ("log_vix", "log_vix_change_5", "log_vix_x_nq_return_5")


def read_vix(path):
    data = pd.read_csv(path, usecols=["DATE", "CLOSE"])
    dates = pd.to_datetime(data.DATE, format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
    close = pd.Series(data.CLOSE.to_numpy(float), index=dates, name="close")
    if not close.index.is_unique or not close.index.is_monotonic_increasing:
        raise ValueError("VIX dates must be unique and increasing")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("VIX closes must be finite and positive")
    return close.loc[METHODOLOGY_START:]


def align_vix(nq_dates, returns, close):
    """Exact prior NQ date match, with differences over observed Cboe sessions."""
    if not (
        nq_dates.index.equals(returns.index)
        and nq_dates.is_monotonic_increasing
        and nq_dates.is_unique
    ):
        raise ValueError("NQ origins must be aligned and strictly increasing")
    log_vix = np.log(close)
    prior = nq_dates.shift(1)
    level = prior.map(log_vix)
    return pd.DataFrame(
        {
            "vix_source_date": prior.where(level.notna()),
            "log_vix": level,
            "log_vix_change_5": prior.map(log_vix.diff(5)),
            "log_vix_x_nq_return_5": level * returns,
        },
        index=nq_dates.index,
    )


def _fit_vix(market, features, horizon, base):
    labels = matured_labels(market, horizon).to_numpy()
    eligible = features.eligible.to_numpy() & np.isfinite(labels)
    indices = np.flatnonzero(eligible)[-WINDOW:]
    indices = indices[labels[indices] != 0]
    columns = (*BASIC, *VIX_COLUMNS)
    x = features.iloc[indices].loc[:, columns]
    complete = x.loc[:, VIX_COLUMNS].notna().all(axis=1)
    # Reuse NQ-only until at least one feature row exists for each class.
    if len(np.unique(labels[indices][complete.to_numpy()] > 0)) < 2:
        return None
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, random_state=SEED),
    )
    model.fit(x.to_numpy(float), labels[indices] > 0)
    identity = content_digest(
        {
            "base_fit": base.identity,
            "features": frame_digest(x),
            "specification": "prior_nq_session_vix_log_level_delta5_interaction",
        }
    )
    return Fit(
        model,
        columns,
        identity,
        base.date,
        base.training_end,
        base.outcome_available_at,
    )


def forecast_pair(market, close, horizon, anchor, start, end):
    """Run both arms. For a daily forecast, set start=end and pass its prefix."""
    if not 0 <= anchor <= start <= end < len(market) or horizon not in (1, 5):
        raise ValueError("Invalid origin or horizon")
    market = market.iloc[: end + 1].reset_index(drop=True)
    features = build_features(market)[[*BASIC, "eligible"]]
    features = features.join(align_vix(market.date, features.return_5, close))
    supported = features.loc[:, VIX_COLUMNS].notna().all(axis=1)
    first_fit = anchor + (start - anchor) // CADENCE * CADENCE
    output = []
    with threadpool_limits(limits=1):
        for fit_index in range(first_fit, end + 1, CADENCE):
            past, past_features = (
                market.iloc[: fit_index + 1],
                features.iloc[: fit_index + 1],
            )
            base = fit_at(past, past_features, horizon, "basic-logistic")
            augmented = _fit_vix(past, past_features, horizon, base)
            i, j = max(start, fit_index), min(end + 1, fit_index + CADENCE)
            batch, bars = features.iloc[i:j], market.iloc[i:j]
            if not batch.eligible.all():
                raise ValueError("Ineligible origin in frozen evaluation range")
            use_vix = supported.iloc[i:j].to_numpy() & (augmented is not None)
            p_base = base.predict(batch)
            p_vix = p_base.copy()
            if use_vix.any():
                p_vix[use_vix] = augmented.predict(batch.loc[use_vix])
            output.append(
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
                        "vix_source_date": batch.vix_source_date,
                        "vix_used": use_vix,
                        "prior_vix_close": np.exp(batch.log_vix),
                        "p_up_nq_only": p_base,
                        "p_up_vix": p_vix,
                        "model_id_nq_only": base.identity,
                        "model_id_vix": np.where(
                            use_vix, augmented.identity, base.identity
                        )
                        if augmented
                        else base.identity,
                    }
                )
            )
    return pd.concat(output, ignore_index=True)


def prediction_frame(paired, arm):
    probability = paired[f"p_up_{arm}"]
    return paired.assign(
        p_up=probability,
        p_down=1 - probability,
        raw_p_up=probability,
        direction=np.where(probability >= 0.5, "up", "down"),
        model_id=paired[f"model_id_{arm}"],
        calibration_slope=np.nan,
    )
