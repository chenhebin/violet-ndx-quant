"""Identical model boundary for one daily forecast and a block of replay dates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.daily_structure.features import FEATURE_SETS
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import content_digest, frame_digest

WINDOW = 1260
CADENCE = 21
SEED = 73142
CANDIDATES = tuple(
    f"{group}-{kind}" for group in FEATURE_SETS for kind in ("logistic", "tree")
)


@dataclass(frozen=True)
class Fit:
    model: object
    columns: tuple
    identity: str
    date: str
    training_end: str
    outcome_available_at: str

    def predict(self, features):
        p = self.model.predict_proba(features.loc[:, self.columns].to_numpy(float))[
            :, 1
        ]
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("Invalid predicted probabilities")
        return p


def fit_at(market, features, horizon, candidate):
    """Use the observed prefix only. Zeros count toward window size, then train on nonzero."""
    group, kind = candidate.split("-")
    if candidate not in CANDIDATES or horizon not in (1, 5):
        raise ValueError("Unregistered candidate or horizon")
    if len(market) != len(features) or not market.index.equals(features.index):
        raise ValueError("Market and feature prefixes differ")
    labels = matured_labels(market, horizon).to_numpy()
    indices = np.flatnonzero(features.eligible.to_numpy() & np.isfinite(labels))[
        -WINDOW:
    ]
    if len(indices) < WINDOW:
        raise ValueError("Insufficient mature history")
    indices = indices[labels[indices] != 0]
    if len(indices) < 30 or len(np.unique(labels[indices] > 0)) != 2:
        raise ValueError("Insufficient direction history")
    availability = pd.to_datetime(market.available_at, utc=True)
    if (
        not availability.is_monotonic_increasing
        or not availability.is_unique
        or availability.isna().any()
    ):
        raise ValueError("Invalid market availability order")
    outcome = availability.iloc[indices[-1] + horizon]
    if outcome > availability.iloc[-1]:
        raise ValueError("Training outcome is unavailable at fit")
    columns = FEATURE_SETS[group]
    x = features.iloc[indices].loc[:, columns]
    if kind == "logistic":
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=500, random_state=SEED),
        )
    else:
        # Histogram binning needs at least one observed value per feature.
        # Decide which columns exist using this fit's training prefix only.
        x = x.loc[:, x.notna().any(axis=0)]
        columns = tuple(x.columns)
        model = HistGradientBoostingClassifier(
            max_iter=60,
            max_leaf_nodes=7,
            min_samples_leaf=40,
            learning_rate=0.05,
            l2_regularization=2,
            early_stopping=False,
            random_state=SEED,
        )
    model.fit(x.to_numpy(float), labels[indices] > 0)
    identity = content_digest(
        {
            "candidate": candidate,
            "horizon": horizon,
            "fit_date": market.date.iloc[-1],
            "features": frame_digest(x),
            "dates": market.date.iloc[indices].tolist(),
            "returns": labels[indices].tolist(),
        }
    )
    return Fit(
        model,
        columns,
        identity,
        market.date.iloc[-1],
        market.date.iloc[indices[-1]],
        outcome.isoformat(),
    )


def forecast_block(market, features, horizon, candidate, anchor, start, end):
    """Produce forecasts over a fixed schedule. A single origin uses this same API."""
    if not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid replay dates")
    first_fit = anchor + (start - anchor) // CADENCE * CADENCE
    rows = []
    for fit_index in range(first_fit, end + 1, CADENCE):
        model = fit_at(
            market.iloc[: fit_index + 1],
            features.iloc[: fit_index + 1],
            horizon,
            candidate,
        )
        i = max(start, fit_index)
        j = min(end + 1, fit_index + CADENCE)
        selected = features.iloc[i:j]
        if not selected.eligible.all():
            raise ValueError("Ineligible origin in frozen evaluation range")
        p = model.predict(selected)
        bar = market.iloc[i:j]
        rows.append(
            pd.DataFrame(
                {
                    "date": bar.date,
                    "available_at": bar.available_at,
                    "contract": bar.contract,
                    "anchor_price": bar.close,
                    "horizon": horizon,
                    "p_up": p,
                    "p_down": 1 - p,
                    "direction": np.where(p >= 0.5, "up", "down"),
                    "raw_p_up": p,
                    "calibration_slope": np.nan,
                    "model_id": model.identity,
                    "fit_date": model.date,
                    "training_end": model.training_end,
                    "latest_training_outcome_at": model.outcome_available_at,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)
