"""Matched binary, severity-aware, and shuffled-severity direction forecasts."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.daily_structure.model import CADENCE, SEED, WINDOW
from experiments.return_distribution import distribution_features
from violet_nas_preview_gen.features import BASIC, matured_labels

ARMS = ("binary", "severity", "shuffled")
COLUMNS = [*BASIC, "signed_share", "share_momentum"]
LARGE, SMALL, UP = 0, 1, 2


def label_classes(returns, scale):
    """Input contains mature, nonflat observations only."""
    returns, scale = np.asarray(returns), np.asarray(scale)
    if (returns.shape != scale.shape or not np.isfinite(returns).all()
            or np.any(returns == 0) or np.any(returns <= -1)
            or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("Invalid return or origin scale")
    return np.where(returns > 0, UP, np.where(-np.log1p(returns) >= scale, LARGE, SMALL))


def shuffled_classes(classes, fit_index, horizon):
    # Preserve directions and class counts. Shuffle using mature rows of this fit only.
    copy = classes.copy()
    down = copy != UP
    rng = np.random.default_rng([SEED, fit_index, horizon])
    copy[down] = rng.permutation(copy[down])
    return copy


def class_probabilities(x, labels, sample):
    classes = np.unique(labels)
    result = np.zeros((len(sample), 3))
    if len(classes) == 1:
        result[:, classes[0]] = 1.0
    else:
        fit = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=SEED)
        fit.fit(x, labels)
        if np.any(fit.n_iter_ >= fit.max_iter):
            raise ValueError("Severity fit did not converge")
        result[:, fit.classes_] = fit.predict_proba(sample)
    return result


def forecast(market, horizon, anchor, start, end):
    if horizon not in (1, 5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid forecast horizon or origins")
    market = market.iloc[:end + 1].reset_index(drop=True)
    available = pd.to_datetime(market.available_at, utc=True)
    if available.hasnans or not available.is_unique or not available.is_monotonic_increasing:
        raise ValueError("Unordered observation times")
    f = distribution_features(market)
    if not f.eligible.iloc[start:end + 1].all():
        raise ValueError("Ineligible origin in study")
    x = f[COLUMNS]
    scale = f.atr_fraction.clip(lower=.001).to_numpy() * np.sqrt(horizon)
    first_fit = anchor + (start - anchor) // CADENCE * CADENCE
    rows = []
    with threadpool_limits(limits=1):
        for i in range(first_fit, end + 1, CADENCE):
            y = matured_labels(market.iloc[:i + 1], horizon).to_numpy()
            train = np.flatnonzero(f.eligible.iloc[:i + 1].to_numpy() & np.isfinite(y))[-WINDOW:]
            if len(train) < WINDOW:
                raise ValueError("Insufficient mature origins")
            train = train[y[train] != 0]
            classes = label_classes(y[train], scale[train])
            left, right = max(i, start), min(i + CADENCE, end + 1)
            transform = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
            inputs = transform.fit_transform(x.iloc[train])
            sample = transform.transform(x.iloc[left:right])
            base = market.iloc[left:right][["date", "available_at"]].copy()
            base["fit_date"] = market.date.iat[i]
            base["latest_label_at"] = market.available_at.iat[train[-1] + horizon]
            base["return_scale"] = scale[left:right]
            base["large_frequency"] = np.mean(classes == LARGE)
            base["prior_up"] = np.mean(classes == UP)
            targets = {"binary": np.where(classes == UP, UP, SMALL), "severity": classes,
                       "shuffled": shuffled_classes(classes, i, horizon)}
            for arm, labels in targets.items():
                probabilities = class_probabilities(inputs, labels, sample)
                rows.append(base.assign(
                    arm=arm, p_up=probabilities[:, UP], p_down=probabilities[:, :UP].sum(axis=1),
                    p_large=probabilities[:, LARGE] if arm == "severity" else np.nan,
                    p_small=probabilities[:, SMALL] if arm == "severity" else np.nan,
                ))
    return pd.concat(rows, ignore_index=True).sort_values(["arm", "date"]).reset_index(drop=True)

