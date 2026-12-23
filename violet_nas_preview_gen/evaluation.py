"""Scoring is performed after prediction files have been sealed."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, average_precision_score

from .features import matured_labels

__all__ = [
    "block_interval",
    "direction_diagnostics",
    "reality_check",
    "score",
    "selective_classification_diagnostics",
]


def direction_diagnostics(actual_up, probability, threshold=0.5):
    """Full-sample metrics; policy threshold never changes the event definition."""
    actual_up = np.asarray(actual_up, dtype=bool)
    probability = np.asarray(probability, dtype=float)
    predicted_up = probability >= np.asarray(threshold)
    tn = int((~actual_up & ~predicted_up).sum())
    fp = int((actual_up & ~predicted_up).sum())
    fn = int((~actual_up & predicted_up).sum())
    tp = int((actual_up & predicted_up).sum())
    down_n, up_n, alerts = tn + fn, tp + fp, tn + fp
    down_recall = tn / down_n if down_n else None
    up_recall = tp / up_n if up_n else None
    return {"n": len(actual_up), "actual_down": down_n, "actual_up": up_n,
            "correct_down": tn, "correct_up": tp, "missed_down": fn, "false_down": fp,
            "predicted_down": alerts, "down_recall": down_recall,
            "down_precision": tn / alerts if alerts else None,
            "false_alarm_rate": fp / up_n if up_n else None,
            "up_recall": up_recall, "down_coverage": alerts / len(actual_up),
            "balanced_accuracy": (down_recall + up_recall) / 2 if down_n and up_n else None,
            "accuracy": float((actual_up == predicted_up).mean()),
            "roc_auc": float(roc_auc_score(actual_up, probability)) if down_n and up_n else None,
            "down_average_precision": float(average_precision_score(~actual_up, 1 - probability)) if down_n and up_n else None,
            "brier": float(((probability - actual_up) ** 2).mean()),
            "probability_std": float(probability.std()),
            "probability_quantiles": np.quantile(probability, [0, .1, .5, .9, 1]).tolist()}


def block_interval(values, seed=73142, block=20, repeats=1000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return [None, None]
    generator = np.random.default_rng(seed)
    block = min(block, len(values))
    count = int(np.ceil(len(values) / block))
    starts = generator.integers(0, len(values), size=(repeats, count))
    indices = (starts[:, :, None] + np.arange(block)) % len(values)
    samples = values[indices.reshape(repeats, -1)[:, :len(values)]].mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def selective_classification_diagnostics(
    actual_up,
    probability,
    confidence_score=None,
    *,
    coverages=(1.0, 0.70, 0.50, 0.30, 0.20),
    block=20,
    seed=73142,
) -> dict:
    """Risk-coverage curve (AURC / E-AURC) and paired always-up gain across confidence buckets."""
    actual_num = np.asarray(actual_up, dtype=float).reshape(-1)
    prob_arr = np.asarray(probability, dtype=float).reshape(-1)
    if actual_num.size != prob_arr.size:
        raise ValueError("actual_up and probability must have identical lengths")

    valid = np.isfinite(actual_num) & np.isfinite(prob_arr)
    actual = actual_num[valid] > 0.5
    prob = prob_arr[valid]
    if confidence_score is None:
        conf = np.abs(prob - 0.5)
    else:
        conf_arr = np.asarray(confidence_score, dtype=float).reshape(-1)
        if conf_arr.size != actual_num.size:
            raise ValueError("confidence_score must match the length of actual_up")
        conf_sub = conf_arr[valid]
        fallback_conf = 0.5 + np.abs(prob - 0.5)
        conf = np.where(np.isfinite(conf_sub), conf_sub, fallback_conf)

    n = int(actual.size)
    if n == 0:
        return {"n": 0, "aurc": None, "full_risk": None, "e_aurc": None, "buckets": {}}

    order = np.lexsort((np.arange(n), -np.abs(prob - 0.5), -conf))
    err_sorted = ((prob[order] >= 0.5) != actual[order]).astype(float)
    prefix_risks = np.cumsum(err_sorted) / np.arange(1, n + 1, dtype=float)
    aurc = float(np.mean(prefix_risks))
    full_risk = float(err_sorted.mean())
    e_aurc = float(aurc - full_risk)

    buckets = {}
    for cov in coverages:
        k = max(1, min(n, int(math.ceil(float(cov) * n))))
        sel_idx = np.sort(order[:k])
        sel_actual = actual[sel_idx]
        sel_prob = prob[sel_idx]
        sel_pred_up = sel_prob >= 0.5
        sel_correct = (sel_pred_up == sel_actual).astype(float)
        sel_always_up = sel_actual.astype(float)
        diff = sel_correct - sel_always_up
        actual_down = int((~sel_actual).sum())
        predicted_down = int((~sel_pred_up).sum())
        tn = int((~sel_actual & ~sel_pred_up).sum())
        buckets[f"{int(round(float(cov) * 100))}%"] = {
            "coverage": float(k / n),
            "n": int(k),
            "accuracy": float(sel_correct.mean()),
            "always_up_accuracy": float(sel_always_up.mean()),
            "gain_vs_always_up": float(diff.mean()),
            "gain_vs_always_up_ci95": block_interval(diff, seed=seed, block=block),
            "brier": float(((sel_prob - sel_always_up) ** 2).mean()),
            "down_recall": float(tn / actual_down) if actual_down else None,
            "actual_down": actual_down,
            "predicted_down": predicted_down,
        }

    return {
        "n": n,
        "aurc": aurc,
        "full_risk": full_risk,
        "e_aurc": e_aurc,
        "buckets": buckets,
    }


def score(predictions, market, horizon):
    if predictions.empty:
        return {"status": "no_predictions", "n": 0}, pd.DataFrame()
    market = market.reset_index(drop=True)
    truth = pd.DataFrame({"date": market.date, "realized_return": matured_labels(market, horizon),
                          "matured_date": market.date.shift(-horizon), "roll": market["roll"]})
    past_return = market.index_close.pct_change(20, fill_method=None)
    past_volatility = market.index_close.pct_change(fill_method=None).rolling(20).std()
    past_median = past_volatility.rolling(252, min_periods=60).median()
    truth["trend_state"] = np.where(past_return >= 0, "rising", "falling")
    truth["volatility_state"] = np.where(past_volatility >= past_median, "high", "low")
    evaluated = predictions.merge(truth, on="date", validate="one_to_one")
    mature = evaluated[evaluated.realized_return.notna()].copy()
    directional = mature[mature.realized_return != 0].copy()
    if directional.empty:
        return {"status": "no_mature_direction_labels", "n": 0}, evaluated
    actual = (directional.realized_return > 0).to_numpy()
    probability = directional.p_up.to_numpy()
    correct = (probability >= 0.5) == actual
    baseline_correct = actual.astype(float)
    clipped = np.clip(probability, 1e-9, 1 - 1e-9)
    brier = (probability - actual) ** 2
    directional["correct"] = correct
    directional["brier"] = brier
    bins = []
    for lower in np.arange(0, 1, 0.1):
        selected = (probability >= lower) & (probability < lower + 0.1 + (1e-12 if lower > 0.89 else 0))
        if selected.any():
            bins.append({"from": float(lower), "to": float(lower + 0.1), "n": int(selected.sum()),
                         "mean_probability": float(probability[selected].mean()), "observed_frequency": float(actual[selected].mean())})
    yearly = {}
    for year, group in directional.groupby(directional.date.str[:4]):
        yearly[year] = {"n": len(group), "accuracy": float(group.correct.mean()), "brier": float(group.brier.mean()),
                        "always_up_accuracy": float((group.realized_return > 0).mean())}
    result = {"status": "scored", "n": len(directional), "predictions": len(predictions),
              "flat_cases": int((mature.realized_return == 0).sum()), "immature_cases": len(evaluated) - len(mature),
              "accuracy": float(correct.mean()), "accuracy_ci95": block_interval(correct),
              "balanced_accuracy": float(balanced_accuracy_score(actual, probability >= 0.5)),
              "always_up_accuracy": float(actual.mean()), "accuracy_gain": float((correct - baseline_correct).mean()),
              "accuracy_gain_ci95": block_interval(correct - baseline_correct),
              "brier": float(brier.mean()),
              "log_loss": float(-(actual * np.log(clipped) + (1 - actual) * np.log(1 - clipped)).mean()),
              "reliability": bins, "yearly": yearly,
              "interpretation": "directional_forecast_quality_not_trading_profitability"}
    result["direction_diagnostics"] = direction_diagnostics(actual, probability)
    result["selective_diagnostics"] = selective_classification_diagnostics(
        actual,
        probability,
        directional["meta_confidence"].to_numpy(dtype=float) if "meta_confidence" in directional.columns else None,
        block=max(20, 2 * horizon),
    )
    if "raw_p_up" in directional:
        result["raw_direction_diagnostics"] = direction_diagnostics(actual, directional.raw_p_up.to_numpy())
        fits = directional.drop_duplicates("model_id")
        slopes = fits.calibration_slope.dropna()
        result["calibration_diagnostics"] = {"fits": len(fits),
            "slope_quantiles": np.quantile(slopes, [0, .1, .5, .9, 1]).tolist() if len(slopes) else [],
            "negative_slope_fits": int((slopes < 0).sum()),
            "near_zero_slope_fits": int((slopes.abs() < 0.1).sum())}
        for year, group in directional.groupby(directional.date.str[:4]):
            result["yearly"][year]["direction_diagnostics"] = direction_diagnostics(group.realized_return > 0, group.p_up)
    if "q10_return" in mature:
        y = mature.realized_return.to_numpy()
        low, high = mature.q10_return.to_numpy(), mature.q90_return.to_numpy()
        interval_score = high - low + 10 * np.maximum(low - y, 0) + 10 * np.maximum(y - high, 0)
        losses = {}
        for quantile, name in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
            residual = y - mature[name + "_return"].to_numpy()
            losses[name] = float(np.maximum(quantile * residual, (quantile - 1) * residual).mean())
        result["interval"] = {"nominal_coverage": 0.8, "coverage": float(((y >= low) & (y <= high)).mean()),
                              "mean_width_return": float((high - low).mean()), "interval_score": float(interval_score.mean()),
                              "quantile_loss": losses}
    for condition, selected in [("roll_day", directional["roll"]), ("non_roll_day", ~directional["roll"])]:
        group = directional.loc[selected]
        result[condition] = {"n": len(group), "accuracy": float(group.correct.mean()) if len(group) else None}
    result["regimes"] = {}
    for column in ("trend_state", "volatility_state"):
        for state, group in directional.groupby(column):
            result["regimes"][f"{column}:{state}"] = {"n": len(group), "accuracy": float(group.correct.mean()),
                                                       "always_up_accuracy": float((group.realized_return > 0).mean()),
                                                       "brier": float(group.brier.mean()),
                                                       "direction_diagnostics": direction_diagnostics(group.realized_return > 0, group.p_up)}
    return result, evaluated


def reality_check(loss_differences, block=20, repeats=1000, seed=73142):
    """Centered moving-block bootstrap of the maximum mean loss advantage.

    Same dates and the full registered candidate set are required. This is a
    conservative max-statistic diagnostic, not a replacement for sealed testing.
    """
    matrix = np.asarray(loss_differences, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or len(matrix) < 2:
        raise ValueError("Reality check needs aligned finite candidate loss differences")
    observed = max(0.0, float(matrix.mean(axis=0).max()))
    centered = matrix - matrix.mean(axis=0)
    rng = np.random.default_rng(seed)
    maxima = []
    for _ in range(repeats):
        starts = rng.integers(0, len(matrix), size=int(np.ceil(len(matrix) / block)))
        indices = ((starts[:, None] + np.arange(block)) % len(matrix)).ravel()[:len(matrix)]
        maxima.append(max(0.0, float(centered[indices].mean(axis=0).max())))
    return {"candidate_count": matrix.shape[1], "sessions": matrix.shape[0], "block_length": block,
            "observed_max_loss_improvement": observed,
            "bootstrap_p": float((1 + np.sum(np.array(maxima) >= observed)) / (repeats + 1))}
