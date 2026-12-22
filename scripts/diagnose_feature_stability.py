"""Reproduce sealed forecasts and audit standardized log-odds contributions."""

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.daily_structure.features import FEATURE_SETS, daily_features
from experiments.daily_structure.model import CADENCE, WINDOW, fit_at
from experiments.daily_structure.run import verify_inputs
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json

PROJECT = Project()
ROOT = PROJECT.root
STUDY = PROJECT.artifacts / "studies" / "9047167be2a04abab817e3d2a7fcbf7e"
GROUPS = {
    "basic": FEATURE_SETS["basic"],
    "context_increment": FEATURE_SETS["context"][len(FEATURE_SETS["basic"]) :],
    "wave_increment": FEATURE_SETS["wave"][len(FEATURE_SETS["context"]) :],
}


def column_audit(weights, contributions, train_support, observed, actual, quarters):
    nonzero = weights[weights != 0]
    sign_share = float((nonzero > 0).mean()) if len(nonzero) else None
    tail = np.abs(contributions)
    return {
        "coefficient_abs_median": float(np.median(np.abs(weights))),
        "positive_coefficient_fraction_when_nonzero": sign_share,
        "train_window_support": np.quantile(train_support, [0, 0.5, 1]).tolist(),
        "observed_fraction": float(observed.mean()),
        "mean_abs_log_odds": float(tail.mean()),
        "p99_abs_log_odds": float(np.quantile(tail, 0.99)),
        "max_abs_log_odds": float(tail.max()),
        "standalone_auc_by_quarter": quarter_auc(contributions, actual, quarters),
    }


def quarter_auc(signal, actual, quarters):
    return [
        float(roc_auc_score(actual[valid], signal[valid]))
        if len(np.unique(actual[valid])) == 2
        else None
        for quarter in quarters
        if len(valid := quarter[np.isfinite(actual[quarter])])
    ]


def audit_model(market, features, horizon, candidate, first, last, sealed):
    if not sealed.date.equals(market.date.iloc[first : last + 1].reset_index(drop=True)):
        raise ValueError("Reference dates differ from the market origins")
    columns = FEATURE_SETS[candidate.split("-")[0]]
    contributions, standard_inputs, raw_inputs = [], [], []
    coefficients, support, probabilities, identities, dates = [], [], [], [], []
    with threadpool_limits(limits=1):
        for fit_index in range(first, last + 1, CADENCE):
            prefix = market.iloc[: fit_index + 1]
            history = features.iloc[: fit_index + 1]
            fit = fit_at(prefix, history, horizon, candidate)
            labels = matured_labels(prefix, horizon).to_numpy()
            ids = np.flatnonzero(history.eligible.to_numpy() & np.isfinite(labels))[-WINDOW:]
            train = history.iloc[ids[labels[ids] != 0]].loc[:, columns]
            support.append(train.notna().sum().to_numpy())
            values = features.iloc[fit_index : min(fit_index + CADENCE, last + 1)]
            raw = values.loc[:, columns].to_numpy(float)
            standardized = fit.model[:-1].transform(raw)
            logistic = fit.model[-1]
            coefficient = logistic.coef_[0]
            additive = standardized * coefficient
            p = fit.predict(values)
            if not np.allclose(
                expit(additive.sum(axis=1) + logistic.intercept_[0]), p, rtol=0, atol=1e-12
            ):
                raise ValueError("Additive contributions fail to reproduce fitted probabilities")
            contributions.append(additive)
            standard_inputs.append(standardized)
            raw_inputs.append(raw)
            coefficients.append(coefficient)
            probabilities.extend(p)
            identities.extend([fit.identity] * len(values))
            dates.append(fit.date)

    error = float(np.max(np.abs(np.asarray(probabilities) - sealed.p_up.to_numpy())))
    if error > 1e-10 or identities != sealed.model_id.tolist():
        raise ValueError("Replayed model or probability differs from the sealed source")
    weights = np.vstack(coefficients)
    effects = np.vstack(contributions)
    observed = np.isfinite(np.vstack(raw_inputs))
    standardized = np.vstack(standard_inputs)
    support = np.vstack(support)
    actual = sealed.realized_return.to_numpy()
    actual = np.where(np.isfinite(actual) & (actual != 0), (actual > 0).astype(float), np.nan)
    quarters = np.array_split(np.arange(len(sealed)), 4)
    per_column = {}
    for i, name in enumerate(columns):
        per_column[name] = {
            **column_audit(weights[:, i], effects[:, i], support[:, i], observed[:, i], actual, quarters),
            "p99_abs_standardized_input": float(np.quantile(np.abs(standardized[:, i]), 0.99)),
            "max_abs_standardized_input": float(np.abs(standardized[:, i]).max()),
        }
    per_group = {}
    for name, members in GROUPS.items():
        active = [columns.index(column) for column in members if column in columns]
        if active:
            total = effects[:, active].sum(axis=1)
            per_group[name] = {
                "std_log_odds": float(total.std()),
                "p99_abs_log_odds": float(np.quantile(np.abs(total), 0.99)),
                "standalone_auc_by_quarter": quarter_auc(total, actual, quarters),
            }
    return {
        "origins": len(sealed),
        "scored_origins": int(np.isfinite(actual).sum()),
        "fits": len(weights),
        "max_probability_reproduction_error": error,
        "groups": per_group,
        "columns": per_column,
        "fit_dates": dates,
        "coefficient_by_fit": dict(zip(columns, weights.T.tolist(), strict=True)),
    }


def run():
    source = verify_inputs(STUDY)
    verified = sum(verify(STUDY / phase) for phase in ("development", "comparison"))
    inputs = {
        "study": STUDY.name,
        "protocol_sha256": digest(STUDY / "protocol.json"),
        "market_sha256": source["market_sha256"],
        "source_sha256": digest(Path(__file__)),
        "method": "Descriptive attribution of already-issued predictions and contiguous-quarter ranking, without formal significance inference",
        "method_reference": "https://doi.org/10.1002/jae.1177",
    }
    parent = PROJECT.artifacts / "diagnostics"
    parent.mkdir(exist_ok=True)
    directory = parent / ("feature-stability-" + content_digest(inputs)[:16])
    with PROJECT.lock("feature-stability"):
        if directory.exists():
            verify(directory)
            return directory
        market = pd.read_parquet(ROOT / source["market_path"])
        results = {}
        for phase, prefix in (("development", "development"), ("comparison", "holdout")):
            first, last = (
                int(market.index[market.date.eq(source[f"{prefix}_{part}"])][0])
                for part in ("start", "end")
            )
            past = market.iloc[: last + 1]
            features = daily_features(past)
            results[phase] = {}
            for h in (1, 5):
                results[phase][str(h)] = {}
                for group in FEATURE_SETS:
                    candidate = f"{group}-logistic"
                    path = STUDY / phase / f"h{h}" / f"{candidate}-scored.parquet"
                    result = audit_model(past, features, h, candidate, first, last, pd.read_parquet(path))
                    results[phase][str(h)][candidate] = result
                    print(f"{phase} h{h} {candidate}: {result['origins']} reproduced", flush=True)
        for phase in ("development", "comparison"):
            verify(STUDY / phase)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            staged = Path(tmp)
            write_json(staged / "inputs.json", inputs)
            write_json(staged / "summary.json", {"created_at": now(), "original_files_verified": verified, "results": results})
            shutil.copyfile(__file__, staged / "source.py")
            seal(staged)
            staged.rename(directory)
    return directory


if __name__ == "__main__":
    print(run())
