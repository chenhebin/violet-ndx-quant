"""Compare a fixed, lagged Nasdaq breadth group against the original NQ control."""

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.breadth_data import COLUMNS, align_breadth, collect, load_indices
from experiments.daily_structure.model import CADENCE, SEED, WINDOW, fit_at
from experiments.daily_structure.run import PREVIOUS, read, verify_inputs
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import block_interval, score
from violet_nas_preview_gen.features import BASIC, build_features, matured_labels
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json

PROJECT = Project()
ROOT = PROJECT.root
REFERENCE = PROJECT.artifacts / "studies" / "9047167be2a04abab817e3d2a7fcbf7e"
ARMS = ("nq_only", "breadth")


def forecast_pair(market, indices, horizon, anchor, start, end):
    """The same anchored schedule serves a single origin or a replay range."""
    if not 0 <= anchor <= start <= end < len(market) or horizon not in (1, 5):
        raise ValueError("Invalid forecast range")
    market = market.iloc[: end + 1].reset_index(drop=True)
    features = build_features(market).loc[:, [*BASIC, "eligible"]]
    features = features.join(align_breadth(market, features.return_5, indices))
    available = features.loc[:, COLUMNS].notna().all(axis=1).to_numpy()
    columns = [*BASIC, *COLUMNS]
    first_fit = anchor + (start - anchor) // CADENCE * CADENCE
    rows = []
    with threadpool_limits(limits=1):
        for i in range(first_fit, end + 1, CADENCE):
            past = market.iloc[: i + 1]
            history = features.iloc[: i + 1]
            base = fit_at(past, history, horizon, "basic-logistic")
            labels = matured_labels(past, horizon).to_numpy()
            train = np.flatnonzero(history.eligible.to_numpy() & np.isfinite(labels))[-WINDOW:]
            train = train[labels[train] != 0]
            y = labels[train] > 0
            left, right = max(start, i), min(end + 1, i + CADENCE)
            sample = features.iloc[left:right]
            if not sample.eligible.all():
                raise ValueError("An original forecast origin became ineligible")
            nq_only = base.predict(sample)
            augmented = nq_only.copy()
            supported = available[left:right] & (np.unique(y[available[train]]).size == 2)
            if supported.any():
                model = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                    LogisticRegression(C=1.0, max_iter=500, random_state=SEED),
                )
                model.fit(features.iloc[train].loc[:, columns].to_numpy(float), y)
                augmented[supported] = model.predict_proba(
                    sample.loc[supported, columns].to_numpy(float)
                )[:, 1]
            bar = market.iloc[left:right]
            rows.append(pd.DataFrame({
                "date": bar.date,
                "available_at": bar.available_at,
                "fit_date": base.date,
                "latest_training_outcome_at": base.outcome_available_at,
                "index_date": sample.index_date.where(supported),
                "breadth_used": supported,
                "nq_only": nq_only,
                "breadth": augmented,
            }))
    return pd.concat(rows, ignore_index=True)


def evaluate(study, source, market, indices, phase):
    target = study / phase
    if target.exists():
        verify(target)
        return read(target / "summary.json")
    prefix = "development" if phase == "development" else "holdout"
    first, last = (pd.Index(market.date).get_loc(source[f"{prefix}_{part}"]) for part in ("start", "end"))
    results = {}
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)
        for horizon in (1, 5):
            pair = forecast_pair(market, indices, horizon, first, first, last)
            reference = REFERENCE / phase / f"h{horizon}"
            previous = pd.read_parquet(reference / "basic-logistic-scored.parquet")
            if not pair.date.equals(previous.date) or not np.allclose(
                pair.nq_only, previous.p_up, rtol=0, atol=1e-10
            ):
                raise ValueError("Original NQ-only predictions did not reproduce")
            used = pair.breadth_used
            prior = market.date.shift().iloc[first : last + 1].to_numpy()
            if (
                not np.array_equal(pair.loc[used, "index_date"], prior[used.to_numpy()])
                or (pair.loc[~used, "breadth"] != pair.loc[~used, "nq_only"]).any()
            ):
                raise ValueError("Invalid lag or fallback prediction")

            output = stage / f"h{horizon}"
            output.mkdir()
            predictions = output / "predictions.parquet"
            pair.to_parquet(predictions, index=False)
            write_json(output / "prediction-seal.json", {"at": now(), "sha256": digest(predictions)})
            baseline = PREVIOUS / phase / f"h{horizon}"
            frequency = pd.read_parquet(baseline / "frequency-scored.parquet")
            always_up = pd.read_parquet(baseline / "always_up-scored.parquet")
            scores, scored = {}, {}
            for arm in ARMS:
                result, frame = score(pair[["date", arm]].rename(columns={arm: "p_up"}), market, horizon)
                if not frame.realized_return.equals(previous.realized_return) or not frame.date.equals(previous.date):
                    raise ValueError("An original outcome changed")
                result["coverage"] = len(frame) / len(previous)
                result["uncertainty"] = paired_uncertainty(frame, frequency)
                result["accuracy_vs_always_up_ci95"] = paired_uncertainty(frame, always_up)[
                    "accuracy_gain_vs_frequency_ci95"
                ]
                result["passes_original_gates"] = passes_gates(result)
                scores[arm] = result
                scored[arm] = directional_rows(frame)
                frame.to_parquet(output / f"{arm}-scored.parquet", index=False)
            comparison = scored["breadth"]
            actual = comparison.realized_return.gt(0)
            gain = (scored["nq_only"].p_up - actual) ** 2 - (comparison.p_up - actual) ** 2
            results[str(horizon)] = {
                "scores": scores,
                "breadth_origins": int(used.sum()),
                "fallback_origins": int((~used).sum()),
                "brier_gain_vs_nq": float(gain.mean()),
                "brier_gain_vs_nq_ci95": block_interval(gain),
                "brier_gain_by_quarter": [
                    float(gain.iloc[idx].mean())
                    for idx in np.array_split(np.arange(len(gain)), 4)
                ],
                "frequency_brier": float(
                    np.mean((directional_rows(frequency).p_up - actual) ** 2)
                ),
            }
            print(f"{phase} h{horizon}: breadth {used.sum()}/{len(pair)}", flush=True)
        write_json(stage / "summary.json", results)
        seal(stage)
        stage.rename(target)
    return results


def run():
    sources = [Path(__file__), Path(__file__).with_name("breadth_data.py")]
    source = verify_inputs(REFERENCE)
    manifest = collect(PROJECT)
    indices = load_indices(manifest)
    protocol = {
        "reference": REFERENCE.name,
        "reference_sha256": digest(REFERENCE / "protocol.json"),
        "market_sha256": source["market_sha256"],
        "sources": {p.name: digest(p) for p in sources},
        "manifest": str(manifest.relative_to(ROOT)),
        "manifest_sha256": digest(manifest),
        "all_origins": source["statistical_contract"],
        "gates": source["gates"],
        "bootstrap": source["bootstrap"],
        "features": list(COLUMNS),
        "lag_rule": "Previous NQ session exactly, usable from next NY calendar day. Missing sources preserve every origin with the NQ-only forecast.",
        "fit": {"window": WINDOW, "cadence": CADENCE, "seed": SEED, "C": 1.0},
        "selection": "Use existing development gates. Original historical comparison has already been seen and is descriptive.",
    }
    study = PROJECT.artifacts / "studies" / ("nasdaq-breadth-" + content_digest(protocol)[:16])
    with PROJECT.lock("nasdaq-breadth-study"):
        if not study.exists():
            with tempfile.TemporaryDirectory(dir=study.parent) as tmp:
                staged = Path(tmp)
                write_json(staged / "protocol.json", {**protocol, "registered_at": now()})
                write_json(staged / "protocol-seal.json", {"sha256": digest(staged / "protocol.json")})
                for path in sources:
                    shutil.copyfile(path, staged / path.name)
                staged.rename(study)
        if read(study / "protocol-seal.json")["sha256"] != digest(study / "protocol.json"):
            raise ValueError("Breadth research registration changed")
        for phase in ("development", "comparison"):
            verify(REFERENCE / phase)
            for horizon in (1, 5):
                verify(PREVIOUS / phase / f"h{horizon}")
        market = pd.read_parquet(ROOT / source["market_path"])
        development = evaluate(study, source, market, indices, "development")
        access = study / "comparison-access.json"
        checksum = digest(study / "development/completion.json")
        if not access.exists():
            write_json(access, {
                "at": now(),
                "development_seal_sha256": checksum,
                "qualified_horizons": [
                    h for h, row in development.items() if row["scores"]["breadth"]["passes_original_gates"]
                ],
            })
        elif read(access)["development_seal_sha256"] != checksum:
            raise ValueError("Development results changed after comparison access")
        evaluate(study, source, market, indices, "comparison")
        for phase in ("development", "comparison"):
            verify(REFERENCE / phase)
            verify(study / phase)
    return study


if __name__ == "__main__":
    print(run(), flush=True)
