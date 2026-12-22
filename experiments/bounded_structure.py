"""Test fixed geometry and sparse-wave representations in the original replay."""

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

from experiments.daily_structure.features import FEATURE_SETS, daily_features
from experiments.daily_structure.model import CADENCE, SEED, WINDOW
from experiments.daily_structure.run import PREVIOUS, verify_inputs
from experiments.v0_4.run import seal, verify
from scripts.diagnose_feature_stability import STUDY
from violet_nas_preview_gen.evaluation import block_interval, score
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json

PROJECT = Project()
ROOT = PROJECT.root
CHANNELS = tuple(name for name in FEATURE_SETS["wave"] if name.endswith("_channel_position"))
WAVES = FEATURE_SETS["wave"][len(FEATURE_SETS["context"]) :]
CONFLICTS = tuple(name for name in WAVES if name.endswith("_candidate_conflict"))


def apply_representation(train, sample, conditional_wave):
    """Use a fixed channel scale and optional conditional empirical wave ranks."""
    columns = FEATURE_SETS["wave"]
    fixed = (*CHANNELS, *WAVES) if conditional_wave else CHANNELS
    ordinary = [column for column in columns if column not in fixed]
    transform = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    training = [transform.fit_transform(train.loc[:, ordinary].to_numpy(float))]
    forecast = [transform.transform(sample.loc[:, ordinary].to_numpy(float))]

    for column in CHANNELS:
        training.append(channel(train[column]))
        forecast.append(channel(sample[column]))
    if conditional_wave:
        for column in WAVES:
            if column in CONFLICTS:
                training.append(train[column].fillna(0).to_numpy(float))
                forecast.append(sample[column].fillna(0).to_numpy(float))
            else:
                train_signal, forecast_signal = conditional_ranks(train[column], sample[column])
                training.append(train_signal)
                forecast.append(forecast_signal)
    return np.column_stack(training), np.column_stack(forecast)


def channel(values):
    return np.clip(2 * (values.fillna(0.5).to_numpy(float) - 0.5), -2, 2)


def conditional_ranks(history, sample):
    values, counts = np.unique(history.dropna().to_numpy(float), return_counts=True)
    if len(values) < 2:
        return np.zeros(len(history)), np.zeros(len(sample))
    positions = 2 * (np.cumsum(counts) - counts / 2) / counts.sum() - 1

    def transform(column):
        signal = np.interp(column.to_numpy(float), values, positions, left=-1, right=1)
        return np.where(column.notna(), signal, 0.0)

    return transform(history), transform(sample)


def predict(market, features, horizon, anchor, start, end):
    if not 0 <= anchor <= start <= end < len(market) or horizon not in (1, 5):
        raise ValueError("Invalid replay bounds or horizon")
    first_fit = anchor + (start - anchor) // CADENCE * CADENCE
    rows = []
    with threadpool_limits(limits=1):
        for i in range(first_fit, end + 1, CADENCE):
            history = market.iloc[: i + 1]
            labels = matured_labels(history, horizon)
            indices = np.flatnonzero(features.eligible.iloc[: i + 1] & labels.notna())[-WINDOW:]
            if len(indices) != WINDOW:
                raise ValueError("Insufficient mature training rows")
            indices = indices[labels.iloc[indices].to_numpy() != 0]
            actual = labels.iloc[indices].to_numpy() > 0
            left, right = max(start, i), min(end + 1, i + CADENCE)
            sample = features.iloc[left:right]
            if not sample.eligible.all() or len(np.unique(actual)) != 2:
                raise ValueError("Ineligible origin or degenerate training window")
            available = pd.Timestamp(history.available_at.iloc[-1])
            latest_label = pd.Timestamp(history.available_at.iloc[indices[-1] + horizon])
            if latest_label > available:
                raise ValueError("A training label was unavailable at fit time")
            row = pd.DataFrame(
                {
                    "date": market.date.iloc[left:right],
                    "available_at": market.available_at.iloc[left:right],
                    "fit_date": history.date.iloc[-1],
                    "latest_training_outcome_at": latest_label.isoformat(),
                }
            )
            for name, use_ranks in (("channel", False), ("channel_and_wave", True)):
                train, future = apply_representation(features.iloc[indices], sample, use_ranks)
                model = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
                model.fit(train, actual)
                row[name] = model.predict_proba(future)[:, 1]
            rows.append(row)
    return pd.concat(rows, ignore_index=True)


def evaluate(directory, source, phase, market, features):
    target = directory / phase
    if target.exists():
        verify(target)
        return json.loads((target / "summary.json").read_text())
    prefix = "development" if phase == "development" else "holdout"
    first, last = (
        int(market.index[market.date.eq(source[f"{prefix}_{part}"])][0])
        for part in ("start", "end")
    )
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp)
        summary = {}
        for h in (1, 5):
            h_dir = staged / f"h{h}"
            h_dir.mkdir()
            forecasts = predict(market, features, h, first, first, last)
            forecasts.to_parquet(h_dir / "predictions.parquet", index=False)
            write_json(h_dir / "prediction-seal.json", {"sha256": digest(h_dir / "predictions.parquet"), "at": now()})
            basic_group = STUDY / phase / f"h{h}"
            mechanism = PREVIOUS / phase / f"h{h}"
            frequency = pd.read_parquet(mechanism / "frequency-scored.parquet")
            always_up = pd.read_parquet(mechanism / "always_up-scored.parquet")
            original = pd.read_parquet(basic_group / "wave-logistic-scored.parquet")
            basic = pd.read_parquet(basic_group / "basic-logistic-scored.parquet")
            outcome = directional_rows(original)
            outcome_up = (outcome.realized_return > 0).to_numpy()
            loss = (outcome.p_up.to_numpy() - outcome_up) ** 2
            scores = {}
            for name in ("channel", "channel_and_wave"):
                values = forecasts[["date", "available_at", "fit_date", "latest_training_outcome_at"]].assign(p_up=forecasts[name])
                if not values.date.equals(original.date):
                    raise ValueError("Registered prediction origins changed")
                metrics, scored = score(values, market, h)
                scored.to_parquet(h_dir / f"{name}-scored.parquet", index=False)
                metrics["coverage"] = len(scored) / len(original)
                metrics["uncertainty"] = paired_uncertainty(scored, frequency)
                metrics["accuracy_vs_always_up_ci95"] = paired_uncertainty(scored, always_up)["accuracy_gain_vs_frequency_ci95"]
                metrics["passes_original_gates"] = passes_gates(metrics)
                directional = directional_rows(scored)
                gain = loss - (directional.p_up.to_numpy() - outcome_up) ** 2
                metrics["brier_gain_vs_original_wave"] = float(gain.mean())
                metrics["brier_gain_vs_original_wave_ci95"] = block_interval(gain)
                metrics["brier_gain_by_quarter"] = [float(block.mean()) for block in np.array_split(gain, 4)]
                scores[name] = metrics
            summary[str(h)] = {
                "scores": scores,
                "original_wave_brier": float(loss.mean()),
                "basic_brier": float(np.mean((directional_rows(basic).p_up.to_numpy() - outcome_up) ** 2)),
                "frequency_brier": float(np.mean((directional_rows(frequency).p_up.to_numpy() - outcome_up) ** 2)),
            }
            print(f"{phase} h{h}: {len(forecasts)} origins each", flush=True)
        write_json(staged / "summary.json", summary)
        seal(staged)
        staged.rename(target)
    return summary


def run():
    source = verify_inputs(STUDY)
    diagnosis = ROOT / "artifacts/diagnostics/feature-stability-163dd9764dd37388"
    verify(diagnosis)
    protocol = {
        "registered_at_source": digest(Path(__file__)),
        "reference_study_sha256": digest(STUDY / "protocol.json"),
        "diagnosis_sha256": digest(diagnosis / "summary.json"),
        "contract": source["statistical_contract"],
        "gates": source["gates"],
        "bootstrap": source["bootstrap"],
        "variants": {
            "channel": "Map midpoint to zero and bound normalized position to [-2,2]; unavailable channel is neutral",
            "channel_and_wave": "Additionally use training-only observed midranks for sparse waves and literal binary conflict flags; absent waves are neutral",
        },
        "selection": "Original development gates only. Existing comparison is exposed and descriptive. No parameter search.",
    }
    directory = PROJECT.artifacts / "studies" / ("bounded-structure-" + content_digest(protocol)[:16])
    with PROJECT.lock("bounded-structure"):
        if not directory.exists():
            with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
                staged = Path(tmp)
                shutil.copyfile(__file__, staged / "source.py")
                write_json(staged / "protocol.json", {**protocol, "registered_at": now()})
                write_json(staged / "protocol-seal.json", {"sha256": digest(staged / "protocol.json")})
                staged.rename(directory)
        protocol_path = directory / "protocol.json"
        if digest(protocol_path) != json.loads((directory / "protocol-seal.json").read_text())["sha256"]:
            raise ValueError("Registered experiment seal changed")
        print(directory, flush=True)
        for phase in ("development", "comparison"):
            verify(STUDY / phase)
            for h in (1, 5):
                verify(PREVIOUS / phase / f"h{h}")
        market = pd.read_parquet(ROOT / source["market_path"])
        features = daily_features(market)
        development = evaluate(directory, source, "development", market, features)
        access = directory / "comparison-access.json"
        completion_hash = digest(directory / "development/completion.json")
        if access.exists():
            if json.loads(access.read_text())["sealed_development_sha256"] != completion_hash:
                raise ValueError("Development archive changed after comparison access")
        else:
            write_json(access, {
                "at": now(),
                "sealed_development_sha256": completion_hash,
                "qualified": {h: [name for name, result in row["scores"].items() if result["passes_original_gates"]] for h, row in development.items()},
            })
        evaluate(directory, source, "comparison", market, features)
        for phase in ("development", "comparison"):
            verify(STUDY / phase)
            verify(directory / phase)
    return directory


if __name__ == "__main__":
    print(run())
