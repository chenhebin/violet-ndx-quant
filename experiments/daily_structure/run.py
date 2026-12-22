"""Freeze six daily models, seal chronological predictions, then score them."""

import argparse
import importlib.metadata
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.daily_structure.features import FEATURE_SETS, daily_features
from experiments.daily_structure.model import (
    CADENCE,
    CANDIDATES,
    SEED,
    WINDOW,
    forecast_block,
)
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import block_interval, reality_check, score
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.optimization import (
    directional_rows,
    paired_uncertainty,
    passes_gates,
)
from violet_nas_preview_gen.project import Project, code_digest, digest, now, write_json

PROJECT = Project()
ROOT = PROJECT.root
PREVIOUS = PROJECT.artifacts / "studies/6b3e1519fde443318bc7e60f7ef46711"
PROTOCOL_KEYS = (
    "market_path",
    "market_sha256",
    "development_start",
    "development_end",
    "holdout_start",
    "holdout_end",
    "bootstrap",
    "statistical_contract",
    "gates",
)


def read(path):
    return json.loads(path.read_text())


def sources():
    paths = sorted(Path(__file__).resolve().parent.glob("*.py"))
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def dependencies():
    return {
        k: importlib.metadata.version(k)
        for k in (
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "pyarrow",
            "threadpoolctl",
        )
    }


def register():
    previous = read(PREVIOUS / "protocol.json")
    if code_digest() != previous["legacy_code_sha256"]:
        raise ValueError("The original forecasting package changed")
    directory = PROJECT.artifacts / "studies" / uuid.uuid4().hex
    directory.mkdir()
    protocol = {key: previous[key] for key in PROTOCOL_KEYS}
    protocol.update(
        {
            "id": directory.name,
            "kind": "daily_structure_ablation",
            "registered_at": now(),
            "legacy_code_sha256": code_digest(),
            "source_sha256": sources(),
            "dependencies": dependencies(),
            "reference_experiment": PREVIOUS.name,
            "candidates": list(CANDIDATES),
            "features": FEATURE_SETS,
            "training": {
                "window": WINDOW,
                "cadence": CADENCE,
                "seed": SEED,
                "latest_mature": True,
                "post_calibration": False,
            },
            "duration": [1, 5],
            "prior_history_exposure": True,
            "selection": "Development gates, then lowest Brier per horizon. Compare six fixed arms on known history. No replacement or forward proof from exposed comparison.",
            "multi_candidate_validation": "Common circular blocks. Report all six arms per horizon; max-statistic diagnostic per horizon.",
            "scope": "daily vector, context/geometry increment, then Elliott hypothesis increment",
        }
    )
    protected = read(PREVIOUS / "protected-artifacts.json")
    protected.update(
        {
            str((PREVIOUS / name).relative_to(ROOT)): value
            for name, value in read(PREVIOUS / "delivery-manifest.json")[
                "files"
            ].items()
        }
    )
    protected[str((PREVIOUS / "delivery-manifest.json").relative_to(ROOT))] = digest(
        PREVIOUS / "delivery-manifest.json"
    )
    write_json(directory / "protected-artifacts.json", protected)
    write_json(directory / "protocol.json", protocol)
    write_json(
        directory / "protocol-seal.json",
        {"sha256": digest(directory / "protocol.json")},
    )
    shutil.copytree(
        Path(__file__).parent,
        directory / "source",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    write_json(
        ROOT / ".cache/daily-structure-location.json",
        {"study": str(directory.relative_to(ROOT))},
    )
    return directory


def verify_inputs(directory):
    protocol = read(directory / "protocol.json")
    if (
        digest(directory / "protocol.json")
        != read(directory / "protocol-seal.json")["sha256"]
    ):
        raise ValueError("Protocol changed")
    if (
        protocol["legacy_code_sha256"] != code_digest()
        or protocol["source_sha256"] != sources()
        or protocol["dependencies"] != dependencies()
    ):
        raise ValueError("Run environment changed")
    if digest(ROOT / protocol["market_path"]) != protocol["market_sha256"]:
        raise ValueError("Market changed")
    return protocol


def diagnose(market, features, start, end, target):
    """Fixed diagnostics describe original development history without feature selection."""
    rows = features.iloc[start : end + 1]
    corr = rows.drop(columns="eligible").corr(method="spearman")
    corr.to_csv(target / "feature-spearman.csv")
    groups = {}
    median_vol = features.volatility_20.rolling(252, min_periods=60).median()
    fixed_blocks = np.array_split(np.arange(start, end + 1), 4)
    for horizon in (1, 5):
        y = matured_labels(market, horizon)
        periods = []
        for block in fixed_blocks:
            sample = features.iloc[block]
            outcome = y.iloc[block]
            states = {}
            for trend in ("up", "down"):
                slow = (
                    sample.weekly_trend.ge(0)
                    if trend == "up"
                    else sample.weekly_trend.lt(0)
                )
                for pullback in ("up", "down"):
                    recent = (
                        sample.return_5.ge(0)
                        if pullback == "up"
                        else sample.return_5.lt(0)
                    )
                    good = slow & recent & outcome.notna() & outcome.ne(0)
                    states[f"weekly_{trend}_recent_{pullback}"] = {
                        "n": int(good.sum()),
                        "actual_down": int((good & outcome.lt(0)).sum()),
                    }
            for high in (True, False):
                state = sample.volatility_20.ge(median_vol.iloc[block]) == high
                for name in ("failed_high", "failed_low"):
                    good = state & sample[name].eq(1) & outcome.notna() & outcome.ne(0)
                    states[f"{name}_high_vol_{high}"] = {
                        "n": int(good.sum()),
                        "actual_down": int((good & outcome.lt(0)).sum()),
                    }
            periods.append(
                {
                    "from": market.date.iloc[block[0]],
                    "to": market.date.iloc[block[-1]],
                    "cells": states,
                }
            )
        groups[str(horizon)] = periods
    write_json(
        target / "diagnosis.json",
        {
            "conditional_counts_descriptive": groups,
            "coverage": rows.notna().mean().to_dict(),
            "confirmation_delay_quantiles_per_origin": {
                str(s): rows[f"{s}_confirmation_delay"]
                .quantile([0.1, 0.5, 0.9])
                .tolist()
                for s in range(3)
            },
            "sample_policy": "diagnostics only, no filtering or candidate revision",
        },
    )


def score_phase(directory, protocol, phase):
    target = directory / phase
    if target.exists():
        verify(target)
        return read(target / "summary.json")
    stage = directory / f".{phase}-{uuid.uuid4().hex}"
    stage.mkdir()
    market = pd.read_parquet(ROOT / protocol["market_path"])
    prefix = "development" if phase == "development" else "holdout"
    first = int(market.index[market.date.eq(protocol[f"{prefix}_start"])][0])
    last = int(market.index[market.date.eq(protocol[f"{prefix}_end"])][0])
    market = market.iloc[: last + 6]
    features = daily_features(market.iloc[: last + 1])
    if phase == "development":
        diagnose(market, features, first, last, stage)
    summary = {}
    for horizon in (1, 5):
        h_dir = stage / f"h{horizon}"
        h_dir.mkdir()
        old = PREVIOUS / phase / f"h{horizon}"
        verify(old)
        baseline = pd.read_parquet(old / "frequency-scored.parquet")
        always_up = pd.read_parquet(old / "always_up-scored.parquet")
        predictions = {}
        with threadpool_limits(limits=1):
            for candidate in CANDIDATES:
                result = forecast_block(
                    market.iloc[: last + 1],
                    features,
                    horizon,
                    candidate,
                    first,
                    first,
                    last,
                )
                if result.date.tolist() != baseline.date.tolist():
                    raise ValueError("Prediction origins changed")
                predictions[candidate] = result
                result.to_parquet(
                    h_dir / f"{candidate}-predictions.parquet", index=False
                )
                print(
                    f"{phase} h{horizon} {candidate} issued {len(result)}", flush=True
                )
        write_json(
            h_dir / "prediction-seal.json",
            {
                "sealed_at": now(),
                "files": {p.name: digest(p) for p in h_dir.glob("*.parquet")},
            },
        )
        reference = directional_rows(baseline)
        y = reference.realized_return.to_numpy() > 0
        reference_loss = (reference.p_up.to_numpy() - y) ** 2
        scores = {}
        losses = {}
        for candidate, result in predictions.items():
            metrics, frame = score(result, market, horizon)
            frame.to_parquet(h_dir / f"{candidate}-scored.parquet", index=False)
            uncertainty = paired_uncertainty(frame, baseline)
            metrics.update(
                uncertainty=uncertainty, coverage=len(result) / (last - first + 1)
            )
            metrics["passes_original_gates"] = passes_gates(metrics)
            metrics["accuracy_gain_vs_always_up_ci95"] = paired_uncertainty(
                frame, always_up
            )["accuracy_gain_vs_frequency_ci95"]
            metrics["daily_probability_minus_frequency"] = float(
                (frame.p_up - baseline.p_up).abs().mean()
            )
            p = directional_rows(frame).p_up.to_numpy()
            losses[candidate] = (p - y) ** 2
            scores[candidate] = metrics
        contrasts = {}
        for before, after in (
            ("basic-logistic", "context-logistic"),
            ("context-logistic", "wave-logistic"),
            ("basic-tree", "context-tree"),
            ("context-tree", "wave-tree"),
            ("basic-logistic", "basic-tree"),
            ("context-logistic", "context-tree"),
            ("wave-logistic", "wave-tree"),
        ):
            delta = losses[before] - losses[after]
            contrasts[f"{after}_vs_{before}"] = {
                "gain": float(delta.mean()),
                "ci95": block_interval(delta),
            }
        summary[str(horizon)] = {
            "scores": scores,
            "contrasts": contrasts,
            "baselines": {
                name: read(old / "summary.json")[name]["direction_diagnostics"]
                for name in ("frequency", "always_up")
            },
            "reality_check": reality_check(
                np.column_stack([reference_loss - v for v in losses.values()])
            ),
        }
    write_json(stage / "summary.json", summary)
    seal(stage)
    stage.rename(target)
    return summary


def run(directory):
    protocol = verify_inputs(directory)
    development = score_phase(directory, protocol, "development")
    selection = directory / "selection.json"
    if not selection.exists():
        choices = {}
        for h, result in development.items():
            qualified = {
                k: v["brier"]
                for k, v in result["scores"].items()
                if v["passes_original_gates"]
            }
            choices[h] = (
                min(qualified, key=lambda k: (qualified[k], k)) if qualified else None
            )
        write_json(
            selection,
            {
                "candidates": choices,
                "development_seal": digest(directory / "development/completion.json"),
            },
        )
    access = directory / "comparison-access.json"
    if not access.exists():
        write_json(access, {"opened_at": now(), "selection_sha256": digest(selection)})
    if read(access)["selection_sha256"] != digest(selection):
        raise ValueError("Development selection was changed")
    score_phase(directory, protocol, "comparison")
    protected = read(directory / "protected-artifacts.json")
    for path, checksum in protected.items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Original result changed: {path}")
    if not (directory / "verification.json").exists():
        write_json(
            directory / "verification.json",
            {
                "previous_files_verified": len(protected),
                "development_files_verified": verify(directory / "development"),
                "comparison_files_verified": verify(directory / "comparison"),
                "validation": "exposed_historical_comparison",
            },
        )
    print(directory, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    with PROJECT.lock("daily-structure"):
        directory = args.study.resolve() if args.study else register()
        print(f"Study {directory}", flush=True)
        run(directory)


if __name__ == "__main__":
    main()
