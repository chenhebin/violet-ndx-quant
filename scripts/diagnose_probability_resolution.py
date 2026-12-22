"""Decompose existing exposed-history Brier losses without changing forecasts."""

import json
from importlib.metadata import version
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from experiments.v0_4.run import verify
from violet_nas_preview_gen.evaluation import direction_diagnostics
from violet_nas_preview_gen.optimization import directional_rows
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json

PROJECT = Project()
STUDIES = PROJECT.artifacts / "studies"
MECHANISM = STUDIES / "6b3e1519fde443318bc7e60f7ef46711"
DAILY = STUDIES / "9047167be2a04abab817e3d2a7fcbf7e"
VIX = STUDIES / "cb8136ca5af446af97865e88907e3bbc"
RATES = STUDIES / "rates-6b43aeaa4f22390a"


def decompose(actual, probability):
    """CORP decomposition is a descriptive fit to already known outcomes."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(probability, dtype=float)
    if (
        y.ndim != 1
        or y.shape != p.shape
        or not len(y)
        or not np.isin(y, [0.0, 1.0]).all()
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Expected aligned binary outcomes and finite probabilities")
    fitted = IsotonicRegression(increasing=True).fit_transform(p, y)
    original = float(np.mean((p - y) ** 2))
    recalibrated = float(np.mean((fitted - y) ** 2))
    uncertainty = float(y.mean() * (1 - y.mean()))
    return {
        "original_brier": original,
        "same_sample_isotonic_brier": recalibrated,
        "miscalibration": original - recalibrated,
        "discrimination": uncertainty - recalibrated,
        "uncertainty": uncertainty,
        "mean_probability": float(p.mean()),
        "actual_up_fraction": float(y.mean()),
        "mean_probability_bias": float(p.mean() - y.mean()),
        "probability_std": float(p.std()),
    }


def summarize(frame):
    rows = directional_rows(frame)
    actual = rows.realized_return.to_numpy() > 0
    probability = rows.p_up.to_numpy()
    return {
        **decompose(actual, probability),
        "direction": direction_diagnostics(actual, probability),
    }


def source_paths(phase, horizon):
    suffix = f"{phase}/h{horizon}"
    return {
        **{
            f"mechanism-{name}": MECHANISM / suffix / f"{name}-scored.parquet"
            for name in ("A", "B", "C", "D", "E", "frequency")
        },
        **{
            name: DAILY / suffix / f"{name}-scored.parquet"
            for name in (
                "basic-logistic",
                "basic-tree",
                "context-logistic",
                "context-tree",
                "wave-logistic",
                "wave-tree",
            )
        },
        "vix-logistic": VIX / suffix / "vix-scored.parquet",
        "rates-logistic": RATES / suffix / "rates-scored.parquet",
    }


def run():
    sealed_files = 0
    for phase in ("development", "comparison"):
        for study in (DAILY, VIX, RATES):
            sealed_files += verify(study / phase)
        for horizon in (1, 5):
            sealed_files += verify(MECHANISM / phase / f"h{horizon}")
    paths = {
        str(p.relative_to(PROJECT.root)): digest(p)
        for phase in ("development", "comparison")
        for horizon in (1, 5)
        for p in source_paths(phase, horizon).values()
    }
    inputs = {
        "files": paths,
        "script_sha256": digest(Path(__file__)),
        "scikit_learn": version("scikit-learn"),
        "meaning": "Known-outcome diagnostic. Same-sample isotonic fit is optimistic and cannot be used as out-of-sample performance or a deployable forecast.",
        "unchanged_primary_contract": "Same original origins, horizons, exact-zero exclusion, targets, probabilities and 0.5 direction threshold.",
        "method": "https://arxiv.org/abs/2008.03033",
    }
    directory = PROJECT.artifacts / "diagnostics" / (
        "probability-resolution-" + content_digest(inputs)[:16]
    )
    with PROJECT.lock("probability-resolution"):
        if directory.exists():
            expected = json.loads((directory / "seal.json").read_text())
            if any(digest(directory / f) != checksum for f, checksum in expected.items()):
                raise ValueError("Diagnostic archive changed")
            return directory
        results = {}
        for phase in ("development", "comparison"):
            results[phase] = {}
            for horizon in (1, 5):
                sources = source_paths(phase, horizon)
                reference = pd.read_parquet(sources["mechanism-frequency"])
                frames = {}
                for name, path in sources.items():
                    frame = pd.read_parquet(path)
                    if not frame.date.equals(reference.date) or not np.array_equal(
                        frame.realized_return, reference.realized_return, equal_nan=True
                    ):
                        raise ValueError("Diagnostic origins or labels differ")
                    quarters = np.array_split(np.arange(len(frame)), 4)
                    frames[name] = {
                        "full": summarize(frame),
                        "chronological_quarters": [
                            summarize(frame.iloc[index]) for index in quarters
                        ],
                    }
                results[phase][str(horizon)] = frames
        if any(digest(PROJECT.root / p) != checksum for p, checksum in paths.items()):
            raise ValueError("An original experiment changed")
        directory.mkdir(parents=True)
        write_json(directory / "inputs.json", inputs)
        write_json(
            directory / "summary.json",
            {
                "created_at": now(),
                "original_files_verified": len(paths),
                "sealed_files_verified": sealed_files,
                "results": results,
            },
        )
        shutil.copyfile(__file__, directory / "source.py")
        write_json(
            directory / "seal.json",
            {name: digest(directory / name) for name in ("inputs.json", "summary.json", "source.py")},
        )
        return directory


if __name__ == "__main__":
    print(run())
