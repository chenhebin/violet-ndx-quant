"""Seal the matched downside-severity experiment before evaluating each phase."""
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from experiments import downside_severity as model
from experiments import return_distribution
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from scripts.diagnose_distribution_misses import STUDY as DISTRIBUTION, summarize
from violet_nas_preview_gen.evaluation import block_interval, reality_check, score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def evaluate(directory, market, phase, h, predictions):
    control = PREVIOUS / phase / f"h{h}"
    verify(control)
    frequency = pd.read_parquet(control / "frequency-scored.parquet")
    old = pd.read_parquet(DISTRIBUTION / phase / f"h{h}/signed_location-scored.parquet")
    result, scored, improvements = {}, {}, []
    for arm in model.ARMS:
        sample = predictions.loc[predictions.arm.eq(arm)].reset_index(drop=True)
        if not np.allclose(sample.p_up + sample.p_down, 1, rtol=0, atol=1e-14):
            raise ValueError("Inconsistent directional probabilities")
        metrics, frame = score(sample, market, h)
        for source in (old, frequency):
            if not frame.date.equals(source.date) or not frame.realized_return.equals(source.realized_return):
                raise ValueError("Forecast dates or outcome values differ")
        if not frame.return_scale.equals(old.return_scale):
            raise ValueError("Loss severity scale changed")
        frame.to_parquet(directory / f"{arm}-scored.parquet", index=False)
        metrics["coverage"] = len(frame) / len(frequency)
        metrics["uncertainty"] = paired_uncertainty(frame, frequency)
        metrics["original_gates"] = passes_gates(metrics)
        metrics["qualified"] = (metrics["original_gates"] and metrics["accuracy_gain_ci95"][0] > 0
                                and metrics["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0] > 0)
        metrics["loss_groups"] = summarize(frame)
        eligible = directional_rows(frame)
        y = eligible.realized_return.gt(0)
        loss = (eligible.p_up - y) ** 2
        improvements.append(((directional_rows(frequency).p_up - y) ** 2 - loss).to_numpy())
        if arm == "severity":
            large = model.label_classes(eligible.realized_return, eligible.return_scale) == model.LARGE
            error = (eligible.p_large - large) ** 2
            gain = (eligible.large_frequency - large) ** 2 - error
            metrics["tail"] = {"predicted_mean": float(eligible.p_large.mean()), "observed": float(large.mean()),
                               "brier": float(error.mean()), "gain_vs_tail_frequency": float(gain.mean()),
                               "brier_gain_ci95": block_interval(gain)}
        scored[arm] = frame
        result[arm] = metrics
    result["paired_training_contrasts"] = {
        baseline: paired_uncertainty(scored["severity"], compared)
        for baseline, compared in (("binary", scored["binary"]), ("shuffled", scored["shuffled"]),
                                  ("previous_distribution", old))}
    result["multiple_comparisons"] = reality_check(np.column_stack(improvements))
    return result


def replay(study, source, market, phase):
    dest = study / phase
    if dest.exists():
        verify(dest)
        return read(dest / "summary.json")
    prefix = "development" if phase == "development" else "holdout"
    first, last = (pd.Index(market.date).get_loc(source[f"{prefix}_{suffix}"]) for suffix in ("start", "end"))
    verify(DISTRIBUTION / phase)
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)
        summary = {}
        for h in (1, 5):
            dest_h = stage / f"h{h}"
            dest_h.mkdir()
            predictions = model.forecast(market.iloc[:last + 1], h, first, first, last)
            path = dest_h / "predictions.parquet"
            predictions.to_parquet(path, index=False)
            write_json(dest_h / "prediction-seal.json", {"sha256": digest(path), "at": now()})
            summary[str(h)] = evaluate(dest_h, market.iloc[:last + h + 1], phase, h, pd.read_parquet(path))
            print(f"{phase} h{h}: {len(predictions)} predictions", flush=True)
        write_json(stage / "summary.json", summary)
        seal(stage)
        stage.rename(dest)
    return summary


def run():
    source = verify_inputs(REFERENCE)
    helpers = [Path(return_distribution.__file__), ROOT / "scripts/diagnose_distribution_misses.py"]
    files = [Path(__file__), Path(model.__file__), *helpers]
    spec = {
        "source_protocol": digest(REFERENCE / "protocol.json"), "prior_distribution": digest(DISTRIBUTION / "protocol.json"),
        "market": source["market_sha256"], "features": model.COLUMNS, "arms": model.ARMS,
        "sources": {p.name: digest(p) for p in files},
        "contract": source["statistical_contract"], "bootstrap": source["bootstrap"], "gates": source["gates"],
        "design": "Same 14 features, training rows, median imputer, scaler, L2 logistic C=1, cadence 21 and window "
                  "1260. Exact flats are removed after window selection. Three-way softmax splits downside "
                  "at -log(1+R) >= max(origin ATR fraction,0.001)*sqrt(h); binary merges the two outcomes. "
                  "A same-capacity placebo permutes only downside severity labels in each training window. "
                  "Infer all original nonflat direction metrics at 0.5. Auxiliary major-loss Brier vs training-window "
                  "major-loss frequency and fixed trend/magnitude counts. Paired block intervals and per-horizon "
                  "max-statistic across the three arms. No retries with revised splits, weights or tuning. "
                  "Development gate including accuracy lower bounds against both baselines. Historical comparison exposed."
    }
    study = PROJECT.artifacts / "studies" / ("severity-training-" + content_digest(spec)[:16])
    with PROJECT.lock("severity-training"):
        if not study.exists():
            with tempfile.TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)
                for p in files:
                    shutil.copyfile(p, stage / p.name)
                write_json(stage / "protocol.json", {**spec, "at": now()})
                write_json(stage / "protocol-seal.json", {"sha256": digest(stage / "protocol.json")})
                stage.rename(study)
        if digest(study / "protocol.json") != read(study / "protocol-seal.json")["sha256"]:
            raise ValueError("Registration changed")
        if any(digest(study / p.name) != digest(p) for p in files):
            raise ValueError("Source changed")
        market = pd.read_parquet(ROOT / source["market_path"])
        development = replay(study, source, market, "development")
        access = study / "comparison-access.json"
        freeze = digest(study / "development/completion.json")
        if not access.exists():
            write_json(access, {"at": now(), "development_sha256": freeze, "qualified": {
                h: [a for a in model.ARMS if result[a]["qualified"]] for h, result in development.items()}})
        if read(access)["development_sha256"] != freeze:
            raise ValueError("Development changed after comparison access")
        replay(study, source, market, "comparison")
        for phase in ("development", "comparison"):
            verify(study / phase)
    return study


if __name__ == "__main__":
    print(run(), flush=True)

