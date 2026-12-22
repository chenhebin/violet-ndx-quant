"""Register the distribution experiment, archive forecasts, then score the original dates."""

from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from experiments import return_distribution
from experiments.daily_structure.run import PROJECT, PREVIOUS, ROOT, read, verify_inputs
from experiments.return_distribution import ARMS, forecast
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import block_interval, reality_check, score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

REFERENCE = PROJECT.artifacts / "studies/9047167be2a04abab817e3d2a7fcbf7e"
ORIGINAL = PROJECT.artifacts / "studies/4a48775dac954dabbac4fc7d3dac0acd"


def interval_loss(frame):
    mature = frame.dropna(subset=["realized_return"]).set_index("date")
    y, lo, hi = mature.realized_return, mature.q10_return, mature.q90_return
    return hi-lo + 10*((lo-y).clip(lower=0) + (y-hi).clip(lower=0))


def evaluate(directory, phase, horizon, predictions, market):
    old = PREVIOUS / phase / f"h{horizon}"
    verify(old)
    baseline = pd.read_parquet(old / "frequency-scored.parquet")
    original, = (ORIGINAL / phase / f"h{horizon}").glob("basic-frequency-*")
    verify(original)
    old_range = pd.read_parquet(original / "scored.parquet")
    errors = {}
    interval_errors = {}
    results = {}
    for arm, sample in predictions.groupby("arm"):
        metrics, frame = score(sample, market, horizon)
        for reference in (baseline, old_range):
            if not frame.date.equals(reference.date) or not frame.realized_return.equals(reference.realized_return):
                raise ValueError("Original origins or outcomes changed")
        metrics["coverage"] = len(frame)/len(baseline)
        metrics["uncertainty"] = paired_uncertainty(frame, baseline)
        metrics["passes_original_gates"] = passes_gates(metrics)
        metrics["qualified"] = (metrics["passes_original_gates"] and metrics["accuracy_gain_ci95"][0] > 0
                                and metrics["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0] > 0)
        actual = directional_rows(frame)
        y = actual.realized_return.gt(0)
        errors[arm] = (directional_rows(baseline).p_up - y)**2 - (actual.p_up - y)**2
        frame.to_parquet(directory / (arm+"-scored.parquet"), index=False)
        interval_errors[arm] = interval_loss(frame)
        results[arm] = metrics
    for arm, loss in interval_errors.items():
        controls = {"recent_history": interval_errors["recent_history"]}
        if "q10_return" in old_range and old_range.q10_return.notna().all():
            controls["original_frequency_interval"] = interval_loss(old_range)
        for name, control in controls.items():
            if not control.index.equals(loss.index):
                raise ValueError("Interval scoring dates changed")
            gain = control - loss
            results[arm].setdefault("interval_contrasts", {})[name] = {
                "mean_gain": float(gain.mean()), "ci95": block_interval(gain),
                "control_score": float(control.mean())}
    results["multiple_comparisons"] = reality_check(np.column_stack([errors[a] for a in ARMS]))
    return results


def phase_run(study, source, market, phase):
    dest = study / phase
    if dest.exists():
        verify(dest)
        return read(dest / "summary.json")
    prefix = "development" if phase == "development" else "holdout"
    first, last = (pd.Index(market.date).get_loc(source[f"{prefix}_{suffix}"]) for suffix in ("start", "end"))
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)
        results = {}
        for h in (1, 5):
            directory = stage / f"h{h}"
            directory.mkdir()
            predictions = forecast(market.iloc[:last+1], h, first, first, last)
            path = directory / "predictions.parquet"
            predictions.to_parquet(path, index=False)
            write_json(directory / "prediction-seal.json", {"sha256": digest(path), "at": now()})
            results[str(h)] = evaluate(directory, phase, h, pd.read_parquet(path), market.iloc[:last+h+1])
            print(f"{phase} h{h}: {len(predictions)} predictions scored", flush=True)
        write_json(stage / "summary.json", results)
        seal(stage)
        stage.rename(dest)
    return results


def run():
    source = verify_inputs(REFERENCE)
    files = [Path(__file__), Path(return_distribution.__file__)]
    protocol = {
        "reference": digest(REFERENCE / "protocol.json"), "market": source["market_sha256"],
        "contract": source["statistical_contract"], "bootstrap": source["bootstrap"], "gates": source["gates"],
        "dates": {k: source[k] for k in ("development_start", "development_end", "holdout_start", "holdout_end")},
        "arms": ARMS, "sources": {p.name: digest(p) for p in files},
        "methods": "Scaled log returns with trailing ATR14 and sqrt(h). Empirical 1260 or 231 mature labels. "
                   "Ridge conditional nonflat location on BASIC, then signed 20-session energy plus 5-day momentum interaction. "
                   "231 genuinely out-of-sample residual origins and flat mass from the same outcomes. "
                   "1260 eligible mature training observations, refit every 21, ridge penalty 126. No tuning.",
        "selection": "Assess all original direction gates and positive paired accuracy lower bounds against both "
                     "controls on development. Descriptive only on previously exposed comparison. "
                     "Report common-block max-statistic per horizon, interval coverage, paired interval score "
                     "vs recent empirical distribution and original stored frequency intervals when available.",
    }
    study = PROJECT.artifacts / "studies" / ("return-distribution-" + content_digest(protocol)[:16])
    with PROJECT.lock("return-distribution-study"):
        if not study.exists():
            with tempfile.TemporaryDirectory(dir=study.parent) as tmp:
                staged = Path(tmp)
                for file in files:
                    shutil.copyfile(file, staged / file.name)
                write_json(staged / "protocol.json", {**protocol, "at": now()})
                write_json(staged / "protocol-seal.json", {"sha256": digest(staged / "protocol.json")})
                staged.rename(study)
        if read(study / "protocol-seal.json")["sha256"] != digest(study / "protocol.json"):
            raise ValueError("Registration changed")
        for file in files:
            if digest(study / file.name) != digest(file):
                raise ValueError("Registered source changed")
        market = pd.read_parquet(ROOT / source["market_path"])
        dev = phase_run(study, source, market, "development")
        access = study / "comparison-access.json"
        frozen = digest(study / "development/completion.json")
        if not access.exists():
            write_json(access, {"at": now(), "development_sha256": frozen, "qualified": {
                h: [a for a in ARMS if results[a]["qualified"]] for h, results in dev.items()}})
        if read(access)["development_sha256"] != frozen:
            raise ValueError("Development seal mismatch")
        phase_run(study, source, market, "comparison")
        for name in ("development", "comparison"):
            verify(study / name)
    return study


if __name__ == "__main__":
    print(run(), flush=True)

