"""Register and replay the staged trend-continuation model and explain one archived origin."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from experiments import option_vintages, trend_path
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from scripts.diagnose_distribution_misses import summarize
from violet_nas_preview_gen.evaluation import reality_check, score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def evaluate(folder, market, phase, h, predictions):
    old = PREVIOUS / phase / f"h{h}"
    verify(old)
    frequency = pd.read_parquet(old / "frequency-scored.parquet")
    prior_artifact = PROJECT.artifacts/"studies/severity-training-458cd7797b54700b"/phase
    verify(prior_artifact)
    binary = pd.read_parquet(prior_artifact/f"h{h}/binary-scored.parquet")
    result, improvements = {}, []
    previous = None
    for arm in trend_path.STAGES:
        sample = predictions[predictions.stage.eq(arm)].reset_index(drop=True)
        metrics, frame = score(sample, market, h)
        for ref in (frequency, binary):
            if not frame.date.equals(ref.date) or not frame.realized_return.equals(ref.realized_return):
                raise ValueError("Original eligibility or labels changed")
        if arm == "prior" and not np.allclose(frame.p_up, binary.prior_up, rtol=0, atol=1e-12):
            raise ValueError("Mature training frequency did not reproduce")
        metrics["coverage"] = len(frame) / len(frequency)
        metrics["uncertainty"] = paired_uncertainty(frame, frequency)
        metrics["qualified"] = (passes_gates(metrics) and metrics["accuracy_gain_ci95"][0] > 0 and
                                metrics["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0] > 0)
        metrics["applied_origins"] = int(frame.applied.sum())
        metrics["loss_groups"] = summarize(frame)
        actual = directional_rows(frame)
        y = actual.realized_return > 0
        improvements.append(((directional_rows(frequency).p_up-y)**2 - (actual.p_up-y)**2).to_numpy())
        if previous is not None:
            before = directional_rows(previous)
            if not np.array_equal(frame.p_up[~frame.applied], previous.p_up[~frame.applied]):
                raise ValueError("Unsupported branch changed its parent probability")
            metrics["vs_parent"] = paired_uncertainty(frame, previous)
            before_right = before.p_up.ge(.5).eq(y)
            after_right = actual.p_up.ge(.5).eq(y)
            metrics["direction_corrections"] = int((after_right & ~before_right).sum())
            metrics["new_errors"] = int((before_right & ~after_right).sum())
        if arm == "options":
            metrics["vs_binary"] = paired_uncertainty(frame, binary)
        result[arm] = metrics
        previous = frame
        frame.to_parquet(folder/f"{arm}-scored.parquet", index=False)
    result["multiple_comparisons"] = reality_check(np.column_stack(improvements))
    return result


def phase_run(study, source, market, vintages, phase):
    dest = study/phase
    if dest.exists():
        verify(dest)
        return read(dest/"summary.json")
    key = "development" if phase == "development" else "holdout"
    first, last = (pd.Index(market.date).get_loc(source[f"{key}_{x}"]) for x in ("start","end"))
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        staged = Path(tmp)
        results = {}
        for h in (1, 5):
            directory = staged/f"h{h}"
            directory.mkdir()
            forecasts = trend_path.forecast(market.iloc[:last+1], vintages, h, first, first, last)
            path = directory/"predictions.parquet"
            forecasts.to_parquet(path, index=False)
            write_json(directory/"prediction-seal.json", {"sha256":digest(path), "at":now()})
            results[str(h)] = evaluate(directory, market.iloc[:last+h+1], phase, h, pd.read_parquet(path))
            print(f"{phase} h{h}: {len(forecasts)} stage forecasts", flush=True)
        write_json(staged/"summary.json", results)
        seal(staged)
        staged.rename(dest)
    return results


def run():
    source = verify_inputs(REFERENCE)
    archive = option_vintages.run()
    files = [Path(__file__), Path(trend_path.__file__), Path(option_vintages.__file__),
             ROOT/"scripts/diagnose_distribution_misses.py"]
    spec = {
        "reference":digest(REFERENCE/"protocol.json"), "market":source["market_sha256"],
        "source_files":{p.name:digest(p) for p in files}, "stages":trend_path.STAGES,
        "options_snapshot":str(archive.relative_to(ROOT)), "option_manifest":digest(archive/"completion.json"),
        "gates":source["gates"], "contract":source["statistical_contract"], "bootstrap":source["bootstrap"],
        "design":"Ordered pathway: mature frequency, 20-day trend, five-day pullback/prior-channel breach, "
                 "confirmed two-ATR counter-structure or supportive breakout, counter-session volume pressure, "
                 "prior-vintage relative option repricing. Volume and options only in contested states. "
                 "Each observed child mixes its empirical standardized return distribution with 63 parent pseudo-observations. "
                 "Unavailable/ambiguous wave, neutral trend branches, unavailable auxiliaries and unseen states inherit parent. "
                 "Probability of direction given nonflat; unconditional 10/50/90 percentiles. 1260 mature observations, "
                 "21-origin refit. No search. Report all stages on common dates, paired directional flips, interval scores, "
                 "paired block uncertainty vs parent and registered frequency. Advancement needs original gates and "
                 "positive accuracy lower bounds vs original two baselines. To recommend a new auxiliary layer, "
                 "also require positive lower bound for its development Brier gain vs parent. Historical comparison exposed."
    }
    study = PROJECT.artifacts/"studies"/("trend-path-"+content_digest(spec)[:16])
    with PROJECT.lock("trend-path-study"):
        if not study.exists():
            with tempfile.TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)
                for p in files:
                    shutil.copyfile(p, stage/p.name)
                write_json(stage/"protocol.json", {**spec, "registered_at":now()})
                write_json(stage/"protocol-seal.json", {"sha256":digest(stage/"protocol.json")})
                stage.rename(study)
        if digest(study/"protocol.json") != read(study/"protocol-seal.json")["sha256"]:
            raise ValueError("Changed protocol")
        if any(digest(study/p.name) != digest(p) for p in files):
            raise ValueError("Changed registered source")
        market = pd.read_parquet(ROOT/source["market_path"])
        vintages = pd.read_parquet(archive/"vintages.parquet")
        dev = phase_run(study, source, market, vintages, "development")
        access = study/"comparison-access.json"
        freeze = digest(study/"development/completion.json")
        if not access.exists():
            write_json(access, {"at":now(), "development_sha256":freeze, "qualified":{
                h:[arm for arm in trend_path.STAGES if result[arm]["qualified"]] for h,result in dev.items()},
                "auxiliary_evidence":{h:[a for a in ("wave","volume","options") if
                result[a]["vs_parent"]["brier_improvement_ci95"][0] > 0] for h,result in dev.items()}})
        if read(access)["development_sha256"] != freeze:
            raise ValueError("Changed development results")
        phase_run(study, source, market, vintages, "comparison")
        for phase in ("development","comparison"):
            verify(study/phase)
    return study


def explain(study, when):
    """Replay the exact historical fit and show the probability change from every branch."""
    stamp = pd.Timestamp(when)
    if stamp.tzinfo is None:
        raise ValueError("Supply a timestamp with its timezone")
    if digest(study/"protocol.json") != read(study/"protocol-seal.json")["sha256"]:
        raise ValueError("Changed protocol")
    spec = read(study/"protocol.json")
    for name, expected in spec["source_files"].items():
        if digest(study/name) != expected:
            raise ValueError("Changed study source")
    if digest(Path(trend_path.__file__)) != spec["source_files"]["trend_path.py"] or digest(Path(option_vintages.__file__)) != spec["source_files"]["option_vintages.py"]:
        raise ValueError("Forecast implementation differs from the study")
    source = verify_inputs(REFERENCE)
    archive = ROOT/spec["options_snapshot"]
    verify(archive)
    if digest(archive/"completion.json") != spec["option_manifest"]:
        raise ValueError("Changed options archive")
    market = pd.read_parquet(ROOT/source["market_path"])
    market = market[pd.to_datetime(market.available_at,utc=True).le(stamp)].reset_index(drop=True)
    if market.empty:
        raise ValueError("Timestamp precedes archive")
    date = market.date.iat[-1]
    key = next((k for k in ("development","holdout") if source[k+"_start"] <= date <= source[k+"_end"]), None)
    if key is None:
        raise ValueError("Origin outside registered replay windows")
    anchor = pd.Index(market.date).get_loc(source[key+"_start"])
    vintages = pd.read_parquet(archive/"vintages.parquet")
    out = {}
    for h in (1,5):
        sample = trend_path.forecast(market, vintages, h, anchor, len(market)-1, len(market)-1)
        phase = "development" if key == "development" else "comparison"
        verify(study/phase)
        archived = pd.read_parquet(study/phase/f"h{h}/predictions.parquet", filters=[("date","=",date)])
        pd.testing.assert_frame_equal(sample.reset_index(drop=True), archived.reset_index(drop=True), check_dtype=False)
        out[h] = json.loads(sample.to_json(orient="records", double_precision=12))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--as-of")
    args = parser.parse_args()
    if bool(args.as_of) != bool(args.study):
        parser.error("Supply both --study and --as-of to explain one origin")
    print(json.dumps(explain(args.study, args.as_of), ensure_ascii=False, indent=2) if args.study else run())

