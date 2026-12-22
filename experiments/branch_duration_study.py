"""Register, replay, then score one duration effect on the original price/wave path."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import branch_duration, trend_path, shared_close
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.shared_close_study import changes
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def evaluate(study, phase, source, vintages):
    target = study / phase
    if target.exists():
        verify(target)
        return read(target/"results.json")
    parent = PARENT / phase
    verify(parent)
    developer_period = phase == "development"
    period = "development" if developer_period else "holdout"
    filters = [("date","<",source["holdout_start"])] if developer_period else None
    market = pd.read_parquet(ROOT/source["market_path"], filters=filters)
    dates = pd.Index(market.date)
    start, end = (dates.get_loc(source[f"{period}_{key}"]) for key in ("start","end"))
    with TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)/"results"
        results = {}
        for h in (5, 1):
            folder = stage/f"h{h}"
            folder.mkdir(parents=True)
            records = branch_duration.forecast(market.iloc[:end+1], vintages, h, start, start, end)
            forecast_file = folder/"predictions.parquet"
            records.to_parquet(forecast_file, index=False)
            write_json(folder/"prediction-seal.json", dict(at=now(), sha256=digest(forecast_file)))
            metrics, scored = score(pd.read_parquet(forecast_file), market.iloc[:end+h+1], h)
            frequency_dir = PREVIOUS/phase/f"h{h}"
            verify(frequency_dir)
            for arm, path in (("frequency", frequency_dir/"frequency-scored.parquet"),
                              ("wave", parent/f"h{h}/wave-scored.parquet"),
                              ("options", parent/f"h{h}/options-scored.parquet")):
                base = pd.read_parquet(path)
                if not base.date.equals(scored.date) or not base.realized_return.equals(scored.realized_return):
                    raise ValueError("Changed prediction dates or labels")
                metrics[arm] = paired_uncertainty(scored, base)
                if arm == "wave":
                    np.testing.assert_allclose(scored.parent_p_up, base.p_up, rtol=0, atol=2e-14)
                    actual, previous = directional_rows(scored), directional_rows(base)
                    metrics["changes"] = changes(actual, previous)
                    metrics["by_trend"] = {name:changes(group, previous.loc[group.index])
                                            for name,group in actual.groupby("trend")}
            metrics["coverage"] = len(records)/(end-start+1)
            metrics["uncertainty"] = metrics["frequency"]
            metrics["qualified"] = bool(passes_gates(metrics) and metrics["accuracy_gain_ci95"][0]>0 and
                metrics["frequency"]["accuracy_gain_vs_frequency_ci95"][0]>0 and
                metrics["wave"]["brier_improvement_ci95"][0]>0)
            scored.to_parquet(folder/"scored.parquet", index=False)
            results[str(h)] = metrics
        write_json(stage/"results.json", results)
        seal(stage)
        stage.rename(target)
    return results


def run():
    source = verify_inputs(REFERENCE)
    parent = read(PARENT/"protocol.json")
    archive = ROOT/parent["options_snapshot"]
    verify(archive)
    if (digest(archive/"completion.json") != parent["option_manifest"] or
        digest(PARENT/"protocol.json") != read(PARENT/"protocol-seal.json")["sha256"] or
        digest(trend_path.__file__) != parent["source_files"]["trend_path.py"]):
        raise ValueError("Parent inputs changed")
    files = [Path(__file__), Path(branch_duration.__file__), Path(shared_close.__file__),
             ROOT/"experiments/failed_high.py", ROOT/"experiments/shared_close_study.py"]
    spec = dict(code={p.name:digest(p) for p in files}, parent=digest(PARENT/"protocol.json"),
                reference=digest(REFERENCE/"protocol.json"), gates=source["gates"],
                rule="Fixed consecutive age of exact trend/price/wave state. Reset on segment change or "
                "ineligible row. Log(age) centered within each state on last 1260 mature training origins. "
                "Fit one duration slope per rising/falling trend using fixed C=1 with state intercepts; "
                "flat trend or unseen state inherits parent. Tilt only direction weight preserving flat mass. "
                "One candidate. Original dates, refit cadence, 0.5 cutoff and gates. Primary h5, secondary h1. "
                "Access already-exposed comparison only if both dev horizons qualify including positive "
                "Brier interval against wave parent. No source of order flow assumed.")
    study = PROJECT.artifacts/"studies"/("branch-duration-"+content_digest(spec)[:16])
    with PROJECT.lock("branch-duration"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)/"registered"
                write_json(stage/"protocol.json", dict(spec, registered_at=now()))
                for file in files:
                    (stage/file.name).write_bytes(file.read_bytes())
                seal(stage, "registration.json")
                stage.rename(study)
        verify(study, "registration.json")
        vintages = pd.read_parquet(archive/"vintages.parquet")
        dev = evaluate(study, "development", source, vintages)
        if all(x["qualified"] for x in dev.values()):
            evaluate(study, "comparison", source, vintages)
    return study


if __name__ == "__main__":
    print(run())
