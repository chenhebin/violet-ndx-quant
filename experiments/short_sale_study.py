"""Development replay of a single public FINRA signal, with a frozen wave-only control."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import finra_qqq, short_sale_model, shared_close, trend_path
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.shared_close_study import changes
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def evaluate(study, source, data, vintages):
    target = study/"development"
    if target.exists():
        verify(target)
        return read(target/"results.json")
    parent = PARENT/"development"
    verify(parent)
    market = pd.read_parquet(ROOT/source["market_path"], filters=[("date","<",source["holdout_start"])])
    start,end = (pd.Index(market.date).get_loc(source["development_"+key]) for key in ("start","end"))
    results = {}
    with TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)/"phase"
        for h in (5,1):
            folder = stage/f"h{h}"
            folder.mkdir(parents=True)
            records = short_sale_model.forecast(market.iloc[:end+1],vintages,data,h,start,start,end)
            path = folder/"predictions.parquet"
            records.to_parquet(path,index=False)
            write_json(folder/"prediction-seal.json", dict(sha256=digest(path),at=now()))
            metrics,scored = score(pd.read_parquet(path),market.iloc[:end+h+1],h)
            baseline = PREVIOUS/"development"/f"h{h}"
            verify(baseline)
            for arm,control_path in (("frequency",baseline/"frequency-scored.parquet"),
                                     ("wave",parent/f"h{h}/wave-scored.parquet"),
                                     ("full_path",parent/f"h{h}/options-scored.parquet")):
                control = pd.read_parquet(control_path)
                if not scored.date.equals(control.date) or not scored.realized_return.equals(control.realized_return):
                    raise ValueError("Changed prediction calendar or labels")
                metrics[arm] = paired_uncertainty(scored,control)
                if arm == "wave":
                    np.testing.assert_allclose(scored.parent_p_up,control.p_up,atol=2e-14,rtol=0)
                    fallback = ~scored.applied
                    cols = ["p_up","p_down","q10_return","q50_return","q90_return"]
                    np.testing.assert_allclose(scored.loc[fallback,cols],control.loc[fallback,cols],atol=2e-14,rtol=0)
                    actual,old = directional_rows(scored),directional_rows(control)
                    metrics["changes"] = changes(actual,old)
                    metrics["by_trend"] = {t:changes(g,old.loc[g.index]) for t,g in actual.groupby("trend")}
                    metrics["applied_changes"] = changes(actual[actual.applied],old.loc[actual[actual.applied].index])
            metrics["coverage"] = len(records)/(end-start+1)
            metrics["input_present"] = int(records.signal.notna().sum())
            metrics["applied"] = int(records.applied.sum())
            metrics["uncertainty"] = metrics["frequency"]
            metrics["qualified"] = bool(passes_gates(metrics) and metrics["accuracy_gain_ci95"][0]>0 and
                metrics["frequency"]["accuracy_gain_vs_frequency_ci95"][0]>0 and
                metrics["wave"]["brier_improvement_ci95"][0]>0)
            metrics["applied_years"] = records[records.applied].date.str[:4].value_counts().sort_index().to_dict()
            scored.to_parquet(folder/"scored.parquet",index=False)
            results[str(h)] = metrics
        write_json(stage/"results.json",results)
        seal(stage)
        stage.rename(target)
    return results


def run(snapshot):
    verify(snapshot)
    source = verify_inputs(REFERENCE)
    parent = read(PARENT/"protocol.json")
    archive = ROOT/parent["options_snapshot"]
    verify(archive)
    if (digest(archive/"completion.json")!=parent["option_manifest"] or
        digest(PARENT/"protocol.json")!=read(PARENT/"protocol-seal.json")["sha256"] or
        digest(trend_path.__file__)!=parent["source_files"]["trend_path.py"]):
        raise ValueError("Changed parent data or code")
    files = [Path(__file__),Path(short_sale_model.__file__),Path(finra_qqq.__file__),
             Path(shared_close.__file__),ROOT/"experiments/failed_high.py",ROOT/"experiments/shared_close_study.py"]
    spec = dict(sources={f.name:digest(f) for f in files}, reference=digest(REFERENCE/"protocol.json"),
        parent=digest(PARENT/"protocol.json"), snapshot=str(snapshot.relative_to(ROOT)),
        snapshot_seal=digest(snapshot/"completion.json"), gates=source["gates"],
        rule="Training and scoring only in development; one candidate. Previous exact NQ session QQQ "
        "FINRA consolidated ShortVolume/TotalVolume minus the prior 20 equity-session mean, units of "
        "0.10. Require every input original schedule 18:00 NY and HTTP Last-Modified <= cutoff. "
        "Within trend/price/wave centered predictor, one signed L2 slope C=1 on mature nonflat outcomes "
        "in last 1260 original training origins; refit every 21 origins. No abstention or threshold change. "
        "Unseen state or unavailable data inherits wave distribution. Report full universe and attributable "
        "flips. Primary 5d, secondary 1d. Grade against original gates and positive paired Brier vs wave. "
        "Archive-based research; HTTP modification time does not establish historic local receipt.")
    study = PROJECT.artifacts/"studies"/("finra-short-"+content_digest(spec)[:16])
    with PROJECT.lock("finra-qqq-study"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)/"registered"
                write_json(stage/"protocol.json",dict(spec,registered_at=now()))
                for f in files:
                    (stage/f.name).write_bytes(f.read_bytes())
                seal(stage,"registration.json")
                stage.rename(study)
        verify(study,"registration.json")
        evaluate(study,source,pd.read_parquet(snapshot/"daily.parquet"),pd.read_parquet(archive/"vintages.parquet"))
    return study


if __name__=="__main__":
    print(run(finra_qqq.snapshot()))
