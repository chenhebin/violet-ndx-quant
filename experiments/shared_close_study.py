"""Register and evaluate the same bearish pressure measurement across both trend backgrounds."""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import shared_close, trend_path
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def changes(actual,old):
    down = actual.realized_return.lt(0)
    call = actual.p_up.lt(.5)
    prior = old.p_up.lt(.5)
    return dict(n=len(actual),actual_down=int(down.sum()),
                repaired_down=int((down & call & ~prior).sum()),lost_down=int((down & ~call & prior).sum()),
                new_false_down=int((~down & call & ~prior).sum()),removed_false_down=int((~down & ~call & prior).sum()),
                brier_gain=float((((old.p_down-down)**2)-((actual.p_down-down)**2)).mean()))


def phase(study, source, name, vintages):
    dest = study/name
    if dest.exists():
        verify(dest)
        return read(dest/"results.json")
    verify(PARENT/name)
    dev = name=="development"
    filters = [("date","<",source["holdout_start"])] if dev else None
    m = pd.read_parquet(ROOT/source["market_path"],filters=filters)
    key = "development" if dev else "holdout"
    start,end = [pd.Index(m.date).get_loc(source[f"{key}_{s}"]) for s in ("start","end")]
    out = {}
    with TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)/"results"
        for h in (1,5):
            folder = stage/f"h{h}"
            folder.mkdir(parents=True)
            path = folder/"predictions.parquet"
            shared_close.forecast(m.iloc[:end+1],vintages,h,start,start,end).to_parquet(path,index=False)
            write_json(folder/"prediction-seal.json",dict(at=now(),sha256=digest(path)))
            metrics,scored = score(pd.read_parquet(path),m.iloc[:end+h+1],h)
            previous = PARENT/name/f"h{h}"
            baseline = PREVIOUS/name/f"h{h}"
            verify(baseline)
            for arm,reference in (("frequency",baseline/"frequency-scored.parquet"),("price",previous/"price-scored.parquet"),
                                  ("options",previous/"options-scored.parquet")):
                control = pd.read_parquet(reference)
                if not scored.date.equals(control.date) or not scored.realized_return.equals(control.realized_return):
                    raise ValueError("Evaluation dates or labels changed")
                metrics[arm] = paired_uncertainty(scored,control)
                if arm=="price":
                    np.testing.assert_allclose(control.p_up,scored.parent_p_up,rtol=0,atol=2e-14)
                    actual,old = directional_rows(scored),directional_rows(control)
                    metrics["by_trend"]={trend:changes(group,old.loc[group.index]) for trend,group in actual.groupby("trend")}
                    metrics["full_change"]=changes(actual,old)
            fits = scored.drop_duplicates("fit_date").slope
            metrics["fits"]=len(fits)
            metrics["positive_slopes"]=int(fits.gt(0).sum())
            metrics["median_slope"]=float(fits.median())
            metrics["coverage"]=len(scored)/len(control)
            metrics["uncertainty"]=metrics["frequency"]
            metrics["qualified"]=bool(passes_gates(metrics) and metrics["accuracy_gain_ci95"][0]>0 and
                metrics["frequency"]["accuracy_gain_vs_frequency_ci95"][0]>0 and metrics["price"]["brier_improvement_ci95"][0]>0)
            scored.to_parquet(folder/"scored.parquet",index=False)
            out[str(h)]=metrics
        write_json(stage/"results.json",out)
        seal(stage)
        stage.rename(dest)
    return out


def run():
    source = verify_inputs(REFERENCE)
    parent = read(PARENT/"protocol.json")
    archive = ROOT/parent["options_snapshot"]
    verify(archive)
    if (digest(PARENT/"protocol.json")!=read(PARENT/"protocol-seal.json")["sha256"]
            or digest(archive/"completion.json")!=parent["option_manifest"]
            or digest(trend_path.__file__)!=parent["source_files"]["trend_path.py"]):
        raise ValueError("Changed parent study or data")
    files = [Path(__file__),Path(shared_close.__file__),ROOT/"experiments/failed_high.py"]
    spec = dict(code={p.name:digest(p) for p in files},parent=digest(PARENT/"protocol.json"),
                reference=digest(REFERENCE/"protocol.json"),gates=source["gates"],
                rule="Keep original trend/price distribution. Add one slope shared by all price states for "
                "settlement location versus previous same-segment daily range, +1 at/below low, -1 at/above high. "
                "Fit binary direction on nonflat mature outcomes, within-state centered signal and separate one-hot "
                "state intercepts, all coefficients L2 C=1, fixed. Add only the shared slope contribution to core odds. "
                "Reweight each sign preserving flat mass and conditional magnitude distribution. Missing or unseen "
                "state: inherit core. Primary 5 sessions, secondary 1. Attribute flips by trend. No tuning. "
                "Run exposed comparison only if both horizons pass original gates and positive paired Brier CI vs price.")
    study=PROJECT.artifacts/"studies"/("shared-close-"+content_digest(spec)[:16])
    with PROJECT.lock("shared-close"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                stage=Path(tmp)/"registered"
                write_json(stage/"protocol.json",dict(spec,registered_at=now()))
                for f in files:
                    shutil.copyfile(f,stage/f.name)
                seal(stage,"registration.json")
                stage.rename(study)
        verify(study,"registration.json")
        vintages=pd.read_parquet(archive/"vintages.parquet")
        dev=phase(study,source,"development",vintages)
        if all(x["qualified"] for x in dev.values()):
            phase(study,source,"comparison",vintages)
    return study


if __name__=="__main__":
    print(run())
