"""Registered NQ break-recovery development replay and paired endpoint attribution."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import break_recovery, overnight_sessions, shared_close, support_timing, trend_path
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.shared_close_study import changes
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def evaluate(folder, records, market, parent, h):
    folder.mkdir(parents=True)
    path = folder/"predictions.parquet"
    records.to_parquet(path,index=False)
    write_json(folder/"prediction-seal.json",dict(sha256=digest(path),at=now()))
    frozen = pd.read_parquet(path)
    age = frozen.assign(p_up=frozen.age_p_up,p_down=1-frozen.age_p_up,
                        q10_return=frozen.age_q10,q50_return=frozen.age_q50,q90_return=frozen.age_q90)
    age_metrics, age_scored = score(age,market,h)
    metrics, result = score(frozen,market,h)
    controls = {"age":age_scored}
    freq = PREVIOUS/"development"/f"h{h}"
    verify(freq)
    for arm,file in (("wave",parent/f"h{h}/wave-scored.parquet"),
                     ("full_path",parent/f"h{h}/options-scored.parquet"),
                     ("frequency",freq/"frequency-scored.parquet")):
        controls[arm] = pd.read_parquet(file)
    for arm, control in controls.items():
        pd.testing.assert_series_equal(result.date,control.date)
        pd.testing.assert_series_equal(result.realized_return,control.realized_return)
        metrics[arm] = paired_uncertainty(result,control)
        metrics[arm]["changes"] = changes(directional_rows(result),directional_rows(control))
    np.testing.assert_allclose(result.parent_p_up,controls["wave"].p_up,atol=2e-14,rtol=0)
    cols = ["p_up","p_down","q10_return","q50_return","q90_return"]
    for fallback, control in ((~result.applied,age_scored),(result.below.isna(),controls["wave"])):
        np.testing.assert_allclose(result.loc[fallback,cols],control.loc[fallback,cols],atol=2e-14,rtol=0)
    metrics["participants"] = dict(eligible=int(result.below.notna().sum()),applied=int(result.applied.sum()),
                                   episodes=int(result.break_date.nunique()))
    metrics["age_control"] = age_metrics["direction_diagnostics"]
    metrics["association"] = overnight_sessions.association(result.assign(pressure=result.below,
                                                         wave=result.wave+"/"+result.age.astype(str)))
    metrics["uncertainty"] = metrics["frequency"]
    metrics["coverage"] = len(result)/len(controls["wave"])
    metrics["qualified"] = bool(passes_gates(metrics) and metrics["accuracy_gain_ci95"][0]>0
        and metrics["frequency"]["accuracy_gain_vs_frequency_ci95"][0]>0
        and all(metrics[k]["brier_improvement_ci95"][0]>0 for k in ("age","wave")))
    result.to_parquet(folder/"scored.parquet",index=False)
    return metrics


def run():
    source = verify_inputs(REFERENCE)
    parent = PARENT/"development"
    verify(parent)
    old = read(PARENT/"protocol.json")
    vintage = ROOT/old["options_snapshot"]
    verify(vintage)
    if (digest(PARENT/"protocol.json")!=read(PARENT/"protocol-seal.json")["sha256"]
            or digest(vintage/"completion.json")!=old["option_manifest"]
            or digest(trend_path.__file__)!=old["source_files"]["trend_path.py"]):
        raise ValueError("Changed wave parent")
    files = [Path(__file__),*(Path(m.__file__) for m in (break_recovery,shared_close,support_timing,overnight_sessions)),
             ROOT/"experiments/shared_close_study.py",ROOT/"experiments/failed_high.py",ROOT/"scripts/audit_shared_pressure.py"]
    spec = dict(sources={p.name:digest(p) for p in files}, parent=digest(parent/"completion.json"),
                reference=digest(REFERENCE/"protocol.json"),gates=source["gates"],
                rule="After first strict close below previous five lows freeze that support for five "
                "subsequent closes in same segment; ignore repeated breaks while active. At ages 1..5 "
                "track current close below versus at/above original support. At age zero or outside episodes "
                "use wave. Control for age by adding it as one hierarchically pooled child to wave. "
                "Within trend/price/wave/exact age fit one centered signed logistic coefficient C=1 on mature "
                "nonflat labels. Apply only with both conditions previously seen in this cell. Tilt direction "
                "only. Existing 1260/21 training window and cadence, 0.5 decision, unchanged full endpoint "
                "grading. Controls are wave, age only, full path and historical frequency. Primary five days, "
                "secondary one day. Existing development history only. Also report 20-origin blocks for "
                "below minus reclaimed endpoint-down rates within identical path and age.")
    study = PROJECT.artifacts/"studies"/("break-recovery-"+content_digest(spec)[:16])
    with PROJECT.lock("break-recovery"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                stage=Path(tmp)/"registration"
                write_json(stage/"protocol.json",dict(spec,registered_at=now()))
                for p in files:
                    (stage/p.name).write_bytes(p.read_bytes())
                seal(stage,"registration.json")
                stage.rename(study)
        verify(study,"registration.json")
        dest = study/"development"
        if dest.exists():
            verify(dest)
            return study
        market = pd.read_parquet(ROOT/source["market_path"],filters=[("date","<",source["holdout_start"])])
        start,end = (pd.Index(market.date).get_loc(source["development_"+k]) for k in ("start","end"))
        vintages = pd.read_parquet(vintage/"vintages.parquet")
        with TemporaryDirectory(dir=study) as tmp:
            stage = Path(tmp)/"evaluation"
            results = {}
            for h in (5,1):
                forecasts = break_recovery.forecast(market.iloc[:end+1],vintages,h,start,start,end)
                results[str(h)] = evaluate(stage/f"h{h}",forecasts,market.iloc[:end+h+1],parent,h)
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(dest)
    return study


if __name__=="__main__":
    print(run())
