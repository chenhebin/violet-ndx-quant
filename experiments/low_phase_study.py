"""Register and evaluate one swing-timing revision inside the falling/aligned path."""
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import low_phase, option_vintages, trend_path
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT, VALUES
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def timing(frame, parent, core, wave):
    y = frame.realized_return.lt(0)
    groups = {}
    branch = frame[frame.trend.eq("falling") & frame.price.eq("aligned")]
    for field in ("low_phase","wave"):
        groups[field] = {}
        for name, group in branch.groupby(field):
            ix = group.index
            outcomes = y.loc[ix]
            def median(col):
                v = group[col].dropna()
                return float(v.median()) if len(v) else None
            groups[field][name] = dict(n=len(ix), down=int(outcomes.sum()), confirmed_lows=int(group.low_date.nunique()),
                median_lag=median("low_confirmation_lag"), median_age=median("confirmation_age"),
                median_move_from_low=median("return_from_confirmed_low"), median_move_from_candidate=median("return_from_candidate"),
                actual_down_rate=float(outcomes.mean()), mean_p_down=float(group.p_down.mean()),
                original_p_down=float(parent.loc[ix,"p_down"].mean()),
                core_brier=float(((core.loc[ix,"p_down"]-outcomes)**2).mean()),
                wave_brier=float(((wave.loc[ix,"p_down"]-outcomes)**2).mean()))
    return groups


def phase(study, source, name, vintages):
    dest = study/name
    if dest.exists():
        verify(dest)
        return read(dest/"metrics.json")
    key = "development" if name == "development" else "holdout"
    filters = [("date","<",source["holdout_start"])] if name == "development" else None
    market = pd.read_parquet(ROOT/source["market_path"],filters=filters)
    dates = pd.Index(market.date)
    first, last = [dates.get_loc(source[f"{key}_{s}"]) for s in ("start","end")]
    verify(PARENT/name)
    with TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)/"results"
        metrics = {}
        for h in (1,5):
            folder = stage/f"h{h}"
            folder.mkdir(parents=True)
            pred = folder/"predictions.parquet"
            low_phase.forecast(market.iloc[:last+1],vintages,h,first,first,last).to_parquet(pred,index=False)
            write_json(folder/"prediction-seal.json",dict(at=now(),sha256=digest(pred)))
            result, scored = score(pd.read_parquet(pred),market.iloc[:last+h+1],h)
            old = PARENT/name/f"h{h}"
            baseline = PREVIOUS/name/f"h{h}"
            verify(baseline)
            control = pd.read_parquet(old/"options-scored.parquet")
            frequency = pd.read_parquet(baseline/"frequency-scored.parquet")
            for other in (control, frequency):
                if not scored.date.equals(other.date) or not scored.realized_return.equals(other.realized_return):
                    raise ValueError("Eligibility or label mismatch")
            missing = scored.phase_support.eq(0)
            if not np.allclose(scored.loc[missing,VALUES],control.loc[missing,VALUES],rtol=0,atol=2e-14):
                raise ValueError("Original forecast changed outside supported branch")
            result["coverage"] = len(scored)/len(control)
            result["uncertainty"] = paired_uncertainty(scored,frequency)
            result["vs_parent"] = paired_uncertainty(scored,control)
            result["qualified"] = bool(passes_gates(result) and result["accuracy_gain_ci95"][0] > 0 and
                result["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0] > 0 and result["vs_parent"]["brier_improvement_ci95"][0]>0)
            actual, parent = map(directional_rows,(scored,control))
            was = parent.p_up.ge(.5).eq(parent.realized_return.gt(0))
            current = actual.p_up.ge(.5).eq(actual.realized_return.gt(0))
            result["corrections"] = int((current & ~was).sum())
            result["new_errors"] = int((~current & was).sum())
            result["timing"] = timing(actual,parent,*[directional_rows(pd.read_parquet(old/f"{arm}-scored.parquet"))
                                                        for arm in ("price","wave")])
            scored.to_parquet(folder/"scored.parquet",index=False)
            metrics[str(h)] = result
        write_json(stage/"metrics.json",metrics)
        seal(stage)
        stage.rename(dest)
    return metrics


def run():
    source = verify_inputs(REFERENCE)
    parent = read(PARENT/"protocol.json")
    if digest(PARENT/"protocol.json") != read(PARENT/"protocol-seal.json")["sha256"]:
        raise ValueError("Changed reference protocol")
    for module in (trend_path,option_vintages):
        path = Path(module.__file__)
        if digest(path) != parent["source_files"][path.name]:
            raise ValueError("Changed parent implementation")
    archive = ROOT/parent["options_snapshot"]
    verify(archive)
    if digest(archive/"completion.json") != parent["option_manifest"]:
        raise ValueError("Changed option vintages")
    files = [Path(__file__),Path(low_phase.__file__),ROOT/"experiments/failed_high.py",
             ROOT/"violet_nas_preview_gen/features.py"]
    spec = dict(sources={p.name:digest(p) for p in files},parent=digest(PARENT/"protocol.json"),
                reference=digest(REFERENCE/"protocol.json"),criteria=source["gates"],
                rule="Falling/aligned only. After the existing wave layer add current 2-ATR swing phase: "
                "at the running closing low, above the running low before confirmation, or upward leg after "
                "low confirmation. Same branch mixture, 63 pseudo-observations, 1260 mature returns, 21-session "
                "cadence, original volume/option questions. Test both horizons. Keep reference denominator, "
                "independent development gates and positive paired Brier interval vs parent. Open the previously "
                "exposed comparison only if both development horizons qualify. No threshold selection.")
    study = PROJECT.artifacts/"studies"/("low-phase-"+content_digest(spec)[:16])
    with PROJECT.lock("low-phase"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)/"registered"
                write_json(stage/"protocol.json",dict(spec,registered_at=now()))
                for path in files:
                    shutil.copyfile(path,stage/path.name)
                seal(stage,"registration.json")
                stage.rename(study)
        verify(study,"registration.json")
        vintages = pd.read_parquet(archive/"vintages.parquet")
        results = phase(study,source,"development",vintages)
        if all(result["qualified"] for result in results.values()):
            phase(study,source,"comparison",vintages)
    return study


if __name__ == "__main__":
    print(run(),flush=True)
