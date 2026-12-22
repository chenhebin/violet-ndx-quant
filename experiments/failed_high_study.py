"""Pre-register one price-branch revision and compare it with the sealed original."""
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from experiments import failed_high, option_vintages, trend_path
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import block_interval, score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

PARENT = PROJECT.artifacts / "studies/trend-path-18954c4f371d9228"
VALUES = ["p_up","p_down","q10_return","q50_return","q90_return"]


def compare_rows(new, old, p_column="p_up", tail_column="p_large_down"):
    a = directional_rows(new).assign(p_up=lambda f: f[p_column])
    b = directional_rows(old).assign(p_up=lambda f: f[p_column])
    y = a.realized_return.gt(0)
    large = -np.log1p(a.realized_return) >= a.return_scale
    a_hit, b_hit = a.p_up.ge(.5).eq(y), b.p_up.ge(.5).eq(y)
    gain = (b[tail_column]-large)**2 - (a[tail_column]-large)**2
    out = {"paired":paired_uncertainty(a.reset_index(), b.reset_index()),
           "tail_brier_gain":float(gain.mean()), "tail_brier_gain_ci95":block_interval(gain)}
    for label, mask in (("full",pd.Series(True,index=a.index)),("trigger",a.trigger)):
        out[label] = {"origins":int(mask.sum()), "actual_down":int((mask & ~y).sum()),
                      "actual_large_down":int((mask & large).sum()),
                      "down_calls":[int((mask & f.p_up.lt(.5)).sum()) for f in (b,a)],
                      "correct_down":[int((mask & ~y & f.p_up.lt(.5)).sum()) for f in (b,a)],
                      "correct_large_down":[int((mask & large & f.p_up.lt(.5)).sum()) for f in (b,a)],
                      "corrections":int((mask & a_hit & ~b_hit).sum()),
                      "new_errors":int((mask & ~a_hit & b_hit).sum())}
    return out


def phase(study, name, market, vintages, protocol):
    dest = study/name
    if dest.exists():
        verify(dest)
        return read(dest/"summary.json")
    verify(PARENT/name)
    key = "development" if name=="development" else "holdout"
    first,last = (pd.Index(market.date).get_loc(protocol[f"{key}_{suffix}"]) for suffix in ("start","end"))
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        stage = Path(tmp)
        results = {}
        for h in (1,5):
            directory = stage/f"h{h}"
            directory.mkdir()
            predictions = failed_high.forecast(market.iloc[:last+1], vintages,h,first,first,last)
            path = directory/"predictions.parquet"
            predictions.to_parquet(path,index=False)
            write_json(directory/"prediction-seal.json",{"sha256":digest(path),"at":now()})
            predictions = pd.read_parquet(path)
            pair = {}
            for arm in ("original","warning"):
                metrics,frame = score(predictions[predictions.arm.eq(arm)].reset_index(drop=True), market.iloc[:last+h+1],h)
                pair[arm] = frame
            old, new = pair["original"],pair["warning"]
            original = pd.read_parquet(PARENT/name/f"h{h}/options-scored.parquet")
            core = pd.read_parquet(PARENT/name/f"h{h}/price-scored.parquet")
            for ref in (original,core):
                if not new.date.equals(ref.date) or not new.realized_return.equals(ref.realized_return):
                    raise ValueError("Original samples changed")
            if not (np.allclose(old[VALUES],original[VALUES],rtol=0,atol=2e-14)
                    and np.allclose(old.core_p_up,core.p_up,rtol=0,atol=2e-14)):
                raise ValueError("Frozen model failed reproduction")
            cols = [*VALUES,"core_p_up","core_large_down","p_large_down"]
            mask = ~new.used
            if not np.array_equal(old.loc[mask,cols],new.loc[mask,cols]):
                raise ValueError("Changed forecast outside supported warning")
            base = PREVIOUS/name/f"h{h}"
            verify(base)
            frequency = pd.read_parquet(base/"frequency-scored.parquet")
            metrics["coverage"] = len(new)/len(original)
            metrics["uncertainty"] = paired_uncertainty(new,frequency)
            final = compare_rows(new,old)
            primary = compare_rows(new,old,"core_p_up","core_large_down")
            metrics["qualified"] = (passes_gates(metrics) and metrics["accuracy_gain_ci95"][0]>0 and
                                    metrics["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0]>0 and
                                    final["paired"]["brier_improvement_ci95"][0]>0)
            results[str(h)] = {"metrics":metrics,"price_branch":primary,"full_path":final,
                               "triggered":int(new.trigger.sum()), "supported":int(new.used.sum())}
            new.to_parquet(directory/"scored.parquet",index=False)
            print(f"{name} h{h}: {int(new.trigger.sum())} triggers across {len(new)} origins",flush=True)
        write_json(stage/"summary.json",results)
        seal(stage)
        stage.rename(dest)
    return results


def run():
    source = verify_inputs(REFERENCE)
    previous = read(PARENT/"protocol.json")
    if digest(PARENT/"protocol.json") != read(PARENT/"protocol-seal.json")["sha256"]:
        raise ValueError("Parent registration changed")
    for module in (trend_path,option_vintages):
        p = Path(module.__file__)
        if digest(p) != previous["source_files"][p.name]:
            raise ValueError("Original path source changed")
    archive = ROOT/previous["options_snapshot"]
    verify(archive)
    if digest(archive/"completion.json") != previous["option_manifest"]:
        raise ValueError("Parent options snapshot changed")
    files = [Path(__file__), Path(failed_high.__file__)]
    spec = {"sources":{p.name:digest(p) for p in files}, "parent":digest(PARENT/"protocol.json"),
            "reference":digest(REFERENCE/"protocol.json"),"gates":source["gates"],"bootstrap":source["bootstrap"],
            "change":"Only when rising/aligned and current high strictly exceeds the previous 20 observed highs "
                     "and close falls strictly below that ceiling, blend mature triggered outcomes into the original "
                     "price-state distribution (same 63 pseudo-observations). Reapply original wave/volume/options "
                     "within the triggered subset, with identical conditions. Nontrigger outputs exactly match the original. "
                     "Assess original gates, paired Brier versus terminal parent, identical labels, CI and 0.5 threshold. "
                     "Inspect price-only and full-route changes; secondary large-loss event conditional on nonflat "
                     "uses the previous one-ATR horizon-adjusted log-loss cutoff. Known comparison descriptive."}
    study = PROJECT.artifacts/"studies"/("failed-high-"+content_digest(spec)[:16])
    with PROJECT.lock("failed-high-study"):
        if not study.exists():
            with tempfile.TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)
                for p in files:
                    shutil.copyfile(p,stage/p.name)
                write_json(stage/"protocol.json",{**spec,"registered_at":now()})
                write_json(stage/"protocol-seal.json",{"sha256":digest(stage/"protocol.json")})
                stage.rename(study)
        if (digest(study/"protocol.json")!=read(study/"protocol-seal.json")["sha256"]
                or any(digest(study/p.name)!=digest(p) for p in files)):
            raise ValueError("Registration or model source changed")
        market = pd.read_parquet(ROOT/source["market_path"])
        vintages = pd.read_parquet(archive/"vintages.parquet")
        dev = phase(study,"development",market,vintages,source)
        access = study/"comparison-access.json"
        frozen = digest(study/"development/completion.json")
        if not access.exists():
            write_json(access,{"at":now(),"development_sha256":frozen,
                               "qualified":[h for h,row in dev.items() if row["metrics"]["qualified"]]})
        if read(access)["development_sha256"] != frozen:
            raise ValueError("Development changed after comparison access")
        phase(study,"comparison",market,vintages,source)
        for name in ("development","comparison"):
            verify(study/name)
    return study


if __name__ == "__main__":
    print(run(),flush=True)

