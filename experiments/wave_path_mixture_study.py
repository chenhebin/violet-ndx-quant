"""Seal a five-day path forecast before scoring it on the original dates."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments import wave_path_mixture as model
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from experiments.wave_reliability_study import NESTED, inputs
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import now, digest, content_digest, write_json


def run():
    source = verify_inputs(REFERENCE)
    verify(NESTED/"development")
    for h in (1,5):
        verify(PREVIOUS/f"development/h{h}")
    files = [Path(__file__), Path(model.__file__), ROOT/"experiments/wave_reliability_study.py"]
    spec = dict(files={p.name:digest(p) for p in files}, reference=digest(REFERENCE/"protocol.json"),
                market=source["market_sha256"], nested=digest(NESTED/"development/completion.json"),
                frequency={str(h):digest(PREVIOUS/f"development/h{h}/frequency-predictions.parquet") for h in (1,5)},
                rule="Five-day follow-up. Integrate down/flat/up first-session outcomes using the sealed one-day "
                "nested-wave nonflat probability and empirical first-flat probability. Learn joint table "
                "of first-day and fifth-day signs, both measured against origin. Last 1260 paired mature "
                "eligible origins including flats. Exact trend20/price5 group counts + 63 units pooled parent. "
                "Marginalize first direction and exclude exact flat only in final five-day probability. "
                "Direct empirical marginal and substitution of one-day frequency isolate the role of wave. "
                "21-origin refit, all prior dates and gates. Additionally require paired Brier improvement "
                "CI lower >0 vs direct and frequency-first controls. No horizon/threshold search or holdout.")
    root = PROJECT.artifacts/"studies"/("wave-path-mixture-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-path-mixture"):
        if not root.exists():
            with TemporaryDirectory(dir=root.parent) as tmp:
                stage=Path(tmp)/"registration"
                write_json(stage/"protocol.json",dict(spec,registered_at=now()))
                for file in files:
                    (stage/file.name).write_bytes(file.read_bytes())
                seal(stage,"registration.json")
                stage.rename(root)
        verify(root,"registration.json")
        dest = root/"development"
        if dest.exists():
            verify(dest)
            return root
        m = pd.read_parquet(ROOT/source["market_path"],filters=[("date","<",source["holdout_start"])])
        start,end = [pd.Index(m.date).get_loc(source["development_"+k]) for k in ("start","end")]
        with TemporaryDirectory(dir=root) as tmp:
            stage=Path(tmp)/"results"
            stage.mkdir()
            file=stage/"predictions.parquet"
            rows=model.forecast(m,inputs(1),start,start,end)
            pd.testing.assert_series_equal(rows.date,inputs(1).date)
            rows.to_parquet(file,index=False)
            write_json(stage/"prediction-seal.json",dict(at=now(),sha256=digest(file)))
            sealed=pd.read_parquet(file)
            metrics, records={}, {}
            for name in ("direct","frequency_first","p_up"):
                metrics[name],records[name]=score(sealed.assign(p_up=sealed[name],p_down=1-sealed[name]),m,5)
            final=metrics["p_up"]
            base=pd.read_parquet(PREVIOUS/"development/h5/frequency-scored.parquet")
            pd.testing.assert_frame_equal(records["p_up"][["date","realized_return"]],base[["date","realized_return"]])
            final.update(coverage=1.,uncertainty=paired_uncertainty(records["p_up"],base),
                         comparisons={k:paired_uncertainty(records["p_up"],v) for k,v in records.items() if k!="p_up"})
            final["qualified"]=bool(passes_gates(final) and final["accuracy_gain_ci95"][0]>0
                and final["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0]>0
                and all(v["brier_improvement_ci95"][0]>0 for v in final["comparisons"].values()))
            records["p_up"].to_parquet(stage/"scored.parquet",index=False)
            write_json(stage/"results.json",metrics)
            seal(stage)
            stage.rename(dest)
    return root


if __name__=="__main__":
    print(run())
