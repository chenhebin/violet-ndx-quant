"""Seal and evaluate the distance to the current child extreme independently."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments import live_wave
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import passes_gates, paired_uncertainty
from violet_nas_preview_gen.project import now, content_digest, digest, write_json


def run():
    source = verify_inputs(REFERENCE)
    files = [Path(__file__), Path(live_wave.__file__), ROOT/"violet_nas_preview_gen/features.py"]
    for h in (1,5):
        verify(PREVIOUS/f"development/h{h}")
    spec = dict(files={p.name:digest(p) for p in files}, market=source["market_sha256"],
                reference=digest(REFERENCE/"protocol.json"), gates=source["gates"],
                frequency={str(h):digest(PREVIOUS/f"development/h{h}/frequency-predictions.parquet") for h in (1,5)},
                rule="Test signed close minus running 1ATR extreme divided by its frozen ATR, sampled after "
                "tracker update. Compare two fixed inputs (2ATR and 1ATR confirmed tracking directions) "
                "versus same two plus live distance; reset distance when a turn is confirmed. L2 logistic "
                "regression C=1 on centered inputs past 1260 eligible mature labels excluding flats. "
                "Apply centered contrasts to original frequency odds. Unresolved waves use frequency. "
                "Same 21-origin refit schedule, all development dates; five primary, one secondary. "
                "Original gates including paired accuracy gains and positive lower paired Brier gain vs "
                "directions alone. Direction-only study. No search or holdout.")
    root = PROJECT.artifacts/"studies"/("live-wave-"+content_digest(spec)[:16])
    with PROJECT.lock("live-wave"):
        if not root.exists():
            with TemporaryDirectory(dir=root.parent) as tmp:
                stage = Path(tmp)/"registration"
                write_json(stage/"protocol.json",dict(spec, registered_at=now()))
                for file in files:
                    (stage/file.name).write_bytes(file.read_bytes())
                seal(stage,"registration.json")
                stage.rename(root)
        verify(root,"registration.json")
        target = root/"development"
        if target.exists():
            verify(target)
            return root
        m = pd.read_parquet(ROOT/source["market_path"], filters=[("date","<",source["holdout_start"])])
        start, end = [pd.Index(m.date).get_loc(source["development_"+s]) for s in ("start","end")]
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)/"results"
            for h in (5,1):
                folder = stage/f"h{h}"
                folder.mkdir(parents=True)
                ref = PREVIOUS/f"development/h{h}/frequency-predictions.parquet"
                baseline = pd.read_parquet(ref,columns=["date","fit_date","available_at","p_up"])
                rows = live_wave.forecast(m,baseline,h,start,start,end)
                pd.testing.assert_series_equal(rows.date,baseline.date)
                rows.to_parquet(folder/"predictions.parquet",index=False)
                write_json(folder/"prediction-seal.json",dict(at=now(),sha256=digest(folder/"predictions.parquet")))
            results = {}
            for h in (5,1):
                folder = stage/f"h{h}"
                rows = pd.read_parquet(folder/"predictions.parquet")
                metrics, records = {}, {}
                for name in ("direction_only","p_up","frequency"):
                    metrics[name], records[name] = score(rows.assign(p_up=rows[name],p_down=1-rows[name]),m,h)
                final = metrics["p_up"]
                original = pd.read_parquet(PREVIOUS/f"development/h{h}/frequency-scored.parquet",
                                           columns=["date","p_up","realized_return"])
                pd.testing.assert_frame_equal(original, records["frequency"][original.columns])
                final.update(coverage=1.,uncertainty=paired_uncertainty(records["p_up"],records["frequency"]),
                             delta_vs_direction=paired_uncertainty(records["p_up"],records["direction_only"]))
                final["qualified"] = bool(passes_gates(final) and final["accuracy_gain_ci95"][0]>0
                    and final["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0]>0
                    and final["delta_vs_direction"]["brier_improvement_ci95"][0]>0)
                records["p_up"].to_parquet(folder/"scored.parquet",index=False)
                results[str(h)] = metrics
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(target)
    return root


if __name__ == "__main__":
    print(run())
