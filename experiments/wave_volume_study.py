"""Pre-register the swing-volume hypothesis, seal both horizons, then score."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import wave_volume
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def run():
    source = verify_inputs(REFERENCE)
    files = [Path(__file__), Path(wave_volume.__file__), ROOT/"violet_nas_preview_gen/features.py"]
    for h in (1, 5):
        verify(PREVIOUS/f"development/h{h}")
    spec = dict(files={p.name: digest(p) for p in files}, market=source["market_sha256"],
                reference=digest(REFERENCE/"protocol.json"), gates=source["gates"],
                frequency={str(h):digest(PREVIOUS/f"development/h{h}/frequency-predictions.parquet")
                           for h in (1,5)},
                rule="Use last confirmed 2ATR pivot, window from extreme date through current date inclusive. "
                "Use adjusted close index and archived main-series reported daily volume. Standardize close "
                "minus equal/volume-weighted average by current 14-day ATR. Positive total valid volume and "
                "one verified contract throughout window for volume arms. Context = 20-session trend sign "
                "and live wave orientation at confirmation. Equal-control, weighted replacement, primary "
                "joint equal position plus weighted-minus-equal residual. All estimated on identical supported "
                "mature nonflat rows in last 1260 mature eligible origins, L2 C=1, train-only scaling. "
                "Anchor centered log-odds contributions on original smoothed last-252 frequency. "
                "Fallback to equal then frequency. Original origins and 21-session refits; five primary, "
                "one secondary. No threshold or model search. Require original gates and positive paired "
                "accuracy lower bounds vs frequency and always-up plus positive lower Brier gain vs equal. "
                "Report weighted replacement separately. Development only; no comparison-set reuse.")
    root = PROJECT.artifacts/"studies"/("wave-volume-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-volume"):
        if not root.exists():
            with TemporaryDirectory(dir=root.parent) as tmp:
                stage = Path(tmp)/"registration"
                write_json(stage/"protocol.json", dict(spec, registered_at=now()))
                for file in files:
                    (stage/file.name).write_bytes(file.read_bytes())
                seal(stage, "registration.json")
                stage.rename(root)
        verify(root, "registration.json")
        dest = root/"development"
        if dest.exists():
            verify(dest)
            return root
        m = pd.read_parquet(ROOT/source["market_path"], filters=[("date","<",source["holdout_start"])])
        start, end = [pd.Index(m.date).get_loc(source["development_"+s]) for s in ("start","end")]
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)/"results"
            for h in (5,1):
                folder = stage/f"h{h}"
                folder.mkdir(parents=True)
                path = folder/"predictions.parquet"
                waves = wave_volume.forecast(m,h,start,start,end)
                base = pd.read_parquet(PREVIOUS/f"development/h{h}/frequency-predictions.parquet")
                pd.testing.assert_frame_equal(waves[["date","available_at","fit_date"]],base[["date","available_at","fit_date"]])
                np.testing.assert_array_equal(waves.frequency,base.p_up)
                waves.to_parquet(path,index=False)
                write_json(folder/"prediction-seal.json", dict(at=now(),sha256=digest(path)))
            results = {}
            for h in (5,1):
                folder = stage/f"h{h}"
                waves = pd.read_parquet(folder/"predictions.parquet")
                metrics, records = {}, {}
                for arm in ("frequency","equal","weighted","p_up"):
                    records_in = waves.assign(p_up=waves[arm],p_down=1-waves[arm])
                    metrics[arm],records[arm] = score(records_in,m.iloc[:end+h+1],h)
                fixed = pd.read_parquet(PREVIOUS/f"development/h{h}/frequency-scored.parquet",
                                        columns=["date","p_up","realized_return"])
                pd.testing.assert_frame_equal(records["frequency"][fixed.columns],fixed)
                final = metrics["p_up"]
                final.update(coverage=1.,supported=int(waves.volume_supported.sum()),
                    uncertainty=paired_uncertainty(records["p_up"],records["frequency"]),
                    vs_equal=paired_uncertainty(records["p_up"],records["equal"]))
                metrics["weighted"]["vs_equal"] = paired_uncertainty(records["weighted"],records["equal"])
                final["qualified"] = bool(passes_gates(final) and final["accuracy_gain_ci95"][0]>0
                    and final["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0]>0
                    and final["vs_equal"]["brier_improvement_ci95"][0]>0)
                records["p_up"].to_parquet(folder/"scored.parquet",index=False)
                results[str(h)] = metrics
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(dest)
    return root


if __name__ == "__main__":
    print(run())
