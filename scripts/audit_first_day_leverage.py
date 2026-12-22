"""Separate the influence of the first-day estimate from fifth-day transition errors."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from experiments.wave_path_mixture import forecast
from experiments.wave_reliability_study import NESTED, inputs
from violet_nas_preview_gen.project import content_digest, digest, write_json

STUDY = PROJECT.artifacts/"studies/wave-path-mixture-a777224c50415879"


def summary(scored, next_day, low, high):
    valid = scored.realized_return.notna() & scored.realized_return.ne(0)
    down = valid & scored.realized_return.lt(0)
    up = valid & ~down
    if next_day[valid].isna().any():
        raise ValueError("Missing first-session diagnostic label")
    reachable = np.minimum(low,high) <= .5+1e-14
    # Preserve fitted first-flat mass. On an actual first-day tie use issued odds.
    informed = np.select([next_day.lt(0),next_day.gt(0)],[low,high],default=scored.p_up)
    return dict(actual_down=int(down.sum()),max_hits=int((down&reachable).sum()),
                down_after_first_up=int((down&next_day.gt(0)).sum()),
                down_after_first_flat=int((down&next_day.eq(0)).sum()),
                down_after_first_down=int((down&next_day.lt(0)).sum()),
                informed_correct_down=int((down&(informed<.5)).sum()),
                informed_false_down=int((up&(informed<.5)).sum()),
                informed_accuracy=float(((informed[valid]>=.5)==up[valid]).mean()))


def run():
    source = verify_inputs(REFERENCE)
    folder = STUDY/"development"
    verify(folder)
    verify(NESTED/"development")
    spec = dict(study=digest(folder/"completion.json"),source=digest(Path(__file__)),
                model=digest(ROOT/"experiments/wave_path_mixture.py"),rule="Post-score diagnostic. Hold transition "
                "table fixed; run nonflat first-up odds 0 and 1. Five-day up odds are a ratio of two affine "
                "functions with positive denominator, extrema at endpoints. Give threshold ties to bearish "
                "bound. Separately substitute the realized first sign, keeping originally estimated first-flat "
                "mass. First-day ties retain issued forecast. Never issue these informed probabilities.")
    output=PROJECT.artifacts/"diagnostics"/("first-day-leverage-"+content_digest(spec)[:16])
    with PROJECT.lock("first-day-leverage"):
        if output.exists():
            verify(output)
            return output
        m = pd.read_parquet(ROOT/source["market_path"],filters=[("date","<",source["holdout_start"])])
        start,end=[pd.Index(m.date).get_loc(source["development_"+s]) for s in ("start","end")]
        scored=pd.read_parquet(folder/"scored.parquet")
        daily=inputs(1)
        replay=forecast(m,daily,start,start,end)
        pd.testing.assert_series_equal(replay.p_up,scored.p_up)
        ends=[forecast(m,daily.assign(wave=p),start,start,end).p_up for p in (0.,1.)]
        next_day=pd.read_parquet(NESTED/"development/h1/scored.parquet",columns=["date","realized_return"])
        pd.testing.assert_series_equal(next_day.date,scored.date)
        result=summary(scored,next_day.realized_return,*ends)
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage=Path(tmp)/"results"
            write_json(stage/"protocol.json",spec)
            write_json(stage/"summary.json",result)
            seal(stage)
            stage.rename(output)
    return output


if __name__=="__main__":
    print(run())
