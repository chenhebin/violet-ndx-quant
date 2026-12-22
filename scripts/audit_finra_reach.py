"""How much of the unchanged recall goal must a limited-coverage source carry?"""
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT
from experiments.finra_market_control import ORIGINAL
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, write_json


def reach(frame, mask, goal):
    valid = frame.realized_return.notna() & frame.realized_return.ne(0)
    down = valid & frame.realized_return.lt(0)
    up = valid & ~down
    prior = frame.parent_p_up.lt(.5)
    actual_down = int(down.sum())
    down_inside = int((down & mask).sum())
    outside_hits = int((down & ~mask & prior).sum())
    outside_false = int((up & ~mask & prior).sum())
    required_hits = ceil(goal*actual_down)
    needed_inside = max(0, required_hits-outside_hits)
    return dict(actual_down=actual_down, outside_hits=outside_hits, outside_false=outside_false,
                down_inside=down_inside, actual_hits_inside=int((down & mask & frame.p_up.lt(.5)).sum()),
                total_possible=outside_hits+down_inside, target_hits=required_hits,
                needed_inside=needed_inside, required_fraction=needed_inside/down_inside if down_inside else None,
                possible_recall=(outside_hits+down_inside)/actual_down if actual_down else None)


def run():
    parent = ORIGINAL/"development"
    verify(parent)
    spec = dict(parent=digest(parent/"completion.json"), code=digest(__file__),
                goal=.20, definition="After scoring, assume perfect downside detection on every "
                "modifiable date and freeze wave parent on all other days; bound, not forecast.")
    dest = PROJECT.artifacts/"diagnostics"/("finra-reach-"+content_digest(spec)[:16])
    with PROJECT.lock("finra-reach"):
        if dest.exists():
            verify(dest)
            return dest
        output = {}
        for h in (1,5):
            frame = pd.read_parquet(parent/f"h{h}/scored.parquet")
            np.testing.assert_allclose(frame.loc[~frame.applied,"p_up"], frame.loc[~frame.applied,"parent_p_up"],
                                       rtol=0, atol=2e-14)
            output[str(h)] = {key:reach(frame,mask,spec["goal"]) for key,mask in
                              (("input_present",frame.signal.notna()),("model_applied",frame.applied))}
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"result"
            write_json(stage/"summary.json",dict(spec=spec, results=output))
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run())
