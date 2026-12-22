"""Compare the registered trend-path family on identical development origins."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PREVIOUS, PROJECT
from experiments.failed_high_study import PARENT
from experiments.trend_path import STAGES
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import reality_check
from violet_nas_preview_gen.optimization import directional_rows
from violet_nas_preview_gen.project import content_digest, digest, write_json


def compare(base, candidates):
    truth = directional_rows(base)
    y = truth.realized_return.gt(0)
    losses = (truth.p_up-y)**2
    gains, rows = [], {}
    for name, candidate in candidates.items():
        if not candidate.date.equals(base.date) or not candidate.realized_return.equals(base.realized_return):
            raise ValueError("Candidate dates or labels differ from reference")
        a = directional_rows(candidate)
        gain = losses-(a.p_up-y)**2
        gains.append(gain.to_numpy())
        down = a.p_up.lt(.5)
        rows[name] = dict(brier_gain=float(gain.mean()),correct_down=int((down & ~y).sum()),
                          false_down=int((down & y).sum()),accuracy=float((~down==y).mean()))
    return dict(origins=len(base),nonflat=len(truth),actual_down=int((~y).sum()),arms=rows,
                family_check=reality_check(np.column_stack(gains)))


def run():
    failed = PROJECT.artifacts/"studies/failed-high-d0b507db3539092f/development"
    low = PROJECT.artifacts/"studies/low-phase-d2ad392a9f86093a/development"
    results,inputs = {},{}
    for d in (PARENT/"development",failed,low):
        verify(d)
    for h in (1,5):
        key = f"h{h}"
        base = PREVIOUS/"development"/key
        verify(base)
        source = {s:PARENT/"development"/key/f"{s}-scored.parquet" for s in STAGES}
        source.update(failed_high=failed/key/"scored.parquet",low_phase=low/key/"scored.parquet")
        control = base/"frequency-scored.parquet"
        for p in [control,*source.values()]:
            inputs[str(p.relative_to(PROJECT.root))] = digest(p)
        results[key] = compare(pd.read_parquet(control),{k:pd.read_parquet(p) for k,p in source.items()})
    inputs["script"] = digest(__file__)
    dest = PROJECT.artifacts/"diagnostics"/("path-family-"+content_digest(inputs)[:16])
    with PROJECT.lock("path-family"):
        if dest.exists():
            verify(dest)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)/"summary"
                write_json(stage/"results.json",dict(inputs=inputs,results=results))
                seal(stage)
                stage.rename(dest)
    return dest


if __name__=="__main__":
    print(run())
