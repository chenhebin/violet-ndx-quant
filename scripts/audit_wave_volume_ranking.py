"""Upper bound on successes achievable by a common monotone risk calibration."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, write_json

STUDY = PROJECT.artifacts/"studies/wave-volume-ccc1917d52fd841a"


def achievable(p_up, realized):
    """Inspect nested bearish sets after each complete tie, never split equal risks."""
    risk = pd.DataFrame(dict(p_up=p_up, realized=realized)).dropna(subset=["realized"])
    risk = risk[risk.realized.ne(0)]
    if not len(risk) or not np.isfinite(risk.p_up).all() or not risk.p_up.between(0,1).all():
        raise ValueError("Missing or invalid scored forecasts")
    by_score = risk.assign(hit=risk.realized.lt(0), false=risk.realized.gt(0)).groupby("p_up")[["hit","false"]].sum()
    cum = by_score.cumsum()
    down = int(cum.hit.iat[-1])
    up = int(cum.false.iat[-1])
    if min(down,up) == 0:
        raise ValueError("Both realized directions are required")
    reached = cum[cum.hit >= int(np.ceil(.2*down))].copy()
    reached["net_correct"] = reached.hit - reached.false
    reached["balanced"] = .5*(reached.hit/down + 1.-reached.false/up)
    # Best observed count, not an out-of-sample threshold to use for future predictions.
    best = reached.loc[reached.net_correct.idxmax()]
    return dict(n=len(risk),actual_down=down,minimum_hits=int(np.ceil(.2*down)),
                maximum_net_correct_vs_always_up=int(best.net_correct),hits_at_max=int(best.hit),
                false_at_max=int(best.false),maximum_balanced_accuracy=float(reached.balanced.max()),
                jointly_possible=bool(((reached.net_correct>0)&(reached.balanced>=.52)).any()))


def run():
    folder = STUDY/"development"
    verify(folder)
    spec = dict(study=digest(folder/"completion.json"),code=digest(Path(__file__)),
                rule="Diagnostic only. Any single nondecreasing map of p_up to calibrated p_up "
                     "selects a prefix of the original ascending score order for bearish calls. "
                     "Include every complete tie, require recall >=20%. Test whether net extra correct "
                     ">0 vs always-up and BA >=52% can be achieved together. No fitted threshold returned.")
    output = PROJECT.artifacts/"diagnostics"/("wave-volume-ranking-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-volume-ranking"):
        if output.exists():
            verify(output)
            return output
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp)/"results"
            summary = {}
            for h in (1,5):
                records = pd.read_parquet(folder/f"h{h}/scored.parquet")
                summary[str(h)] = {arm:achievable(records[arm],records.realized_return)
                                   for arm in ("frequency","equal","weighted","p_up")}
            write_json(stage/"protocol.json",spec)
            write_json(stage/"summary.json",summary)
            seal(stage)
            stage.rename(output)
    return output


if __name__ == "__main__":
    print(run())
