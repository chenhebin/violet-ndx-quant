"""Optimistic downside recall under the actual refit schedule, labels used only for audit."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import logit

from experiments.daily_structure.run import PROJECT, read
from experiments.v0_4.run import seal, verify
from experiments.wave_reliability import WINDOW
from violet_nas_preview_gen.project import content_digest, digest, write_json

STUDY = PROJECT.artifacts/"studies/wave-reliability-619c0dbe98c35dfe"


def max_hits(frequency, parent, wave):
    """Max overlap of closed bearish half-planes in the weight square.

    A nonempty intersection is a compact polygon (possibly a segment or point)
    and contains an arrangement vertex. Include the threshold in favor of recall.
    """
    f, p, w = logit(np.array([frequency, parent, wave], dtype=np.longdouble))
    lines = np.column_stack((p-f, w-p, -f))
    box = np.array([[1,0,0], [1,0,1], [0,1,0], [0,1,1]], dtype=np.longdouble)
    best = 0
    for (a,b,c), (d,e,g) in combinations(np.vstack((box, lines)), 2):
        det = a*e-b*d
        if det == 0:
            continue
        x, y = (c*e-b*g)/det, (a*g-c*d)/det
        if min(x,y) >= -1e-12 and max(x,y) <= 1+1e-12:
            covered = (p-f)*x + (w-p)*y + f <= 1e-12
            best = max(best, int(covered.sum()))
    return best


def run():
    source = STUDY/"development"
    verify(source)
    spec = dict(study=digest(source/"completion.json"), code=digest(Path(__file__)),
                rule="Post-score oracle recall upper bound. Per refit maximize bearish half-plane "
                "overlap only among realized negative endpoints. Ignore false alarms. Favor numerical "
                "ties for fitted weights. Enforce frequency fallback during calibration warm-up.")
    folder = PROJECT.artifacts/"diagnostics"/("wave-calibration-capacity-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-calibration-capacity"):
        if folder.exists():
            verify(folder)
            return folder
        with TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp)/"results"
            write_json(stage/"protocol.json", spec)
            summary = {}
            for h in (5,1):
                scores = pd.read_parquet(source/f"h{h}/scored.parquet")
                rows = []
                for fit, group in scores.groupby("fit_date", sort=False):
                    d = group[group.realized_return.lt(0)]
                    actual = int(d.p_up.lt(.5).sum())
                    calibrated = group.n_calibration.iat[0] == WINDOW
                    cap = max_hits(d.frequency, d.parent_p_up, d.wave) if calibrated else int(d.frequency.lt(.5).sum())
                    if cap < actual:
                        raise ValueError("Optimistic bound smaller than realized recall")
                    rows.append(dict(fit_date=fit, trained=calibrated, down=len(d), actual=actual, cap=cap))
                blocks = pd.DataFrame(rows)
                blocks.to_parquet(stage/f"h{h}-blocks.parquet", index=False)
                summary[str(h)] = {k:int(blocks[k].sum()) for k in ("down", "actual", "cap")}
            write_json(stage/"summary.json", summary)
            seal(stage)
            stage.rename(folder)
    return folder


if __name__ == "__main__":
    print(run())
