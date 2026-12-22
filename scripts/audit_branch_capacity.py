"""Optimistic development bounds for decision rules that depend only on the frozen branch states."""
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from experiments.daily_structure.run import PROJECT
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, write_json


def capacity(frame, keys):
    realized = frame.realized_return.dropna()
    valid = frame.loc[realized[realized.ne(0)].index].copy()
    if valid[keys].isna().any(axis=None):
        raise ValueError("Unspecified branch on an eligible date")
    grouped = valid.assign(is_down=valid.realized_return.lt(0)).groupby(keys, observed=True).is_down
    cells = grouped.agg(down="sum", total="size").reset_index()
    cells["up"] = cells.total - cells.down
    down = cells.down.to_numpy(dtype=float)
    up = cells.up.to_numpy(dtype=float)
    if not down.sum() or not up.sum():
        raise ValueError("Both directional classes required")
    n = len(valid)
    gain = down-up  # Additional correct directions compared with always calling up.
    down_rate = down/down.sum()
    up_rate = up/up.sum()
    # x[j] is the probability of calling down in cell j, independent of outcome within the cell.
    # Giving the oracle all outcomes and permitting fractional calls relaxes the actual model.
    def best(constraints, lower):
        fit = linprog(-gain, A_ub=-np.stack(constraints), b_ub=-np.array(lower),
                      bounds=(0, 1), method="highs")
        if fit.status == 2:
            return None
        if not fit.success:
            raise RuntimeError(fit.message)
        return float((up.sum()+gain@fit.x)/n)

    return cells, dict(nonflat=n, actual_down=int(down.sum()), actual_up=int(up.sum()),
                       branches=len(cells), down_majority_branches=int((down>up).sum()),
                       always_up=float(up.sum()/n),
                       best_accuracy=float((up.sum()+np.maximum(gain,0).sum())/n),
                       best_balanced_accuracy=float(.5+.5*np.maximum(down_rate-up_rate,0).sum()),
                       best_accuracy_at_target_recall=best([down_rate], [.20]),
                       best_accuracy_at_both_targets=best([down_rate, down_rate-up_rate], [.20,.04]),
                       needed_correct_down=ceil(.2*down.sum()))


def run():
    historical = PARENT/"development"
    verify(historical)
    inputs = dict(development=digest(historical/"completion.json"), code=digest(__file__),
                  kind="Post-hoc bound only for time-invariant state-only policies. No model fitted for deployment.")
    dest = PROJECT.artifacts/"diagnostics"/("branch-capacity-"+content_digest(inputs)[:16])
    with PROJECT.lock("branch-capacity"):
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"results"
            write_json(stage/"inputs.json", inputs)
            results = {}
            for horizon in (1,5):
                data = pd.read_parquet(historical/f"h{horizon}/price-scored.parquet")
                if not data.date.is_unique or not data.date.is_monotonic_increasing:
                    raise ValueError("Development ledger order or uniqueness changed")
                report = dict(origins=len(data), start=data.date.iloc[0], end=data.date.iloc[-1])
                for keyset in (["trend","price"], ["trend","price","wave"]):
                    cells, metrics = capacity(data,keyset)
                    stage_name = keyset[-1]
                    cells.to_csv(stage/f"h{horizon}-{stage_name}.csv",index=False)
                    report[stage_name] = metrics
                results[str(horizon)] = report
            write_json(stage/"summary.json",results)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run())
