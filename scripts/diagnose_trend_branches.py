"""Attribute development errors to the fixed trend and price states on their original dates."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, read
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.optimization import directional_rows
from violet_nas_preview_gen.project import content_digest, digest, write_json


def branch_rows(frames):
    full = directional_rows(frames["options"])
    data = full[["trend", "price", "realized_return", "return_scale"]].copy()
    data["block"] = 0
    for k, indexes in enumerate(np.array_split(np.arange(len(data)), 4), 1):
        data.iloc[indexes, data.columns.get_loc("block")] = k
    data["up"] = data.realized_return.gt(0)
    data["large_down"] = -np.log1p(data.realized_return) >= data.return_scale
    for stage, frame in frames.items():
        subset = directional_rows(frame)
        if not data.realized_return.equals(subset.realized_return):
            raise ValueError("Branch attribution changed scoring dates")
        data[stage] = subset.p_up
    rows = []
    for (trend, price), group in data.groupby(["trend","price"],sort=True):
        for block, sub in [(0,group), *group.groupby("block",sort=True)]:
            core = sub.price_probability
            rows.append({"trend":trend,"price":price,"block":int(block),"origins":len(sub),
                         "actual_up":int(sub.up.sum()),"actual_down":int((~sub.up).sum()),
                         "core_mean_up":float(core.mean()),"actual_up_share":float(sub.up.mean()),
                         "core_correct_down":int((core.lt(.5) & ~sub.up).sum()),
                         "full_correct_down":int((sub.options.lt(.5) & ~sub.up).sum()),
                         "actual_large_down":int(sub.large_down.sum()),
                         "core_correct_large_down":int((core.lt(.5) & sub.large_down).sum()),
                         "full_correct_large_down":int((sub.options.lt(.5) & sub.large_down).sum()),
                         "core_brier_gain_vs_prior":float(((sub.prior-sub.up)**2-(core-sub.up)**2).mean()),
                         "aux_brier_gain_vs_core":float(((core-sub.up)**2-(sub.options-sub.up)**2).mean())})
    result = pd.DataFrame(rows)
    total = result[result.block.eq(0)]
    if total.origins.sum()!=len(data) or total.actual_down.sum()!=int((~data.up).sum()):
        raise ValueError("State attribution failed to reconcile")
    return result


def run(study):
    dev = study/"development"
    verify(dev)
    spec = {"study":study.name,"development_sha256":digest(dev/"completion.json"),
            "source":digest(Path(__file__)),"usage":"Descriptive localization on development only. "
            "Block 0 is the full period, 1-4 are consecutive quarters by directional observation count."}
    dest = PROJECT.artifacts/"diagnostics"/("trend-branches-"+content_digest(spec)[:16])
    with PROJECT.lock("trend-branch-attribution"):
        if dest.exists():
            verify(dest)
            return dest
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)
            for h in (1,5):
                rows = {}
                for name in ("prior","price","options"):
                    data = pd.read_parquet(dev/f"h{h}/{name}-scored.parquet")
                    key = "price_probability" if name == "price" else name
                    rows[key] = data
                frame = branch_rows(rows)
                expected = read(dev/"summary.json")[str(h)]["options"]["direction_diagnostics"]
                if frame.loc[frame.block.eq(0),"full_correct_down"].sum()!=expected["correct_down"]:
                    raise ValueError("Downside attribution differs from original")
                frame.to_csv(stage/f"h{h}.csv",index=False)
            write_json(stage/"inputs.json",spec)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    print(run(parser.parse_args().study))

