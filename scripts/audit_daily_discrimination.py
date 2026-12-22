"""How well do daily forecasts distinguish up and down endpoints under the same fit?"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, read
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.forward.protocol import REFERENCE
from violet_nas_preview_gen.project import content_digest, digest, write_json


def same_fit(frame):
    if not frame.date.is_unique or not frame.date.is_monotonic_increasing or not frame.fit_date.is_monotonic_increasing:
        raise ValueError("Invalid forecast chronology")
    columns = ["recent_up_frequency","raw_p_up","p_up"]
    if not frame[columns].apply(lambda x:x.between(0,1).all()).all():
        raise ValueError("Missing or invalid probability")
    records = []
    for fit, group in frame.groupby("fit_date",sort=False):
        if group.recent_up_frequency.nunique()!=1:
            raise ValueError("Historical frequency changed within a fit")
        up, down = group[group.realized_return.gt(0)],group[group.realized_return.lt(0)]
        pairs = len(up)*len(down)
        row = dict(fit=fit, origins=len(group), pairs=pairs)
        for key in columns:
            delta = up[key].to_numpy()[:,None]-down[key].to_numpy()
            row[key] = float((delta>0).sum()+.5*(delta==0).sum())
        records.append(row)
    rows = pd.DataFrame(records)
    terms = rows[columns].to_numpy()
    pairs = rows.pairs.to_numpy()
    count = len(rows)
    if pairs.sum()==0 or count<2:
        raise ValueError("At least two fits and one contrasting pair are required")
    # Two adjacent refit batches keep overlapping target windows together within blocks.
    rng = np.random.default_rng(73142)
    starts = rng.integers(count,size=(1000,(count+1)//2))
    draws = ((starts[:,:,None]+np.arange(2))%count).reshape(1000,-1)[:,:count]
    sizes = pairs[draws].sum(axis=1)
    nonempty = sizes>0
    sims = terms[draws[nonempty]].sum(axis=1)/sizes[nonempty,None]
    return dict(origins=len(frame),fits=count,mixed_fits=int((pairs>0).sum()),pairs=int(pairs.sum()),
                ordering={key:dict(value=float(terms[:,i].sum()/pairs.sum()),
                                   descriptive_ci95=np.quantile(sims[:,i],[.025,.975]).tolist())
                          for i,key in enumerate(columns)},
                raw_bearish=int(frame.raw_p_up.lt(.5).sum()), final_bearish=int(frame.p_up.lt(.5).sum()))


def run():
    study = PROJECT.artifacts/"studies"/REFERENCE
    arms = read(study/"challengers.json")["selections"]
    if digest(study/"challengers.json")!=read(study/"challengers-seal.json")["sha256"]:
        raise ValueError("Challenger registration changed")
    inputs = {}
    for phase in ("development","comparison"):
        for h in (1,5):
            folder, = (study/phase/f"h{h}").glob(arms[str(h)]["key"]+"-*")
            verify(folder)
            inputs[f"{phase}_{h}"] = folder/"scored.parquet"
    spec = dict(code=digest(__file__),inputs={key:digest(p) for key,p in inputs.items()},
                rule="Relative order of a realized-up vs realized-down origin sharing the same fit. "
                "Count ties at half. Weight by number of pairs, exclude exact flat endpoints from "
                "pairs only. Compare history frequency, raw and calibrated forecasts. Descriptive "
                "two-consecutive-fit circular bootstrap; 1000 draws. Existing exposed phases only; no refit.")
    target = PROJECT.artifacts/"diagnostics"/("daily-discrimination-"+content_digest(spec)[:16])
    with PROJECT.lock("daily-discrimination"):
        if target.exists():
            verify(target)
            return target
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp)/"result"
            write_json(stage/"summary.json",dict(spec=spec,results={
                k:same_fit(pd.read_parquet(p)) for k,p in inputs.items()}))
            seal(stage)
            stage.rename(target)
    return target


if __name__=="__main__":
    print(run())
