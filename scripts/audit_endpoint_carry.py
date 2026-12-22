"""How much does the first move distinguish the endpoint and the remaining four sessions?"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from experiments.wave_reliability_study import NESTED
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import content_digest, digest, write_json


def split_risks(first, target):
    first, target = np.asarray(first), np.asarray(target)
    valid = np.isfinite(target) & (target != 0) & np.isfinite(first)
    after_down = valid & (first < 0)
    after_up = valid & (first > 0)
    # Resample the entire original timeline, retaining adjacent overlapping labels.
    counts = np.column_stack((after_down & (target < 0), after_down, after_up & (target < 0), after_up))
    totals = counts.sum(axis=0)
    n = len(first)
    rng = np.random.default_rng(73142)
    starts = rng.integers(0,n,size=(1000,int(np.ceil(n/20))))
    idx = ((starts[:,:,None]+np.arange(20))%n).reshape(1000,-1)[:,:n]
    block = counts[idx].sum(axis=1)
    block = block[(block[:,1]>0)&(block[:,3]>0)]
    if not len(block) or not min(totals[1],totals[3]):
        raise ValueError("Both first-day signs need observed nonflat endpoints")
    diff = block[:,0]/block[:,1] - block[:,2]/block[:,3]
    return dict(down_after_down=int(totals[0]),n_after_down=int(totals[1]),down_after_up=int(totals[2]),
                n_after_up=int(totals[3]),risk_difference=float(totals[0]/totals[1]-totals[2]/totals[3]),
                ci95=np.quantile(diff,[.025,.975]).tolist())


def run():
    source=verify_inputs(REFERENCE)
    folder=NESTED/"development"
    verify(folder)
    spec=dict(code=digest(Path(__file__)),market=source["market_sha256"],history=digest(folder/"completion.json"),
              rule="Post-score description of actual first sign against origin-to-fifth and first-to-fifth "
              "nonflat returns, separately. Same market chain, no lookahead allowed in any forecast. "
              "Risk differences with 20-day circular block bootstrap, 1000 replicates, seed 73142.")
    output=PROJECT.artifacts/"diagnostics"/("endpoint-carry-"+content_digest(spec)[:16])
    with PROJECT.lock("endpoint-carry"):
        if output.exists():
            verify(output)
            return output
        market=pd.read_parquet(ROOT/source["market_path"],filters=[("date","<",source["holdout_start"])])
        daily,five=[pd.read_parquet(folder/f"h{h}/scored.parquet",columns=["date","realized_return"]) for h in (1,5)]
        pd.testing.assert_series_equal(daily.date,five.date)
        pos=pd.Index(market.date).get_indexer(daily.date)
        if (pos<0).any():
            raise ValueError("Archived origin missing")
        for h,table in ((1,daily),(5,five)):
            np.testing.assert_array_equal(matured_labels(market,h).iloc[pos],table.realized_return)
        remaining=matured_labels(market,4).iloc[pos+1].to_numpy()
        result=dict(endpoint=split_risks(daily.realized_return,five.realized_return),
                    remaining_four=split_risks(daily.realized_return,remaining))
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage=Path(tmp)/"results"
            write_json(stage/"protocol.json",spec)
            write_json(stage/"summary.json",result)
            seal(stage)
            stage.rename(output)
    return output


if __name__=="__main__":
    print(run())
