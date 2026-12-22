"""Within a fixed NQ path, does the opening component of the last five sessions matter?"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.finra_market_control import partial_slopes
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def inputs(market):
    if not market.date.is_monotonic_increasing or not market.date.is_unique:
        raise ValueError("Invalid market chronology")
    valid = market.valid_contract & market.open.gt(0) & market.close.gt(0) & market["return"].gt(-1)
    total = np.log1p(market["return"].where(valid))
    during = np.log(market.close.where(valid)/market.open.where(valid))
    parts = pd.DataFrame(dict(opening=total-during, total=total))
    trailing = parts.groupby(market.segment,sort=False).transform(lambda values: values.rolling(5).sum())
    return trailing.assign(date=market.date)


def estimate(frame):
    data = frame.reset_index(drop=True)
    use = data.dropna(subset=["opening", "total", "realized_return"])
    use = use[use.realized_return.ne(0)]
    groups = use.groupby(["trend", "price", "wave"])
    moments = np.zeros((len(data), groups.ngroups, 9))
    for k, (_, group) in enumerate(groups):
        opening, total = group.opening.to_numpy(), group.total.to_numpy()
        down = group.realized_return.lt(0).to_numpy(float)
        moments[group.index,k] = np.column_stack([np.ones(len(group)), opening,total,down,
            opening**2,total**2,opening*total,opening*down,total*down])
    cumulative = np.concatenate([np.zeros_like(moments[:1]), moments.cumsum(axis=0)])
    block = 20
    blocks, tail = divmod(len(data),block)
    rng = np.random.default_rng(73142)
    draws = []
    for _ in range(1000):
        starts = rng.integers(0,len(data)-block+1,size=blocks)
        draw = (cumulative[starts+block]-cumulative[starts]).sum(axis=0)
        if tail:
            j = rng.integers(0,len(data)-tail+1)
            draw += cumulative[j+tail]-cumulative[j]
        beta = partial_slopes(draw)
        if beta is not None:
            draws.append(beta[0])
    slope = partial_slopes(moments.sum(axis=0))[0]
    quarters = [partial_slopes(x.sum(axis=0))[0] for x in np.array_split(moments,4)]
    ci = np.quantile(draws,[.025,.975]).tolist() if len(draws)==1000 else None
    return dict(origins=len(data), available=int(data.opening.notna().sum()), nonflat=len(use),
                slope=slope, ci95=ci, contiguous_quarters=quarters,
                research_screen=bool(ci and ci[0]*ci[1]>0 and all(slope*q>0 for q in quarters)),
                opening_quartiles=use.opening.quantile([.25,.5,.75]).tolist())


def run():
    parent = PARENT/"development"
    verify(parent)
    source = verify_inputs(REFERENCE)
    spec = dict(parent=digest(parent/"completion.json"), market=source["market_sha256"],
                code=digest(__file__), projection=digest(ROOT/"experiments/finra_market_control.py"),
                rule="Primary 5d and secondary 1d development-only conditional association. Over the five "
                "most recent completed sessions, decompose same-contract chain log returns into open to "
                "reported daily close and remainder. Express remainder and net return in units of the "
                "origin ATR fraction. Within existing trend/price/wave, project future down indicator "
                "on both remainder and net return. Thus compare moves of equal net size. No clipping, "
                "threshold fitting or abstention. Whole original development calendar, 1000 moving "
                "blocks of 20 and four consecutive quarters. Only consider forecasting if primary "
                "partial opening effect interval excludes zero and sign agrees in all four quarters. "
                "Archived daily open/close do not identify an equity daytime or overnight trading session.")
    target = PROJECT.artifacts/"diagnostics"/("opening-component-"+content_digest(spec)[:16])
    with PROJECT.lock("opening-component"):
        if target.exists():
            verify(target)
            return target
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp)/"result"
            write_json(stage/"protocol.json",dict(spec,registered_at=now()))
            market = pd.read_parquet(ROOT/source["market_path"], filters=[("date","<=",source["development_end"])])
            parts = inputs(market)
            results = {}
            for h in (5,1):
                path = parent/f"h{h}"
                ledger = pd.read_parquet(path/"predictions.parquet",filters=[("stage","==","wave")],
                          columns=["date","available_at","trend","price","wave","return_scale"])
                joined = ledger.merge(parts, on="date",how="left",validate="one_to_one")
                atr = joined.return_scale/np.sqrt(h)
                joined[["opening","total"]] = joined[["opening","total"]].div(atr,axis=0)
                frozen = stage/f"h{h}-inputs.parquet"
                joined.to_parquet(frozen, index=False)
                write_json(stage/f"h{h}-seal.json",dict(sha256=digest(frozen),at=now()))
                truth = pd.read_parquet(path/"wave-scored.parquet",columns=["date","realized_return"])
                pd.testing.assert_series_equal(joined.date,truth.date)
                results[str(h)] = estimate(joined.merge(truth,on="date",validate="one_to_one"))
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(target)
    return target


if __name__ == "__main__":
    print(run())
