"""Exploratory screen of one-day-lagged QQQ customer opening flow, with unchanged NQ endpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import phlx_flow
from experiments.daily_structure.run import PROJECT
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal,verify
from scripts.audit_shared_pressure import within_price
from violet_nas_preview_gen.project import content_digest,digest,now,write_json


def align(ledger,flows):
    if not ledger.date.is_unique or not ledger.date.is_monotonic_increasing or not flows.date.is_unique:
        raise ValueError("Unordered or duplicate sessions")
    # One exchange trading date must exactly match the previous NQ origin. No carry across missing rows.
    keys=ledger[["date","trend","price","wave","available_at"]].assign(flow_date=ledger.date.shift())
    return keys.merge(flows.rename(columns={"date":"flow_date"}),on="flow_date",how="left",validate="many_to_one")


def screen(frame):
    dated=frame[frame.pressure.notna()]
    span=frame[frame.date.between(dated.date.min(),dated.date.max())]
    valid=(span.pressure.notna() & span.realized_return.notna() & span.realized_return.ne(0)
           & span.trend.eq("rising") & span.price.ne("breach"))
    obs=span[valid]
    states=sorted(set(zip(obs.price,obs.wave)))
    daily=np.zeros((len(span),len(states),5))
    for k,(price,wave) in enumerate(states):
        ix=valid & span.price.eq(price) & span.wave.eq(wave)
        x=span.loc[ix,"pressure"].to_numpy()
        y=span.loc[ix,"realized_return"].lt(0).to_numpy(float)
        daily[ix,k]=np.column_stack([np.ones(len(x)),x,y,x*x,x*y])
    rng=np.random.default_rng(73142)
    draws=[]
    for _ in range(1000):
        starts=rng.integers(0,len(span),size=(len(span)+19)//20)
        idx=((starts[:,None]+np.arange(20))%len(span)).ravel()[:len(span)]
        value=within_price(daily[idx].sum(axis=0))
        if value is not None:
            draws.append(value)
    return dict(original_dates=len(frame),overlapping_dates=len(dated),span=len(span),selected=len(obs),
        positive_n=int(obs.pressure.gt(0).sum()),positive_down=int((obs.pressure.gt(0)&obs.realized_return.lt(0)).sum()),
        other_n=int(obs.pressure.le(0).sum()),other_down=int((obs.pressure.le(0)&obs.realized_return.lt(0)).sum()),
        slope=within_price(daily.sum(axis=0)),ci95=np.quantile(draws,[.025,.975]).tolist() if len(draws)==1000 else None,
        quarters=[within_price(q.sum(axis=0)) for q in np.array_split(daily,4)])


def run():
    parent=PARENT/"development"
    verify(parent)
    archive=phlx_flow.snapshot(PROJECT)
    spec=dict(inputs=digest(archive/"completion.json"),development=digest(parent/"completion.json"),
        code=digest(__file__),projection=digest(Path(__file__).resolve().parents[1]/"scripts/audit_shared_pressure.py"),
        hypothesis="Higher customer opening put buys minus sells less call buys minus sells, divided by total "
        "customer opening contracts across three size buckets of unadjusted QQQ-root series on PHLX, "
        "predicts more down endpoints before breach in rising NQ. Last cumulative snapshot only, lagged "
        "exactly one NQ session with missing fallback. Test association within price/wave strata. "
        "Primary 5 days, secondary 1; 20-day chronological circular blocks, same seed, no tuning. "
        "Historical delivery of these 2014 copies unverified. Study only; no blind or production score.")
    dest=PROJECT.artifacts/"diagnostics"/("phlx-flow-"+content_digest(spec)[:16])
    with PROJECT.lock("phlx-flow-study"):
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"audit"
            write_json(stage/"protocol.json",dict(spec,registered_at=now()))
            flows=pd.read_parquet(archive/"flows.parquet")
            result={}
            for h in (1,5):
                old=parent/f"h{h}"
                ledger=pd.read_parquet(old/"predictions.parquet",filters=[("stage","==","price")])
                inputs=align(ledger,flows)
                p=stage/f"h{h}-inputs.parquet"
                inputs.to_parquet(p,index=False)
                write_json(stage/f"h{h}-seal.json",dict(sha256=digest(p),at=now()))
                truth=pd.read_parquet(old/"price-scored.parquet",columns=["date","realized_return"])
                if not truth.date.equals(inputs.date):
                    raise ValueError("Changed scoring dates")
                result[str(h)]=screen(inputs.merge(truth,on="date",validate="one_to_one"))
            write_json(stage/"summary.json",dict(results=result,flow_dates=len(flows),
                first=flows.date.min(),last=flows.date.max(),snapshot=str(archive.relative_to(PROJECT.root)),
                historically_receipt_verified=0))
            seal(stage)
            stage.rename(dest)
    return dest


if __name__=="__main__":
    print(run())
