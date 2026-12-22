"""Test weekly financial-risk deterioration inside one as-of NQ rebound state."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import nfci_vintages
from experiments.daily_structure.run import PROJECT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

LOW = PROJECT.artifacts/"studies/low-phase-d2ad392a9f86093a"


def difference(counts):
    """Slope of down outcome on tightening after within-wave demeaning.

    counts[wave, risk, 0/1] contains total observations and downs. Strata with
    no observations in one arm contribute zero to the common-support contrast.
    """
    n, downs = counts[...,0], counts[...,1]
    valid = n.min(axis=1)>0
    if not valid.any():
        return None
    n = n[valid]
    rates = downs[valid]/n
    weights = n.prod(axis=1)/n.sum(axis=1)
    return float(np.average(rates[:,1]-rates[:,0],weights=weights))


def analysis(rows):
    nonflat = rows.realized_return.notna() & rows.realized_return.ne(0)
    branch = rows.trend.eq("falling") & rows.price.eq("aligned") & rows.low_phase.eq("unconfirmed_bounce")
    take = branch & nonflat & rows.change.notna()
    names = sorted(rows.loc[take,"wave"].unique())
    daily = np.zeros((len(rows),len(names),2,2),dtype=int)
    for w,name in enumerate(names):
        for arm in (0,1):
            mask = take & rows.wave.eq(name) & rows.change.gt(0).eq(bool(arm))
            daily[mask,w,arm,0] = 1
            daily[mask,w,arm,1] = rows.loc[mask,"realized_return"].lt(0)
    totals = daily.sum(axis=0)
    # Bootstrap consecutive forecast origins, keeping repeated weekly readings together within blocks.
    timeline = daily[rows.date.ge(nfci_vintages.FIRST)]
    block = 20
    cumsum = np.concatenate([np.zeros_like(timeline[:1]),timeline.cumsum(axis=0)])
    rng = np.random.default_rng(73142)
    full,tail = divmod(len(timeline),block)
    draws = []
    for _ in range(1000):
        starts = rng.integers(len(timeline)-block+1,size=full)
        counts = (cumsum[starts+block]-cumsum[starts]).sum(axis=0)
        if tail:
            last = rng.integers(len(timeline)-block+1)
            counts += cumsum[last+tail]-cumsum[last]
        estimate = difference(counts)
        if estimate is not None:
            draws.append(estimate)
    ci = np.quantile(draws,[.025,.975]).tolist() if len(draws)==1000 else None
    periods = [difference(group.sum(axis=0)) for group in np.array_split(timeline,4)]
    return dict(origins=len(rows),nonflat=int(nonflat.sum()),branch_nonflat=int((branch & nonflat).sum()),
                branch_with_version=int(take.sum()),risk_weeks=int(rows.loc[take,"vintage"].nunique()),
                stratified_difference=difference(totals),ci95=ci,quarters=periods,
                states={name:{"not_rising":totals[i,0].tolist(),"rising":totals[i,1].tolist()}
                        for i,name in enumerate(names)},all_states=totals.sum(axis=0).tolist())


def run():
    source = verify_inputs(REFERENCE)
    verify(LOW,"registration.json")
    verify(LOW/"development")
    archive = nfci_vintages.snapshot(PROJECT,source["development_end"])
    spec = dict(reference=digest(REFERENCE/"protocol.json"),parent=digest(LOW/"development/completion.json"),
                snapshot=digest(archive/"completion.json"),sources=[digest(__file__),digest(nfci_vintages.__file__)],
                hypothesis="In falling/aligned NQ with a rebound above its running closing low that has not yet "
                "confirmed a low, higher weekly NFCIRISK vs the previous Friday within the same Thursday vintage "
                "is associated with more down endpoints than flat/lower weekly risk, within identical wave states. "
                "Last Thursday as of Friday NY midnight, no forward fill across missing vintages. "
                "Primary 5 sessions, secondary 1. No thresholds searched. Direction given nonflat. "
                "Freeze before evaluation. Before fitting require primary positive lower interval and all four "
                "quarter estimates positive. Moving blocks of 20 NQ origins, 1000 draws, from source era. "
                "Prior studies used development outcomes; this is a development screen, not blind proof.")
    dest = PROJECT.artifacts/"diagnostics"/("nfci-rebound-"+content_digest(spec)[:16])
    with PROJECT.lock("nfci-rebound"):
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"audit"
            write_json(stage/"protocol.json",dict(spec,registered=now()))
            versions = pd.read_parquet(archive/"vintages.parquet")
            summary = {}
            for h in (1,5):
                base = pd.read_parquet(LOW/"development"/f"h{h}/predictions.parquet")
                ext = nfci_vintages.align(base,versions)
                features = base.merge(ext[["vintage","observed","change"]],on="date",validate="one_to_one")
                file = stage/f"h{h}-inputs.parquet"
                features.to_parquet(file,index=False)
                write_json(stage/f"h{h}-inputs.json",dict(at=now(),sha256=digest(file)))
                scored = pd.read_parquet(LOW/"development"/f"h{h}/scored.parquet",columns=["date","realized_return"])
                if not scored.date.equals(features.date):
                    raise ValueError("Development coverage changed")
                summary[str(h)] = analysis(features.merge(scored,on="date",validate="one_to_one"))
            primary = summary["5"]
            write_json(stage/"results.json",dict(horizons=summary,available_vintages=int(versions.change.notna().sum()),
                requested_vintages=len(versions),snapshot=str(archive.relative_to(PROJECT.root)),
                proceed=bool(primary["ci95"] and primary["ci95"][0]>0 and all(v is not None and v>0 for v in primary["quarters"]))))
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run())
