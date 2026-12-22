"""Historical screen for overnight price direction inside a frozen price and wave state."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from scripts.audit_shared_pressure import within_price
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

COMMIT = "93060062c517fd345f2a3fc7c213dac45bc26a53"
SOURCE = PROJECT.data / "external/nq-session-replication" / COMMIT


def align(ledger, sessions):
    if not ledger.date.is_unique or not ledger.date.is_monotonic_increasing or not sessions.date.is_unique:
        raise ValueError("Invalid dates")
    signs = sessions[["asia_dir", "london_dir"]]
    if not signs.isin([-1, 0, 1]).all(axis=None):
        raise ValueError("Invalid session direction")
    observation = sessions[["date"]].assign(pressure=-signs.mean(axis=1))
    joined = ledger[["date","available_at","trend","price","wave"]].merge(observation, on="date", how="left",
                                                                       validate="one_to_one")
    cutoff = pd.to_datetime(joined.available_at, utc=True)
    london_end = (pd.to_datetime(joined.date+" 05:00").dt.tz_localize("America/New_York").dt.tz_convert("UTC"))
    joined["measurement_end"] = london_end.where(joined.pressure.notna())
    if joined.measurement_end.gt(cutoff).any():
        raise ValueError("Incomplete London window at the cutoff")
    return joined


def association(frame):
    eligible = frame.pressure.notna() & frame.realized_return.notna() & frame.realized_return.ne(0)
    subset = frame.loc[eligible].copy()
    subset["down"] = subset.realized_return.lt(0)
    states = ["trend","price","wave"]
    groups = list(subset.groupby(states, sort=True))
    cells = np.zeros((len(frame),len(groups),5))
    for k, (_, group) in enumerate(groups):
        x, y = group.pressure.to_numpy(), group.down.to_numpy(dtype=float)
        cells[frame.index.get_indexer(group.index), k] = np.column_stack([np.ones(len(x)),x,y,x*x,x*y])
    cumulative = np.concatenate([np.zeros_like(cells[:1]), cells.cumsum(axis=0)])
    rng = np.random.default_rng(73142)
    sims = []
    blocks, rem = divmod(len(frame), 20)
    for _ in range(1000):
        starts = rng.integers(0, len(frame)-19, size=blocks)
        draw = (cumulative[starts+20]-cumulative[starts]).sum(axis=0)
        if rem:
            last = rng.integers(0,len(frame)-rem+1)
            draw += cumulative[last+rem]-cumulative[last]
        estimate = within_price(draw)
        if estimate is not None:
            sims.append(estimate)
    return dict(origins=len(frame), matched=int(frame.pressure.notna().sum()), nonflat=len(subset),
                cells=len(groups), slope=within_price(cells.sum(axis=0)),
                descriptive_ci95=np.quantile(sims,[.025,.975]).tolist() if len(sims)==1000 else None,
                period_slopes=[within_price(p.sum(axis=0)) for p in np.array_split(cells,4)],
                groups=[dict(pressure=float(level),n=len(group),down=int(group.down.sum()))
                        for level,group in subset.groupby("pressure")])


def run():
    source = SOURCE/"ml_dataset1.csv"
    manifest = json.loads((SOURCE/"sources.json").read_text())
    if any(digest(SOURCE/name)!=meta["sha256"] for name,meta in manifest.items()):
        raise ValueError("Changed research inputs")
    parent = PARENT/"development"
    verify(parent)
    spec = dict(source=digest(source), source_commit=COMMIT, sources_file=digest(SOURCE/"sources.json"),
                parent=digest(parent/"completion.json"), code=digest(__file__),
                projection=digest(PROJECT.root/"scripts/audit_shared_pressure.py"),
                rule="Same-date pressure = minus half the sum of Asia and London return signs. "
                "All exact source dates; retain every original NQ development origin. Original nonflat "
                "5-day primary / 1-day secondary outcome. Fixed within-(trend,price,wave) linear projection, "
                "1000 chronological 20-day block draws. No signal thresholds or fitting a forecast. "
                "No verified actual historic receipt, data derived from a vendor continuous series. "
                "Range target, forecasts, exclusions and news are not model inputs.")
    dest = PROJECT.artifacts/"diagnostics"/("overnight-sessions-"+content_digest(spec)[:16])
    with PROJECT.lock("overnight-sessions"):
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"result"
            write_json(stage/"protocol.json",dict(spec, registered_at=now()))
            sessions = pd.read_csv(source, usecols=["date","asia_dir","london_dir"])
            results = {}
            for h in (5,1):
                old = parent/f"h{h}"
                ledger = pd.read_parquet(old/"predictions.parquet", filters=[("stage","==","wave")])
                inputs = align(ledger, sessions)
                path = stage/f"h{h}-inputs.parquet"
                inputs.to_parquet(path,index=False)
                write_json(stage/f"h{h}-seal.json",dict(at=now(),sha256=digest(path)))
                truth = pd.read_parquet(old/"wave-scored.parquet",columns=["date","realized_return"])
                if not inputs.date.equals(truth.date):
                    raise ValueError("Changed origin calendar")
                results[str(h)] = association(inputs.merge(truth,on="date",validate="one_to_one"))
            write_json(stage/"summary.json",results)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run())
