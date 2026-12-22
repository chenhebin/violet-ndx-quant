"""Archive Thursday ALFRED versions of the Chicago Fed weekly risk subindex."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json

FIRST = "2012-07-05"
SERIES = "NFCIRISK"


def parse(payload, dates):
    frame = pd.read_csv(BytesIO(payload),index_col="observation_date")
    expected = [SERIES+"_"+date.replace("-","") for date in dates]
    if list(frame.columns) != expected or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Unexpected vintage headers or duplicate/unordered observation dates")
    rows = []
    for date, col in zip(dates,expected):
        x = pd.to_numeric(frame[col].dropna(),errors="raise")
        obs = pd.to_datetime(x.index,format="%Y-%m-%d",errors="raise")
        if (obs > pd.Timestamp(date)).any() or not (obs.day_of_week==4).all() or not np.isfinite(x).all():
            raise ValueError("Invalid weekly observation in vintage")
        end = pd.Timestamp(date)-pd.Timedelta(days=6)
        if pd.Timestamp(date).weekday()!=3:
            raise ValueError("Expected Thursday vintage")
        pair = [d.date().isoformat() for d in (end-pd.Timedelta(days=7),end)]
        change = float(x[pair[1]]-x[pair[0]]) if all(k in x for k in pair) else None
        usable = (pd.Timestamp(date)+pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")
        rows.append(dict(vintage=date, observed=pair[1] if change is not None else None,
                         available_at=usable,change=change))
    return rows


def fetch(batch, folder):
    dates = list(batch)
    n = len(dates)
    query = dict(id=",".join([SERIES]*n),vintage_date=",".join(dates),coed=",".join(dates),
                 cosd=",".join([(pd.Timestamp(d)-pd.Timedelta(days=20)).date().isoformat() for d in dates]))
    url = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?"+urlencode(query)
    path = folder/(dates[0]+"_"+dates[-1]+".csv")
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(url,timeout=25) as res:
                    payload = res.read(100001)
                if len(payload)>100000:
                    raise ValueError("Oversized response")
                parse(payload,dates)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(payload)
                tmp.replace(path)
                break
            except OSError:
                if attempt==2:
                    raise
                time.sleep(2**attempt)
    return parse(path.read_bytes(),dates),dict(file=path.name,url=url,sha256=digest(path))


def snapshot(project,last):
    dates = pd.date_range(FIRST,last,freq="W-THU").strftime("%Y-%m-%d").tolist()
    parent = project.data/"external/alfred/nfci-risk"
    cache = parent/"requests"
    cache.mkdir(parents=True,exist_ok=True)
    target = parent/("snapshot-"+content_digest([dates,digest(__file__)])[:16])
    with project.lock("nfci-risk"):
        if not target.exists():
            chunks = [dates[i:i+8] for i in range(0,len(dates),8)]
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(lambda ds: fetch(ds,cache),chunks))
            with TemporaryDirectory(dir=parent) as tmp:
                stage = Path(tmp)/"data"
                records = [row for rows,_ in results for row in rows]
                if [r["vintage"] for r in records] != dates:
                    raise ValueError("Missing or unordered vintage snapshots")
                write_json(stage/"manifest.json",dict(created=now(),first=FIRST,through=dates[-1],
                    series=SERIES,files=[entry for _,entry in results]))
                pd.DataFrame(records).to_parquet(stage/"vintages.parquet",index=False)
                seal(stage)
                stage.rename(target)
        verify(target)
        for source in json.loads((target/"manifest.json").read_text())["files"]:
            if digest(cache/source["file"])!=source["sha256"]:
                raise ValueError("Raw vintage file changed")
    return target


def align(market, vintages):
    cutoffs = pd.to_datetime(market.available_at,utc=True)
    if not cutoffs.is_monotonic_increasing or not cutoffs.is_unique:
        raise ValueError("Unordered cutoffs")
    latest = pd.merge_asof(pd.DataFrame(dict(date=market.date,cutoff=cutoffs)),vintages,
                           left_on="cutoff",right_on="available_at",tolerance=pd.Timedelta(days=7),
                           direction="backward")
    # Missing this week's version stays missing, including daylight-saving transitions.
    local = latest.cutoff.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    wanted = local - pd.to_timedelta((local.dt.day_of_week-4)%7+1,unit="D")
    latest["change"] = latest.change.where(latest.vintage.eq(wanted.dt.strftime("%Y-%m-%d")))
    return latest.set_index("date")


if __name__ == "__main__":
    from experiments.distribution_study import REFERENCE
    from experiments.daily_structure.run import read
    print(snapshot(Project(),read(REFERENCE/"protocol.json")["development_end"]))
