"""Read the last published cumulative PHOTO sample per date. Never add snapshots."""
import gzip
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import numpy as np
import pandas as pd

from experiments.v0_4.run import seal,verify
from violet_nas_preview_gen.project import Project,content_digest,digest,now,write_json

BASE="https://emi.nasdaq.com/Options/Trade%20Outline/PHOTO/PHOTO/Intraday_6month_history/"
BINS=("< 100","100 - 199","> 199")
KEY=["Trade Date","Underlying Symbol","Option Symbol","Expiration Date","Strike Price","Product Kind"]
FLOW=[f"Customer Opening {side} Volume {size}" for side in ("Buy","Sell") for size in BINS]


def last_files(index):
    names=re.findall(r'href="[^"]*/(Intra_Day_Trade_Outline_\d{8}_\d{2}_\d{2}_\d{2}\.csv\.gz)"',unquote(index),re.I)
    if not names or len(names)!=len(set(names)):
        raise ValueError("Missing or duplicated archive links")
    by_date={}
    for name in sorted(names):
        day=name.split("_")[4]
        by_date[day]=name
    return list(by_date.values())


def aggregate(frame,day):
    target=frame[frame["Underlying Symbol"].eq("QQQ") & frame["Option Symbol"].eq("QQQ")].copy()
    if target.empty or not target["Trade Date"].astype(str).eq(day).all() or target.duplicated(KEY).any():
        raise ValueError(f"Missing, wrong-date or duplicate QQQ series for {day}")
    if not target["Product Kind"].isin(["P","C"]).all():
        raise ValueError("Unknown option kind")
    nums=target[FLOW].apply(pd.to_numeric,errors="raise")
    if not np.isfinite(nums).all(axis=None) or (nums<0).any(axis=None) or (nums%1!=0).any(axis=None):
        raise ValueError("Invalid customer opening contract count")
    sums={}
    for kind in ("P","C"):
        part=nums[target["Product Kind"].eq(kind)]
        for side in ("Buy","Sell"):
            cols=[f"Customer Opening {side} Volume {k}" for k in BINS]
            sums[kind+side]=int(part[cols].sum().sum())
    total=sum(sums.values())
    net=sums["PBuy"]-sums["PSell"]-sums["CBuy"]+sums["CSell"]
    return dict(date=pd.Timestamp(day).date().isoformat(),series=len(target),**sums,total=total,
                pressure=net/total if total else None)


def extract(path,name):
    day=name.split("_")[4]
    with gzip.open(path,"rt") as f:
        if "Intra-Day PHLX Options Trade Outline" not in f.readline():
            raise ValueError("Unexpected report type")
        if not f.readline().startswith("Note: Columns 10 through 16"):
            raise ValueError("Missing intraday report field notice")
        rows=pd.read_csv(f,usecols=KEY+FLOW,low_memory=False)
    return aggregate(rows,day)


def download(url,path):
    subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","2","--max-time","45",
                    url,"-o",str(path)],check=True)


def snapshot(project):
    folder=project.data/"external/nasdaq-trade-outline"
    folder.mkdir(exist_ok=True,parents=True)
    cache=folder/"cumulative"
    cache.mkdir(exist_ok=True)
    index=folder/"intraday-index.html"
    with project.lock("phlx-flow"):
        if not index.exists():
            with TemporaryDirectory(dir=folder) as tmp:
                p=Path(tmp)/"index"
                download(BASE,p)
                last_files(p.read_text())
                p.rename(index)
        names=last_files(index.read_text())
        dest=folder/("snapshot-"+content_digest([digest(index),digest(__file__)])[:16])
        if dest.exists():
            verify(dest)
            from json import loads
            for item in loads((dest/"manifest.json").read_text())["files"]:
                if digest(cache/item["file"])!=item["sha256"]:
                    raise ValueError("Changed raw PHOTO input")
            return dest
        def collect(name):
            path=cache/name
            if not path.exists():
                with TemporaryDirectory(dir=cache) as tmp:
                    staged=Path(tmp)/name
                    download(BASE+name,staged)
                    row=extract(staged,name)
                    staged.rename(path)
            else:
                row=extract(path,name)
            return dict(**row,snapshot_time=":".join(name.removesuffix(".csv.gz").split("_")[-3:])),dict(file=name,sha256=digest(path))
        with ThreadPoolExecutor(max_workers=4) as pool:
            items=list(pool.map(collect,names))
        with TemporaryDirectory(dir=folder) as tmp:
            stage=Path(tmp)/"output"
            write_json(stage/"manifest.json",dict(directory=BASE,index_sha256=digest(index),created_at=now(),
                mode="Research sample; archive copies lack historic receipt timestamps.",files=[rec for _,rec in items]))
            pd.DataFrame([row for row,_ in items]).to_parquet(stage/"flows.parquet",index=False)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__=="__main__":
    print(snapshot(Project()))
