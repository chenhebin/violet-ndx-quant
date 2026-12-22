"""Daily paired ALFRED volatility vintages for the frozen NQ research calendar."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.error import HTTPError
from pathlib import Path
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

FIRST = "2014-04-17"
BASE = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?"
SERIES = ("VXNCLS", "VIXCLS")


def parse(payload, dates):
    table = pd.read_csv(BytesIO(payload), index_col="observation_date")
    expected = [f"{s}_{d.replace('-', '')}" for d in dates for s in SERIES]
    if list(table) != expected or not table.index.is_unique or not table.index.is_monotonic_increasing:
        raise ValueError("Historical version columns or dates differ")
    observations = pd.to_datetime(table.index, format="%Y-%m-%d")
    rows = []
    for i, date in enumerate(dates):
        pair = table.iloc[:, 2*i:2*i+2].apply(pd.to_numeric, errors="raise")
        if pair.loc[observations > pd.Timestamp(date)].notna().any().any():
            raise ValueError("Future observation in a vintage")
        common = pair.dropna()
        if (not np.isfinite(common.to_numpy()).all() or common.le(0).any().any()):
            raise ValueError("Invalid option index levels")
        change, latest, earlier = np.nan, None, None
        if len(common) >= 6:
            latest, earlier = common.index[-1], common.index[-6]
            if (pd.Timestamp(latest) - pd.Timestamp(earlier)).days <= 12:
                relative = np.log(common.iloc[:, 0] / common.iloc[:, 1])
                change = float(relative.iloc[-1] - relative.iloc[-6])
        usable = (pd.Timestamp(date) + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")
        rows.append(dict(vintage=date, observation=latest, previous=earlier,
                         usable_from=usable.isoformat(), relative_change=change))
    return rows


def fetch(folder, dates):
    symbols = list(SERIES) * len(dates)
    vintages = [d for d in dates for _ in SERIES]
    begin = (pd.Timestamp(dates[0]) - pd.Timedelta(days=18)).date().isoformat()
    url = BASE + urlencode({"id": ",".join(symbols), "vintage_date": ",".join(vintages),
                            "cosd": ",".join([begin]*len(vintages)), "coed": ",".join(vintages)})
    path = folder / f"{dates[0]}_{dates[-1]}.csv"
    def download(target, address):
        if target.exists():
            return target.read_bytes()
        for attempt in range(4):
            try:
                with urlopen(address, timeout=25) as response:
                    data = response.read(250001)
                if len(data) > 250000:
                    raise ValueError("Unexpected payload size")
                temp = target.with_suffix(".part")
                temp.write_bytes(data)
                temp.replace(target)
                return data
            except OSError as exc:
                if isinstance(exc, HTTPError) and exc.code == 404:
                    return None
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    payload = download(path, url)
    rejected = []
    if payload is not None:
        try:
            rows = parse(payload, dates)
        except ValueError as exc:
            rejected.append({"path":path.name, "url":url, "sha256":digest(path), "rejected":str(exc)})
        else:
            return [{"path":path.name, "url":url, "sha256":digest(path)}], rows
    if len(dates) > 1:
        merged, records = rejected, []
        for date in dates:
            files, data = fetch(folder, [date])
            merged.extend(files)
            records.extend(data)
        return merged, records

    date = dates[0]
    columns, files = [], rejected
    for symbol in SERIES:
        endpoint = BASE + urlencode({"id": symbol, "vintage_date": date, "cosd": begin, "coed": date})
        target = folder/f"{symbol}_{date}.csv"
        data = download(target, endpoint)
        if data is None:
            files.append({"url":endpoint, "http_status":404})
        else:
            part = pd.read_csv(BytesIO(data), index_col="observation_date")
            if list(part) != [symbol+"_"+date.replace("-", "")] or not part.index.is_unique:
                raise ValueError("Unexpected single-series version")
            columns.append(part)
            files.append({"url":endpoint, "path":target.name, "sha256":digest(target)})
    if len(columns) == len(SERIES):
        merged = pd.concat(columns, axis=1).sort_index().to_csv().encode()
        return files, parse(merged, dates)
    return files, [dict(vintage=date, observation=None, previous=None, usable_from=None, relative_change=np.nan)]


def run():
    source = verify_inputs(REFERENCE)
    market = pd.read_parquet(ROOT / source["market_path"], columns=["date"])
    wanted = market.loc[market.date.between(FIRST, source["holdout_end"]), "date"].tolist()
    spec = {"market": source["market_sha256"], "calendar": content_digest(wanted), "first": FIRST,
            "last": wanted[-1], "collector": digest(Path(__file__)), "series": SERIES,
            "rule": "Use immediately previous NQ session vintage after NY midnight. Common observed levels only, "
                    "latest common observation <=3 calendar days before vintage. Compare to fifth earlier common observation."}
    folder = PROJECT.data / "external/alfred" / ("daily-option-pair-"+content_digest(spec)[:16])
    raw_folder = folder.parent / "daily-option-requests-v1"
    with PROJECT.lock("daily-option-vintages"):
        dest = folder / "snapshot"
        if dest.exists():
            verify(dest)
            for f in read(dest / "manifest.json")["batches"]:
                if "path" in f and digest(raw_folder / f["path"]) != f["sha256"]:
                    raise ValueError("Archived ALFRED response changed")
            return dest
        folder.mkdir(parents=True, exist_ok=True)
        raw_folder.mkdir(exist_ok=True)
        batches = [wanted[i:i+5] for i in range(0, len(wanted), 5)]
        records, sources = [], []
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i, (item, rows) in enumerate(pool.map(lambda ds: fetch(raw_folder, ds), batches), 1):
                sources.extend(item)
                records.extend(rows)
                if i % 100 == 0:
                    print(f"{i}/{len(batches)} vintage batches validated", flush=True)
        table = pd.DataFrame(records)
        if table.vintage.tolist() != wanted:
            raise ValueError("Incomplete archive")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            table.to_parquet(stage / "vintages.parquet", index=False)
            write_json(stage / "manifest.json", {**spec, "at": now(), "raw_root":str(raw_folder.relative_to(ROOT)), "batches": sources})
            seal(stage)
            stage.rename(dest)
        return dest


def align(market, vintages):
    prior = market.date.shift()
    data = vintages.set_index("vintage").reindex(prior)
    data.index = market.index
    obs = pd.to_datetime(data.observation)
    age = (pd.to_datetime(prior) - obs).dt.days
    timely = pd.to_datetime(data.usable_from, utc=True).le(pd.to_datetime(market.available_at, utc=True))
    data["relative_change"] = data.relative_change.where(timely & age.between(0, 3))
    data["vintage"] = prior.where(data.usable_from.notna())
    return data


if __name__ == "__main__":
    print(run(), flush=True)

