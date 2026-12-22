"""Check selected VXN and VIX release-day vintages against archived exchange closes."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import tempfile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, read
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

DATES = ("2006-06-19", "2009-09-14", "2014-04-17", "2015-08-21", "2020-03-16", "2026-11-09")
SERIES = {"VXNCLS": "VXN", "VIXCLS": "VIX"}


def fetch(stage, archives, query):
    date, series = query
    vintage = pd.Timestamp(date)
    params = {"id": series, "vintage_date": date, "cosd": date[:8]+"01", "coed": date}
    url = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?" + urlencode(params)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=15) as response:
                payload = response.read(500001)
            break
        except HTTPError as err:
            if err.code == 404:
                return {"date": date, "series": series, "url": url, "status": 404}
            if attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
    if len(payload) > 500000:
        raise ValueError("Unexpected response size")
    name = f"{series}_{date.replace('-', '')}"
    df = pd.read_csv(BytesIO(payload))
    if list(df) != ["observation_date", name] or not df.observation_date.is_unique:
        raise ValueError("Unexpected vintage format")
    dates = pd.to_datetime(df.observation_date, format="%Y-%m-%d")
    if not dates.is_monotonic_increasing or dates.gt(vintage).any():
        raise ValueError("Invalid vintage dates")
    levels = pd.to_numeric(df[name], errors="raise").dropna()
    if levels.empty or levels.le(0).any():
        raise ValueError("Invalid volatility index levels")
    observation = df.observation_date.loc[levels.index[-1]]
    level = float(levels.iloc[-1])
    exchange = archives[SERIES[series]].get(observation)
    path = stage / (name+".csv")
    path.write_bytes(payload)
    return {"date": date, "series": series, "url": url, "status": 200, "file": path.name,
            "latest_observation": observation, "level": level,
            "current_exchange_close": None if exchange is None else float(exchange),
            "starting_at": (vintage + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC").isoformat()}


def run():
    audit = read(PROJECT.data / "external/cboe/availability-audit.json")
    spec = {"dates": DATES, "series": SERIES, "script": digest(Path(__file__)),
            "exchange_files": {s: audit["files"][s]["sha256"] for s in SERIES.values()}}
    dest = PROJECT.data / "external/alfred" / ("volatility-audit-"+content_digest(spec)[:16])
    with PROJECT.lock("volatility-vintage-audit"):
        if dest.exists():
            verify(dest)
            return dest
        archives = {}
        for s in SERIES.values():
            file = ROOT / audit["files"][s]["file"]
            if digest(file) != audit["files"][s]["sha256"]:
                raise ValueError("Cboe snapshot changed")
            raw = pd.read_csv(file)
            raw.columns = raw.columns.str.strip().str.upper()
            value = "CLOSE" if "CLOSE" in raw.columns else s
            archives[s] = pd.Series(raw[value].values, index=pd.to_datetime(raw.DATE).dt.strftime("%Y-%m-%d"))
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)
            queries = [(d, s) for d in DATES for s in SERIES]
            with ThreadPoolExecutor(max_workers=3) as workers:
                results = list(workers.map(lambda q: fetch(stage, archives, q), queries))
            write_json(stage/"manifest.json", {**spec, "at": now(), "rows": results,
                       "use": "Release availability spot check. No outcomes or model selection."})
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run(), flush=True)

