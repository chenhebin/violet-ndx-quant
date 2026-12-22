"""Archive official consolidated FINRA daily files and extract QQQ share counts."""
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import pandas as pd

from experiments.breadth_data import FOLDER, read_export
from experiments.daily_structure.run import PROJECT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

BASE = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol"
START = "2018-08-01"
END = "2024-10-29"  # Previous session of the last development origin.
HEADER = b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market"


def extract(data, day):
    lines = data.strip().splitlines()
    if (len(lines) < 2 or lines[0] != HEADER or not lines[-1].isdigit()
            or int(lines[-1]) != len(lines)-2):
        raise ValueError(f"Invalid FINRA header or record count on {day}")
    selected = [row.split(b"|") for row in lines[1:-1] if b"|QQQ|" in row]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one QQQ consolidated row for {day}")
    date, symbol, short, exempt, total, venues = selected[0]
    if date.decode() != day.replace("-", "") or symbol != b"QQQ" or not venues:
        raise ValueError(f"Invalid security or date on {day}")
    if not all(v.isdigit() for v in (short, exempt, total)):
        raise ValueError("Invalid share counts")
    short, exempt, total = map(int, (short, exempt, total))
    if not 0 <= exempt <= short <= total or total == 0:
        raise ValueError("Inconsistent short sale counts")
    return dict(date=day, short=short, exempt=exempt, total=total, facilities=venues.decode(),
                short_fraction=short/total)


def collect_day(args):
    folder, day = args
    dest = folder/day
    if dest.exists():
        info = json.loads((dest/"source.json").read_text())
        if digest(dest/"file.gz") != info["gzip_sha256"]:
            raise ValueError(f"Changed cached archive for {day}")
        with gzip.open(dest/"file.gz","rb") as handle:
            data = handle.read()
        if hashlib.sha256(data).hexdigest() != info["raw_sha256"]:
            raise ValueError("Changed source content")
    else:
        url = BASE+day.replace("-","")+".txt"
        with TemporaryDirectory(dir=folder) as tmp:
            incoming = Path(tmp)/"incoming"
            response = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                                       "--compressed", "--retry", "4", "--retry-all-errors", "--max-time", "35",
                                       "--dump-header", "-", "--output", str(incoming), url],
                                      capture_output=True, check=False)
            if response.returncode:
                raise RuntimeError(f"Download failed for {day}: {response.stderr.decode().strip()}")
            headers = response.stdout.decode("latin1").splitlines()
            modified = next((h.split(":",1)[1].strip() for h in reversed(headers)
                             if h.lower().startswith("last-modified:")), None)
            data = incoming.read_bytes()
            extract(data,day)
            stage = Path(tmp)/"day"
            stage.mkdir()
            (stage/"file.gz").write_bytes(gzip.compress(data, compresslevel=1, mtime=0))
            info = dict(url=url, raw_sha256=hashlib.sha256(data).hexdigest(), retrieved_at=now(),
                        gzip_sha256=digest(stage/"file.gz"),
                        last_modified=parsedate_to_datetime(modified).isoformat() if modified else None)
            write_json(stage/"source.json",info)
            stage.rename(dest)
    return dict(**extract(data,day), last_modified=info["last_modified"]), dict(date=day,**info)


def snapshot(project=PROJECT):
    calendar = project.data/FOLDER/"NDX.xlsx"
    dates = read_export(calendar, "NDX").dropna().loc[START:END].index.tolist()
    folder = project.data/"external/finra-qqq"
    raw = folder/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    with project.lock("finra-qqq"):
        with ThreadPoolExecutor(max_workers=5) as pool:
            items = list(pool.map(collect_day, ((raw,d) for d in dates)))
        manifest = [source for _,source in items]
        key = content_digest(dict(sources=manifest, calendar=digest(calendar), code=digest(__file__)))
        dest = folder/("snapshot-"+key[:16])
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=folder) as tmp:
            stage=Path(tmp)/"result"
            write_json(stage/"sources.json",dict(calendar_sha256=digest(calendar), files=manifest))
            pd.DataFrame([row for row,_ in items]).to_parquet(stage/"daily.parquet",index=False)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(snapshot())
