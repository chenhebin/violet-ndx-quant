"""Collect immutable month-end snapshots of the two-year Treasury yield."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from violet_nas_preview_gen.project import Project, digest, now, write_json

SERIES = "DGS2"
FIRST = "2005-06-30"
LAST = "2026-10-31"
BASE = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
DATE_LIMIT_DAYS = 40


def month_ends():
    return pd.date_range(FIRST, LAST, freq="ME")


def url_for(vintage):
    vintage = pd.Timestamp(vintage)
    return (
        BASE
        + "?"
        + urlencode(
            {
                "id": SERIES,
                "vintage_date": vintage.date().isoformat(),
                "cosd": (vintage - pd.Timedelta(days=45)).date().isoformat(),
                "coed": vintage.date().isoformat(),
            }
        )
    )


def read_vintage(source, vintage):
    vintage = pd.Timestamp(vintage)
    data = pd.read_csv(source, dtype={"observation_date": str})
    expected = f"{SERIES}_{vintage:%Y%m%d}"
    if data.columns.tolist() != ["observation_date", expected]:
        raise ValueError(f"Unexpected ALFRED vintage column for {vintage.date()}")
    dates = pd.to_datetime(data.observation_date, format="%Y-%m-%d", errors="raise")
    values = pd.to_numeric(data[expected], errors="raise")
    good = values.notna()
    if (
        not dates.is_unique
        or not dates.is_monotonic_increasing
        or dates.isna().any()
        or dates.gt(vintage).any()
        or not good.any()
        or values[good].abs().gt(30).any()
    ):
        raise ValueError(f"Invalid ALFRED observations for {vintage.date()}")
    newest = dates[good].iloc[-1]
    if (vintage - newest).days > 10:
        raise ValueError(f"No recent ALFRED observation as of {vintage.date()}")
    return newest, float(values[good].iloc[-1])


def fetch_one(folder, vintage):
    date = vintage.date().isoformat()
    url = url_for(vintage)
    path = folder / f"{date}.csv"
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(url, timeout=18) as response:
                    data = response.read(1_000_000)
                read_vintage(BytesIO(data), vintage)
                temp = path.with_suffix(".part")
                temp.write_bytes(data)
                temp.replace(path)
                break
            except (HTTPError, OSError) as error:
                if (
                    attempt == 2
                    or isinstance(error, HTTPError)
                    and error.code in (400, 404)
                ):
                    raise
                sleep(1 + attempt)
    observed, level = read_vintage(path, vintage)
    available = (
        (vintage + pd.Timedelta(days=1))
        .tz_localize("America/New_York")
        .tz_convert("UTC")
    )
    return {
        "vintage": date,
        "source_url": url,
        "path": path.name,
        "sha256": digest(path),
        "available_at": available.isoformat(),
        "latest_observation": observed.date().isoformat(),
        "rate_percent": level,
    }


def collect(project):
    folder = project.data / "external" / "alfred" / "dgs2-month-end"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    with project.lock("alfred-vintages"):
        if manifest.exists():
            return manifest
        months = month_ends()

        def fetch(vintage):
            try:
                row = fetch_one(folder, vintage)
            except (OSError, ValueError) as error:
                return {"vintage": vintage.date().isoformat(), "error": str(error)}
            return row

        with ThreadPoolExecutor(max_workers=5) as pool:
            rows = []
            for row in pool.map(fetch, months):
                rows.append(row)
                if len(rows) % 24 == 0:
                    print(f"Checked {len(rows)}/{len(months)} vintages", flush=True)
        missing = [r for r in rows if "error" in r]
        evidence = {
            "created_at": now(),
            "series": SERIES,
            "first_vintage": FIRST,
            "last_vintage": LAST,
            "availability_rule": "Beginning of the next New York calendar day",
            "rows": [r for r in rows if "error" not in r],
            "failed": missing,
        }
        if missing:
            write_json(folder / "latest-attempt.json", evidence)
            raise ValueError(
                f"{len(missing)} vintages need a retry; valid raw files retained"
            )
        write_json(manifest, evidence)
        return manifest


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(collect(Project()), flush=True)


if __name__ == "__main__":
    main()
