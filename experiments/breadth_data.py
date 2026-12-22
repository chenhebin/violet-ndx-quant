"""Archive and validate the Nasdaq EOD index exports used for breadth."""

import io
import json
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

from violet_nas_preview_gen.project import Project, digest, now, write_json

SYMBOLS = ("NDX", "NDXE")
START = "2005-07-28"
END = "2026-11-09"
FOLDER = "external/nasdaq-breadth/2005-07-28_2026-11-09"
EXPORT = "https://indexes.nasdaqomx.com/Index/ExportHistory"
XML = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
COLUMNS = ("relative_return_1", "relative_return_5", "relative_return_5_x_nq_return_5")


def read_export(path, symbol):
    """Read the actual history sheet and verify the export's own ticker title."""
    with ZipFile(path) as archive:
        properties = ElementTree.fromstring(archive.read("docProps/core.xml"))
        titles = [child.text for child in properties if child.tag.endswith("}title")]
        if titles != [f"Historical values for {symbol}."]:
            raise ValueError(f"Archive title does not identify {symbol}")
        strings = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        headers = [item.findtext("x:t", namespaces=XML) for item in strings]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = sheet.findall("x:sheetData/x:row", XML)
    lookup = [cell.findtext("x:v", namespaces=XML) for cell in rows[0][:2]]
    if [headers[int(idx)] for idx in lookup] != ["Trade Date", "Index Value"]:
        raise ValueError(f"Unexpected {symbol} table headers")
    data = []
    placeholders = []
    for row in rows[1:]:
        key = row.get("r")
        vals = {
            cell.get("r"): cell.findtext("x:v", namespaces=XML)
            for cell in row
        }
        serial, level = vals.get(f"A{key}"), vals.get(f"B{key}")
        if serial is None and level is None:
            continue
        day = (date(1899, 12, 30) + timedelta(days=int(serial))).isoformat()
        close = float(level)
        if close == 0 and all(float(vals[f"{col}{key}"]) == 0 for col in "CDE"):
            placeholders.append(day)
        data.append((day, close))
    frame = pd.DataFrame(data, columns=["date", symbol]).set_index("date").sort_index()
    if (
        frame.empty
        or not frame.index.is_unique
        or not np.isfinite(frame[symbol]).all()
        or not frame.loc[~frame.index.isin(placeholders), symbol].gt(0).all()
        or frame.index[0] < START
        or frame.index[-1] > END
    ):
        raise ValueError(f"Invalid {symbol} closes or trading dates")
    frame.loc[placeholders, symbol] = np.nan
    frame.attrs["zero_placeholder_dates"] = sorted(placeholders)
    return frame


def collect(project):
    directory = project.data / FOLDER
    manifest = directory / "manifest.json"
    with project.lock("nasdaq-index-exports"):
        if manifest.exists():
            return manifest
        directory.mkdir(parents=True, exist_ok=True)
        sources = {}
        for symbol in SYMBOLS:
            query = urlencode(
                {"startDate": START + "T00:00:00.000", "endDate": END + "T00:00:00.000", "timeOfDay": "EOD"}
            )
            url = f"{EXPORT}/{symbol}?{query}"
            with urlopen(url, timeout=35) as response:
                raw = response.read()
            frame = read_export(io.BytesIO(raw), symbol)
            path = directory / f"{symbol}.xlsx"
            if path.exists() and path.read_bytes() != raw:
                # Excel container metadata can vary across identical downloads.
                # Keep the file already collected if its actual values agree.
                pd.testing.assert_frame_equal(read_export(path, symbol), frame)
            elif not path.exists():
                path.write_bytes(raw)
            sources[symbol] = {
                "url": url,
                "file": path.name,
                "sha256": digest(path),
                "rows": len(frame),
                "first": frame.index[0],
                "last": frame.index[-1],
                "zero_placeholder_dates": frame.attrs["zero_placeholder_dates"],
            }
        write_json(manifest, {
            "retrieved_at": now(),
            "basis": "official retrospective end-of-day price index exports; original publication versions not archived",
            "publication_evidence": "https://ir.nasdaq.com/static-files/4b0264d3-51f4-491c-af2c-588b8cc33d09",
            "sources": sources,
        })
    return manifest


def load_indices(manifest: Path):
    sources = json.loads(manifest.read_text())["sources"]
    frames = []
    for symbol in SYMBOLS:
        entry = sources[symbol]
        path = manifest.parent / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Saved {symbol} export hash changed")
        frame = read_export(path, symbol)
        if (len(frame), frame.index[0], frame.index[-1]) != (
            entry["rows"], entry["first"], entry["last"]
        ):
            raise ValueError(f"Saved {symbol} export extent changed")
        frames.append(frame)
    return pd.concat(frames, axis=1).sort_index().dropna(how="all")


def align_breadth(market, nq_return_5, indices):
    """Require the previous NQ session and a complete cash observation window."""
    if not market.index.equals(nq_return_5.index) or not market.date.is_monotonic_increasing or not market.date.is_unique:
        raise ValueError("Breadth must align to ordered NQ dates")
    ratio = np.log(indices.NDXE) - np.log(indices.NDX)
    five = ratio.diff(5).where(ratio.rolling(6).count().eq(6))
    spreads = pd.DataFrame({COLUMNS[0]: ratio.diff(), COLUMNS[1]: five})
    previous = market.date.shift()
    matched = spreads.reindex(previous).set_axis(market.index)
    known_from = (
        (pd.to_datetime(previous) + pd.Timedelta(days=1))
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
    )
    dates = pd.to_datetime(market.available_at, utc=True, format="ISO8601")
    matched = matched.where(known_from.le(dates), axis=0)
    matched[COLUMNS[2]] = matched[COLUMNS[1]] * nq_return_5
    matched["index_date"] = previous.where(matched.loc[:, COLUMNS].notna().all(axis=1))
    return matched


if __name__ == "__main__":
    manifest = collect(Project())
    table = load_indices(manifest)
    print(manifest, len(table), table.notna().all(axis=1).sum())
