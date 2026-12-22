"""Archive time-stamped CFTC E-mini reports and build past-only position inputs."""

import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from violet_nas_preview_gen.project import Project, digest, now, write_json

ENDPOINT = "https://publicreportinghub.cftc.gov/resource/gpe5-46if.json"
CODE = "209742"
FIELDS = (
    ":id", ":created_at", ":updated_at", "report_date_as_yyyy_mm_dd",
    "cftc_contract_market_code", "market_and_exchange_names",
    "open_interest_all", "lev_money_positions_long", "lev_money_positions_short",
)
NET, CHANGE, INTERACTION = ("leveraged_net_share", "leveraged_net_change", "net_change_x_nq_return_5")
COLUMNS = (NET, CHANGE, INTERACTION)
MAX_REPORT_AGE_DAYS = 14


def parse_snapshot(raw, retrieved_at):
    table = pd.DataFrame(json.loads(raw)).loc[:, FIELDS]
    if (
        table.empty
        or not table.cftc_contract_market_code.eq(CODE).all()
        or not table[":id"].is_unique
        or not table.market_and_exchange_names.str.endswith(" - CHICAGO MERCANTILE EXCHANGE").all()
    ):
        raise ValueError("Unexpected position source or duplicate row ID")
    reports = pd.to_datetime(table.report_date_as_yyyy_mm_dd, format="ISO8601")
    created = pd.to_datetime(table[":created_at"], utc=True, format="ISO8601")
    updated = pd.to_datetime(table[":updated_at"], utc=True, format="ISO8601")
    positions = table.loc[:, FIELDS[-3:]].apply(pd.to_numeric)
    oi, longs, shorts = (positions[name] for name in FIELDS[-3:])
    if (
        reports.isna().any() or not reports.is_unique or not reports.is_monotonic_increasing
        or created.isna().any() or updated.isna().any()
        or (created > updated).any() or (updated > pd.Timestamp(retrieved_at)).any()
        or (reports.dt.tz_localize("America/New_York").dt.tz_convert("UTC") >= created).any()
        or not np.isfinite(positions).all().all()
        or (oi <= 0).any() or (longs < 0).any() or (shorts < 0).any()
        or (longs > oi).any() or (shorts > oi).any()
    ):
        raise ValueError("CFTC rows have unreasonable dates, versions, or position values")
    local_day = updated.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    usable = (local_day + pd.Timedelta(days=1)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    return pd.DataFrame({
        "report": reports,
        "created_at": created,
        "updated_at": updated,
        "usable_from": usable,
        NET: (longs - shorts) / oi,
    })


def collect(project):
    params = {
        "$select": ",".join(FIELDS),
        "$where": f"cftc_contract_market_code = '{CODE}'",
        "$order": "report_date_as_yyyy_mm_dd ASC",
        "$limit": "5000",
    }
    url = ENDPOINT + "?" + urlencode(params)
    with project.lock("cftc-position-data"):
        with urlopen(url, timeout=30) as response:
            raw = response.read()
        retrieved = now()
        rows = parse_snapshot(raw, retrieved)
        if len(rows) == int(params["$limit"]):
            raise ValueError("Source response may be paginated")
        checksum = hashlib.sha256(raw).hexdigest()
        parent = project.data / "external" / "cftc-tff"
        directory = parent / checksum[:24]
        if not directory.exists():
            parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=parent) as tmp:
                staged = Path(tmp)
                (staged / "response.json").write_bytes(raw)
                write_json(staged / "manifest.json", {
                    "uri": url,
                    "retrieved_at": retrieved,
                    "sha256": checksum,
                    "code": CODE,
                    "rows": len(rows),
                    "first_report": rows.report.iloc[0].date().isoformat(),
                    "last_report": rows.report.iloc[-1].date().isoformat(),
                    "bulk_imported_before_2022_09_14": int(
                        (rows.created_at < pd.Timestamp("2022-09-14T00:00:00Z")).sum()
                    ),
                    "revised_rows": int((rows.created_at != rows.updated_at).sum()),
                })
                staged.rename(directory)
    return directory


def load_snapshot(directory):
    path = directory / "response.json"
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["sha256"] != digest(path) or manifest["code"] != CODE:
        raise ValueError("Archived CFTC response changed")
    result = parse_snapshot(path.read_bytes(), manifest["retrieved_at"])
    if len(result) != manifest["rows"]:
        raise ValueError("Archived CFTC row count changed")
    return result


def align_positions(cutoffs, market_dates, nq_return, reports):
    """Select the latest nonstale report whose current and prior values are usable."""
    if not cutoffs.index.equals(market_dates.index) or not cutoffs.index.equals(nq_return.index):
        raise ValueError("CFTC inputs must share the NQ date index")
    gaps = reports.report.diff().dt.days
    changes = reports.loc[gaps.between(3, 10), ["report", NET]].copy()
    changes[CHANGE] = reports[NET].diff()
    previous_usable = reports.usable_from.shift()
    usable = reports.usable_from.where(reports.usable_from >= previous_usable, previous_usable)
    changes["usable_from"] = usable
    changes = changes.sort_values(["usable_from", "report"])
    # Revising an old report never displaces a newer reported week.
    changes = changes.loc[changes.report.eq(changes.report.cummax())]
    times = pd.to_datetime(cutoffs, utc=True, format="ISO8601").astype("datetime64[ns, UTC]")
    selected = pd.merge_asof(
        pd.DataFrame({"cutoff": times}).reset_index(drop=True),
        changes.assign(usable_from=changes.usable_from.astype("datetime64[ns, UTC]")),
        left_on="cutoff", right_on="usable_from",
    ).set_axis(cutoffs.index)
    age = (pd.to_datetime(market_dates) - selected.report).dt.days
    selected = selected.where(age.between(0, MAX_REPORT_AGE_DAYS), axis=0)
    selected[INTERACTION] = selected[CHANGE] * nq_return
    return selected.drop(columns="cutoff")


if __name__ == "__main__":
    path = collect(Project())
    print(path, len(load_snapshot(path)), flush=True)
