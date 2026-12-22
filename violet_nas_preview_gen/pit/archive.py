"""Resolve the latest locally archived, contract-verified market at a timestamp."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from violet_nas_preview_gen.project import digest


def utc_timestamp(value):
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is None:
        raise ValueError(
            "A precise cutoff needs an ISO 8601 timestamp with a time zone"
        )
    return result.tz_convert("UTC")


@dataclass(frozen=True)
class ArchivedMarket:
    manifest_path: Path
    market_path: Path
    created_at: pd.Timestamp
    sha256: str

    def prefix_at(self, cutoff):
        requested = utc_timestamp(cutoff)
        if self.created_at > requested:
            raise ValueError("The archive was not created by the forecast cutoff")
        market = pd.read_parquet(self.market_path)
        dates = market.date
        if not dates.is_unique or not dates.is_monotonic_increasing:
            raise ValueError("The archive has duplicate or unordered trading dates")
        available = pd.to_datetime(market.available_at, utc=True, format="ISO8601")
        retrieved = pd.to_datetime(market.retrieved_at, utc=True, format="ISO8601")
        known = (
            market.complete.eq(True)
            & available.le(requested)
            & retrieved.le(self.created_at)
        )
        count = int(known.sum())
        if not count or not known.iloc[:count].all():
            raise ValueError("The archive does not provide a contiguous known prefix")
        if (
            available.iloc[:count].isna().any()
            or not available.iloc[:count].is_monotonic_increasing
        ):
            raise ValueError("Archived availability is invalid")
        return market.iloc[:count].reset_index(drop=True)


def select_archive(project, cutoff):
    requested = utc_timestamp(cutoff)
    archives = []
    for path in (project.data / "derived").glob("*/manifest.json"):
        manifest = json.loads(path.read_text())
        created = utc_timestamp(manifest["created_at"])
        if created <= requested:
            archives.append((created, path, manifest))
    if not archives:
        raise ValueError("No locally archived derived market existed by this timestamp")
    created, path, manifest = max(
        archives, key=lambda item: (item[0], item[1].parent.name)
    )
    market_path = (project.root / manifest["path"]).resolve()
    expected_dir = path.parent.resolve()
    if market_path.parent != expected_dir or not market_path.is_relative_to(
        project.data.resolve()
    ):
        raise ValueError(
            "The archived market path does not match the manifest directory"
        )
    if digest(market_path) != manifest["sha256"]:
        raise ValueError("The selected archived market failed checksum verification")
    return ArchivedMarket(path, market_path, created, manifest["sha256"])
