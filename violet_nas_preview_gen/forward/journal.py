"""Seal genuinely issued records and validate data lineage before scoring."""

import math
from pathlib import Path

import pandas as pd

from violet_nas_preview_gen.engine import scheduled_forecast
from violet_nas_preview_gen.features import build_features_for_config, resolve_project_context_dir
from violet_nas_preview_gen.forward.protocol import HORIZONS, load, read
from violet_nas_preview_gen.models import ModelConfig
from violet_nas_preview_gen.pit.archive import select_archive, utc_timestamp
from violet_nas_preview_gen.project import (
    content_digest,
    digest,
    frame_digest,
    now,
    write_json,
)

ARMS = ("challenger", "frequency", "always_up")


def window(protocol, origin):
    days = protocol["calendar"]
    lookup = {row["date"]: i for i, row in enumerate(days)}
    index = lookup.get(origin)
    if index is None or index >= protocol["checkpoint"]["origins"]:
        raise ValueError("The origin is outside the registered forecast cohort")
    return utc_timestamp(days[index + 1]["opens_at"])


def check_clock(protocol, origin, available, archived, issued):
    available, archived, issued = map(utc_timestamp, (available, archived, issued))
    if issued < max(available, archived, utc_timestamp(protocol["frozen_at"])):
        raise ValueError("The inputs or protocol were unavailable at issuance")
    if issued >= window(protocol, origin):
        raise ValueError("The next session has opened. Late predictions are ineligible")


def records(directory, protocol, checksum):
    result = {}
    for path in sorted((directory / "records").glob("*.json")):
        container = read(path)
        item = container["record"]
        if (
            container["sha256"] != content_digest(item)
            or item["origin"] != path.stem
            or item["protocol_sha256"] != checksum
        ):
            raise ValueError(f"Invalid record seal: {path.name}")
        check_clock(
            protocol,
            item["origin"],
            item["available_at"],
            item["archived_at"],
            item["issued_at"],
        )
        keys = [(p["horizon"], p["arm"]) for p in item["predictions"]]
        if sorted(keys) != sorted((h, arm) for h in HORIZONS for arm in ARMS):
            raise ValueError("Forecast arms or horizons are incomplete")
        for p in item["predictions"]:
            if (
                p["date"] != item["origin"]
                or not math.isfinite(p["p_up"])
                or not 0 <= p["p_up"] <= 1
                or p["latest_label_date"] > item["origin"]
                or p["fit_date"] > item["origin"]
                or p["direction"] != ("up" if p["p_up"] >= 0.5 else "down")
            ):
                raise ValueError("Invalid sealed forecast")
        result[item["origin"]] = item
    return result


def validate_market_history(project, protocol, market):
    frozen = pd.read_parquet(project.root / protocol["frozen_history"]["file"])
    old = market.loc[market.date <= protocol["frozen_history"]["last"]]
    if frame_digest(frozen) != frame_digest(old):
        raise ValueError("The market revised the frozen history")
    new = market.loc[market.date > protocol["frozen_history"]["last"]]
    dates = [r["date"] for r in protocol["calendar"]]
    observed = new.loc[new.date <= dates[-1]]
    if (
        observed.date.tolist() != dates[: len(observed)]
        or not observed.valid_contract.all()
    ):
        raise ValueError(
            "The archive differs from the registered calendar or lacks verified contracts"
        )


def issue(project, directory):
    """Use only the wall clock. Archived reconstructions have no import route."""
    with project.lock(f"forward-{directory.name}"), project.lock("forecast"):
        protocol, checksum = load(project, directory)
        started = now()
        if utc_timestamp(started) < utc_timestamp(
            protocol["calendar"][0]["expected_available_at"]
        ):
            raise ValueError(
                "The first registered origin has not reached its daily data cutoff"
            )
        archived = select_archive(project, started)
        market = archived.prefix_at(started)
        origin = market.date.iloc[-1]
        existing = records(directory, protocol, checksum)
        path = directory / "records" / f"{origin}.json"
        check_clock(
            protocol, origin, market.available_at.iloc[-1], archived.created_at, started
        )
        if origin in existing:
            return path
        validate_market_history(project, protocol, market)
        index = int(pd.Index(market.date).get_loc(protocol["schedule_anchor"]))
        resolved_ctx = resolve_project_context_dir(project)
        feat_cache = {}
        forecasts = []
        for horizon in HORIZONS:
            for arm in ("challenger", "frequency"):
                config = ModelConfig(**protocol["arms"][str(horizon)][arm])
                features = build_features_for_config(
                    market, config, context_dir=resolved_ctx, cache=feat_cache
                )
                _, forecast, _ = scheduled_forecast(
                    project, market, features, config, horizon, index, checksum
                )
                forecasts.append({**forecast, "arm": arm})
            frequency = forecasts[-1]
            forecasts.append(
                {
                    "arm": "always_up",
                    "horizon": horizon,
                    "date": origin,
                    "p_up": 1.0,
                    "p_down": 0.0,
                    "direction": "up",
                    "fit_date": origin,
                    "latest_label_date": frequency["latest_label_date"],
                }
            )
        item = {
            "protocol_sha256": checksum,
            "origin": origin,
            "available_at": market.available_at.iloc[-1],
            "archived_at": archived.created_at.isoformat(),
            "archive": str(archived.market_path.relative_to(project.root)),
            "archive_sha256": archived.sha256,
            "archive_manifest": str(archived.manifest_path.relative_to(project.root)),
            "archive_manifest_sha256": digest(archived.manifest_path),
            "market_prefix_sha256": frame_digest(market),
            "market_rows": len(market),
            "compute_started_at": started,
            "predictions": forecasts,
        }
        item["issued_at"] = now()
        check_clock(
            protocol,
            origin,
            item["available_at"],
            item["archived_at"],
            item["issued_at"],
        )
        write_json(path, {"record": item, "sha256": content_digest(item)})
        return path


def verify_issued_inputs(project, market, records_by_date):
    for origin, item in records_by_date.items():
        for name, checksum in (
            ("archive", "archive_sha256"),
            ("archive_manifest", "archive_manifest_sha256"),
        ):
            if digest(project.root / Path(item[name])) != item[checksum]:
                raise ValueError(f"Changed archived input for issued origin {origin}")
        scored_prefix = market.loc[market.date <= origin]
        if (
            len(scored_prefix) != item["market_rows"]
            or frame_digest(scored_prefix) != item["market_prefix_sha256"]
        ):
            raise ValueError(f"Market changed a previously issued prefix at {origin}")


def status(project, directory):
    protocol, checksum = load(project, directory)
    saved = records(directory, protocol, checksum)
    rows = protocol["calendar"][: protocol["checkpoint"]["origins"]]
    current = utc_timestamp(now())
    missing = [row for row in rows if row["date"] not in saved]
    late = [row["date"] for row in missing if window(protocol, row["date"]) <= current]
    next_row = next((row for row in missing if row["date"] not in late), None)
    return {
        "protocol": str(directory),
        "recorded": len(saved),
        "required": len(rows),
        "expired_unrecorded": late,
        "next_origin": next_row["date"] if next_row else None,
        "estimated_next_input_availability": next_row["expected_available_at"]
        if next_row
        else None,
        "next_deadline": window(protocol, next_row["date"]).isoformat()
        if next_row
        else None,
        "checkpoint_date": protocol["checkpoint"]["maturity_date"],
    }
