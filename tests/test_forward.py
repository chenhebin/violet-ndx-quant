"""Check the new issuance boundary and coverage-preserving final checkpoint."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.forward import journal
from violet_nas_preview_gen.forward.journal import ARMS, check_clock, records
from violet_nas_preview_gen.forward.protocol import calendar_rows, code_identity
from violet_nas_preview_gen.forward.scoring import score_checkpoint
from violet_nas_preview_gen.project import Project, content_digest, digest, write_json


def protocol(count=252):
    metadata = {"timezone": "America/Chicago", "session": "1700-1600", "delay": 600}
    return {
        "frozen_at": "2026-11-17T09:50:00Z",
        "calendar": calendar_rows(metadata, date(2026, 11, 17), count),
        "checkpoint": {"origins": count, "minimum_actual_down": 100},
    }


def test_live_window_rejects_premature_and_late_origin():
    plan = protocol()
    origin = "2026-11-17"
    available = "2026-11-17T22:10:00Z"
    archived = "2026-11-17T22:12:00Z"
    check_clock(plan, origin, available, archived, "2026-11-17T22:13:00Z")
    with pytest.raises(ValueError, match="unavailable"):
        check_clock(plan, origin, available, archived, "2026-11-17T22:11:00Z")
    with pytest.raises(ValueError, match="has opened"):
        check_clock(plan, origin, available, archived, "2026-11-17T23:00:00Z")
    with pytest.raises(ValueError, match="outside"):
        check_clock(plan, "2026-11-16", available, archived, "2026-11-17T22:13:00Z")


def rows(origin):
    return [
        {
            "horizon": h,
            "arm": arm,
            "date": origin,
            "latest_label_date": origin,
            "fit_date": origin,
            "p_up": 0.55,
            "p_down": 0.45,
            "direction": "up",
        }
        for h in (1, 5)
        for arm in ARMS
    ]


def test_archive_is_checked_before_record_use(tmp_path):
    plan = protocol()
    origin = plan["calendar"][0]["date"]
    item = {
        "origin": origin,
        "protocol_sha256": "protocol-id",
        "available_at": "2026-11-17T22:10:00Z",
        "archived_at": "2026-11-17T22:12:00Z",
        "issued_at": "2026-11-17T22:13:00Z",
        "predictions": rows(origin),
    }
    record = tmp_path / "records" / f"{origin}.json"
    checksum = content_digest(item)
    write_json(record, {"record": item, "sha256": checksum})
    assert records(tmp_path, plan, "protocol-id")[origin] == item
    item["predictions"][0]["p_up"] = 0.4
    write_json(record, {"record": item, "sha256": checksum})
    with pytest.raises(ValueError, match="seal"):
        records(tmp_path, plan, "protocol-id")


def test_checkpoint_cannot_score_only_the_dates_that_were_recorded():
    plan = protocol()
    market = pd.DataFrame(
        {
            "date": [row["date"] for row in plan["calendar"]],
            "index_close": np.tile([100.0, 101.0], 129)[:-1],
            "segment": 0,
            "roll": False,
        }
    )
    outcomes = {h: matured_labels(market, h) for h in (1, 5)}
    issued = {}
    for i, day in enumerate(market.date.iloc[:252]):
        predictions = rows(day)
        for item in predictions:
            p = {
                "frequency": 0.55,
                "always_up": 1.0,
                "challenger": 0.9 if outcomes[item["horizon"]].iloc[i] > 0 else 0.1,
            }[item["arm"]]
            item.update(p_up=p, p_down=1 - p, direction="up" if p >= 0.5 else "down")
        issued[day] = {"predictions": predictions}

    result = score_checkpoint(plan, market, issued)
    assert result["status"] == "passed"
    assert result["actual_down"] == {"1": 126, "5": 126}
    assert result["horizons"]["5"]["metrics"]["challenger"]["n"] == 252
    missing = market.date.iloc[63]
    del issued[missing]
    result = score_checkpoint(plan, market, issued)
    assert result == {
        "status": "insufficient_coverage",
        "required": 252,
        "issued": 251,
        "missing": [missing],
    }


def test_issue_uses_verified_archive_and_commits_both_horizons(tmp_path, monkeypatch):
    actual = (
        Project().data
        / "derived"
        / "251c06714e37e88fd9e107d404cfecbaf36ee04fb77884f7938a1194af583ad6"
    )
    historical = (
        pd.read_parquet(actual / "continuous.parquet").tail(350).reset_index(drop=True)
    )
    origin = "2026-11-17"
    new = historical.iloc[[-1]].copy()
    new.loc[:, "date"] = origin
    new.loc[:, "available_at"] = "2026-11-17T22:10:00Z"
    new.loc[:, "retrieved_at"] = "2026-11-17T22:11:00Z"
    complete = pd.concat([historical, new], ignore_index=True)
    project = Project(tmp_path)
    frozen = project.data / "frozen.parquet"
    frozen.parent.mkdir()
    historical.to_parquet(frozen, index=False)
    market = project.data / "derived" / "verified" / "continuous.parquet"
    market.parent.mkdir(parents=True)
    complete.to_parquet(market, index=False)
    write_json(
        market.parent / "manifest.json",
        {
            "path": str(market.relative_to(project.root)),
            "created_at": "2026-11-17T22:12:00Z",
            "sha256": digest(market),
        },
    )
    directory = project.artifacts / "forward" / "simulated"
    plan = protocol()
    plan.update(
        id=directory.name,
        software=code_identity(),
        calendar_source=str(frozen.relative_to(project.root)),
        calendar_source_sha256=digest(frozen),
        frozen_history={
            "file": str(frozen.relative_to(project.root)),
            "sha256": digest(frozen),
            "last": historical.date.iloc[-1],
        },
        schedule_anchor=historical.date.iloc[-1],
        arms={
            str(h): {
                name: {
                    "estimator": estimator,
                    "training_sessions": 50,
                    "calibration_sessions": 20,
                }
                for name, estimator in (
                    ("challenger", "logistic"),
                    ("frequency", "frequency"),
                )
            }
            for h in (1, 5)
        },
    )
    path = directory / "protocol.json"
    write_json(path, plan)
    write_json(directory / "protocol-seal.json", {"sha256": digest(path)})
    monkeypatch.setattr(journal, "now", lambda: "2026-11-17T22:13:00Z")
    saved = journal.issue(project, directory)
    checksum = digest(saved)
    assert journal.issue(project, directory) == saved
    assert digest(saved) == checksum
    logged = records(directory, plan, digest(path))[origin]
    assert len(logged["predictions"]) == 6
    assert logged["archive_sha256"] == digest(market)
    assert all(p["latest_label_date"] <= origin for p in logged["predictions"])
