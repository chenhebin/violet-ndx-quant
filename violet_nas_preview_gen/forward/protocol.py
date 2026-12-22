"""Pin dates, arms, data, source, and the inherited acceptance contract."""

import json
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version
from pathlib import Path

from violet_nas_preview_gen.pit.archive import utc_timestamp
from violet_nas_preview_gen.project import code_digest, digest, now, write_json
from violet_nas_preview_gen.study import open_study
from violet_nas_preview_gen.tradingview import session_calendar

REFERENCE = "4a48775dac954dabbac4fc7d3dac0acd"
HORIZONS = (1, 5)


def read(path):
    return json.loads(path.read_text())


def code_identity():
    directory = Path(__file__).parent
    paths = sorted(directory.glob("*.py")) + [directory.parent / "pit" / "archive.py"]
    return {
        "forecast_package": code_digest(),
        "forward_sources": {x.name: digest(x) for x in paths},
        "dependencies": {
            x: version(x)
            for x in (
                "numpy",
                "pandas",
                "pyarrow",
                "scipy",
                "scikit-learn",
                "joblib",
                "threadpoolctl",
            )
        },
    }


def calendar_rows(metadata, start, count):
    length = count + max(HORIZONS)
    end = start + timedelta(days=length * 2)
    rows = sorted(session_calendar(metadata, start, end).items(), key=lambda x: x[1][0])
    delay = timedelta(seconds=int(metadata.get("delay", 0)))
    result = [
        {
            "date": d.isoformat(),
            "opens_at": datetime.fromtimestamp(stamp, UTC).isoformat(),
            "expected_available_at": (close + delay).isoformat(),
        }
        for stamp, (d, close) in rows[:length]
    ]
    if len(result) != length or result[0]["date"] != start.isoformat():
        raise ValueError(
            "The registered first origin is missing from the source calendar"
        )
    return result


def register(project):
    """Use the previously nominated challenger regardless of the exposed results."""
    reference = project.artifacts / "studies" / REFERENCE
    handle = open_study(project, reference, require_selection=True)
    challenger_path = reference / "challengers.json"
    checksum = digest(challenger_path)
    access = read(reference / "comparison-access.json")
    if (
        checksum != read(reference / "challengers-seal.json")["sha256"]
        or checksum != access["challengers_sha256"]
        or handle.selection_sha256 != access["selection_sha256"]
    ):
        raise ValueError("Prior candidate registration verification failed")
    challenger = read(challenger_path)
    if utc_timestamp(challenger["frozen_at"]) > utc_timestamp(access["opened_at"]):
        raise ValueError("Challenger was selected after access to the comparison")
    if (
        challenger["market_sha256"] != handle.protocol["market_sha256"]
        or challenger["code_sha256"] != code_digest()
    ):
        raise ValueError("Challenger data or code identification changed")
    plan = read(reference / "forward-plan.json")
    metadata_path = project.latest_snapshot().parent / "symbol.json"
    count = int(plan["minimum_mature_origins"])
    dates = calendar_rows(
        read(metadata_path), date.fromisoformat(plan["first_unseen_origin"]), count
    )
    frozen = now()
    if utc_timestamp(frozen) >= utc_timestamp(dates[0]["expected_available_at"]):
        raise ValueError(
            "Original first origin is no longer eligible for prospective registration"
        )
    if plan["horizons"] != list(HORIZONS) or plan["decision_threshold"] != 0.5:
        raise ValueError("The inherited horizon or threshold changed")
    for horizon in HORIZONS:
        if (
            handle.selection["selections"][str(horizon)]["config"]["estimator"]
            != "frequency"
        ):
            raise ValueError("This runner expects the sealed frequency baseline")
    directory = (
        project.artifacts / "forward" / f"{REFERENCE}-{plan['first_unseen_origin']}"
    )
    if directory.exists():
        load(project, directory)
        return directory
    directory.mkdir(parents=True)
    protocol = {
        "id": directory.name,
        "frozen_at": frozen,
        "mode": "shadow_research_only",
        "reference_study": str(reference.relative_to(project.root)),
        "reference_plan_sha256": digest(reference / "forward-plan.json"),
        "reference_selection_sha256": handle.selection_sha256,
        "reference_challenger_sha256": checksum,
        "frozen_history": {
            "file": handle.protocol["market_path"],
            "sha256": handle.protocol["market_sha256"],
            "last": handle.protocol["data_end"],
        },
        "calendar_source": str(metadata_path.relative_to(project.root)),
        "calendar_source_sha256": digest(metadata_path),
        "calendar": dates,
        "issue_window": "After verified completed archive and before next calendar trading session opens.",
        "schedule_anchor": handle.protocol["holdout_start"],
        "checkpoint": {
            "origins": count,
            "minimum_actual_down": plan["minimum_actual_down"],
            "maturity_date": dates[-1]["date"],
        },
        "statistical_contract": handle.protocol["research_context"]["contract"],
        "bootstrap": handle.protocol["bootstrap"],
        "gates": handle.protocol["research_context"]["development_gates"],
        "horizons": list(HORIZONS),
        "arms": {
            str(h): {
                arm: selection["selections"][str(h)]["config"]
                for arm, selection in (
                    ("challenger", challenger),
                    ("frequency", handle.selection),
                )
            }
            for h in HORIZONS
        },
        "software": code_identity(),
    }
    write_json(directory / "protocol.json", protocol)
    write_json(
        directory / "protocol-seal.json",
        {"sha256": digest(directory / "protocol.json")},
    )
    return directory


def load(project, directory):
    path = directory / "protocol.json"
    checksum = digest(path)
    if checksum != read(directory / "protocol-seal.json")["sha256"]:
        raise ValueError("Forward protocol checksum mismatch")
    p = read(path)
    if p["id"] != directory.name or p["software"] != code_identity():
        raise ValueError("Forward protocol identity or runtime code changed")
    for name, expected in (
        (p["calendar_source"], p["calendar_source_sha256"]),
        (p["frozen_history"]["file"], p["frozen_history"]["sha256"]),
    ):
        if digest(project.root / name) != expected:
            raise ValueError(f"Forward protocol input changed: {name}")
    return p, checksum
