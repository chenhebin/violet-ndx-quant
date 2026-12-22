"""Freeze a prospective continuation after an interrupted issuance cohort."""

import argparse
from datetime import date
import json
from pathlib import Path
import shutil

from violet_nas_preview_gen.forward.journal import status, validate_market_history
from violet_nas_preview_gen.forward.protocol import calendar_rows, load
from violet_nas_preview_gen.pit.archive import select_archive, utc_timestamp
from violet_nas_preview_gen.project import Project, digest, now, write_json


def register_continuation(project, previous):
    with project.lock("forward-registration"):
        parent, parent_sha = load(project, previous)
        link = previous / "continuation.json"
        if link.exists():
            saved = json.loads(link.read_text())
            target = project.root / saved["protocol"]
            _, checksum = load(project, target)
            if saved["protocol_sha256"] != checksum:
                raise ValueError("The continuation registration changed")
            return target

        state = status(project, previous)
        if not state["expired_unrecorded"] or state["next_origin"] is None:
            raise ValueError("A continuation requires an expired, missing origin")
        frozen = now()
        origin = state["next_origin"]
        if utc_timestamp(frozen) >= utc_timestamp(
            state["estimated_next_input_availability"]
        ):
            raise ValueError("The next origin's result is already eligible")

        archived = select_archive(project, frozen)
        market = archived.prefix_at(frozen)
        validate_market_history(project, parent, market)
        index = next(
            i for i, row in enumerate(parent["calendar"]) if row["date"] == origin
        )
        if market.date.iloc[-1] != parent["calendar"][index - 1]["date"]:
            raise ValueError("Archive the completed session before continuing")

        directory = project.artifacts / "forward" / f"{previous.name}-continued-{origin}"
        if directory.exists():
            raise ValueError("An unlinked continuation already exists")
        dates = calendar_rows(
            json.loads((project.root / parent["calendar_source"]).read_text()),
            date.fromisoformat(origin),
            parent["checkpoint"]["origins"],
        )
        continuation = {
            **parent,
            "id": directory.name,
            "frozen_at": frozen,
            "frozen_history": {
                "file": str(archived.market_path.relative_to(project.root)),
                "sha256": archived.sha256,
                "last": market.date.iloc[-1],
            },
            "calendar": dates,
            "checkpoint": {
                **parent["checkpoint"],
                "maturity_date": dates[-1]["date"],
            },
            "predecessor": {
                "protocol": str(previous.relative_to(project.root)),
                "protocol_sha256": parent_sha,
                "status_at_continuation": state,
                "reason": "Issuance interrupted before any performance-based decision",
                "original_coverage_eligible": False,
            },
            "registration_script_sha256": digest(Path(__file__)),
        }
        directory.mkdir(parents=True)
        for package in ("forward", "pit"):
            source = Path(__file__).resolve().parents[1] / "violet_nas_preview_gen" / package
            for path in source.glob("*.py"):
                dest = directory / "source" / package / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        source_manifest = {
            str(path.relative_to(directory)): digest(path)
            for path in (directory / "source").rglob("*.py")
        }
        write_json(directory / "source-manifest.json", source_manifest)
        write_json(directory / "protocol.json", continuation)
        checksum = digest(directory / "protocol.json")
        write_json(directory / "protocol-seal.json", {"sha256": checksum})
        load(project, directory)
        write_json(
            link,
            {
                "protocol": str(directory.relative_to(project.root)),
                "protocol_sha256": checksum,
                "registered_at": frozen,
                "expired_unrecorded": state["expired_unrecorded"],
            },
        )
        return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = register_continuation(Project(), args.previous.resolve())
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"protocol": str(result)}, indent=2))


if __name__ == "__main__":
    main()
