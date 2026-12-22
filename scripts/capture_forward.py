"""Refresh verified inputs and issue the current registered forward forecast."""

import argparse
import json
from pathlib import Path
import time

import pandas as pd

from violet_nas_preview_gen.forward.journal import issue, status
from violet_nas_preview_gen.forward.protocol import load
from violet_nas_preview_gen.forward.scoring import evaluate
from violet_nas_preview_gen.market import download_contracts, prepare_market, sync
from violet_nas_preview_gen.pit.archive import utc_timestamp
from violet_nas_preview_gen.project import Project, now


def refresh_inputs(project, origin):
    refreshed = sync(project, end=origin)
    if refreshed["last_date"] != origin:
        raise ValueError(
            f"Latest completed NQ bar is {refreshed['last_date']}; waiting for {origin}"
        )
    snapshot = project.data / "snapshots" / refreshed["id"] / "bars.parquet"
    download_contracts(project, pd.read_parquet(snapshot))
    _, quality = prepare_market(project, snapshot)
    if origin in quality["unmatched_dates"]:
        raise ValueError(f"No verified dated-contract return for {origin}")


def capture(project, protocol):
    with project.lock("forward-capture"):
        state = status(project, protocol)
        origin = state["next_origin"]
        if origin is None:
            return state

        current = utc_timestamp(now())
        available = utc_timestamp(state["estimated_next_input_availability"])
        deadline = utc_timestamp(state["next_deadline"])
        if current < available:
            return {**state, "capture": "waiting_for_cutoff"}
        if current >= deadline:
            raise ValueError(f"The capture window for {origin} closed at {deadline}")

        refresh_inputs(project, origin)
        record = issue(project, protocol)
        if record.stem != origin:
            raise ValueError(f"Expected a record for {origin}; found {record.name}")
        return {**status(project, protocol), "record": str(record)}


def wait_and_capture(project, protocol):
    """Wait for one record, retrying retrieval until its fixed deadline."""
    while True:
        state = status(project, protocol)
        if state["expired_unrecorded"]:
            raise ValueError(
                f"The cohort has missing expired origins: {state['expired_unrecorded']}"
            )
        try:
            result = capture(project, protocol)
        except (OSError, ValueError, RuntimeError) as error:
            print(json.dumps({"at": now(), "retry_error": str(error)}), flush=True)
        else:
            if result.get("capture") != "waiting_for_cutoff":
                return result
        time.sleep(60)


def follow_cohort(project, protocol):
    """Collect the registered cohort, then wait for its fixed final outcomes."""
    with project.lock(f"forward-collector-{protocol.name}"):
        if (protocol / "checkpoint.json").exists():
            return evaluate(project, protocol)
        state = status(project, protocol)
        while state["recorded"] < state["required"]:
            result = wait_and_capture(project, protocol)
            print(json.dumps({"issued": result}), flush=True)
            state = status(project, protocol)

        plan, _ = load(project, protocol)
        cutoff = utc_timestamp(plan["calendar"][-1]["expected_available_at"])
        checkpoint = plan["checkpoint"]["maturity_date"]
        print(json.dumps({"waiting_for_checkpoint": checkpoint}), flush=True)
        while True:
            if utc_timestamp(now()) >= cutoff:
                try:
                    refresh_inputs(project, checkpoint)
                except (OSError, ValueError, RuntimeError) as error:
                    print(
                        json.dumps({"at": now(), "outcome_input_retry": str(error)}),
                        flush=True,
                    )
                else:
                    report = evaluate(project, protocol)
                    if not report["status"].startswith("waiting_"):
                        return report
            time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wait", action="store_true", help="Wait for one eligible record")
    mode.add_argument(
        "--until-checkpoint",
        action="store_true",
        help="Collect all registered origins and evaluate at the fixed checkpoint",
    )
    args = parser.parse_args()
    try:
        project, protocol = Project(), args.protocol.resolve()
        if args.wait or args.until_checkpoint:
            print(json.dumps({"waiting": status(project, protocol)}), flush=True)
            operation = follow_cohort if args.until_checkpoint else wait_and_capture
            result = operation(project, protocol)
        else:
            result = capture(project, protocol)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
