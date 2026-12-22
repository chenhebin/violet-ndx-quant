"""Score only the complete prospective checkpoint from sealed forecast records."""

import pandas as pd

from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.forward.journal import (
    ARMS,
    records,
    validate_market_history,
    verify_issued_inputs,
)
from violet_nas_preview_gen.forward.protocol import HORIZONS, load, read
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.pit.archive import select_archive, utc_timestamp
from violet_nas_preview_gen.project import content_digest, now, write_json


def score_checkpoint(protocol, market, issued):
    count = protocol["checkpoint"]["origins"]
    dates = [row["date"] for row in protocol["calendar"][:count]]
    missing = sorted(set(dates) - issued.keys())
    if missing:
        return {
            "status": "insufficient_coverage",
            "required": count,
            "issued": count - len(missing),
            "missing": missing,
        }
    observed = {}
    for horizon in HORIZONS:
        truth = matured_labels(market, horizon).loc[market.date.isin(dates)]
        if len(truth) != count or truth.isna().any():
            raise ValueError(
                "Checkpoint outcomes are incomplete or cross an unverified segment"
            )
        observed[str(horizon)] = int(truth.lt(0).sum())
    if min(observed.values()) < protocol["checkpoint"]["minimum_actual_down"]:
        return {"status": "insufficient_down_outcomes", "actual_down": observed}
    results = {}
    for horizon in HORIZONS:
        frames, metrics = {}, {}
        for arm in ARMS:
            items = [
                p
                for date in dates
                for p in issued[date]["predictions"]
                if p["horizon"] == horizon and p["arm"] == arm
            ]
            metrics[arm], frames[arm] = score(pd.DataFrame(items), market, horizon)
        report = metrics["challenger"]
        report["coverage"] = 1.0
        report["uncertainty"] = paired_uncertainty(
            frames["challenger"], frames["frequency"]
        )
        report["paired_accuracy_vs_always_up_ci95"] = paired_uncertainty(
            frames["challenger"], frames["always_up"]
        )["accuracy_gain_vs_frequency_ci95"]
        results[str(horizon)] = {
            "metrics": metrics,
            "passes_original_gates": passes_gates(report),
        }
    return {
        "status": "passed"
        if all(x["passes_original_gates"] for x in results.values())
        else "failed_gates",
        "actual_down": observed,
        "horizons": results,
    }


def evaluate(project, directory):
    with project.lock(f"forward-{directory.name}"):
        p, checksum = load(project, directory)
        checkpoint = directory / "checkpoint.json"
        if checkpoint.exists():
            prior = read(checkpoint)
            if (
                content_digest(prior["report"]) != prior["sha256"]
                or prior["report"]["protocol_sha256"] != checksum
            ):
                raise ValueError("Checkpoint seal mismatch")
            return prior["report"]
        evaluated = now()
        if utc_timestamp(evaluated) < utc_timestamp(
            p["calendar"][-1]["expected_available_at"]
        ):
            return {
                "status": "waiting_for_fixed_checkpoint",
                "date": p["checkpoint"]["maturity_date"],
            }
        archived = select_archive(project, evaluated)
        market = archived.prefix_at(evaluated)
        end = p["checkpoint"]["maturity_date"]
        if market.date.iloc[-1] < end:
            return {"status": "waiting_for_checkpoint_data", "date": end}
        market = market.loc[market.date <= end].reset_index(drop=True)
        validate_market_history(project, p, market)
        issued = records(directory, p, checksum)
        verify_issued_inputs(project, market, issued)
        outcome = score_checkpoint(p, market, issued)
        report = {
            "protocol_sha256": checksum,
            "evaluated_at": evaluated,
            "outcome_archive": str(archived.market_path.relative_to(project.root)),
            "outcome_sha256": archived.sha256,
            "origin_record_hashes": {
                date: content_digest(row) for date, row in issued.items()
            },
            **outcome,
        }
        write_json(checkpoint, {"report": report, "sha256": content_digest(report)})
        return report
