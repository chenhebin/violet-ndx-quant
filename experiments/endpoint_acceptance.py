"""Apply all direction gates to sealed reports without changing ongoing cohort identity."""
import argparse
import json
from pathlib import Path

from violet_nas_preview_gen.forward import scoring
from violet_nas_preview_gen.forward.protocol import HORIZONS
from violet_nas_preview_gen.optimization import passes_gates
from violet_nas_preview_gen.project import Project


def positive_lower(interval):
    return bool(interval and interval[0] is not None and interval[0] > 0)


def passes_full(metrics, *, versus_always_up):
    return (passes_gates(metrics) and positive_lower(versus_always_up)
            and positive_lower(metrics["uncertainty"].get("accuracy_gain_vs_frequency_ci95")))


def acceptance(report):
    if report["status"] not in ("passed", "failed_gates"):
        return dict(status=report["status"], original_status=report["status"])
    details = {}
    for h in HORIZONS:
        metrics = report["horizons"][str(h)]["metrics"]["challenger"]
        always = metrics.get("paired_accuracy_vs_always_up_ci95")
        details[str(h)] = dict(
            passed=passes_full(metrics, versus_always_up=always),
            accuracy_vs_always_up_ci95=always,
            accuracy_vs_frequency_ci95=metrics["uncertainty"].get("accuracy_gain_vs_frequency_ci95"),
        )
    return dict(status="passed" if all(x["passed"] for x in details.values()) else "failed_gates",
                original_status=report["status"], horizons=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    args = parser.parse_args()
    report = scoring.evaluate(Project(), args.protocol.resolve())
    print(json.dumps(acceptance(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
