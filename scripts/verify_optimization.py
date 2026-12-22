"""Verify preserved experiments, sealed new outputs and real-data daily/replay parity."""

import json
from pathlib import Path

import pandas as pd

from violet_nas_preview_gen.cli import predict_or_train
from violet_nas_preview_gen.engine import scheduled_forecast
from violet_nas_preview_gen.features import build_features
from violet_nas_preview_gen.models import ModelConfig
from violet_nas_preview_gen.optimization import load_scored
from violet_nas_preview_gen.project import Project, code_digest, digest, write_json
from violet_nas_preview_gen.study import open_study


def assert_record_matches(record, row):
    for name, value in record.items():
        wanted = row.name if name == "date" else row[name]
        if value is None and pd.isna(wanted):
            continue
        assert value == wanted, (name, value, wanted)


def main():
    project = Project()
    directory = Path(
        json.loads(
            (project.root / ".cache/optimization/study-location.json").read_text()
        )["directory"]
    )
    handle = open_study(project, directory, require_selection=True)
    summary = json.loads((directory / "comparison-summary.json").read_text())
    assert (
        digest(directory / "comparison-summary.json")
        == json.loads((directory / "comparison-seal.json").read_text())["sha256"]
    )
    protected = json.loads(
        (project.root / ".cache/optimization/original-artifacts.json").read_text()
    )
    assert all(
        digest(project.root / name) == value for name, value in protected.items()
    )
    checked_files = 0
    for seal in directory.glob("*/h*/*/completion.json"):
        for name, value in json.loads(seal.read_text())["files"].items():
            assert digest(seal.parent / name) == value
            checked_files += 1
    market = pd.read_parquet(handle.market_path)
    features = build_features(market)
    first = int(market.index[market.date == handle.protocol["holdout_start"]][0])
    checks = []
    with project.lock("forecast"):
        for h in (1, 5):
            m = summary[str(h)]["roles"]["after"]
            expected = load_scored(directory, "comparison", m).set_index("date")
            config = ModelConfig(**m["config"])
            for offset in (20, 21, 503):
                end = first + offset
                _, record, state = scheduled_forecast(
                    project,
                    market.iloc[: end + 1],
                    features.iloc[: end + 1],
                    config,
                    h,
                    first,
                    digest(directory / "challengers.json"),
                )
                assert_record_matches(record, expected.loc[market.date.iloc[end]])
                checks.append(
                    {
                        "role": "challenger",
                        "horizon": h,
                        "date": record["date"],
                        "fit_date": record["fit_date"],
                        "restored": state["restored"],
                        "all_fields_equal": True,
                    }
                )
    # Actual CLI-selected config must also be the deployment config scored in the comparison.
    result = predict_or_train(project, handle.protocol["holdout_end"], directory)
    assert (
        result["validation_status"] == "research_only_no_independent_forward_validation"
    )
    for record in result["forecasts"]:
        h = str(record["horizon"])
        expected = load_scored(
            directory, "comparison", summary[h]["roles"]["deployment"]
        ).set_index("date")
        assert_record_matches(
            {k: v for k, v in record.items() if k != "geometry"},
            expected.loc[record["date"]],
        )
        checks.append(
            {
                "role": "CLI_deployment",
                "horizon": int(h),
                "date": record["date"],
                "all_fields_equal": True,
            }
        )
    report = {
        "code_sha256": code_digest(),
        "protected_original_files_unchanged": len(protected),
        "new_sealed_files_verified": checked_files,
        "real_data_daily_replay_parity": checks,
        "cli_prediction": result["output"],
    }
    target = directory / "verification.json"
    if target.exists():
        raise ValueError(
            "Verification already exists; keep the original verification record"
        )
    write_json(target, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
