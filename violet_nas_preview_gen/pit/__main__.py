"""Use the historical model schedule with a verified local information cutoff."""

import argparse
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd

from violet_nas_preview_gen.engine import default_start, scheduled_forecast
from violet_nas_preview_gen.features import build_features
from violet_nas_preview_gen.models import ModelConfig
from violet_nas_preview_gen.forward.protocol import REFERENCE
from violet_nas_preview_gen.pit.targets import calendar_for_archive, endpoint_dates, explain_direction
from violet_nas_preview_gen.pit.archive import select_archive, utc_timestamp
from violet_nas_preview_gen.project import Project, code_digest, digest, now, write_json
from violet_nas_preview_gen.study import open_study


def predict_at(project, cutoff, study=None, *, target_date=None, wave_evidence=False, endpoint_study=None):
    requested = utc_timestamp(cutoff)
    if requested > utc_timestamp(now()):
        raise ValueError("The requested timestamp is in the future")
    archived = select_archive(project, requested)
    market = archived.prefix_at(requested)
    origin = market.date.iloc[-1]
    targets = None
    if endpoint_study is not None and target_date is None:
        target_date = "both"
    if target_date is not None:
        metadata, calendar = calendar_for_archive(project, archived)
        targets = endpoint_dates(metadata, origin, requested, target_date)
        if study is None:
            study = project.artifacts/"studies"/REFERENCE
    handle = open_study(project, study, require_selection=True) if study else None
    if handle:
        if (
            utc_timestamp(handle.selection["frozen_at"]) > requested
            or origin < handle.protocol["holdout_start"]
        ):
            raise ValueError(
                "The study selection was not available at this timestamp and origin"
            )
        handle.validate_prediction_market(market)
        schedule_start = int(
            pd.Index(market.date).get_loc(handle.protocol["holdout_start"])
        )

    wave = {}
    if wave_evidence:
        from experiments.wave_outlook import human_report, outlook
        wave = outlook(project, market, requested, targets if targets is not None else (1, 5))

    endpoint = {}
    if endpoint_study is not None:
        from experiments.endpoint_outlook import endpoint_outlook, human_report as endpoint_report
        endpoint = endpoint_outlook(project, market, endpoint_study, requested, targets)

    directory = project.artifacts / "point-in-time" / uuid.uuid4().hex
    forecasts = []
    with project.lock("forecast"):
        directory.mkdir(parents=True)
        for horizon in (targets if targets is not None else (1, 5)):
            config = (
                ModelConfig(**handle.selection["selections"][str(horizon)]["config"])
                if handle
                else ModelConfig()
            )
            features = build_features(
                market, ordinary_control=config.group == "ordinary_control"
            )
            start = schedule_start if handle else default_start(config)
            bundle, prediction, state = scheduled_forecast(
                project,
                market,
                features,
                config,
                horizon,
                start,
                handle.selection_sha256 if handle else None,
            )
            model_path = directory / f"h{horizon}.joblib"
            joblib.dump(bundle, model_path)
            context = {}
            for name in (
                "return_5",
                "weekly_trend",
                "volume_relative",
                "s1_unresolved",
            ):
                value = features.iloc[-1][name]
                context[name] = None if pd.isna(value) else float(value)
            forecasts.append(
                {
                    **prediction,
                    **({"research_wave": wave[horizon]} if wave_evidence else {}),
                    **({"endpoint_research": endpoint[horizon]} if endpoint else {}),
                    "direction_evidence": explain_direction(prediction, config.estimator),
                    **(targets[horizon] if targets is not None else {}),
                    "historical_frequency_reference": prediction["recent_up_frequency"],
                    "observed_context": context,
                    "observed_context_role": "descriptive input context; frequency direction uses historical frequency alone",
                    "config": asdict(config),
                    "schedule_start": state["request"]["schedule_start"],
                    "model_path": model_path.name,
                    "model_sha256": digest(model_path),
                }
            )
        report = {
            "computed_at": now(),
            "information_as_of": requested.isoformat(),
            "origin": origin,
            "execution_mode": "local_archive_asof_reconstruction",
            "validation_status": "research_only",
            "market": {
                "archived_at": archived.created_at.isoformat(),
                "manifest": str(archived.manifest_path.relative_to(project.root)),
                "manifest_sha256": digest(archived.manifest_path),
                "data": str(archived.market_path.relative_to(project.root)),
                "data_sha256": archived.sha256,
                "source_estimated_available_at": market.available_at.iloc[-1],
                "provider_retrieved_at": market.retrieved_at.iloc[-1],
            },
            "code_sha256": code_digest(),
            "point_in_time_source_sha256": {
                p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            },
            "selection_sha256": handle.selection_sha256 if handle else None,
            "forecasts": forecasts,
        }
        if wave_evidence:
            report["wave_presentation_sha256"] = digest(project.root/"experiments/wave_outlook.py")
        if endpoint:
            report["endpoint_presentation_sha256"] = digest(project.root/"experiments/endpoint_outlook.py")
        if targets is not None:
            report.update(requested_target=target_date, calendar=calendar,
                          study=str(handle.directory))
        destination = directory / "prediction.json"
        seals = {}
        if wave_evidence or endpoint:
            presentation = directory / "outlook.md"
            body = human_report(report) if wave_evidence else "# 纳指 100 期货研究预判\n"
            if endpoint:
                body += "\n" + endpoint_report(report)
            presentation.write_text(body, encoding="utf-8")
            report["outlook_file"] = presentation.name
            seals["outlook_sha256"] = digest(presentation)
        write_json(destination, report)
        write_json(directory / "seal.json", {"sha256": digest(destination), **seals})
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--as-of", help="ISO 8601 timestamp with time zone (target-date queries default to now)"
    )
    parser.add_argument("--target-date", help="目标交易日 YYYY-MM-DD，或 both 同时查询两个期限")
    parser.add_argument("--wave-evidence", action="store_true", help="附上两级波浪研究预报和开发期检验结果")
    parser.add_argument("--study", type=Path)
    parser.add_argument("--endpoint-study", type=Path, help="附上已封存的价格与分段研究预判")
    args = parser.parse_args()
    if args.as_of is None and args.target_date is None and args.endpoint_study is None:
        parser.error("请选择 --as-of 或 --target-date")
    try:
        output = predict_at(Project(), args.as_of or now(), args.study, target_date=args.target_date,
                            wave_evidence=args.wave_evidence, endpoint_study=args.endpoint_study)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    response = {"output": str(output)}
    if args.wave_evidence or args.endpoint_study:
        response["outlook"] = str(output.with_name("outlook.md"))
    if args.target_date is not None or args.endpoint_study is not None:
        report = json.loads(output.read_text())
        response.update(origin=report["origin"], information_as_of=report["information_as_of"],
                        validation_status=report["validation_status"], execution_mode=report["execution_mode"], forecasts=[
                            {k:row[k] for k in ("target_session","target_session_end","horizon","p_up","p_down",
                                                "anchor_price","q10_price","q50_price","q90_price",
                                                "direction_evidence","research_wave","endpoint_research") if k in row}
                            for row in report["forecasts"]])
    print(json.dumps(response, ensure_ascii=False))


if __name__ == "__main__":
    main()
