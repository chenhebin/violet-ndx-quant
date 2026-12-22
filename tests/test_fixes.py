from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from violet_nas_preview_gen import cli, research, study as study_module
from violet_nas_preview_gen.engine import ForecastEngine, scheduled_forecast
from violet_nas_preview_gen.features import Pivot, build_features, impulse_valid, structure_values
from violet_nas_preview_gen.models import ModelConfig
from violet_nas_preview_gen.project import Project, digest, write_json
from violet_nas_preview_gen.replay import replay
from test_causality import synthetic_market


@pytest.fixture
def frozen_study(tmp_path, monkeypatch):
    project = Project(tmp_path)
    config = ModelConfig(training_sessions=75, calibration_sessions=30)
    monkeypatch.setattr(research, "configs", lambda: [config])
    market = synthetic_market(1000)
    source = tmp_path / "market.parquet"
    market.to_parquet(source, index=False)
    directory = research.create_study(project, source)
    protocol = json.loads((directory / "protocol.json").read_text())
    selection = {"code_sha256": protocol["code_sha256"], "market_sha256": protocol["market_sha256"],
        "selections": {str(h): {"config": asdict(config), "key": config.key, "qualified": True} for h in (1, 5)}}
    write_json(directory / "selection.json", selection)
    write_json(directory / "selection-seal.json", {"sha256": digest(directory / "selection.json")})
    monkeypatch.setattr(cli, "load_market", lambda _: source)
    return project, directory, market, config, protocol


def test_cli_matches_process_replay_across_retrain_boundary_and_historical_request(frozen_study, monkeypatch, capsys):
    project, directory, market, config, protocol = frozen_study
    first = int(market.index[market.date == protocol["holdout_start"]][0])
    features = build_features(market)
    expected = {}
    for horizon in (1, 5):
        frame, skipped = replay(market, features, config, horizon, first, first + 22, True)
        assert not skipped
        expected[horizon] = frame.set_index("date")
    for offset in (20, 21, 22, 22, 10):
        day = market.date.iloc[first + offset]
        monkeypatch.setattr(sys, "argv", ["violet-nas", "--root", str(project.root), "predict", "--study", str(directory), "--as-of", day])
        cli.main()
        output = json.loads(capsys.readouterr().out)
        for record in output["forecasts"]:
            wanted = expected[record["horizon"]].loc[day].to_dict()
            for name, value in wanted.items():
                assert record[name] == value, (offset, record["horizon"], name)
            assert record["fit_date"] == market.date.iloc[first + (21 if offset >= 21 else 0)]
            metadata = json.loads((Path(output["output"]) / f"h{record['horizon']}-manifest.json").read_text())
            assert metadata["state_restored"] is (offset in (21, 22))
            assert metadata["selection_sha256"] == digest(directory / "selection.json")


def test_training_entry_reuses_same_scheduled_model(frozen_study):
    project, directory, market, _, protocol = frozen_study
    start = int(market.index[market.date == protocol["holdout_start"]][0])
    before = cli.predict_or_train(project, market.date.iloc[start], directory)
    trained = cli.predict_or_train(project, market.date.iloc[start + 1], directory, training_only=True)
    assert trained["forecasts"] == []
    for h in (1, 5):
        metadata = json.loads((Path(trained["output"]) / f"h{h}-manifest.json").read_text())
        assert metadata["fit_date"] == before["effective_date"]
        assert metadata["state_restored"]


@pytest.mark.parametrize("target", ["selection", "code", "protocol", "access"])
def test_all_execution_entries_reject_changed_study(frozen_study, monkeypatch, target):
    project, directory, market, _, protocol = frozen_study
    write_json(directory / "holdout-access.json", {"code_sha256": protocol["code_sha256"],
               "selection_sha256": digest(directory / "selection.json")})
    write_json(directory / "holdout-summary.json", {"sentinel": "must not return this"})
    write_json(directory / "holdout-seal.json", {"summary_sha256": digest(directory / "holdout-summary.json"),
               "selection_sha256": digest(directory / "selection.json")})
    if target == "code":
        monkeypatch.setattr(study_module, "code_digest", lambda: "changed")
    elif target == "selection":
        path = directory / "selection.json"
        value = json.loads(path.read_text()); value["selections"]["1"]["config"]["seed"] = 999
        write_json(path, value)
    elif target == "protocol":
        path = directory / "protocol.json"
        value = json.loads(path.read_text()); value["holdout_start"] = market.date.iloc[5]
        write_json(path, value)
    else:
        write_json(directory / "holdout-access.json", {"selection_sha256": "wrong", "code_sha256": protocol["code_sha256"]})
    for action in (lambda: cli.selected_config(directory, 1, market.date.iloc[-1], project),
                   lambda: cli.predict_or_train(project, market.date.iloc[-1], directory),
                   lambda: research.holdout(project, directory)):
        with pytest.raises(ValueError):
            action()


def test_completed_summary_is_verified_before_cache_return(frozen_study):
    project, directory, _, _, protocol = frozen_study
    selected = digest(directory / "selection.json")
    write_json(directory / "holdout-access.json", {"code_sha256": protocol["code_sha256"], "selection_sha256": selected})
    write_json(directory / "holdout-summary.json", {"original": True})
    write_json(directory / "holdout-seal.json", {"summary_sha256": digest(directory / "holdout-summary.json"), "selection_sha256": selected})
    assert research.holdout(project, directory) == {"original": True}
    write_json(directory / "holdout-summary.json", {"changed": True})
    with pytest.raises(ValueError, match="summary"):
        research.holdout(project, directory)


@pytest.mark.parametrize("change", ["training_sessions", "calibration_sessions", "retrain_sessions", "seed", "intervals", "range", "market", "features", "code"])
def test_candidate_cache_uses_complete_request(tmp_path, monkeypatch, change):
    project = Project(tmp_path)
    market = synthetic_market(30)
    features = pd.DataFrame({"signal": range(30)})
    config = ModelConfig()
    calls = []
    def fake_replay(market, features, config, horizon, first, last, intervals, save):
        calls.append(config)
        frame = pd.DataFrame({"date": market.date.iloc[first:last + 1], "p_up": 0.6})
        return frame, []
    monkeypatch.setattr(research, "replay", fake_replay)
    directory = project.artifacts / "study" / "development"
    original = research.run_candidate(project, directory, market, features, config, 1, 5, 10, False)
    cached = research.run_candidate(project, directory, market, features, config, 1, 5, 10, False)
    assert cached == original and len(calls) == 1
    original_files = {str(p): digest(p) for p in (directory / original["artifact"]).iterdir() if p.is_file()}
    end, intervals = 10, False
    if change in {"training_sessions", "calibration_sessions", "retrain_sessions", "seed"}:
        config = replace(config, **{change: getattr(config, change) + 1})
    elif change == "intervals": intervals = True
    elif change == "range": end = 11
    elif change == "market": market.loc[0, "index_close"] += 1
    elif change == "features": features.loc[0, "signal"] += 1
    else: monkeypatch.setattr(research, "code_digest", lambda: "new-code")
    changed = research.run_candidate(project, directory, market, features, config, 1, 5, end, intervals)
    assert len(calls) == 2
    assert changed["artifact"] != original["artifact"]
    assert changed["config"] == asdict(config)
    assert all(digest(path) == value for path, value in original_files.items())


@pytest.mark.parametrize("direction", [1, -1])
def test_post_extension_uses_same_impulse_predicate(direction):
    def values(prices):
        prices = [200 + direction * p for p in prices]
        pivots = [Pivot(i * 10, i * 10 + 1, p, "low" if (i % 2 == 0) == (direction == 1) else "high") for i, p in enumerate(prices)]
        return impulse_valid(prices[:6]), structure_values(pivots, 80, prices[-1], 2)
    valid, invalid = values([100,110,105,111,107,127,117,130])
    assert not valid
    assert invalid["post_extension_retrace"] == invalid["double_retracement"] == 0
    valid, accepted = values([100,110,105,117,112,132,122,135])
    assert valid
    assert accepted["post_extension_retrace"] == 0.5
    assert accepted["double_retracement"] == 1


def test_engine_keeps_due_retrain_pending_through_ineligible_days():
    market = synthetic_market(450)
    features = build_features(market)
    config = ModelConfig(training_sessions=75, calibration_sessions=30, retrain_sessions=3)
    features.loc[373:374, "eligible"] = False
    engine = ForecastEngine(config, 5, False)
    engine.warmup(market.iloc[:370].to_dict("records"), features.iloc[:370].to_dict("records"))
    for index in range(370, 376):
        result = engine.step(market.iloc[index].to_dict(), features.iloc[index].to_dict())
        if index in (373,374): assert result["status"] == "ineligible"
    assert engine.bundle.fit_date == market.date.iloc[375]


def test_forecast_state_detects_tampering_and_rebuilds_revised_prefix(tmp_path):
    project = Project(tmp_path)
    market = synthetic_market(450)
    features = build_features(market)
    config = ModelConfig(training_sessions=75, calibration_sessions=30)
    _, _, first = scheduled_forecast(project, market.iloc[:375], features.iloc[:375], config, 1, 370)
    revised = market.iloc[:376].copy(); revised.loc[100, "index_close"] *= 1.01
    _, _, second = scheduled_forecast(project, revised, build_features(revised), config, 1, 370)
    assert not first["restored"] and not second["restored"]
    pointer = next((project.artifacts / "forecast-states").glob("*/latest.json"))
    metadata = json.loads(pointer.read_text())
    (pointer.parent / metadata["file"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        scheduled_forecast(project, revised, build_features(revised), config, 1, 370)


def test_new_study_lifecycle_and_reports_are_immutable(tmp_path, monkeypatch):
    project = Project(tmp_path)
    monkeypatch.setattr(research, "configs", lambda: [ModelConfig(estimator=name) for name in
                                                     ("frequency", "always_up", "momentum", "logistic")])
    market = synthetic_market(2400)
    source = tmp_path / "market.parquet"
    market.to_parquet(source, index=False)
    directory = research.create_study(project, source, development_sessions=21)
    selected = research.develop(project, directory)
    assert set(selected["selections"]) == {"1", "5"}
    result = research.holdout(project, directory)
    assert all(value["selected"]["predictions"] == 504 for value in result.values())
    assert research.holdout(project, directory) == result
    before = {str(p): digest(p) for p in directory.rglob("*") if p.is_file()}
    first = research.report(directory, project)
    second = research.report(directory, project)
    assert first != second and first.read_text() == second.read_text()
    assert all(digest(path) == value for path, value in before.items())
    with pytest.raises(ValueError, match="Holdout has been opened"):
        research.develop(project, directory)
