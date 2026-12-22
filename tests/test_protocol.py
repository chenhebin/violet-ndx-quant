from datetime import date
import json

import pandas as pd
import pytest

from violet_nas_preview_gen.market import prepare_market, validate_bars
from violet_nas_preview_gen.project import Project, digest, write_json
from violet_nas_preview_gen.research import create_study, develop, load_protocol, run_candidate
from violet_nas_preview_gen.models import ModelConfig
from violet_nas_preview_gen.features import build_features
from violet_nas_preview_gen.tradingview import frames, session_calendar
from test_causality import synthetic_market


def test_holdout_purge_and_data_integrity(tmp_path):
    project = Project(tmp_path)
    path = tmp_path / "continuous.parquet"
    market = synthetic_market(2500)
    market.to_parquet(path, index=False)
    directory = create_study(project, path)
    protocol = json.loads((directory / "protocol.json").read_text())
    dates = list(market.date)
    assert dates.index(protocol["holdout_end"]) - dates.index(protocol["holdout_start"]) + 1 == 504
    assert dates.index(protocol["development_end"]) + 5 < dates.index(protocol["holdout_start"])
    load_protocol(project, directory)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="data changed"):
        load_protocol(project, directory)


def test_sessions_dst_and_multiday_holiday():
    metadata = {"timezone": "America/Chicago", "session": "1700F1-1600",
                "session_holidays": "", "session-correction": "1700F4-1600:20200908"}
    calendar = session_calendar(metadata, date(2020, 9, 8), date(2020, 9, 8))
    stamp = next(iter(calendar))
    assert pd.Timestamp(stamp, unit="s", tz="UTC").isoformat() == "2020-09-04T22:00:00+00:00"
    before = session_calendar(metadata, date(2020, 3, 6), date(2020, 3, 6))
    after = session_calendar(metadata, date(2020, 3, 9), date(2020, 3, 9))
    assert next(iter(before.values()))[1].hour == 22
    assert next(iter(after.values()))[1].hour == 21


def test_frame_parser_and_truncation():
    assert list(frames('~m~2~m~{}~m~4~m~null')) == ['{}', 'null']
    with pytest.raises(ValueError, match="Truncated"):
        list(frames('~m~5~m~{}'))


def test_settlement_can_exceed_traded_high():
    bars = synthetic_market(10)
    bars.loc[0, "close"] = bars.loc[0, "high"] + 1
    quality = validate_bars(bars)
    assert quality["valid"]
    assert quality["warnings"]


def test_concurrent_writer_is_rejected(tmp_path):
    project = Project(tmp_path)
    with project.lock("sync"):
        with pytest.raises(RuntimeError, match="Another"):
            with project.lock("sync"):
                pass


def test_derived_versions_preserve_old_experiments(tmp_path):
    project = Project(tmp_path)
    bars = synthetic_market(10)
    source = tmp_path / "source.parquet"
    bars.to_parquet(source, index=False)
    contract_dir = project.data / "contracts" / "version1"
    contract_dir.mkdir(parents=True)
    contract = bars.assign(symbol="TEST")
    contract_path = contract_dir / "bars.parquet"
    contract.to_parquet(contract_path, index=False)
    write_json(contract_dir / "manifest.json", {"sha256": digest(contract_path)})
    write_json(contract_dir.parent / "download-report.json", {"paths": [str(contract_path.relative_to(tmp_path))]})
    old, old_manifest = prepare_market(project, source)
    repeated, _ = prepare_market(project, source)
    assert repeated == old
    replacement_dir = project.data / "contracts" / "version2"
    replacement_dir.mkdir()
    replacement = replacement_dir / "bars.parquet"
    contract.loc[0, "close"] += 1
    contract.to_parquet(replacement, index=False)
    write_json(replacement_dir / "manifest.json", {"sha256": digest(replacement)})
    write_json(contract_dir.parent / "download-report.json", {"paths": [str(replacement.relative_to(tmp_path))]})
    new, _ = prepare_market(project, source)
    assert new != old
    assert digest(old) == old_manifest["sha256"]
    assert json.loads((tmp_path / "continuous-manifest.json").read_text())["path"] == str(new.relative_to(tmp_path))
    with project.lock("prepare"):
        with pytest.raises(RuntimeError, match="Another"):
            prepare_market(project, source)


def test_opened_holdout_blocks_development(tmp_path):
    project = Project(tmp_path)
    source = tmp_path / "market.parquet"
    synthetic_market(2500).to_parquet(source, index=False)
    study = create_study(project, source)
    protocol = json.loads((study / "protocol.json").read_text())
    selection = {"code_sha256": protocol["code_sha256"], "market_sha256": protocol["market_sha256"],
                 "selections": {str(h): {"config": protocol["configs"][0]} for h in (1, 5)}}
    write_json(study / "selection.json", selection)
    write_json(study / "selection-seal.json", {"sha256": digest(study / "selection.json")})
    write_json(study / "holdout-access.json", {"selection_sha256": digest(study / "selection.json"),
                                               "code_sha256": protocol["code_sha256"]})
    with pytest.raises(ValueError, match="Holdout has been opened"):
        develop(project, study)


def test_resuming_candidate_rejects_modified_predictions(tmp_path):
    project = Project(tmp_path)
    config = ModelConfig(training_sessions=75, calibration_sessions=30)
    directory = project.artifacts / "study" / "development"
    market = synthetic_market(450)
    features = build_features(market)
    metrics = run_candidate(project, directory, market, features, config, 1, 370, 376, False)
    target = directory / metrics["artifact"]
    output = target / "predictions.parquet"
    output.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Sealed candidate artifact changed"):
        run_candidate(project, directory, market, features, config, 1, 370, 376, False)
