"""Check that an interrupted cohort retains its failure and frozen contract."""

from datetime import date
import json

import pandas as pd
import pytest

from scripts import resume_forward
from violet_nas_preview_gen.forward import journal
from violet_nas_preview_gen.forward.protocol import calendar_rows, code_identity, load
from violet_nas_preview_gen.project import Project, digest, write_json


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    project = Project(tmp_path)
    source = project.data / "source.json"
    metadata = {"timezone": "America/Chicago", "session": "1700-1600", "delay": 600}
    write_json(source, metadata)
    market = pd.DataFrame(
        {
            "date": ["2026-11-16", "2026-11-17"],
            "available_at": ["2026-11-16T22:10:00Z", "2026-11-17T22:10:00Z"],
            "retrieved_at": ["2026-11-18T01:10:00Z"] * 2,
            "complete": [True, True],
            "valid_contract": [True, True],
            "close": [25000.0, 24900.0],
        }
    )
    frozen = project.data / "frozen.parquet"
    market.iloc[:1].to_parquet(frozen, index=False)
    history = project.data / "derived" / "current" / "continuous.parquet"
    history.parent.mkdir(parents=True)
    market.to_parquet(history, index=False)
    write_json(
        history.parent / "manifest.json",
        {
            "path": str(history.relative_to(project.root)),
            "created_at": "2026-11-18T01:11:00Z",
            "sha256": digest(history),
        },
    )
    directory = project.artifacts / "forward" / "original"
    dates = calendar_rows(metadata, date(2026, 11, 17), 252)
    plan = {
        "id": directory.name,
        "frozen_at": "2026-11-17T09:00:00Z",
        "calendar": dates,
        "checkpoint": {
            "origins": 252,
            "minimum_actual_down": 100,
            "maturity_date": dates[-1]["date"],
        },
        "calendar_source": str(source.relative_to(project.root)),
        "calendar_source_sha256": digest(source),
        "frozen_history": {
            "file": str(frozen.relative_to(project.root)),
            "last": "2026-11-16",
            "sha256": digest(frozen),
        },
        "software": code_identity(),
        "horizons": [1, 5],
        "arms": {"1": {"challenger": "same-model"}},
        "statistical_contract": {"decision_threshold": 0.5},
        "gates": {"down_recall": 0.2, "balanced_accuracy": 0.52},
    }
    write_json(directory / "protocol.json", plan)
    write_json(
        directory / "protocol-seal.json",
        {"sha256": digest(directory / "protocol.json")},
    )
    monkeypatch.setattr(resume_forward, "now", lambda: "2026-11-18T01:25:00Z")
    monkeypatch.setattr(journal, "now", lambda: resume_forward.now())
    return project, directory, history


def test_continuation_preserves_original_contract_and_missed_origin(interrupted):
    project, original, _ = interrupted
    parent, checksum = load(project, original)
    descendant = resume_forward.register_continuation(project, original)
    plan, _ = load(project, descendant)
    assert digest(original / "protocol.json") == checksum
    assert plan["calendar"][0]["date"] == "2026-11-18"
    assert plan["frozen_history"]["last"] == "2026-11-17"
    for field in ("software", "arms", "statistical_contract", "gates", "horizons"):
        assert plan[field] == parent[field]
    assert plan["checkpoint"]["origins"] == 252
    assert plan["checkpoint"]["minimum_actual_down"] == 100
    assert plan["predecessor"]["status_at_continuation"]["expired_unrecorded"] == [
        "2026-11-17"
    ]
    assert plan["predecessor"]["original_coverage_eligible"] is False
    assert journal.status(project, original)["expired_unrecorded"] == ["2026-11-17"]
    assert journal.status(project, descendant)["expired_unrecorded"] == []
    assert resume_forward.register_continuation(project, original) == descendant


@pytest.mark.parametrize(
    ("clock", "message"),
    [
        ("2026-11-17T22:20:00Z", "expired, missing"),
        ("2026-11-18T22:10:00Z", "already eligible"),
    ],
)
def test_continuation_requires_interruption_and_unseen_next_origin(
    interrupted, monkeypatch, clock, message
):
    project, original, _ = interrupted
    monkeypatch.setattr(resume_forward, "now", lambda: clock)
    with pytest.raises(ValueError, match=message):
        resume_forward.register_continuation(project, original)
    assert not (original / "continuation.json").exists()


def test_continuation_requires_history_through_last_completed_session(interrupted):
    project, original, history = interrupted
    pd.read_parquet(history).iloc[:1].to_parquet(history, index=False)
    path = history.parent / "manifest.json"
    metadata = json.loads(path.read_text())
    write_json(path, {**metadata, "sha256": digest(history)})
    with pytest.raises(ValueError, match="Archive the completed session"):
        resume_forward.register_continuation(project, original)
    assert not (original / "continuation.json").exists()
