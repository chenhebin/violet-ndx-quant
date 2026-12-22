"""Check synchronization boundaries leading to the sealed issuance path."""

import pandas as pd
import pytest

from scripts import capture_forward
from violet_nas_preview_gen.project import Project


@pytest.fixture
def capture_state(tmp_path, monkeypatch):
    project = Project(tmp_path)
    protocol = tmp_path / "protocol"
    state = {
        "next_origin": "2026-11-17",
        "estimated_next_input_availability": "2026-11-17T22:10:00Z",
        "next_deadline": "2026-11-17T23:00:00Z",
        "recorded": 0,
        "required": 2,
        "expired_unrecorded": [],
    }
    monkeypatch.setattr(capture_forward, "status", lambda *_: state.copy())
    monkeypatch.setattr(capture_forward, "now", lambda: "2026-11-17T22:20:00Z")
    return project, protocol, state


def unexpected(*_args, **_kwargs):
    pytest.fail("The pipeline advanced with unavailable inputs")


def test_capture_waits_without_syncing(capture_state, monkeypatch):
    project, protocol, state = capture_state
    monkeypatch.setattr(capture_forward, "now", lambda: "2026-11-17T22:09:59Z")
    monkeypatch.setattr(capture_forward, "sync", unexpected)

    result = capture_forward.capture(project, protocol)

    assert result == {**state, "capture": "waiting_for_cutoff"}
    assert "record" not in result


def test_capture_requires_requested_completed_bar(capture_state, monkeypatch):
    project, protocol, _ = capture_state
    monkeypatch.setattr(
        capture_forward, "sync", lambda project, *, end: {"last_date": "2026-11-16"}
    )
    monkeypatch.setattr(capture_forward, "download_contracts", unexpected)
    monkeypatch.setattr(capture_forward, "issue", unexpected)

    with pytest.raises(ValueError, match="waiting for 2026-11-17"):
        capture_forward.capture(project, protocol)


@pytest.mark.parametrize("matched", [False, True])
def test_capture_prepares_exact_snapshot_before_issue(capture_state, monkeypatch, matched):
    project, protocol, state = capture_state
    origin = state["next_origin"]
    snapshot = project.data / "snapshots" / "retrieval" / "bars.parquet"
    snapshot.parent.mkdir(parents=True)
    pd.DataFrame({"date": [origin]}).to_parquet(snapshot, index=False)
    stages = []

    def sync(received_project, *, end):
        assert received_project is project and end == origin
        stages.append("sync")
        return {"id": "retrieval", "last_date": origin}

    def contracts(received_project, bars):
        assert received_project is project and bars.date.tolist() == [origin]
        stages.append("contracts")

    def prepare(received_project, received_snapshot):
        assert received_project is project and received_snapshot == snapshot
        stages.append("prepare")
        return None, {"unmatched_dates": [] if matched else [origin]}

    def issue(received_project, received_protocol):
        assert matched
        assert received_project is project and received_protocol == protocol
        stages.append("issue")
        state.update(recorded=1, next_origin="2026-11-18")
        return protocol / "records" / f"{origin}.json"

    monkeypatch.setattr(capture_forward, "sync", sync)
    monkeypatch.setattr(capture_forward, "download_contracts", contracts)
    monkeypatch.setattr(capture_forward, "prepare_market", prepare)
    monkeypatch.setattr(capture_forward, "issue", issue)

    if matched:
        result = capture_forward.capture(project, protocol)
        assert stages == ["sync", "contracts", "prepare", "issue"]
        assert result["recorded"] == 1
        assert result["record"].endswith(f"/records/{origin}.json")
    else:
        with pytest.raises(ValueError, match="No verified dated-contract return"):
            capture_forward.capture(project, protocol)
        assert stages == ["sync", "contracts", "prepare"]


def test_wait_retries_retrieval_and_returns_only_after_issuance(
    capture_state, monkeypatch
):
    project, protocol, _ = capture_state
    attempts = iter(
        [
            {"capture": "waiting_for_cutoff"},
            OSError("temporarily unavailable"),
            {"record": "sealed.json"},
        ]
    )
    sleeps = []

    def attempt(*_):
        result = next(attempts)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(capture_forward, "capture", attempt)
    monkeypatch.setattr(capture_forward.time, "sleep", sleeps.append)
    assert capture_forward.wait_and_capture(project, protocol) == {"record": "sealed.json"}
    assert sleeps == [60, 60]


def test_wait_stops_when_an_origin_expires(capture_state, monkeypatch):
    project, protocol, state = capture_state
    state["expired_unrecorded"] = ["2026-11-17"]
    monkeypatch.setattr(capture_forward, "capture", unexpected)
    with pytest.raises(ValueError, match="missing expired origins"):
        capture_forward.wait_and_capture(project, protocol)


@pytest.mark.parametrize("retry_final_inputs", [False, True])
def test_cohort_records_all_origins_before_waiting_for_mature_outcomes(
    capture_state, monkeypatch, retry_final_inputs
):
    project, protocol, state = capture_state
    cutoff = "2026-11-24T22:10:00Z"
    clock = ["2026-11-17T22:20:00Z"]
    stages = []
    sleeps = []

    def capture_one(*_):
        assert state["recorded"] < state["required"]
        state["recorded"] += 1
        stages.append("issued")
        return {"record": f"{state['recorded']}.json"}

    def sleep(seconds):
        sleeps.append(seconds)
        assert state["recorded"] == state["required"]
        clock[0] = cutoff

    attempts = [OSError("temporary source failure")] if retry_final_inputs else []

    def refresh(received_project, origin):
        assert received_project is project
        assert state["recorded"] == state["required"]
        assert clock[0] == cutoff and origin == "2026-11-24"
        if attempts:
            raise attempts.pop()
        stages.append("outcomes")

    def evaluate(*_):
        assert stages == ["issued", "issued", "outcomes"]
        stages.append("evaluate")
        return {"status": "failed_gates"}

    monkeypatch.setattr(capture_forward, "now", lambda: clock[0])
    monkeypatch.setattr(capture_forward, "wait_and_capture", capture_one)
    monkeypatch.setattr(
        capture_forward,
        "load",
        lambda *_: (
            {
                "calendar": [{"expected_available_at": cutoff}],
                "checkpoint": {"maturity_date": "2026-11-24"},
            },
            "sealed-protocol",
        ),
    )
    monkeypatch.setattr(capture_forward, "refresh_inputs", refresh)
    monkeypatch.setattr(capture_forward, "evaluate", evaluate)
    monkeypatch.setattr(capture_forward.time, "sleep", sleep)

    assert capture_forward.follow_cohort(project, protocol) == {"status": "failed_gates"}
    assert stages == ["issued", "issued", "outcomes", "evaluate"]
    assert sleeps == [60] * (2 if retry_final_inputs else 1)


def test_cohort_keeps_missing_origin_failure(capture_state, monkeypatch):
    project, protocol, state = capture_state
    state["expired_unrecorded"] = ["2026-11-17"]
    monkeypatch.setattr(capture_forward, "refresh_inputs", unexpected)
    monkeypatch.setattr(capture_forward, "evaluate", unexpected)
    with pytest.raises(ValueError, match="missing expired origins"):
        capture_forward.follow_cohort(project, protocol)


def test_cohort_reuses_sealed_checkpoint_without_downloading(capture_state, monkeypatch):
    project, protocol, _ = capture_state
    protocol.mkdir()
    (protocol / "checkpoint.json").touch()
    monkeypatch.setattr(capture_forward, "status", unexpected)
    monkeypatch.setattr(capture_forward, "refresh_inputs", unexpected)
    monkeypatch.setattr(
        capture_forward, "evaluate", lambda *_: {"status": "failed_gates"}
    )
    assert capture_forward.follow_cohort(project, protocol) == {"status": "failed_gates"}
