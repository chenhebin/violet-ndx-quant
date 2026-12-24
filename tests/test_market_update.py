"""Tests for unified last-trade close basis, basis guards, and update_market orchestration."""

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from violet_nas_preview_gen import cli, market, tradingview
from violet_nas_preview_gen.project import Project


def _fake_metadata(delay=None):
    return {
        "timezone": "America/Chicago",
        "session": "1700-1600",
        "session_holidays": "",
        "session-correction": "",
        "delay": delay,
    }


def _fake_bars(symbol, dates, close_offset=0.0):
    rows = []
    for i, day in enumerate(dates):
        base = 20000.0 + i * 10.0
        rows.append(
            {
                "date": day,
                "symbol": symbol,
                "timestamp": 1700000000 + i * 86400,
                "session_end": f"{day}T22:00:00+00:00",
                "available_at": f"{day}T22:00:00+00:00",
                "retrieved_at": f"{day}T22:05:00+00:00",
                "open": base,
                "high": base + 20.0,
                "low": base - 20.0,
                "close": base + 5.0 + close_offset,
                "volume": 1000.0,
                "complete": True,
            }
        )
    return pd.DataFrame(rows)


def _fake_provenance(symbol, start, end, settlement_as_close):
    return {
        "provider": "TradingView",
        "request": {
            "symbol": symbol,
            "adjustment": "splits",
            "session": "extended",
            "settlement-as-close": bool(settlement_as_close),
        },
        "endpoint": tradingview.ENDPOINT,
        "requested_start": str(start),
        "requested_end": str(end),
        "retrieved_at": "2026-12-22T00:00:00+00:00",
        "completion_reason": "requested_start_reached",
        "batches": 1,
        "price_basis": "unadjusted_settlement" if settlement_as_close else "unadjusted_last_trade",
        "availability_basis": "session_end_plus_declared_delay_estimate",
        "historical_vintage": "retrieved_snapshot_not_original_publication_vintage",
    }


def test_sync_rejects_incremental_basis_mismatch_until_full(tmp_path, monkeypatch):
    project = Project(tmp_path)
    dates = ["2026-12-16", "2026-12-17", "2026-12-18"]
    calls = []

    def fake_fetch(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        Path(directory).mkdir(parents=True, exist_ok=True)
        calls.append((symbol, start, end, settlement_as_close))
        offset = 1.5 if settlement_as_close else 0.0
        return (
            _fake_bars(symbol, dates, close_offset=offset),
            _fake_metadata(delay=None),
            _fake_provenance(symbol, start, end, settlement_as_close),
        )

    monkeypatch.setattr(market, "fetch_retry", fake_fetch)

    first = market.sync(project, start="2026-12-16", end="2026-12-18", full=True, settlement_as_close=True)
    assert first["price_basis"] == "unadjusted_settlement"

    with pytest.raises(ValueError, match="full=True"):
        market.sync(project, start="2026-12-16", end="2026-12-21", full=False, settlement_as_close=False)

    rebuilt = market.sync(project, start="2026-12-16", end="2026-12-18", full=True, settlement_as_close=False)
    assert rebuilt["price_basis"] == "unadjusted_last_trade"
    assert rebuilt["revised_dates"] == dates
    assert len(calls) == 2


def test_download_contracts_invalidates_cache_on_basis_change(tmp_path, monkeypatch):
    project = Project(tmp_path)
    dates = ["2026-12-16", "2026-12-17", "2026-12-18"]
    bars = _fake_bars("CME_MINI:NQ1!", dates)
    fetches = []

    def fake_fetch(symbol, start, end, directory, initial_bars=500, settlement_as_close=False):
        Path(directory).mkdir(parents=True, exist_ok=True)
        fetches.append((symbol, settlement_as_close))
        return (
            _fake_bars(symbol, dates),
            _fake_metadata(delay=None),
            _fake_provenance(symbol, start, end, settlement_as_close),
        )

    monkeypatch.setattr(market, "fetch_retry", fake_fetch)

    first = market.download_contracts(project, bars, refresh=False, settlement_as_close=True, on_progress=lambda _: None)
    assert first["failures"] == []
    count_after_first = len(fetches)
    assert count_after_first > 0

    # Same basis reuses cache (zero fetches)
    second = market.download_contracts(project, bars, refresh=False, settlement_as_close=True, on_progress=lambda _: None)
    assert second["failures"] == []
    assert len(fetches) == count_after_first

    # Different basis invalidates cache even when refresh=False
    third = market.download_contracts(project, bars, refresh=False, settlement_as_close=False, on_progress=lambda _: None)
    assert third["failures"] == []
    assert len(fetches) == count_after_first * 2


def test_update_market_and_cli_one_shot(tmp_path, monkeypatch, capsys):
    project = Project(tmp_path)
    dates = ["2026-12-16", "2026-12-17", "2026-12-18"]

    def fake_fetch(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        Path(directory).mkdir(parents=True, exist_ok=True)
        assert settlement_as_close is False
        # Match NQ1! with NQH2027 only (other contracts have offset prices)
        offset = 0.0 if symbol in {"CME_MINI:NQ1!", "CME_MINI:NQH2027"} else 500.0
        return (
            _fake_bars(symbol, dates, close_offset=offset),
            _fake_metadata(delay=None),
            _fake_provenance(symbol, start, end, settlement_as_close),
        )

    monkeypatch.setattr(market, "fetch_retry", fake_fetch)
    from violet_nas_preview_gen import nq_context as nq_context_mod

    monkeypatch.setattr(
        nq_context_mod,
        "sync_nq_context",
        lambda project=None, **kwargs: {"snapshot_id": "stub-ctx", "ok_count": 15, "failed": []},
    )

    summary = market.update_market(
        project,
        start="2026-12-16",
        end="2026-12-18",
        full=True,
        on_progress=lambda _: None,
    )
    assert summary["mode"] == "full"
    assert summary["price_basis"] == "unadjusted_last_trade"
    assert summary["settlement_as_close"] is False
    assert summary["rows"] == 3
    assert summary["matched_rows"] == 3
    assert summary["unmatched_dates"] == []
    assert summary["contract_failures"] == []
    assert summary["valid"] is True

    # CLI incremental one-shot via update-data
    monkeypatch.setattr(
        sys,
        "argv",
        ["violet-nas", "--root", str(project.root), "update-data", "--start", "2026-12-16", "--end", "2026-12-18"],
    )
    cli.main()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    # Final JSON block starts at first '{' of the pretty-printed summary
    joined = "\n".join(lines)
    cli_summary = json.loads(joined[joined.rfind("\n{") + 1 :] if "\n{" in joined else joined)
    assert cli_summary["mode"] == "incremental"
    assert cli_summary["price_basis"] == "unadjusted_last_trade"
    assert cli_summary["revised_dates"] == []
    assert cli_summary["matched_rows"] == 3
    assert cli_summary["unmatched_dates"] == []


def test_prune_market_snapshots_protects_artifact_references_and_cleans_sqlite(tmp_path):
    """prune_market_snapshots drops old unreferenced snapshots/derived archives while protecting study references."""
    project = Project(tmp_path / "proj_prune_mkt")
    sids = [f"{i:032x}" for i in range(1, 6)]
    dids = [f"{(100 + i):032x}" for i in range(1, 6)]

    with project.connect() as conn:
        for idx, (sid, did) in enumerate(zip(sids, dids)):
            sdir = project.data / "snapshots" / sid
            sdir.mkdir(parents=True, exist_ok=True)
            bars_file = sdir / "bars.parquet"
            bars_file.write_bytes(f"bars-{idx}".encode("utf-8"))
            cman = {"path": f"data/derived/{did}/continuous.parquet"}
            (sdir / "continuous-manifest.json").write_text(json.dumps(cman), encoding="utf-8")

            ddir = project.data / "derived" / did
            ddir.mkdir(parents=True, exist_ok=True)
            (ddir / "continuous.parquet").write_bytes(f"cont-{idx}".encode("utf-8"))
            (ddir / "manifest.json").write_text(
                json.dumps(
                    {
                        "created_at": f"2026-12-1{idx + 1}T00:00:00+00:00",
                        "path": f"data/derived/{did}/continuous.parquet",
                        "snapshot": f"data/snapshots/{sid}/bars.parquet",
                    }
                ),
                encoding="utf-8",
            )
            conn.execute(
                "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    "CME_MINI:NQ1!",
                    f"2026-12-1{idx + 1}T00:00:00+00:00",
                    f"data/snapshots/{sid}/bars.parquet",
                    "sha",
                    "2026-12-01",
                    f"2026-12-1{idx + 1}",
                    10 + idx,
                ),
            )
        conn.commit()

    # Seal a fake study referencing the OLDEST derived archive dids[0] -> must protect both dids[0] AND sids[0]!
    study_dir = project.artifacts / "studies" / "sealed_01"
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "protocol.json").write_text(
        json.dumps({"market_path": f"data/derived/{dids[0]}/continuous.parquet"}),
        encoding="utf-8",
    )

    res = market.prune_market_snapshots(project, keep=2)
    # Top-2 newest (index 4, 3) + study-referenced oldest (index 0) must survive; middle two (index 1, 2) pruned!
    assert set(res["pruned_snapshots"]) == {sids[1], sids[2]}
    assert set(res["pruned_derived"]) == {dids[1], dids[2]}
    for idx in (0, 3, 4):
        assert (project.data / "snapshots" / sids[idx]).is_dir()
        assert (project.data / "derived" / dids[idx]).is_dir()
    with project.connect() as conn:
        remaining = {r[0] for r in conn.execute("SELECT id FROM snapshots").fetchall()}
    assert remaining == {sids[0], sids[3], sids[4]}


def test_session_status_and_1h_staleness_gate_catch_missing_dec23_on_dec24_beijing(tmp_path):
    """On 2026-12-24 09:05 Beijing time (2026-12-24T01:05Z), 2026-12-23 is completed and 2026-12-22 is rejected."""
    from datetime import datetime, timezone

    project = Project(tmp_path / "proj_dec24")
    snap_dir = project.data / "snapshots" / ("a" * 32)
    snap_dir.mkdir(parents=True, exist_ok=True)
    bars = _fake_bars("CME_MINI:NQ1!", ["2026-12-21", "2026-12-22"])
    bars_path = snap_dir / "bars.parquet"
    bars.to_parquet(bars_path, index=False)
    (snap_dir / "symbol.json").write_text(
        json.dumps(
            {
                "timezone": "America/Chicago",
                "session": "1700-1600",
                "session_holidays": "20261225",
                "subsession_id": "regular",
                "subsessions": [
                    {
                        "id": "regular",
                        "session": "1700-1600",
                        "session-correction": "1700-1215:20261224",
                    }
                ],
                "delay": None,
            }
        ),
        encoding="utf-8",
    )
    # Last sync happened yesterday BEFORE 2026-12-23 closed (> 9 hours ago)
    (snap_dir / "manifest.json").write_text(
        json.dumps({"retrieved_at": "2026-12-23T15:50:00+00:00", "last_date": "2026-12-22"}),
        encoding="utf-8",
    )
    with project.connect() as conn:
        conn.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "a" * 32,
                "CME_MINI:NQ1!",
                "2026-12-23T15:50:00+00:00",
                str(bars_path.relative_to(project.root)),
                market.digest(bars_path),
                "2026-12-21",
                "2026-12-22",
                2,
            ),
        )
        conn.commit()

    # At 2026-12-24 09:05 Beijing time = 2026-12-24T01:05:00Z = 2026-12-23 19:05 CT (3h05m after 2026-12-23 close)
    now_dec24_bj = datetime(2026, 12, 24, 1, 5, tzinfo=timezone.utc)
    status = market.resolve_exchange_session_status(project, now_utc=now_dec24_bj)
    assert status["beijing_date"] == "2026-12-24"
    assert status["exchange_date"] == "2026-12-23"
    assert status["latest_completed_session"] == "2026-12-23"
    assert status["in_progress_session"] == "2026-12-24"
    assert status["in_progress_close_beijing"] == "2026-12-25 02:15"

    # Old 24h grace loophole would have let 2026-12-22 pass; new 1h settlement gate immediately blocks 2026-12-22!
    with pytest.raises(ValueError, match="last stored session 2026-12-22, expected 2026-12-23"):
        market.check_market_staleness(project, "2026-12-22", now_utc=now_dec24_bj)
    # Once synced to 2026-12-23, freshness check passes cleanly
    market.check_market_staleness(project, "2026-12-23", now_utc=now_dec24_bj)


def test_pre_forecast_sync_runs_by_default_before_predictions_and_supports_gap_fill_and_no_sync(
    tmp_path, monkeypatch
):
    """pre_forecast_sync runs automatically on live wave-forecast & predict without --sync, gap-fills historical dates, and respects --no-sync."""
    from datetime import datetime, timezone
    from violet_nas_preview_gen.providers.calendar import RuleBasedCmeCalendar
    from violet_nas_preview_gen.wave import forecast as wf_mod

    project = Project(tmp_path / "proj_presync")
    cal = RuleBasedCmeCalendar()
    all_days = [
        d.isoformat()
        for d, _ in sorted(cal.sessions(datetime(2025, 4, 1).date(), datetime(2026, 12, 23).date()).values())
    ]
    assert all_days[-2:] == ["2026-12-22", "2026-12-23"]

    # Initially feed only up to 2026-12-22, then advance upstream feed to 2026-12-23
    feed_state = {"end_idx": len(all_days) - 1, "update_calls": 0}

    def fake_fetch(symbol, start, end, directory, initial_bars=8000, settlement_as_close=False):
        Path(directory).mkdir(parents=True, exist_ok=True)
        avail_days = [d for d in all_days[: feed_state["end_idx"]] if start <= d <= end]
        # Give each quarterly contract clean non-overlapping front-month windows matching NQ1!
        front_windows = {
            "CME_MINI:NQM2025": ("2025-03-20", "2025-06-19"),
            "CME_MINI:NQU2025": ("2025-06-20", "2025-09-18"),
            "CME_MINI:NQZ2025": ("2025-09-19", "2025-12-18"),
            "CME_MINI:NQH2026": ("2025-12-19", "2026-03-19"),
            "CME_MINI:NQM2026": ("2026-03-20", "2026-06-18"),
            "CME_MINI:NQU2026": ("2026-06-19", "2026-09-17"),
            "CME_MINI:NQZ2026": ("2026-09-18", "2026-12-17"),
            "CME_MINI:NQH2027": ("2026-12-18", "2027-03-18"),
        }
        day_index = {d: i for i, d in enumerate(all_days)}
        rows = []
        for day in avail_days:
            i = day_index[day]
            base = 20000.0 + i * 10.0 + (i % 7 - 3) * 15.0
            if symbol == "CME_MINI:NQ1!":
                offset = 0.0
            elif symbol in front_windows and front_windows[symbol][0] <= day <= front_windows[symbol][1]:
                offset = 0.0
            else:
                offset = 400.0
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "timestamp": 1700000000 + i * 86400,
                    "session_end": f"{day}T22:00:00+00:00",
                    "available_at": f"{day}T22:00:00+00:00",
                    "retrieved_at": f"{day}T22:05:00+00:00",
                    "open": base + offset,
                    "high": base + 25.0 + offset,
                    "low": base - 25.0 + offset,
                    "close": base + 5.0 + offset,
                    "volume": 1000.0,
                    "complete": True,
                }
            )
        return (
            pd.DataFrame(rows),
            {
                "timezone": "America/Chicago",
                "session": "1700-1600",
                "session_holidays": "20261225",
                "subsession_id": "regular",
                "subsessions": [
                    {"id": "regular", "session": "1700-1600", "session-correction": "1700-1215:20261224"}
                ],
                "delay": None,
            },
            _fake_provenance(symbol, start, end, settlement_as_close),
        )

    monkeypatch.setattr(market, "fetch_retry", fake_fetch)
    orig_update_market = market.update_market

    def tracked_update_market(*args, **kwargs):
        feed_state["update_calls"] += 1
        return orig_update_market(*args, **kwargs)

    monkeypatch.setattr(market, "update_market", tracked_update_market)

    # Seed project at 2026-12-22
    orig_update_market(project, start=all_days[0], end="2026-12-22", full=True, sync_context=False, on_progress=lambda _: None)
    assert market._local_market_last_date(project) == "2026-12-22"
    assert feed_state["update_calls"] == 0

    # Upstream feed now publishes 2026-12-23 (simulating 2026-12-24 09:05 Beijing morning)
    feed_state["end_idx"] = len(all_days)
    now_dec24_bj = datetime(2026, 12, 24, 1, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(market, "_coerce_utc", lambda moment=None: moment or now_dec24_bj)

    # 1) Historical as_of already covered locally (2026-12-22) skips redundant network sync automatically
    skip_res = market.pre_forecast_sync(project, as_of="2026-12-22", offline_context=True)
    assert skip_res["executed"] is False
    assert skip_res["reason"] == "historical_already_covered"
    assert feed_state["update_calls"] == 0

    # 2) Calling forecast_wave(project) WITHOUT sync_first=True automatically runs pre_forecast_sync and advances 2026-12-22 -> 2026-12-23!
    wf_res = wf_mod.forecast_wave(
        project,
        as_of="latest",
        offline_context=True,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
        holdout_sessions=20,
    )
    assert feed_state["update_calls"] == 1
    assert wf_res["effective_date"] == "2026-12-23"
    assert wf_res["sync_info"]["executed"] is True
    assert wf_res["sync_info"]["reason"] == "pre_forecast_auto_latest"
    assert wf_res["sync_info"]["previous_last_date"] == "2026-12-22"
    assert wf_res["sync_info"]["synced_last_date"] == "2026-12-23"
    assert wf_res["sync_info"]["advanced"] is True
    assert "2026-12-23" in wf_res["sync_info"]["status_note_zh"]
    assert "2026-12-24" in wf_res["sync_info"]["status_note_zh"]
    assert wf_res["report_path"] is None and wf_res["json_path"] is None
    assert [p.name for p in Path(wf_res["output_dir"]).iterdir()] == ["chart.html"]
    html_text = Path(wf_res["chart_path"]).read_text(encoding="utf-8")
    assert "前置数据同步" in html_text and "2026-12-23" in html_text
    assert 'data-role="audit-trail"' in html_text and 'data-role="audit-json"' in html_text

    # 3) CLI `wave-forecast --no-sync` explicitly bypasses pre_forecast_sync without extra update_market calls
    orig_forecast_wave = wf_mod.forecast_wave
    monkeypatch.setattr(
        wf_mod,
        "forecast_wave",
        lambda *a, **k: orig_forecast_wave(
            *a,
            training_sessions=60,
            calibration_sessions=25,
            holdout_sessions=20,
            **k,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "violet-nas",
            "--root",
            str(project.root),
            "wave-forecast",
            "--no-sync",
            "--offline-context",
            "--skip-backtest",
            "--json",
        ],
    )
    cli.main()
    assert feed_state["update_calls"] == 1

    # 4) CLI `predict` (without --sync!) also runs pre_forecast_sync automatically by default
    monkeypatch.setattr(
        sys,
        "argv",
        ["violet-nas", "--root", str(project.root), "predict", "--offline-context"],
    )
    # Override default_start/training window via small study-less config so 430 synthetic bars suffice
    small_cfg = cli.ModelConfig(
        group="nq_enhanced",
        estimator="nq_calibrated",
        training_sessions=80,
        calibration_sessions=30,
    )
    monkeypatch.setattr(cli, "selected_config", lambda *a, **k: (small_cfg, "test_small_cfg"))
    cli.main()
    assert feed_state["update_calls"] == 2


def test_project_connect_closes_sqlite_and_staleness_gate_works_without_symbol_json(tmp_path):
    """Project.connect closes SQLite handles cleanly, staleness gate falls back to CME rules without symbol.json, and wave-backtest accepts DI flags."""
    from datetime import datetime, timezone
    import sqlite3

    project = Project(tmp_path / "proj_c2_c3_c4")
    with project.connect() as conn:
        conn.execute("SELECT 1").fetchone()
    # C2: Connection must already be closed upon exiting `with project.connect()`
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")

    # C3: Snapshot with NO symbol.json still rejects stale data via RuleBasedCmeCalendar
    snap_dir = project.data / "snapshots" / ("b" * 32)
    snap_dir.mkdir(parents=True, exist_ok=True)
    bars = _fake_bars("CME_MINI:NQ1!", ["2026-12-21", "2026-12-22"])
    bars_path = snap_dir / "bars.parquet"
    bars.to_parquet(bars_path, index=False)
    with project.connect() as c2:
        c2.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "b" * 32,
                "CME_MINI:NQ1!",
                "2026-12-23T12:00:00+00:00",
                str(bars_path.relative_to(project.root)),
                market.digest(bars_path),
                "2026-12-21",
                "2026-12-22",
                2,
            ),
        )
    assert not (snap_dir / "symbol.json").exists()
    now_dec24_bj = datetime(2026, 12, 24, 1, 5, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="expected 2026-12-23"):
        market.check_market_staleness(project, "2026-12-22", now_utc=now_dec24_bj)
    market.check_market_staleness(project, "2026-12-23", now_utc=now_dec24_bj)

    # C4: wave-backtest CLI parser accepts --provider, --provider-dir, --offline-context
    parsed = cli.parser().parse_args(
        ["wave-backtest", "--provider", "local", "--provider-dir", str(tmp_path), "--offline-context"]
    )
    assert parsed.provider == "local"
    assert parsed.provider_dir == tmp_path
    assert parsed.offline_context is True
