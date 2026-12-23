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
