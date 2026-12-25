"""Unit tests for the append-only SHA-256 hash-chained virtual paper-portfolio ledger."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from violet_nas_preview_gen.project import Project, content_digest
from violet_nas_preview_gen.sim.paper_ledger import (
    PAPER_PORTFOLIO_FILENAME,
    PAPER_PORTFOLIO_LEDGER_SCHEMA,
    PAPER_PORTFOLIO_SUMMARY_SCHEMA,
    _FallbackLongOnlyRiskManagedPolicy,
    _FallbackNextOpenBarSimVenue,
    load_paper_ledger_entries,
    reconcile_and_stage_paper_portfolio,
)
from violet_nas_preview_gen.sim.ports import (
    AccountState,
    DEFAULT_INITIAL_CAPITAL,
    ExecutionVenuePort,
    InstrumentProfile,
    MNQ_MICRO_FUTURES,
    PositionSizingPolicy,
    QQQ_NORMALIZED_1X,
    STRATEGY_A_LONG_SHIELD,
    SignalSnapshot,
    TargetOrder,
)


def _make_signal(
    date_str: str,
    anchor_close: float = 20_000.0,
    *,
    anchor_index_close: float = 1_000.0,
    h5_p_up: float = 0.65,
    h1_p_breach: float | None = 0.08,
    h5_p_breach: float | None = 0.10,
    h1_path_low_q20_price: float | None = None,
    h5_path_low_q20_price: float | None = None,
    realized_vol_20d: float = 0.20,
) -> SignalSnapshot:
    return SignalSnapshot(
        date=date_str,
        split="live",
        anchor_close=anchor_close,
        anchor_index_close=anchor_index_close,
        realized_vol_20d=realized_vol_20d,
        h5_p_up=h5_p_up,
        h5_selective_action="long_bias" if h5_p_up >= 0.55 else "neutral",
        h5_meta_rank_tier="high" if h5_p_up >= 0.60 else "mid",
        h5_q10_price=anchor_close * 0.97,
        h5_q50_price=anchor_close * 1.01,
        h5_q90_price=anchor_close * 1.04,
        h5_path_low_q20_price=h5_path_low_q20_price if h5_path_low_q20_price is not None else anchor_close * 0.975,
        h5_p_breach=h5_p_breach,
        h1_p_up=h5_p_up,
        h1_p_breach=h1_p_breach,
        h1_path_low_q20_price=h1_path_low_q20_price if h1_path_low_q20_price is not None else anchor_close * 0.985,
        card_stance_code="long_core" if h5_p_up >= 0.58 else "neutral_wait",
        radar_stage=0,
    )


def _make_market_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in rows:
        o = float(row["open"])
        h = float(row["high"])
        lo = float(row["low"])
        c = float(row["close"])
        scale = float(row.get("index_scale", 20.0))
        records.append(
            {
                "date": str(row["date"]),
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "index_open": float(row.get("index_open", o / scale)),
                "index_high": float(row.get("index_high", h / scale)),
                "index_low": float(row.get("index_low", lo / scale)),
                "index_close": float(row.get("index_close", c / scale)),
                "roll": bool(row.get("roll", False)),
                "segment": int(row.get("segment", 0)),
                "contract": row.get("contract", "NQH2026"),
                "complete": bool(row.get("complete", True)),
            }
        )
    return pd.DataFrame(records)


def test_allow_persist_false_writes_nothing_and_returns_unsealed_preview(tmp_path: Path) -> None:
    project = Project(tmp_path)
    ledger_file = project.data / PAPER_PORTFOLIO_FILENAME

    market_df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_850.0, "close": 20_000.0},
        ]
    )
    signal = _make_signal("2026-01-05", anchor_close=20_000.0, h5_p_up=0.66)

    summary = reconcile_and_stage_paper_portfolio(
        project,
        market_df,
        signal,
        allow_persist=False,
    )

    assert not ledger_file.exists()
    assert not project.data.exists()
    assert summary["schema"] == PAPER_PORTFOLIO_SUMMARY_SCHEMA
    assert summary["strategy_id"] == STRATEGY_A_LONG_SHIELD
    assert summary["initial_capital_usd"] == DEFAULT_INITIAL_CAPITAL
    assert summary["ledger_entries_count"] == 0
    assert summary["settled_fills_count"] == 0
    assert summary["has_settled_fills"] is False
    assert summary["has_pending_order"] is True
    assert summary["pending_order_sealed"] is False

    # Strict JSON-serializability without NaN/Inf
    serialized = json.dumps(summary, allow_nan=False)
    assert serialized

    qqq = summary["tracks"]["qqq_1x"]
    mnq = summary["tracks"]["mnq_futures"]
    assert qqq["profile_key"] == "qqq_1x"
    assert qqq["label_zh"] == QQQ_NORMALIZED_1X.label_zh
    assert qqq["equity_usd"] == DEFAULT_INITIAL_CAPITAL
    assert qqq["current_contracts"] == 0
    assert qqq["margin_used_usd"] == 0.0
    assert qqq["pending_order"] is not None
    assert qqq["pending_order"]["sealed"] is False
    assert qqq["pending_order"]["signal_date"] == "2026-01-05"
    assert qqq["pending_order"]["target_weight"] > 0.0
    assert qqq["pending_order"]["target_contracts_est"] == 0
    assert qqq["pending_order"]["stop_price_raw"] is not None

    assert mnq["profile_key"] == "mnq_futures"
    assert mnq["label_zh"] == MNQ_MICRO_FUTURES.label_zh
    assert mnq["equity_usd"] == DEFAULT_INITIAL_CAPITAL
    assert mnq["pending_order"] is not None
    assert mnq["pending_order"]["sealed"] is False
    assert mnq["pending_order"]["target_contracts_est"] >= 1


def test_multiday_live_lifecycle_idempotency_settlement_and_stops(tmp_path: Path) -> None:
    project = Project(tmp_path)
    ledger_file = project.data / PAPER_PORTFOLIO_FILENAME

    # --- Day 1 close: stages order_staged (seq=1) ---
    day1_df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
        ]
    )
    sig_day1 = _make_signal(
        "2026-01-05",
        anchor_close=20_000.0,
        h5_p_up=0.68,
        h1_path_low_q20_price=19_700.0,
    )
    res_d1 = reconcile_and_stage_paper_portfolio(project, day1_df, sig_day1, allow_persist=True)

    assert ledger_file.exists()
    assert res_d1["ledger_entries_count"] == 1
    assert res_d1["settled_fills_count"] == 0
    assert res_d1["has_settled_fills"] is False
    assert res_d1["has_pending_order"] is True
    assert res_d1["pending_order_sealed"] is True
    assert res_d1["tracks"]["qqq_1x"]["pending_order"]["sealed"] is True
    assert res_d1["tracks"]["mnq_futures"]["pending_order"]["sealed"] is True
    assert res_d1["tracks"]["mnq_futures"]["pending_order"]["target_contracts_est"] == 2

    entries_after_d1 = load_paper_ledger_entries(project)
    assert len(entries_after_d1) == 1
    assert entries_after_d1[0]["seq"] == 1
    assert entries_after_d1[0]["entry_type"] == "order_staged"
    assert entries_after_d1[0]["schema"] == PAPER_PORTFOLIO_LEDGER_SCHEMA
    first_sha = entries_after_d1[0]["entry_sha256"]
    first_order_weight = entries_after_d1[0]["orders"]["qqq_1x"]["target_weight"]

    # --- Same-day re-run on Day 1 with altered signal: strictly idempotent ---
    sig_day1_modified = _make_signal("2026-01-05", anchor_close=20_000.0, h5_p_up=0.30)
    res_d1_repeat = reconcile_and_stage_paper_portfolio(
        project, day1_df, sig_day1_modified, allow_persist=True
    )
    assert res_d1_repeat["ledger_entries_count"] == 1
    assert res_d1_repeat["settled_fills_count"] == 0
    assert res_d1_repeat["tracks"]["qqq_1x"]["pending_order"]["target_weight"] == first_order_weight

    lines_d1 = ledger_file.read_text(encoding="utf-8").splitlines()
    assert len(lines_d1) == 1
    assert load_paper_ledger_entries(project)[0]["entry_sha256"] == first_sha

    # --- Day 2 bar arrives (strong rally Open=20020 -> Close=20300): settles Day 1 (seq=2) & stages Day 2 (seq=3) ---
    day2_df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
            {"date": "2026-01-06", "open": 20_020.0, "high": 20_340.0, "low": 19_980.0, "close": 20_300.0},
        ]
    )
    sig_day2 = _make_signal(
        "2026-01-06",
        anchor_close=20_300.0,
        h5_p_up=0.66,
        h1_path_low_q20_price=20_000.0,
    )
    res_d2 = reconcile_and_stage_paper_portfolio(project, day2_df, sig_day2, allow_persist=True)

    entries_after_d2 = load_paper_ledger_entries(project)
    assert [e["seq"] for e in entries_after_d2] == [1, 2, 3]
    assert [e["entry_type"] for e in entries_after_d2] == [
        "order_staged",
        "order_settled",
        "order_staged",
    ]
    assert entries_after_d2[1]["signal_date"] == "2026-01-05"
    assert entries_after_d2[1]["exec_date"] == "2026-01-06"
    assert entries_after_d2[2]["signal_date"] == "2026-01-06"

    assert res_d2["ledger_entries_count"] == 3
    assert res_d2["settled_fills_count"] == 1
    assert res_d2["has_settled_fills"] is True
    assert res_d2["has_pending_order"] is True
    assert res_d2["pending_order_sealed"] is True

    qqq_d2 = res_d2["tracks"]["qqq_1x"]
    mnq_d2 = res_d2["tracks"]["mnq_futures"]

    # Both tracks entered at Day 2 Open (20020) and profited on rally to 20300, paying positive friction
    assert qqq_d2["equity_usd"] > DEFAULT_INITIAL_CAPITAL
    assert qqq_d2["net_profit_usd"] == pytest.approx(qqq_d2["equity_usd"] - DEFAULT_INITIAL_CAPITAL)
    assert qqq_d2["total_costs_usd"] > 0.0
    assert qqq_d2["current_weight"] == pytest.approx(1.0)
    assert qqq_d2["win_rate"] == pytest.approx(1.0)
    assert qqq_d2["curves"]["dates"] == ["2026-01-05", "2026-01-06"]
    assert qqq_d2["curves"]["benchmark_equity"][0] == DEFAULT_INITIAL_CAPITAL
    assert qqq_d2["curves"]["benchmark_equity"][1] > DEFAULT_INITIAL_CAPITAL
    assert len(qqq_d2["recent_fills"]) == 1
    assert qqq_d2["recent_fills"][0]["exec_date"] == "2026-01-06"
    assert qqq_d2["recent_fills"][0]["stop_triggered"] is False

    # MNQ entered 2 contracts at 20020 -> +280 pts * $2 * 2 = +$1120 gross minus commission/slippage
    assert mnq_d2["current_contracts"] == 2
    assert mnq_d2["margin_used_usd"] == pytest.approx(2 * MNQ_MICRO_FUTURES.initial_margin_per_contract)
    assert mnq_d2["equity_usd"] > DEFAULT_INITIAL_CAPITAL
    assert mnq_d2["total_costs_usd"] > 0.0
    assert mnq_d2["curves"]["benchmark_equity"][1] > DEFAULT_INITIAL_CAPITAL

    day2_stop_price = res_d2["tracks"]["qqq_1x"]["pending_order"]["stop_price_raw"]
    assert day2_stop_price is not None and day2_stop_price < 20_300.0

    # --- Day 3 gap-down crash below Day 2 stop_price_raw: triggers gap_stop=True & flattens ---
    gap_open = round(day2_stop_price - 250.0, 2)
    day3_df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
            {"date": "2026-01-06", "open": 20_020.0, "high": 20_340.0, "low": 19_980.0, "close": 20_300.0},
            {
                "date": "2026-01-07",
                "open": gap_open,
                "high": gap_open + 40.0,
                "low": gap_open - 300.0,
                "close": gap_open - 220.0,
            },
        ]
    )
    sig_day3 = _make_signal("2026-01-07", anchor_close=gap_open - 220.0, h5_p_up=0.62)
    res_d3 = reconcile_and_stage_paper_portfolio(project, day3_df, sig_day3, allow_persist=True)

    assert res_d3["settled_fills_count"] == 2
    for track_key in ("qqq_1x", "mnq_futures"):
        track = res_d3["tracks"][track_key]
        latest_fill = track["recent_fills"][0]
        assert latest_fill["exec_date"] == "2026-01-07"
        assert latest_fill["stop_triggered"] is True
        assert latest_fill["gap_stop"] is True
        assert latest_fill["end_weight"] == 0.0
        assert latest_fill["end_contracts"] == 0
        assert track["current_weight"] == 0.0
        assert track["current_contracts"] == 0
        assert track["margin_used_usd"] == 0.0
        # Gap-stop protected equity against the further -220pt RTH drop vs Buy & Hold
        assert track["equity_usd"] > track["curves"]["benchmark_equity"][-1]

    # --- Day 4 intraday stop (opens above stop, plunges intraday below stop): stop_triggered=True, gap_stop=False ---
    day3_stop_price = res_d3["tracks"]["qqq_1x"]["pending_order"]["stop_price_raw"]
    assert day3_stop_price is not None
    day4_open = round(day3_stop_price + 300.0, 2)
    day4_low = round(day3_stop_price - 120.0, 2)
    day4_df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
            {"date": "2026-01-06", "open": 20_020.0, "high": 20_340.0, "low": 19_980.0, "close": 20_300.0},
            {
                "date": "2026-01-07",
                "open": gap_open,
                "high": gap_open + 40.0,
                "low": gap_open - 300.0,
                "close": gap_open - 220.0,
            },
            {
                "date": "2026-01-08",
                "open": day4_open,
                "high": day4_open + 50.0,
                "low": day4_low,
                "close": day4_low + 30.0,
            },
        ]
    )
    res_d4 = reconcile_and_stage_paper_portfolio(project, day4_df, None, allow_persist=True)
    assert res_d4["settled_fills_count"] == 3
    for track_key in ("qqq_1x", "mnq_futures"):
        latest_fill = res_d4["tracks"][track_key]["recent_fills"][0]
        assert latest_fill["exec_date"] == "2026-01-08"
        assert latest_fill["stop_triggered"] is True
        assert latest_fill["gap_stop"] is False
        assert latest_fill["end_weight"] == 0.0
        assert latest_fill["end_contracts"] == 0

    # Strict JSON output check
    json.dumps(res_d4, allow_nan=False)


def test_tamper_detection_raises_value_error_on_single_char_mutation(tmp_path: Path) -> None:
    project = Project(tmp_path)
    ledger_file = project.data / PAPER_PORTFOLIO_FILENAME

    df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
            {"date": "2026-01-06", "open": 20_010.0, "high": 20_150.0, "low": 19_950.0, "close": 20_120.0},
        ]
    )
    reconcile_and_stage_paper_portfolio(project, df.iloc[:1], _make_signal("2026-01-05"), allow_persist=True)
    reconcile_and_stage_paper_portfolio(project, df, _make_signal("2026-01-06"), allow_persist=True)

    original = ledger_file.read_text(encoding="utf-8")
    assert len(load_paper_ledger_entries(project)) == 3

    # Mutate exactly 1 digit in the first entry's anchor_close without breaking JSON syntax
    idx = original.index('"anchor_close":20000.0') + len('"anchor_close":')
    tampered = original[:idx] + "3" + original[idx + 1 :]
    assert len(tampered) == len(original)
    ledger_file.write_text(tampered, encoding="utf-8")

    with pytest.raises(ValueError, match="Corrupt or tampered"):
        load_paper_ledger_entries(project)

    with pytest.raises(ValueError, match="Corrupt or tampered"):
        reconcile_and_stage_paper_portfolio(project, df, None, allow_persist=False)

    # Restore valid ledger and test forged duplicate order_staged (even with valid SHA-256 chain)
    ledger_file.write_text(original, encoding="utf-8")
    valid_entries = load_paper_ledger_entries(project)
    dup_body = {k: v for k, v in valid_entries[0].items() if k != "entry_sha256"}
    dup_body["seq"] = len(valid_entries) + 1
    dup_body["prev_sha256"] = valid_entries[-1]["entry_sha256"]
    dup_body["entry_sha256"] = content_digest(dup_body)
    with ledger_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dup_body, sort_keys=True, separators=(",", ":")) + "\n")

    with pytest.raises(ValueError, match="duplicate order_staged"):
        load_paper_ledger_entries(project)

    # Test deleted middle line (seq / prev_sha256 break)
    lines = original.splitlines()
    ledger_file.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or tampered"):
        load_paper_ledger_entries(project)


def test_historical_as_of_causal_replay_reveals_zero_future_fills(tmp_path: Path) -> None:
    project = Project(tmp_path)
    ledger_file = project.data / PAPER_PORTFOLIO_FILENAME

    full_df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
            {"date": "2026-01-06", "open": 20_020.0, "high": 20_180.0, "low": 19_990.0, "close": 20_150.0},
            {"date": "2026-01-07", "open": 20_160.0, "high": 20_320.0, "low": 20_120.0, "close": 20_300.0},
            {"date": "2026-01-08", "open": 20_310.0, "high": 20_480.0, "low": 20_280.0, "close": 20_450.0},
            {"date": "2026-01-09", "open": 20_460.0, "high": 20_650.0, "low": 20_420.0, "close": 20_600.0},
        ]
    )

    # Progressively build a 5-day live ledger (4 settled fills + 5 staged orders = 9 entries)
    for i in range(len(full_df)):
        sub_df = full_df.iloc[: i + 1]
        row = full_df.iloc[i]
        sig = _make_signal(str(row["date"]), anchor_close=float(row["close"]), h5_p_up=0.65)
        reconcile_and_stage_paper_portfolio(project, sub_df, sig, allow_persist=True)

    raw_before = ledger_file.read_text(encoding="utf-8")
    all_entries = load_paper_ledger_entries(project)
    assert len(all_entries) == 9  # 5 order_staged + 4 order_settled

    # Replay causally truncated to Day 2 (2026-01-06) with allow_persist=False
    day2_df = full_df.iloc[:2]
    day2_sig = _make_signal("2026-01-06", anchor_close=20_150.0, h5_p_up=0.65)
    replay = reconcile_and_stage_paper_portfolio(
        project,
        day2_df,
        day2_sig,
        allow_persist=False,
    )

    # Ledger file on disk must be untouched
    assert ledger_file.read_text(encoding="utf-8") == raw_before

    # Visible entries strictly <= Day 2: seq 1 (staged D1), seq 2 (settled D1->D2), seq 3 (staged D2)
    assert replay["ledger_entries_count"] == 3
    assert replay["settled_fills_count"] == 1
    assert replay["has_settled_fills"] is True
    assert replay["has_pending_order"] is True
    assert replay["pending_order_sealed"] is True

    future_dates = {"2026-01-07", "2026-01-08", "2026-01-09"}
    for track_key in ("qqq_1x", "mnq_futures"):
        track = replay["tracks"][track_key]
        assert len(track["recent_fills"]) == 1
        assert track["recent_fills"][0]["exec_date"] == "2026-01-06"
        assert not (set(track["curves"]["dates"]) & future_dates)
        assert track["curves"]["dates"] == ["2026-01-05", "2026-01-06"]
        assert track["pending_order"] is not None
        assert track["pending_order"]["signal_date"] == "2026-01-06"
        assert track["pending_order"]["sealed"] is True


def test_incomplete_next_bar_does_not_settle_prematurely(tmp_path: Path) -> None:
    project = Project(tmp_path)
    df_day1 = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
        ]
    )
    reconcile_and_stage_paper_portfolio(project, df_day1, _make_signal("2026-01-05"), allow_persist=True)

    df_day2_incomplete = _make_market_df(
        [
            {"date": "2026-01-05", "open": 19_900.0, "high": 20_050.0, "low": 19_880.0, "close": 20_000.0},
            {
                "date": "2026-01-06",
                "open": 20_020.0,
                "high": 20_100.0,
                "low": 19_990.0,
                "close": 20_080.0,
                "complete": False,
            },
        ]
    )
    res = reconcile_and_stage_paper_portfolio(project, df_day2_incomplete, None, allow_persist=True)
    assert res["settled_fills_count"] == 0
    assert res["ledger_entries_count"] == 1
    assert res["has_pending_order"] is True
    assert res["pending_order_sealed"] is True


def test_roll_day_eliminates_carry_basis_jump_and_charges_roll_cost(tmp_path: Path) -> None:
    project = Project(tmp_path)

    # Day 1 -> Day 2 enters long; Day 3 rolls with +240pt raw carry basis jump but 0% real index change
    df = _make_market_df(
        [
            {
                "date": "2026-03-17",
                "open": 20_000.0,
                "high": 20_050.0,
                "low": 19_950.0,
                "close": 20_000.0,
                "index_open": 1_000.0,
                "index_high": 1_002.5,
                "index_low": 997.5,
                "index_close": 1_000.0,
                "roll": False,
                "contract": "NQH2026",
            },
            {
                "date": "2026-03-18",
                "open": 20_000.0,
                "high": 20_050.0,
                "low": 19_950.0,
                "close": 20_000.0,
                "index_open": 1_000.0,
                "index_high": 1_002.5,
                "index_low": 997.5,
                "index_close": 1_000.0,
                "roll": False,
                "contract": "NQH2026",
            },
            {
                "date": "2026-03-19",
                "open": 20_240.0,
                "high": 20_260.0,
                "low": 20_220.0,
                "close": 20_240.0,
                "index_open": 1_000.0,
                "index_high": 1_001.0,
                "index_low": 999.0,
                "index_close": 1_000.0,
                "roll": True,
                "contract": "NQM2026",
            },
        ]
    )

    reconcile_and_stage_paper_portfolio(project, df.iloc[:1], _make_signal("2026-03-17"), allow_persist=True)
    reconcile_and_stage_paper_portfolio(project, df.iloc[:2], _make_signal("2026-03-18"), allow_persist=True)
    res_d3 = reconcile_and_stage_paper_portfolio(project, df, _make_signal("2026-03-19", anchor_close=20_240.0), allow_persist=True)

    entries = load_paper_ledger_entries(project)
    roll_settled = [e for e in entries if e["entry_type"] == "order_settled" and e["exec_date"] == "2026-03-19"][0]
    for track_key in ("qqq_1x", "mnq_futures"):
        fill = roll_settled["fills"][track_key]
        assert fill["rolled"] is True
        # Zero fake overnight/RTH profit from the +240pt contract carry roll jump
        assert fill["gross_pnl_usd"] == pytest.approx(0.0, abs=1e-6)
        assert fill["roll_cost_usd"] > 0.0
        assert fill["net_pnl_usd"] < 0.0
        assert res_d3["tracks"][track_key]["total_costs_usd"] > 0.0


def test_dependency_injection_and_protocol_conformance(tmp_path: Path) -> None:
    assert isinstance(_FallbackLongOnlyRiskManagedPolicy(), PositionSizingPolicy)
    assert isinstance(_FallbackNextOpenBarSimVenue(), ExecutionVenuePort)

    class _ConstantHalfPolicy:
        strategy_id = STRATEGY_A_LONG_SHIELD
        label_zh = "固定半仓测试策略"

        def decide(
            self,
            signal: SignalSnapshot,
            prev_state: AccountState,
            profile: InstrumentProfile,
        ) -> TargetOrder:
            del prev_state, profile
            return TargetOrder(
                signal_date=signal.date,
                strategy_id=self.strategy_id,
                target_weight=0.5,
                stop_return_from_signal_close=-0.03,
                stop_price_raw=signal.anchor_close * 0.97,
                stance_label_zh="半仓测试",
                reason_zh="注入策略固定 0.5x",
            )

    project = Project(tmp_path)
    df = _make_market_df(
        [
            {"date": "2026-01-05", "open": 20_000.0, "high": 20_050.0, "low": 19_950.0, "close": 20_000.0},
            {"date": "2026-01-06", "open": 20_000.0, "high": 20_250.0, "low": 19_980.0, "close": 20_200.0},
        ]
    )
    policy = _ConstantHalfPolicy()
    venue = _FallbackNextOpenBarSimVenue()

    reconcile_and_stage_paper_portfolio(
        project,
        df.iloc[:1],
        _make_signal("2026-01-05"),
        allow_persist=True,
        policy=policy,
        venue=venue,
    )
    res = reconcile_and_stage_paper_portfolio(
        project,
        df,
        _make_signal("2026-01-06", anchor_close=20_200.0),
        allow_persist=True,
        policy=policy,
        venue=venue,
    )
    assert res["tracks"]["qqq_1x"]["current_weight"] == pytest.approx(0.5)
    assert res["tracks"]["mnq_futures"]["current_contracts"] == 1
    assert res["tracks"]["qqq_1x"]["pending_order"]["stance_label_zh"] == "半仓测试"


def test_paper_ledger_module_respects_zero_wave_and_cli_import_boundary() -> None:
    src_path = Path(__file__).resolve().parents[1] / "violet_nas_preview_gen" / "sim" / "paper_ledger.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    forbidden = [
        m
        for m in imported
        if "wave" in m.split(".") or "cli" in m.split(".")
    ]
    assert forbidden == [], f"paper_ledger.py must never import wave or cli: {forbidden}"
