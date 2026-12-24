"""Unit tests for the permanent hash-chained forward ledger and causal maturity reconciliation."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.project import Project, content_digest
from violet_nas_preview_gen.wave.forecast import prune_wave_forecasts
from violet_nas_preview_gen.wave.ledger import (
    LEDGER_FILENAME,
    LEDGER_SCHEMA,
    load_ledger_entries,
    reconcile_forward_ledger,
    record_live_forecast,
)


def _trading_dates(start: str, count: int) -> list[str]:
    cur = date.fromisoformat(start)
    out: list[str] = []
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _make_payload(
    effective_date: str,
    *,
    forecast_id: str = "run-001",
    anchor_close: float = 20000.0,
    anchor_index_close: float | None = 1000.0,
    horizon_overrides: dict[str, dict[str, Any]] | None = None,
    created_at: str = "2026-01-05T22:15:00+00:00",
) -> dict[str, Any]:
    overrides = horizon_overrides or {}
    horizons: dict[str, Any] = {}
    for h, default_ret in ((1, 0.005), (5, 0.012), (21, 0.025)):
        h_key = str(h)
        base_h: dict[str, Any] = {
            "horizon": h,
            "target_date": f"target-{effective_date}-h{h}",
            "model_arm": "nq_macro_wave",
            "p_up": 0.62,
            "p_down": 0.38,
            "selective_action": "long_bias",
            "q10_return": -0.02 * (h ** 0.5),
            "q50_return": default_ret,
            "q90_return": 0.025 * (h ** 0.5),
            "q10_price": anchor_close * (1.0 - 0.02 * (h ** 0.5)),
            "q50_price": anchor_close * (1.0 + default_ret),
            "q90_price": anchor_close * (1.0 + 0.025 * (h ** 0.5)),
            "path_low_q20_return": -0.015 * (h ** 0.5),
            "path_low_q20_price": anchor_close * (1.0 - 0.015 * (h ** 0.5)),
            "p_downside_breach": 0.25,
            "barrier_stop_return": -0.02 * (h ** 0.5),
            "barrier_stop_price": anchor_close * (1.0 - 0.02 * (h ** 0.5)),
            "barrier_elevated_threshold": None,
            "dev_qualified": True,
        }
        base_h.update(overrides.get(h_key, {}))
        horizons[h_key] = base_h

    return {
        "id": forecast_id,
        "created_at": created_at,
        "effective_date": effective_date,
        "contract": "NQH2026",
        "anchor_close": anchor_close,
        "anchor_index_close": anchor_index_close,
        "wave_code_sha256": "code-sha-123",
        "market_sha256": "market-sha-456",
        "context_fingerprint": "ctx-fp-789",
        "context_mode": "standard",
        "horizons": horizons,
    }


def _build_market_df(
    dates: list[str],
    index_closes: list[float],
    index_lows: list[float],
    *,
    index_highs: list[float] | None = None,
    segments: list[int] | None = None,
    completes: list[bool] | None = None,
    raw_offset: float = 19000.0,
) -> pd.DataFrame:
    n = len(dates)
    highs = index_highs if index_highs is not None else [c * 1.005 for c in index_closes]
    df = pd.DataFrame(
        {
            "date": dates,
            "available_at": [f"{d}T22:10:00Z" for d in dates],
            "open": [c + raw_offset for c in index_closes],
            "high": [h + raw_offset for h in highs],
            "low": [lo + raw_offset for lo in index_lows],
            "close": [c + raw_offset for c in index_closes],
            "index_high": highs,
            "index_low": index_lows,
            "index_close": index_closes,
            "segment": segments if segments is not None else [0] * n,
            "complete": completes if completes is not None else [True] * n,
        }
    )
    return df


def test_first_issuance_wins_immutability(tmp_path: Path):
    project = Project(tmp_path)
    p1 = _make_payload(
        "2026-01-05",
        forecast_id="first-run",
        anchor_close=20100.0,
        horizon_overrides={"1": {"p_up": 0.64, "p_down": 0.36}},
    )
    r1 = record_live_forecast(project, p1)
    assert r1["recorded"] is True
    assert r1["reason"] == "sealed_first_issuance"
    assert r1["effective_date"] == "2026-01-05"
    assert r1["total_entries"] == 1
    assert r1["entry"]["seq"] == 1
    assert r1["entry"]["prev_sha256"] == "0" * 64
    assert r1["entry"]["schema"] == LEDGER_SCHEMA
    assert r1["entry"]["horizons"]["1"]["p_up"] == pytest.approx(0.64)
    assert r1["entry"]["horizons"]["1"]["barrier_elevated_threshold"] is None

    # Second run on the SAME effective_date with mutated probabilities must NOT overwrite
    p1_mutated = _make_payload(
        "2026-01-05",
        forecast_id="second-run-same-day",
        anchor_close=20999.0,
        horizon_overrides={"1": {"p_up": 0.15, "p_down": 0.85}},
    )
    r2 = record_live_forecast(project, p1_mutated)
    assert r2["recorded"] is False
    assert r2["reason"] == "already_sealed_for_effective_date"
    assert r2["total_entries"] == 1
    assert r2["entry"] == r1["entry"]
    assert r2["entry"]["forecast_id"] == "first-run"
    assert r2["entry"]["horizons"]["1"]["p_up"] == pytest.approx(0.64)

    # Next trading session appends cleanly with chained prev_sha256
    p2 = _make_payload(
        "2026-01-06",
        forecast_id="day2-run",
        anchor_close=20250.0,
        horizon_overrides={"1": {"p_up": 0.42, "p_down": 0.58}},
    )
    r3 = record_live_forecast(project, p2)
    assert r3["recorded"] is True
    assert r3["total_entries"] == 2
    assert r3["entry"]["seq"] == 2
    assert r3["entry"]["prev_sha256"] == r1["entry"]["entry_sha256"]

    entries = load_ledger_entries(project)
    assert len(entries) == 2
    assert entries[0]["horizons"]["1"]["p_up"] == pytest.approx(0.64)
    assert entries[1]["horizons"]["1"]["p_up"] == pytest.approx(0.42)


def test_tamper_detection_rejects_edits_and_chain_breaks(tmp_path: Path):
    project = Project(tmp_path)
    record_live_forecast(project, _make_payload("2026-01-05", forecast_id="d1"))
    record_live_forecast(project, _make_payload("2026-01-06", forecast_id="d2"))
    ledger_file = project.data / LEDGER_FILENAME
    original_lines = ledger_file.read_text(encoding="utf-8").splitlines()
    assert len(original_lines) == 2

    # 1. Tamper with a probability on line 1 without touching hashes
    e0 = json.loads(original_lines[0])
    e0["horizons"]["1"]["p_up"] = 0.99
    ledger_file.write_text(json.dumps(e0) + "\n" + original_lines[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or tampered forward ledger"):
        load_ledger_entries(project, verify_integrity=True)

    # verify_integrity=False allows raw inspection without raising
    raw = load_ledger_entries(project, verify_integrity=False)
    assert raw[0]["horizons"]["1"]["p_up"] == pytest.approx(0.99)

    # 2. Tamper with line 1 AND re-sign line 1's entry_sha256 -> breaks line 2's prev_sha256
    e0_body = {k: v for k, v in e0.items() if k != "entry_sha256"}
    e0["entry_sha256"] = content_digest(e0_body)
    ledger_file.write_text(json.dumps(e0) + "\n" + original_lines[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prev_sha256 mismatch"):
        load_ledger_entries(project, verify_integrity=True)

    # 3. Tamper directly with prev_sha256 on line 2
    e1 = json.loads(original_lines[1])
    e1["prev_sha256"] = "f" * 64
    ledger_file.write_text(original_lines[0] + "\n" + json.dumps(e1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or tampered forward ledger"):
        load_ledger_entries(project, verify_integrity=True)

    # 4. Corrupt truncated JSON line
    ledger_file.write_text(original_lines[0] + "\n{truncated", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_ledger_entries(project, verify_integrity=True)


def test_ledger_immune_to_prune_wave_forecasts(tmp_path: Path):
    project = Project(tmp_path)
    wf_root = project.artifacts / "wave-forecasts"
    dates = _trading_dates("2026-01-05", 5)

    for idx, d in enumerate(dates):
        run_id = f"run-{idx:03d}"
        run_dir = wf_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "chart.html").write_text(f"<html>{run_id}</html>", encoding="utf-8")
        record_live_forecast(project, _make_payload(d, forecast_id=run_id))

    pruned = prune_wave_forecasts(project, keep=1)
    assert len(pruned) == 4
    remaining_dirs = [p for p in wf_root.iterdir() if p.is_dir()]
    assert len(remaining_dirs) == 1

    # Ledger under data/wave_forward_ledger.jsonl is 100% intact
    ledger_file = project.data / LEDGER_FILENAME
    assert ledger_file.is_file()
    entries = load_ledger_entries(project, verify_integrity=True)
    assert len(entries) == 5
    assert [e["effective_date"] for e in entries] == dates


def test_progressive_25_day_walk_forward_reconciliation(tmp_path: Path):
    project = Project(tmp_path)
    dates = _trading_dates("2026-01-05", 26)  # t = 0 .. 25

    # Deterministic zig-zag index path with sharp dips for path-low & barrier checks
    # Make index_close distinct from raw close (raw_offset = 19000) so roll-free index_* is verified.
    returns_1d = [
        0.010, -0.025, 0.015, -0.010, 0.020,
        -0.030, 0.012, 0.008, -0.018, 0.022,
        0.005, -0.014, -0.020, 0.030, -0.006,
        0.011, -0.028, 0.019, 0.007, -0.015,
        0.024, -0.009, 0.013, -0.022, 0.016,
    ]
    index_closes = [1000.0]
    for r in returns_1d:
        index_closes.append(index_closes[-1] * (1.0 + r))

    # Intraday lows dip further on negative sessions so path-low & barrier breaches trigger selectively
    index_lows = [index_closes[0] * 0.996]
    for i, r in enumerate(returns_1d, start=1):
        extra_dip = 0.012 if r < -0.015 else 0.003
        index_lows.append(index_closes[i] * (1.0 - extra_dip))

    full_market = _build_market_df(dates, index_closes, index_lows, raw_offset=19000.0)

    # Issue 25 daily forecasts for origins t=0..24
    for t in range(25):
        h_overrides: dict[str, dict[str, Any]] = {}
        for h in (1, 5, 21):
            # Alternate bullish and bearish calls with varied probabilities and thresholds
            p_up = 0.65 if (t + h) % 2 == 0 else 0.35
            q10 = -0.018 if h == 1 else (-0.030 if h == 5 else -0.045)
            q50 = 0.004 if p_up >= 0.5 else -0.004
            q90 = 0.018 if h == 1 else (0.035 if h == 5 else 0.060)
            path_low_q20 = -0.015 if h == 1 else (-0.035 if h == 5 else -0.055)
            barrier_stop = -0.020 if h == 1 else (-0.040 if h == 5 else -0.060)
            # Fire elevated alert roughly every 3rd origin
            p_breach = 0.42 if (t % 3 == 0) else 0.18
            # Test both explicit custom threshold and None -> default 0.30 fallback
            thr = 0.40 if (t % 2 == 0) else None
            h_overrides[str(h)] = {
                "target_date": dates[min(t + h, 25)],
                "p_up": p_up,
                "p_down": 1.0 - p_up,
                "q10_return": q10,
                "q50_return": q50,
                "q90_return": q90,
                "q10_price": (index_closes[t] + 19000.0) * (1.0 + q10),
                "q50_price": (index_closes[t] + 19000.0) * (1.0 + q50),
                "q90_price": (index_closes[t] + 19000.0) * (1.0 + q90),
                "path_low_q20_return": path_low_q20,
                "path_low_q20_price": (index_closes[t] + 19000.0) * (1.0 + path_low_q20),
                "p_downside_breach": p_breach,
                "barrier_stop_return": barrier_stop,
                "barrier_stop_price": (index_closes[t] + 19000.0) * (1.0 + barrier_stop),
                "barrier_elevated_threshold": thr,
            }
        res = record_live_forecast(
            project,
            _make_payload(
                dates[t],
                forecast_id=f"live-{t:02d}",
                anchor_close=index_closes[t] + 19000.0,
                anchor_index_close=index_closes[t],
                horizon_overrides=h_overrides,
            ),
        )
        assert res["recorded"] is True

    # Stage A: Reconcile at t=2 (market has bars 0, 1, 2)
    # Only 1d from t=0, 1 matured; 5d and 21d strictly pending!
    rec_t2 = reconcile_forward_ledger(project, full_market.iloc[:3].copy())
    assert rec_t2["integrity_ok"] is True
    assert rec_t2["total_origins"] == 25
    assert rec_t2["first_origin_date"] == dates[0]
    assert rec_t2["last_origin_date"] == dates[24]
    assert rec_t2["by_horizon"]["1"]["matured_n"] == 2
    assert rec_t2["by_horizon"]["1"]["pending_n"] == 23
    assert rec_t2["by_horizon"]["5"]["matured_n"] == 0
    assert rec_t2["by_horizon"]["5"]["pending_n"] == 25
    assert rec_t2["by_horizon"]["5"]["accuracy"] is None
    assert rec_t2["by_horizon"]["21"]["matured_n"] == 0
    assert rec_t2["by_horizon"]["21"]["pending_n"] == 25
    assert rec_t2["by_horizon"]["21"]["accuracy"] is None
    assert rec_t2["total_matured_predictions"] == 2
    assert rec_t2["total_pending_predictions"] == 73

    # Stage B: Reconcile at t=7 (market has bars 0..7)
    # 1d matured for t=0..6 (7); 5d matured for t=0..2 (3); 21d still pending (0)
    rec_t7 = reconcile_forward_ledger(project, full_market.iloc[:8].copy())
    assert rec_t7["by_horizon"]["1"]["matured_n"] == 7
    assert rec_t7["by_horizon"]["1"]["pending_n"] == 18
    assert rec_t7["by_horizon"]["5"]["matured_n"] == 3
    assert rec_t7["by_horizon"]["5"]["pending_n"] == 22
    assert rec_t7["by_horizon"]["21"]["matured_n"] == 0
    assert rec_t7["by_horizon"]["21"]["pending_n"] == 25
    assert rec_t7["total_matured_predictions"] == 10
    assert rec_t7["total_pending_predictions"] == 65

    # Stage C: Reconcile at t=25 (all 26 bars 0..25 available)
    rec_t25 = reconcile_forward_ledger(project, full_market)
    assert rec_t25["by_horizon"]["1"]["matured_n"] == 25
    assert rec_t25["by_horizon"]["1"]["pending_n"] == 0
    assert rec_t25["by_horizon"]["5"]["matured_n"] == 21
    assert rec_t25["by_horizon"]["5"]["pending_n"] == 4
    assert rec_t25["by_horizon"]["21"]["matured_n"] == 5
    assert rec_t25["by_horizon"]["21"]["pending_n"] == 20
    assert rec_t25["total_matured_predictions"] == 51
    assert rec_t25["total_pending_predictions"] == 24

    # Verify exact mathematical agreement against independent ground-truth calculation
    entries = load_ledger_entries(project)
    c_arr = np.asarray(index_closes, dtype=float)
    l_arr = np.asarray(index_lows, dtype=float)
    for h in (1, 5, 21):
        h_key = str(h)
        stats = rec_t25["by_horizon"][h_key]
        matured_origins = list(range(0, 26 - h))
        assert stats["matured_n"] == len(matured_origins)

        dir_hits = []
        au_hits = []
        briers = []
        down_pred = 0
        down_corr = 0
        act_down = 0
        close_hits = []
        path_hits = []
        bar_alerts = 0
        bar_breaches = 0
        bar_tp = 0
        bar_briers = []

        for t in matured_origins:
            h_rec = entries[t]["horizons"][h_key]
            ret = float(c_arr[t + h] / c_arr[t] - 1.0)
            min_low_ret = float(np.min(l_arr[t + 1 : t + h + 1]) / c_arr[t] - 1.0)
            p_up = float(h_rec["p_up"])
            if ret != 0.0:
                actual_up = ret > 0.0
                pred_up = p_up >= 0.5
                dir_hits.append(pred_up == actual_up)
                au_hits.append(actual_up)
                briers.append((p_up - float(actual_up)) ** 2)
                if not pred_up:
                    down_pred += 1
                if not actual_up:
                    act_down += 1
                if (not pred_up) and (not actual_up):
                    down_corr += 1
            close_hits.append(h_rec["q10_return"] <= ret <= h_rec["q90_return"])
            path_hits.append(min_low_ret >= h_rec["path_low_q20_return"])

            breach = min_low_ret <= h_rec["barrier_stop_return"]
            thr = h_rec["barrier_elevated_threshold"] if h_rec["barrier_elevated_threshold"] is not None else 0.30
            fired = h_rec["p_downside_breach"] >= thr
            bar_alerts += int(fired)
            bar_breaches += int(breach)
            bar_tp += int(fired and breach)
            bar_briers.append((h_rec["p_downside_breach"] - float(breach)) ** 2)

        assert stats["directional_n"] == len(dir_hits)
        assert stats["accuracy"] == pytest.approx(np.mean(dir_hits), abs=1e-12)
        assert stats["always_up_accuracy"] == pytest.approx(np.mean(au_hits), abs=1e-12)
        assert stats["gain_vs_always_up"] == pytest.approx(
            np.mean(dir_hits) - np.mean(au_hits), abs=1e-12
        )
        assert stats["brier"] == pytest.approx(np.mean(briers), abs=1e-12)
        assert stats["down_predicted"] == down_pred
        assert stats["down_correct"] == down_corr
        assert stats["actual_down"] == act_down
        assert stats["down_precision"] == (
            pytest.approx(down_corr / down_pred, abs=1e-12) if down_pred > 0 else None
        )
        assert stats["down_recall"] == (
            pytest.approx(down_corr / act_down, abs=1e-12) if act_down > 0 else None
        )
        assert stats["close_interval_coverage"] == pytest.approx(np.mean(close_hits), abs=1e-12)
        assert stats["path_low_coverage"] == pytest.approx(np.mean(path_hits), abs=1e-12)
        assert stats["barrier_alerts_fired"] == bar_alerts
        assert stats["barrier_true_breaches"] == bar_breaches
        assert stats["barrier_alert_precision"] == (
            pytest.approx(bar_tp / bar_alerts, abs=1e-12) if bar_alerts > 0 else None
        )
        assert stats["barrier_alert_recall"] == (
            pytest.approx(bar_tp / bar_breaches, abs=1e-12) if bar_breaches > 0 else None
        )
        assert stats["barrier_brier"] == pytest.approx(np.mean(bar_briers), abs=1e-12)

    # Verify recent_records caps at 15 and is sorted newest first
    recent = rec_t25["recent_records"]
    assert len(recent) == 15
    assert [r["effective_date"] for r in recent] == list(reversed(dates[10:25]))

    # Verify full reconciliation payload is strictly JSON-serializable (no NaN / numpy scalars)
    serialized = json.dumps(rec_t25, allow_nan=False)
    assert json.loads(serialized)["total_matured_predictions"] == 51

    # Verify unsorted market_df produces identical reconciliation result
    shuffled_market = full_market.iloc[::-1].reset_index(drop=True)
    rec_shuffled = reconcile_forward_ledger(project, shuffled_market)
    assert rec_shuffled == rec_t25

    # Verify incomplete final bar keeps endpoints landing on t=25 strictly pending
    incomplete_market = full_market.copy()
    incomplete_market.loc[25, "complete"] = False
    rec_inc = reconcile_forward_ledger(project, incomplete_market)
    assert rec_inc["by_horizon"]["1"]["matured_n"] == 24
    assert rec_inc["by_horizon"]["1"]["pending_n"] == 1
    assert rec_inc["by_horizon"]["5"]["matured_n"] == 20
    assert rec_inc["by_horizon"]["5"]["pending_n"] == 5
    assert rec_inc["by_horizon"]["21"]["matured_n"] == 4
    assert rec_inc["by_horizon"]["21"]["pending_n"] == 21


def test_segment_break_marks_horizon_unscored(tmp_path: Path):
    project = Project(tmp_path)
    dates = _trading_dates("2026-02-02", 10)  # t = 0..9

    # Segment 0 for t=0..3, then unvalidated contract jump into segment 1 at t=4..9
    index_closes = [1000.0, 1010.0, 1020.0, 1030.0, 1500.0, 1515.0, 1490.0, 1520.0, 1530.0, 1540.0]
    index_lows = [c * 0.995 for c in index_closes]
    segments = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    market = _build_market_df(dates, index_closes, index_lows, segments=segments)

    # Record origins at t=2 (1d safe in seg 0; 5d crosses break at t=4),
    # t=3 (1d crosses break at t=4; 5d crosses break),
    # t=4 (1d and 5d both safe in seg 1)
    for t in (2, 3, 4):
        record_live_forecast(
            project,
            _make_payload(
                dates[t],
                forecast_id=f"seg-{t}",
                anchor_close=index_closes[t] + 19000.0,
                anchor_index_close=index_closes[t],
                horizon_overrides={
                    "1": {"p_up": 0.70, "p_down": 0.30},
                    "5": {"p_up": 0.70, "p_down": 0.30},
                    "21": {"p_up": 0.70, "p_down": 0.30},
                },
            ),
        )

    summary = reconcile_forward_ledger(project, market)
    by_origin = {r["effective_date"]: r for r in summary["recent_records"]}

    # Origin t=2: 1d -> t=3 (seg 0 -> seg 0) matured; 5d -> t=7 (crosses seg 0->1) unscored
    assert by_origin[dates[2]]["horizons"]["1"]["status"] == "matured"
    assert by_origin[dates[2]]["horizons"]["1"]["matured"] is True
    assert by_origin[dates[2]]["horizons"]["1"]["realized_return"] == pytest.approx(
        1030.0 / 1020.0 - 1.0
    )
    assert by_origin[dates[2]]["horizons"]["5"]["status"] == "segment_break_unscored"
    assert by_origin[dates[2]]["horizons"]["5"]["matured"] is False
    assert by_origin[dates[2]]["horizons"]["5"]["realized_return"] is None

    # Origin t=3: 1d -> t=4 crosses segment break -> unscored (no bogus +45% return!)
    assert by_origin[dates[3]]["horizons"]["1"]["status"] == "segment_break_unscored"
    assert by_origin[dates[3]]["horizons"]["1"]["matured"] is False
    assert by_origin[dates[3]]["horizons"]["5"]["status"] == "segment_break_unscored"

    # Origin t=4: both 1d (t=5) and 5d (t=9) stay in segment 1 -> matured
    assert by_origin[dates[4]]["horizons"]["1"]["status"] == "matured"
    assert by_origin[dates[4]]["horizons"]["5"]["status"] == "matured"
    assert by_origin[dates[4]]["horizons"]["5"]["realized_return"] == pytest.approx(
        1540.0 / 1500.0 - 1.0
    )

    assert summary["by_horizon"]["1"]["matured_n"] == 2
    assert summary["by_horizon"]["1"]["unscored_n"] == 1
    assert summary["by_horizon"]["5"]["matured_n"] == 1
    assert summary["by_horizon"]["5"]["unscored_n"] == 2
    assert summary["by_horizon"]["21"]["pending_n"] == 3


def test_empty_ledger_flat_return_fallback_and_timeline_checks(tmp_path: Path):
    project = Project(tmp_path)
    dates = _trading_dates("2026-03-02", 4)

    # Market without index_* columns (falls back to close/high/low) and a flat 1d return
    market = pd.DataFrame(
        {
            "date": dates,
            "available_at": [f"{d}T22:10:00Z" for d in dates],
            "high": [101.0, 102.0, 103.0, 104.0],
            "low": [99.0, 99.5, 99.0, 101.0],
            "close": [100.0, 100.0, 102.0, 101.0],
        }
    )

    # 1. Empty ledger returns clean structure
    empty_res = reconcile_forward_ledger(project, market)
    assert empty_res["integrity_ok"] is True
    assert empty_res["total_origins"] == 0
    assert empty_res["first_origin_date"] is None
    assert empty_res["last_origin_date"] is None
    assert empty_res["total_matured_predictions"] == 0
    assert empty_res["total_pending_predictions"] == 0
    assert empty_res["recent_records"] == []
    assert empty_res["by_horizon"]["1"]["path_low_coverage"] is None

    # 2. Flat 1d return on t=0 -> t=1 (100.0 -> 100.0) excluded from directional_n, kept in close_interval_coverage
    record_live_forecast(
        project,
        _make_payload(
            dates[0],
            forecast_id="flat-day",
            anchor_close=100.0,
            anchor_index_close=None,
            horizon_overrides={
                "1": {
                    "p_up": 0.60,
                    "p_down": 0.40,
                    "q10_return": -0.02,
                    "q50_return": 0.0,
                    "q90_return": 0.02,
                    "path_low_q20_return": None,
                    "path_low_q20_price": None,
                    "p_downside_breach": None,
                    "barrier_stop_return": None,
                    "barrier_stop_price": None,
                }
            },
        ),
    )
    res = reconcile_forward_ledger(project, market)
    h1 = res["by_horizon"]["1"]
    assert h1["matured_n"] == 1
    assert h1["directional_n"] == 0
    assert h1["accuracy"] is None
    assert h1["always_up_accuracy"] is None
    assert h1["brier"] is None
    assert h1["close_interval_coverage"] == pytest.approx(1.0)
    assert h1["path_low_coverage"] is None
    assert h1["barrier_brier"] is None

    # 3. Non-monotonic available_at is rejected
    bad_market = market.copy()
    bad_market.loc[2, "available_at"] = f"{dates[1]}T22:00:00Z"
    with pytest.raises(ValueError, match="available_at"):
        reconcile_forward_ledger(project, bad_market)
