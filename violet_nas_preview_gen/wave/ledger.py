"""Permanent append-only hash-chained forward ledger and causal maturity reconciliation.

Stores immutable first-issuance live forecast records in
``<project.data>/wave_forward_ledger.jsonl`` — outside ``artifacts/wave-forecasts/``
so pruning historical HTML/JSON forecast folders can never delete sealed live records.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd

from violet_nas_preview_gen.calibration import (
    NAT_NS,
    is_endpoint_matured,
    parse_session_dates_ns,
    validate_market_timeline,
)
from violet_nas_preview_gen.project import Project, content_digest, now
from violet_nas_preview_gen.providers.converters import _parse_strict_boolean_series

LEDGER_FILENAME = "wave_forward_ledger.jsonl"
LEDGER_SCHEMA = "violet-nas-wave-ledger-v1"
LEDGER_HORIZONS: tuple[int, ...] = (1, 5, 21)
DEFAULT_BARRIER_ELEVATED_THRESHOLD = 0.30
RECENT_RECORDS_LIMIT = 15

__all__ = [
    "DEFAULT_BARRIER_ELEVATED_THRESHOLD",
    "LEDGER_FILENAME",
    "LEDGER_HORIZONS",
    "LEDGER_SCHEMA",
    "RECENT_RECORDS_LIMIT",
    "load_ledger_entries",
    "reconcile_forward_ledger",
    "record_live_forecast",
]


def _resolve_ledger_path(project: Project, ledger_path: Path | None = None) -> Path:
    return Path(ledger_path) if ledger_path is not None else (project.data / LEDGER_FILENAME)


def _clean_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _require_float(value: Any, field_name: str) -> float:
    cleaned = _clean_float(value)
    if cleaned is None:
        raise ValueError(f"Invalid or missing finite numeric field: {field_name}")
    return cleaned


def _clean_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _atomic_write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
    """Write the complete JSONL ledger atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(
                    json.dumps(
                        entry,
                        ensure_ascii=False,
                        sort_keys=True,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def load_ledger_entries(
    project: Project,
    *,
    ledger_path: Path | None = None,
    verify_integrity: bool = True,
) -> list[dict[str, Any]]:
    """Load all sealed entries from the append-only forward ledger.

    When ``verify_integrity=True``, strictly validates ``schema``, contiguous
    ``seq`` numbering, ``prev_sha256`` chaining, ``entry_sha256`` content seals,
    and unique ``effective_date`` keys, raising ``ValueError`` on any corruption
    or tampering.
    """
    path = _resolve_ledger_path(project, ledger_path)
    if not path.exists():
        return []

    raw_text = path.read_text(encoding="utf-8")
    if not raw_text:
        return []

    lines = raw_text.splitlines()
    entries: list[dict[str, Any]] = []
    expected_prev = "0" * 64
    seen_dates: set[str] = set()

    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            if verify_integrity:
                raise ValueError(f"Corrupt or tampered forward ledger: blank line at line {line_no}")
            continue
        try:
            entry = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Corrupt or tampered forward ledger: invalid JSON at line {line_no}"
            ) from exc
        if not isinstance(entry, dict):
            raise ValueError(
                f"Corrupt or tampered forward ledger: non-object entry at line {line_no}"
            )

        if verify_integrity:
            expected_seq = len(entries) + 1
            if entry.get("schema") != LEDGER_SCHEMA:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at line {line_no}: "
                    f"unexpected schema {entry.get('schema')!r}"
                )
            seq = entry.get("seq")
            if isinstance(seq, bool) or not isinstance(seq, int) or seq != expected_seq:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at line {line_no}: "
                    f"expected seq={expected_seq}, got {seq!r}"
                )
            prev_sha = entry.get("prev_sha256")
            if prev_sha != expected_prev:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at seq={expected_seq}: "
                    f"prev_sha256 mismatch (expected {expected_prev}, got {prev_sha!r})"
                )
            stored_sha = entry.get("entry_sha256")
            if not isinstance(stored_sha, str) or len(stored_sha) != 64:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at seq={expected_seq}: "
                    "missing or malformed entry_sha256"
                )
            body = {k: v for k, v in entry.items() if k != "entry_sha256"}
            try:
                computed_sha = content_digest(body)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at seq={expected_seq}: "
                    "unserializable entry body"
                ) from exc
            if stored_sha != computed_sha:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at seq={expected_seq}: "
                    f"entry_sha256 mismatch (expected {computed_sha}, got {stored_sha})"
                )
            eff_date = entry.get("effective_date")
            if not isinstance(eff_date, str) or not eff_date:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at seq={expected_seq}: "
                    "missing effective_date"
                )
            if eff_date in seen_dates:
                raise ValueError(
                    f"Corrupt or tampered forward ledger at seq={expected_seq}: "
                    f"duplicate effective_date {eff_date!r}"
                )
            seen_dates.add(eff_date)
            expected_prev = stored_sha

        entries.append(entry)

    return entries


def _extract_horizon_record(horizon: int, item: dict[str, Any]) -> dict[str, Any]:
    h_key = str(horizon)
    if not isinstance(item, dict):
        raise ValueError(f"Invalid horizon record for h={h_key}")
    target_date = item.get("target_date")
    if not target_date:
        raise ValueError(f"Missing target_date for h={h_key}")
    p_up = _require_float(item.get("p_up"), f"horizons[{h_key}].p_up")
    p_down_raw = item.get("p_down")
    p_down = (
        _require_float(p_down_raw, f"horizons[{h_key}].p_down")
        if p_down_raw is not None
        else float(1.0 - p_up)
    )
    return {
        "horizon": int(horizon),
        "target_date": str(target_date),
        "model_arm": str(item.get("model_arm") or ""),
        "p_up": p_up,
        "p_down": p_down,
        "selective_action": item.get("selective_action"),
        "q10_return": _require_float(item.get("q10_return"), f"horizons[{h_key}].q10_return"),
        "q50_return": _require_float(item.get("q50_return"), f"horizons[{h_key}].q50_return"),
        "q90_return": _require_float(item.get("q90_return"), f"horizons[{h_key}].q90_return"),
        "q10_price": _require_float(item.get("q10_price"), f"horizons[{h_key}].q10_price"),
        "q50_price": _require_float(item.get("q50_price"), f"horizons[{h_key}].q50_price"),
        "q90_price": _require_float(item.get("q90_price"), f"horizons[{h_key}].q90_price"),
        "path_low_q20_return": _clean_float(item.get("path_low_q20_return")),
        "path_low_q20_price": _clean_float(item.get("path_low_q20_price")),
        "p_downside_breach": _clean_float(item.get("p_downside_breach")),
        "barrier_stop_return": _clean_float(item.get("barrier_stop_return")),
        "barrier_stop_price": _clean_float(item.get("barrier_stop_price")),
        "barrier_elevated_threshold": _clean_float(item.get("barrier_elevated_threshold")),
        "dev_qualified": _clean_bool(item.get("dev_qualified")),
    }


def record_live_forecast(
    project: Project,
    payload: dict[str, Any],
    *,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Seal a live wave forecast into the permanent append-only ledger (first-issuance-wins).

    If an entry for ``payload["effective_date"]`` already exists in the ledger,
    returns without modifying the ledger file so re-runs on the same session can
    never overwrite or duplicate the original sealed forecast.
    """
    path = _resolve_ledger_path(project, ledger_path)
    eff_raw = payload.get("effective_date")
    if not eff_raw:
        raise ValueError("Forecast payload missing effective_date")
    effective_date = str(eff_raw)

    with project.lock("wave-forward-ledger"):
        entries = load_ledger_entries(project, ledger_path=path, verify_integrity=True)

        for existing in entries:
            if str(existing.get("effective_date")) == effective_date:
                return {
                    "recorded": False,
                    "reason": "already_sealed_for_effective_date",
                    "effective_date": effective_date,
                    "entry": existing,
                    "total_entries": len(entries),
                }

        horizons_src = payload.get("horizons")
        if not isinstance(horizons_src, dict) or not horizons_src:
            raise ValueError("Forecast payload missing horizons")

        horizons_sealed: dict[str, dict[str, Any]] = {}
        for h in LEDGER_HORIZONS:
            item = horizons_src.get(str(h))
            if item is None:
                item = horizons_src.get(h)
            if item is not None:
                horizons_sealed[str(h)] = _extract_horizon_record(h, item)
        if not horizons_sealed:
            raise ValueError("Forecast payload contains none of the expected horizons (1, 5, 21)")

        contract_val = payload.get("contract")
        record: dict[str, Any] = {
            "schema": LEDGER_SCHEMA,
            "seq": len(entries) + 1,
            "prev_sha256": entries[-1]["entry_sha256"] if entries else ("0" * 64),
            "sealed_at": str(payload.get("created_at") or now()),
            "forecast_id": str(payload.get("id") or ""),
            "effective_date": effective_date,
            "contract": str(contract_val) if contract_val is not None else None,
            "anchor_close": _require_float(payload.get("anchor_close"), "anchor_close"),
            "anchor_index_close": _clean_float(payload.get("anchor_index_close")),
            "wave_code_sha256": payload.get("wave_code_sha256"),
            "market_sha256": payload.get("market_sha256"),
            "context_fingerprint": payload.get("context_fingerprint"),
            "context_mode": payload.get("context_mode"),
            "horizons": horizons_sealed,
        }
        record["entry_sha256"] = content_digest(record)

        _atomic_write_jsonl(path, [*entries, record])

        return {
            "recorded": True,
            "reason": "sealed_first_issuance",
            "effective_date": effective_date,
            "entry": record,
            "total_entries": len(entries) + 1,
        }


def _prepare_market_truth(
    market_df: pd.DataFrame,
) -> tuple[
    list[str],
    dict[str, int],
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Validate and extract chronologically sorted roll-free truth arrays from ``market_df``."""
    if "date" not in market_df.columns:
        raise ValueError("market_df must contain a 'date' column")
    if market_df.empty:
        empty_f = np.empty(0, dtype=np.float64)
        return [], {}, empty_f, empty_f, None, None, None

    market = market_df.reset_index(drop=True)
    raw_dates_ns = parse_session_dates_ns(market["date"], strict_calendar_day=True)
    if not np.any(raw_dates_ns == NAT_NS) and len(raw_dates_ns) > 1 and np.any(np.diff(raw_dates_ns) < 0):
        order = np.argsort(raw_dates_ns, kind="mergesort")
        market = market.iloc[order].reset_index(drop=True)

    dates_ns, avail_ns = validate_market_timeline(
        market,
        require_monotonic_avail=True,
        allow_nat_avail=False,
    )

    if {"index_close", "index_low"}.issubset(market.columns):
        close_arr = pd.to_numeric(market["index_close"], errors="coerce").to_numpy(dtype=np.float64)
        low_arr = pd.to_numeric(market["index_low"], errors="coerce").to_numpy(dtype=np.float64)
    elif {"close", "low"}.issubset(market.columns):
        close_arr = pd.to_numeric(market["close"], errors="coerce").to_numpy(dtype=np.float64)
        low_arr = pd.to_numeric(market["low"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        raise KeyError("market_df must contain ('index_close', 'index_low') or ('close', 'low')")

    complete_arr: np.ndarray | None = None
    if "complete" in market.columns:
        complete_arr = _parse_strict_boolean_series(market["complete"], "complete").to_numpy(dtype=bool)

    segment_vals: np.ndarray | None = None
    if "segment" in market.columns:
        segment_vals = market["segment"].to_numpy()

    date_strs = [pd.Timestamp(int(ns), unit="ns", tz="UTC").strftime("%Y-%m-%d") for ns in dates_ns]
    date_to_idx = {d: idx for idx, d in enumerate(date_strs)}
    return date_strs, date_to_idx, close_arr, low_arr, complete_arr, segment_vals, avail_ns


def _empty_horizon_stats() -> dict[str, Any]:
    return {
        "matured_n": 0,
        "pending_n": 0,
        "unscored_n": 0,
        "directional_n": 0,
        "accuracy": None,
        "always_up_accuracy": None,
        "gain_vs_always_up": None,
        "brier": None,
        "down_predicted": 0,
        "down_correct": 0,
        "actual_down": 0,
        "down_precision": None,
        "down_recall": None,
        "close_interval_coverage": None,
        "path_low_coverage": None,
        "barrier_alerts_fired": 0,
        "barrier_true_breaches": 0,
        "barrier_alert_precision": None,
        "barrier_alert_recall": None,
        "barrier_brier": None,
    }


def reconcile_forward_ledger(
    project: Project,
    market_df: pd.DataFrame,
    *,
    ledger_path: Path | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Reconcile sealed forward ledger entries against strictly matured market truth.

    Never peeks at incomplete or unmatured future trading sessions: a horizon ``h``
    originating at ``origin_idx`` is scored only when all sessions
    ``origin_idx .. origin_idx + h`` exist in ``market_df``, are marked complete
    (if a ``complete`` column is present), satisfy ``available_at`` maturity, and
    remain within an unbroken contract ``segment``. When ``as_of_date`` is provided,
    both ledger origins and market bars are strictly capped at ``<= as_of_date``.
    """
    entries = load_ledger_entries(project, ledger_path=ledger_path, verify_integrity=True)
    if as_of_date is not None:
        cutoff_str = str(as_of_date)
        entries = [e for e in entries if str(e.get("effective_date", "")) <= cutoff_str]
    date_strs, date_to_idx, close_arr, low_arr, complete_arr, segment_vals, avail_ns = (
        _prepare_market_truth(market_df)
    )
    if as_of_date is not None:
        cutoff_str = str(as_of_date)
        keep_n = sum(1 for d in date_strs if d <= cutoff_str)
        date_strs = date_strs[:keep_n]
        date_to_idx = {d: idx for idx, d in enumerate(date_strs)}
        close_arr = close_arr[:keep_n]
        low_arr = low_arr[:keep_n]
        if complete_arr is not None:
            complete_arr = complete_arr[:keep_n]
        if segment_vals is not None:
            segment_vals = segment_vals[:keep_n]
        if avail_ns is not None:
            avail_ns = avail_ns[:keep_n]
    n_bars = len(date_strs)

    accum: dict[str, dict[str, Any]] = {
        str(h): {
            "matured_n": 0,
            "pending_n": 0,
            "unscored_n": 0,
            "direction_hits": [],
            "always_up_hits": [],
            "briers": [],
            "down_predicted": 0,
            "down_correct": 0,
            "actual_down": 0,
            "close_interval_hits": [],
            "path_low_hits": [],
            "barrier_alerts_fired": 0,
            "barrier_true_breaches": 0,
            "barrier_true_positives": 0,
            "barrier_briers": [],
        }
        for h in LEDGER_HORIZONS
    }

    origin_summaries: list[dict[str, Any]] = []

    for entry in entries:
        origin_date = str(entry["effective_date"])
        origin_idx = date_to_idx.get(origin_date)
        horizons_map = entry.get("horizons") or {}
        rec_horizons: dict[str, dict[str, Any]] = {}

        for h in LEDGER_HORIZONS:
            h_key = str(h)
            h_rec = horizons_map.get(h_key)
            if not isinstance(h_rec, dict):
                continue

            bucket = accum[h_key]
            p_up = float(h_rec["p_up"])
            q10_ret = float(h_rec["q10_return"])
            q50_ret = float(h_rec["q50_return"])
            q90_ret = float(h_rec["q90_return"])
            path_low_q20_ret = _clean_float(h_rec.get("path_low_q20_return"))
            p_breach = _clean_float(h_rec.get("p_downside_breach"))
            barrier_stop_ret = _clean_float(h_rec.get("barrier_stop_return"))

            h_detail: dict[str, Any] = {
                "horizon": h,
                "status": "pending",
                "matured": False,
                "target_date": h_rec.get("target_date"),
                "realized_date": None,
                "model_arm": h_rec.get("model_arm"),
                "p_up": p_up,
                "q10_return": q10_ret,
                "q50_return": q50_ret,
                "q90_return": q90_ret,
                "realized_return": None,
                "realized_min_low_return": None,
                "direction_hit": None,
                "always_up_hit": None,
                "brier": None,
                "close_interval_hit": None,
                "path_low_q20_return": path_low_q20_ret,
                "path_low_hit": None,
                "p_downside_breach": p_breach,
                "barrier_stop_return": barrier_stop_ret,
                "realized_breach": None,
                "alert_fired": None,
            }

            if origin_idx is None or origin_idx + h >= n_bars:
                bucket["pending_n"] += 1
                rec_horizons[h_key] = h_detail
                continue

            if complete_arr is not None and not bool(np.all(complete_arr[origin_idx : origin_idx + h + 1])):
                bucket["pending_n"] += 1
                rec_horizons[h_key] = h_detail
                continue

            if avail_ns is not None and not is_endpoint_matured(origin_idx, h, n_bars - 1, avail_ns):
                bucket["pending_n"] += 1
                rec_horizons[h_key] = h_detail
                continue

            if segment_vals is not None:
                seg_window = segment_vals[origin_idx : origin_idx + h + 1]
                origin_seg = seg_window[0]
                if pd.isna(origin_seg) or any(pd.isna(v) or v != origin_seg for v in seg_window[1:]):
                    h_detail["status"] = "segment_break_unscored"
                    bucket["unscored_n"] += 1
                    rec_horizons[h_key] = h_detail
                    continue

            c0 = float(close_arr[origin_idx])
            ch = float(close_arr[origin_idx + h])
            low_slice = low_arr[origin_idx + 1 : origin_idx + h + 1]
            if (
                not math.isfinite(c0)
                or c0 <= 0.0
                or not math.isfinite(ch)
                or ch <= 0.0
                or low_slice.size == 0
                or not bool(np.all(np.isfinite(low_slice)))
                or bool(np.any(low_slice <= 0.0))
            ):
                h_detail["status"] = "invalid_price_unscored"
                bucket["unscored_n"] += 1
                rec_horizons[h_key] = h_detail
                continue

            realized_date = date_strs[origin_idx + h]
            realized_return = float(ch / c0 - 1.0)
            realized_min_low_return = float(np.min(low_slice) / c0 - 1.0)

            bucket["matured_n"] += 1
            h_detail["status"] = "matured"
            h_detail["matured"] = True
            h_detail["realized_date"] = realized_date
            h_detail["realized_return"] = realized_return
            h_detail["realized_min_low_return"] = realized_min_low_return

            if realized_return != 0.0:
                actual_up = bool(realized_return > 0.0)
                pred_up = bool(p_up >= 0.5)
                direction_hit = bool(pred_up == actual_up)
                always_up_hit = actual_up
                brier = float((p_up - float(actual_up)) ** 2)

                bucket["direction_hits"].append(direction_hit)
                bucket["always_up_hits"].append(always_up_hit)
                bucket["briers"].append(brier)
                if not pred_up:
                    bucket["down_predicted"] += 1
                if not actual_up:
                    bucket["actual_down"] += 1
                if (not pred_up) and (not actual_up):
                    bucket["down_correct"] += 1

                h_detail["direction_hit"] = direction_hit
                h_detail["always_up_hit"] = always_up_hit
                h_detail["brier"] = brier

            close_hit = bool(q10_ret <= realized_return <= q90_ret)
            bucket["close_interval_hits"].append(close_hit)
            h_detail["close_interval_hit"] = close_hit

            if path_low_q20_ret is not None:
                path_low_hit = bool(realized_min_low_return >= path_low_q20_ret)
                bucket["path_low_hits"].append(path_low_hit)
                h_detail["path_low_hit"] = path_low_hit

            if p_breach is not None and barrier_stop_ret is not None:
                realized_breach = bool(realized_min_low_return <= barrier_stop_ret)
                raw_thr = _clean_float(h_rec.get("barrier_elevated_threshold"))
                thr = raw_thr if raw_thr is not None else DEFAULT_BARRIER_ELEVATED_THRESHOLD
                alert_fired = bool(p_breach >= thr)
                barrier_brier = float((p_breach - float(realized_breach)) ** 2)

                if alert_fired:
                    bucket["barrier_alerts_fired"] += 1
                if realized_breach:
                    bucket["barrier_true_breaches"] += 1
                if alert_fired and realized_breach:
                    bucket["barrier_true_positives"] += 1
                bucket["barrier_briers"].append(barrier_brier)

                h_detail["realized_breach"] = realized_breach
                h_detail["alert_fired"] = alert_fired

            rec_horizons[h_key] = h_detail

        origin_summaries.append(
            {
                "seq": int(entry["seq"]),
                "effective_date": origin_date,
                "sealed_at": entry.get("sealed_at"),
                "forecast_id": entry.get("forecast_id"),
                "anchor_close": entry.get("anchor_close"),
                "horizons": rec_horizons,
            }
        )

    by_horizon: dict[str, dict[str, Any]] = {}
    total_matured = 0
    total_pending = 0
    total_unscored = 0

    for h in LEDGER_HORIZONS:
        h_key = str(h)
        b = accum[h_key]
        stats = _empty_horizon_stats()
        stats["matured_n"] = b["matured_n"]
        stats["pending_n"] = b["pending_n"]
        stats["unscored_n"] = b["unscored_n"]
        total_matured += b["matured_n"]
        total_pending += b["pending_n"]
        total_unscored += b["unscored_n"]

        dir_n = len(b["direction_hits"])
        stats["directional_n"] = dir_n
        if dir_n > 0:
            acc = float(np.mean(b["direction_hits"]))
            au_acc = float(np.mean(b["always_up_hits"]))
            stats["accuracy"] = acc
            stats["always_up_accuracy"] = au_acc
            stats["gain_vs_always_up"] = float(acc - au_acc)
            stats["brier"] = float(np.mean(b["briers"]))

        stats["down_predicted"] = b["down_predicted"]
        stats["down_correct"] = b["down_correct"]
        stats["actual_down"] = b["actual_down"]
        if b["down_predicted"] > 0:
            stats["down_precision"] = float(b["down_correct"] / b["down_predicted"])
        if b["actual_down"] > 0:
            stats["down_recall"] = float(b["down_correct"] / b["actual_down"])

        if b["close_interval_hits"]:
            stats["close_interval_coverage"] = float(np.mean(b["close_interval_hits"]))
        if b["path_low_hits"]:
            stats["path_low_coverage"] = float(np.mean(b["path_low_hits"]))

        stats["barrier_alerts_fired"] = b["barrier_alerts_fired"]
        stats["barrier_true_breaches"] = b["barrier_true_breaches"]
        if b["barrier_alerts_fired"] > 0:
            stats["barrier_alert_precision"] = float(
                b["barrier_true_positives"] / b["barrier_alerts_fired"]
            )
        if b["barrier_true_breaches"] > 0:
            stats["barrier_alert_recall"] = float(
                b["barrier_true_positives"] / b["barrier_true_breaches"]
            )
        if b["barrier_briers"]:
            stats["barrier_brier"] = float(np.mean(b["barrier_briers"]))

        by_horizon[h_key] = stats

    origin_dates = [str(e["effective_date"]) for e in entries]
    ordered_origins = sorted(origin_summaries, key=lambda rec: (rec["effective_date"], rec["seq"]))
    recent_records = list(reversed(ordered_origins[-RECENT_RECORDS_LIMIT:]))

    return {
        "integrity_ok": True,
        "total_origins": len(entries),
        "first_origin_date": min(origin_dates) if origin_dates else None,
        "last_origin_date": max(origin_dates) if origin_dates else None,
        "total_matured_predictions": total_matured,
        "total_pending_predictions": total_pending,
        "total_unscored_predictions": total_unscored,
        "by_horizon": by_horizon,
        "recent_records": recent_records,
    }
