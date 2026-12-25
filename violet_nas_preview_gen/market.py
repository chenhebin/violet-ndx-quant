"""Immutable market snapshots, incremental updates, and contract-safe returns."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .project import Project, digest, now, write_json
from .providers import (
    ContextDataProvider,
    DOMAIN_CONTEXT_SPECS,
    InstrumentSpec,
    MarketDataProvider,
    ProviderBundle,
    SessionCalendarPort,
    resolve_market_provider,
    resolve_providers,
    resolve_session_calendar,
)
from .tradingview import fetch, session_calendar

CANONICAL_NQ_STORAGE_SLOT = "CME_MINI:NQ1!"


def load_continuous_market(project) -> Path:
    """Return checksum-verified continuous NQ market parquet path for ``project``."""
    proj = project if isinstance(project, Project) else Project(project)
    source = proj.latest_snapshot()
    manifest_path = source.parent / "continuous-manifest.json"
    if not manifest_path.exists():
        raise ValueError("Run prepare-data after syncing contracts")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = proj.root / manifest["path"] if "path" in manifest else source.parent / "continuous.parquet"
    if digest(path) != manifest["sha256"]:
        raise ValueError("Continuous market data checksum mismatch")
    return path


def resolve_market_path(project) -> Path:
    """Resolve continuous market parquet path while honoring test monkeypatches on ``cli.load_market``."""
    cli_mod = sys.modules.get("violet_nas_preview_gen.cli")
    if cli_mod is not None:
        hook = getattr(cli_mod, "load_market", None)
        if callable(hook) and hook is not load_continuous_market:
            return hook(project)
    return load_continuous_market(project)


def _coerce_utc(moment: datetime | None = None) -> datetime:
    if moment is None:
        return datetime.now(timezone.utc)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def exchange_today(now_utc: datetime | None = None):
    """Return current CME exchange calendar date (America/Chicago) in ISO format."""
    return _coerce_utc(now_utc).astimezone(ZoneInfo("America/Chicago")).date().isoformat()


def resolve_exchange_session_status(
    project=None,
    *,
    calendar: SessionCalendarPort | None = None,
    now_utc: datetime | None = None,
) -> dict:
    """Resolve completed vs in-progress CME daily sessions across UTC, Chicago, and Beijing clocks."""
    current = _coerce_utc(now_utc)
    metadata = None
    if project is not None:
        proj = project if isinstance(project, Project) else Project(project)
        try:
            source = proj.latest_snapshot()
            sym_path = source.parent / "symbol.json"
            if sym_path.is_file():
                metadata = json.loads(sym_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = None
    cal_port = calendar or resolve_session_calendar(metadata)
    sessions = cal_port.sessions(current.date() - timedelta(days=14), current.date() + timedelta(days=7))

    chicago_tz = ZoneInfo("America/Chicago")
    beijing_tz = ZoneInfo("Asia/Shanghai")
    completed_pairs = sorted(
        ((str(day), close_dt) for _open_ts, (day, close_dt) in sessions.items() if close_dt <= current),
        key=lambda item: item[0],
    )
    cur_ts = int(current.timestamp())
    active_pairs = sorted(
        (
            (str(day), open_ts, close_dt)
            for open_ts, (day, close_dt) in sessions.items()
            if open_ts <= cur_ts < int(close_dt.timestamp())
        ),
        key=lambda item: item[0],
    )
    upcoming_pairs = sorted(
        (
            (str(day), open_ts, close_dt)
            for open_ts, (day, close_dt) in sessions.items()
            if int(close_dt.timestamp()) > cur_ts
        ),
        key=lambda item: item[0],
    )

    latest_completed_session = completed_pairs[-1][0] if completed_pairs else None
    latest_completed_close = completed_pairs[-1][1] if completed_pairs else None
    in_progress_session = active_pairs[0][0] if active_pairs else None
    in_progress_close = active_pairs[0][2] if active_pairs else None
    next_session = upcoming_pairs[0][0] if upcoming_pairs else None
    next_close = upcoming_pairs[0][2] if upcoming_pairs else None

    return {
        "now_utc": current.isoformat(),
        "exchange_date": current.astimezone(chicago_tz).date().isoformat(),
        "beijing_date": current.astimezone(beijing_tz).date().isoformat(),
        "beijing_now": current.astimezone(beijing_tz).strftime("%Y-%m-%d %H:%M"),
        "latest_completed_session": latest_completed_session,
        "latest_completed_close_utc": latest_completed_close.isoformat() if latest_completed_close else None,
        "latest_completed_close_beijing": (
            latest_completed_close.astimezone(beijing_tz).strftime("%Y-%m-%d %H:%M")
            if latest_completed_close
            else None
        ),
        "in_progress_session": in_progress_session,
        "in_progress_close_utc": in_progress_close.isoformat() if in_progress_close else None,
        "in_progress_close_chicago": (
            in_progress_close.astimezone(chicago_tz).strftime("%Y-%m-%d %H:%M CT")
            if in_progress_close
            else None
        ),
        "in_progress_close_beijing": (
            in_progress_close.astimezone(beijing_tz).strftime("%Y-%m-%d %H:%M")
            if in_progress_close
            else None
        ),
        "next_closing_session": next_session,
        "next_closing_beijing": (
            next_close.astimezone(beijing_tz).strftime("%Y-%m-%d %H:%M")
            if next_close
            else None
        ),
    }


def check_market_staleness(
    project,
    effective_date: str,
    *,
    allow_missing_snapshot: bool = False,
    calendar: SessionCalendarPort | None = None,
    now_utc: datetime | None = None,
) -> None:
    """Reject stale local NQ1! bars on live ``as_of='latest'`` runs against the CME session calendar.

    When ``delay`` is omitted (``None``), allows only the 1-hour CME Globex daily
    maintenance/settlement window (16:00–17:00 CT) plus a 1-session upstream feed
    lag ONLY if a live sync actually ran within the last 2 hours. Any un-synced
    local snapshot missing an already-closed CME trading day is rejected immediately.
    """
    try:
        source = project.latest_snapshot()
    except ValueError as exc:
        if allow_missing_snapshot and "No local snapshot" in str(exc):
            return
        raise
    sym_path = source.parent / "symbol.json"
    if sym_path.is_file():
        metadata = json.loads(sym_path.read_text(encoding="utf-8"))
    else:
        metadata = {}
    current = _coerce_utc(now_utc)
    cal_port = calendar or resolve_session_calendar(metadata)
    sessions = cal_port.sessions(current.date() - timedelta(days=14), current.date() + timedelta(days=1))
    raw_delay = metadata.get("delay")
    eod_grace = timedelta(hours=1) if raw_delay is None else timedelta(seconds=max(0, int(raw_delay)))
    completed = sorted(str(day) for day, close in sessions.values() if close + eod_grace <= current)
    if not completed:
        return
    expected = completed[-1]
    if str(effective_date) >= expected:
        return

    # If a live sync genuinely ran within the last 2 hours and upstream EOD publication lags by 1 session, tolerate 1 session
    man_path = source.parent / "manifest.json"
    if len(completed) >= 2 and str(effective_date) >= completed[-2] and man_path.is_file():
        try:
            retrieved_raw = json.loads(man_path.read_text(encoding="utf-8")).get("retrieved_at")
            if retrieved_raw:
                retrieved_dt = datetime.fromisoformat(str(retrieved_raw))
                if retrieved_dt.tzinfo is None:
                    retrieved_dt = retrieved_dt.replace(tzinfo=timezone.utc)
                if timedelta(0) <= (current - retrieved_dt) <= timedelta(hours=2):
                    return
        except Exception:
            pass

    raise ValueError(
        f"Market data are stale: last stored session {effective_date}, expected {expected}. "
        f"Run './scripts/sync_nq.sh' (or omit '--no-sync' so pre_forecast_sync runs automatically)."
    )


def _snapshot_settlement_basis(snapshot_path):
    manifest_path = Path(snapshot_path).parent / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    request = manifest.get("request")
    if isinstance(request, dict) and "settlement-as-close" in request:
        return bool(request["settlement-as-close"])
    return None


def validate_bars(bars):
    errors, warnings = [], []
    required = {"date", "open", "high", "low", "close", "volume", "available_at", "complete"}
    missing = required - set(bars.columns)
    if missing:
        return {"valid": False, "errors": [f"Missing columns: {sorted(missing)}"], "warnings": []}
    if bars.empty:
        errors.append("Empty dataset")
    if bars.date.duplicated().any():
        errors.append("Duplicate trading dates")
    if not bars.date.is_monotonic_increasing:
        errors.append("Trading dates are not ordered")
    numeric = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        errors.append("Nonfinite or nonpositive NQ prices")
    invalid = (bars.high < bars.low) | (bars.high < bars.open) | (bars.low > bars.open)
    if invalid.any():
        errors.append(f"Invalid traded OHLC bounds on {bars.loc[invalid, 'date'].tolist()[:20]}")
    settlement_outside = (bars.close > bars.high) | (bars.close < bars.low)
    if settlement_outside.any():
        warnings.append(f"Settlement lies outside traded range on {int(settlement_outside.sum())} sessions")
    volume = pd.to_numeric(bars.volume, errors="coerce")
    if (volume.dropna() < 0).any() or np.isinf(volume).any():
        errors.append("Invalid volume")
    if volume.isna().any():
        warnings.append(f"Missing volume on {int(volume.isna().sum())} sessions")
    try:
        pd.to_datetime(bars.date, format="%Y-%m-%d", errors="raise")
        pd.to_datetime(bars.available_at, utc=True, errors="raise")
    except (ValueError, TypeError):
        errors.append("Invalid date or availability timestamp")
    return {"valid": not errors, "rows": len(bars), "errors": errors, "warnings": warnings}


def _retryable_ws_exceptions() -> tuple[type[BaseException], ...]:
    try:
        import websocket

        return (OSError, RuntimeError, ValueError, websocket.WebSocketException)
    except ImportError:
        return (OSError, RuntimeError, ValueError)


def fetch_retry(
    symbol,
    start,
    end,
    directory,
    initial_bars=8000,
    settlement_as_close=False,
    *,
    attempts: int = 3,
    backoff_base: float = 1.0,
):
    directory = Path(directory)
    retryable = _retryable_ws_exceptions()
    max_attempts = max(1, int(attempts))
    for attempt in range(max_attempts):
        try:
            return fetch(
                symbol,
                start,
                end,
                directory / f"attempt-{attempt + 1}.jsonl.gz",
                initial_bars,
                settlement_as_close=settlement_as_close,
            )
        except retryable as error:
            if isinstance(error, ValueError) and "Start must not follow end" in str(error):
                raise
            write_json(directory / f"attempt-{attempt + 1}-error.json", {"error": str(error), "at": now()})
            if attempt == max_attempts - 1:
                raise
            delay = float(backoff_base) * (2 ** attempt)
            if delay > 0:
                time.sleep(delay)


def merge_bars(previous, fresh):
    """Revision comparison excludes fetch-time metadata."""
    if previous.empty:
        return fresh.sort_values("date").reset_index(drop=True), []
    fields = ["open", "high", "low", "close", "volume", "complete", "available_at"]
    left, right = previous.set_index("date"), fresh.set_index("date")
    common = left.index.intersection(right.index)
    old, new = left.loc[common, fields], right.loc[common, fields]
    equal = old.eq(new) | (old.isna() & new.isna())
    revised = list(common[~equal.all(axis=1)])
    merged = pd.concat([previous, fresh]).drop_duplicates("date", keep="last")
    return merged.sort_values("date").reset_index(drop=True), revised


def sync(
    project,
    start="1999-01-01",
    end=None,
    full=False,
    settlement_as_close=False,
    *,
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    provider_dir: Path | str | None = None,
):
    end = end or exchange_today()
    settlement_as_close = bool(settlement_as_close)
    mkt_provider = resolve_market_provider(provider, provider_dir=provider_dir)
    nq_spec = InstrumentSpec("NQ")
    with project.lock("sync"):
        with project.connect() as connection:
            row = connection.execute(
                "SELECT path FROM snapshots WHERE symbol=? ORDER BY created_at DESC LIMIT 1",
                (CANONICAL_NQ_STORAGE_SLOT,),
            ).fetchone()
        previous = pd.DataFrame()
        previous_path = None
        if row:
            previous_path = project.latest_snapshot()
            previous = pd.read_parquet(previous_path)
        query_start = start
        if not previous.empty and not full:
            previous_basis = _snapshot_settlement_basis(previous_path)
            if previous_basis is not None and previous_basis != settlement_as_close:
                raise ValueError(
                    f"Previous snapshot uses settlement-as-close={previous_basis}, "
                    f"but requested {settlement_as_close}. Run with full=True (--full) to rebuild cleanly."
                )
            query_start = max(start, previous.date.iloc[max(0, len(previous) - 10)])
        if query_start > end:
            raise ValueError("Requested end precedes local overlap window. Use --full for a historical import.")
        identity = uuid.uuid4().hex
        directory = project.data / "snapshots" / identity
        fetched = mkt_provider.fetch_bars(
            nq_spec,
            query_start,
            end,
            directory / "raw",
            initial_bars=8000 if full or previous.empty else 100,
            settlement_as_close=settlement_as_close,
        )
        fresh, metadata, provenance = fetched.bars, dict(fetched.metadata), dict(fetched.provenance)
        directory.mkdir(parents=True, exist_ok=True)
        fresh.to_parquet(directory / "received.parquet", index=False)
        merged, revised = merge_bars(previous, fresh[fresh.complete].copy())
        removed = []
        if full:
            removed = sorted(set(previous.get("date", [])) - set(fresh.loc[fresh.complete, "date"]))
            merged = fresh[fresh.complete].sort_values("date").reset_index(drop=True)
        quality = validate_bars(merged)
        write_json(directory / "symbol.json", metadata)
        provenance.update({"id": identity, "revised_dates": revised, "removed_dates": removed, "quality": quality})
        if not quality["valid"]:
            write_json(directory / "manifest.json", provenance)
            raise ValueError(f"Source validation failed: {quality['errors']}")
        if merged.empty:
            raise ValueError("No complete daily bars available")
        schedule = mkt_provider.calendar(metadata).sessions(
            date.fromisoformat(merged.date.iloc[0]),
            date.fromisoformat(merged.date.iloc[-1]),
        )
        expected = {str(day) for day, _ in schedule.values()}
        provenance["calendar_gaps"] = sorted(expected - set(merged.date))
        path = directory / "bars.parquet"
        merged.to_parquet(path, index=False)
        provenance.update({"sha256": digest(path), "first_date": merged.date.iloc[0], "last_date": merged.date.iloc[-1], "rows": len(merged)})
        write_json(directory / "manifest.json", provenance)
        with project.connect() as connection:
            connection.execute("INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                identity, CANONICAL_NQ_STORAGE_SLOT, now(), str(path.relative_to(project.root)), digest(path),
                merged.date.iloc[0], merged.date.iloc[-1], len(merged),
            ))
        return provenance


def expiry_date(year, month):
    first = date(year, month, 1)
    return first + timedelta(days=(4 - first.weekday()) % 7 + 14)


def download_contracts(
    project,
    bars,
    refresh=False,
    settlement_as_close=False,
    max_workers=3,
    on_progress=None,
    *,
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    provider_dir: Path | str | None = None,
):
    """Fetch dated contracts around their active quarters, retaining failures."""
    settlement_as_close = bool(settlement_as_close)
    mkt_provider = resolve_market_provider(provider, provider_dir=provider_dir)
    if not mkt_provider.supports_dated_contracts:
        with project.lock("contracts"):
            report = {
                "created_at": now(),
                "mode": "provider_continuous_direct",
                "provider": mkt_provider.name,
                "settlement_as_close": settlement_as_close,
                "paths": [],
                "failures": [],
            }
            write_json(project.data / "contracts" / "download-report.json", report)
        return report

    max_workers = max(1, int(max_workers))
    begin, end = date.fromisoformat(bars.date.iloc[0]), date.fromisoformat(bars.date.iloc[-1])
    tasks: list[tuple[InstrumentSpec, str, date, date]] = []
    for year in range(begin.year, end.year + 2):
        for month, code in [(3, "H"), (6, "M"), (9, "U"), (12, "Z")]:
            expiry = expiry_date(year, month)
            active_start = expiry - timedelta(days=200)
            if expiry >= begin and active_start <= end:
                spec = InstrumentSpec("NQ", contract_month=code, contract_year=year)
                tasks.append(
                    (
                        spec,
                        mkt_provider.resolve_symbol(spec),
                        max(begin - timedelta(days=7), active_start),
                        min(end, expiry),
                    )
                )
    failures, available = [], []

    def download(task: tuple[InstrumentSpec, str, date, date]):
        spec, symbol, first, last = task
        base = project.data / "contracts" / spec.canonical_symbol
        pointer = base / "latest.json"
        if pointer.exists():
            cached = json.loads(pointer.read_text())
            path = project.root / cached["path"]
            if digest(path) != cached["sha256"]:
                raise ValueError(f"Corrupt contract cache: {symbol}")
            cached_basis = cached.get("request", {}).get("settlement-as-close")
            if not refresh and cached["requested_end"] >= str(last) and cached_basis == settlement_as_close:
                return path
        run = base / uuid.uuid4().hex
        fetched = mkt_provider.fetch_bars(
            spec,
            str(first),
            str(last),
            run / "raw",
            initial_bars=500,
            settlement_as_close=settlement_as_close,
        )
        frame, metadata, provenance = fetched.bars, dict(fetched.metadata), dict(fetched.provenance)
        frame = frame[frame.complete].reset_index(drop=True)
        quality = validate_bars(frame)
        if not quality["valid"]:
            raise ValueError(str(quality["errors"]))
        path = run / "bars.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        write_json(run / "symbol.json", metadata)
        provenance.update({"path": str(path.relative_to(project.root)), "sha256": digest(path), "quality": quality})
        write_json(run / "manifest.json", provenance)
        write_json(pointer, provenance)
        return path

    with project.lock("contracts"):
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            pending = {pool.submit(download, task): task[1] for task in tasks}
            for future in as_completed(pending):
                symbol = pending[future]
                try:
                    available.append(future.result())
                except Exception as error:
                    failures.append({"symbol": symbol, "error": str(error)})
                progress = {"contract": symbol, "finished": len(available) + len(failures), "total": len(tasks)}
                if on_progress is None:
                    print(json.dumps(progress, ensure_ascii=False), flush=True)
                else:
                    on_progress(progress)
        report = {
            "created_at": now(),
            "mode": "dated_contracts",
            "provider": mkt_provider.name,
            "settlement_as_close": settlement_as_close,
            "paths": [str(p.relative_to(project.root)) for p in sorted(available)],
            "failures": failures,
        }
        write_json(project.data / "contracts" / "download-report.json", report)
    return report


def continuous_from_contracts(bars, contracts):
    """Match the published continuous to dated contracts and remove roll gaps.

    Same-contract close-to-close returns are compounded into a research index.
    Matching uses only the current and previous session, never a later price.
    """
    lookup = {}
    for frame in contracts:
        for row in frame.itertuples(index=False):
            lookup.setdefault(row.date, []).append(row)
    rows = []
    previous_contract = None
    level = 100.0
    segment = 0
    previous_date = None
    for bar in bars.itertuples(index=False):
        matches = [row for row in lookup.get(bar.date, []) if all(
            abs(getattr(row, field) - getattr(bar, field)) <= 0.0001
            for field in ("open", "high", "low", "close")
        )]
        preferred = [row for row in matches if row.symbol == previous_contract]
        chosen = preferred[0] if preferred else (matches[0] if len(matches) == 1 else None)
        earlier = [row for row in lookup.get(previous_date, []) if chosen is not None and row.symbol == chosen.symbol]
        valid = chosen is not None and (previous_date is None or len(earlier) == 1)
        if not valid:
            segment += 1
            level = 100.0
            change = np.nan
        elif previous_date is None:
            change = np.nan
        else:
            change = chosen.close / earlier[0].close - 1
            level *= 1 + change
        scale = level / bar.close
        item = bar._asdict()
        item.update({"contract": chosen.symbol if chosen else None,
                     "roll": chosen is not None and previous_contract is not None and chosen.symbol != previous_contract,
                     "segment": segment, "valid_contract": valid, "return": change,
                     "index_close": level, "index_open": bar.open * scale,
                     "index_high": bar.high * scale, "index_low": bar.low * scale})
        rows.append(item)
        previous_contract = chosen.symbol if chosen else None
        previous_date = bar.date
    return pd.DataFrame(rows)


def continuous_from_direct_bars(bars: pd.DataFrame, *, gap_threshold: float = 0.12) -> pd.DataFrame:
    """Build canonical ``continuous.parquet`` from a provider supplying pre-stitched continuous bars.

    Preserves explicit ``index_*`` / ``segment`` / ``contract`` columns when supplied by the
    adapter's format converter; otherwise compounds daily close-to-close returns into a
    research index rebased at ``100.0`` and starts a new ``segment`` across explicit
    ``segment`` breaks or unvalidated price discontinuities exceeding ``gap_threshold``.
    """
    if bars.empty:
        return bars.copy()
    has_index_cols = all(c in bars.columns for c in ("index_open", "index_high", "index_low", "index_close"))
    has_src_seg = "segment" in bars.columns
    has_contract = "contract" in bars.columns

    rows: list[dict] = []
    level = 100.0
    segment = 0
    prev_close: float | None = None
    prev_src_seg: object = None
    prev_contract: object = None

    for idx, bar in enumerate(bars.itertuples(index=False)):
        item = bar._asdict()
        cur_close = float(bar.close)
        cur_contract = getattr(bar, "contract", None) if has_contract else str(getattr(bar, "symbol", "NQ"))
        cur_src_seg = getattr(bar, "segment", 0) if has_src_seg else 0
        is_roll = bool(
            getattr(bar, "roll", False)
            if "roll" in bars.columns
            else (prev_contract is not None and cur_contract != prev_contract)
        )
        valid = bool(getattr(bar, "valid_contract", True)) if "valid_contract" in bars.columns else True

        if idx == 0:
            change = np.nan
            level = float(getattr(bar, "index_close")) if has_index_cols else 100.0
        elif not valid or (has_src_seg and cur_src_seg != prev_src_seg):
            segment += 1
            change = np.nan
            level = float(getattr(bar, "index_close")) if has_index_cols else 100.0
        else:
            assert prev_close is not None
            if has_index_cols:
                prev_idx_c = float(rows[-1]["index_close"])
                cur_idx_c = float(getattr(bar, "index_close"))
                change = (cur_idx_c / prev_idx_c - 1.0) if prev_idx_c > 0 else np.nan
                level = cur_idx_c
            else:
                raw_ret = cur_close / prev_close - 1.0
                if not has_src_seg and abs(raw_ret) > gap_threshold and is_roll:
                    segment += 1
                    change = np.nan
                    level = 100.0
                else:
                    change = raw_ret
                    level *= 1.0 + change

        if has_index_cols:
            idx_o = float(getattr(bar, "index_open"))
            idx_h = float(getattr(bar, "index_high"))
            idx_l = float(getattr(bar, "index_low"))
            idx_c = float(getattr(bar, "index_close"))
        else:
            scale = level / cur_close
            idx_c = level
            idx_o = float(bar.open) * scale
            idx_h = float(bar.high) * scale
            idx_l = float(bar.low) * scale

        item.update(
            {
                "contract": cur_contract,
                "roll": is_roll,
                "segment": segment,
                "valid_contract": valid,
                "return": change,
                "index_close": idx_c,
                "index_open": idx_o,
                "index_high": idx_h,
                "index_low": idx_l,
            }
        )
        rows.append(item)
        prev_close = cur_close
        prev_src_seg = cur_src_seg
        prev_contract = cur_contract
    return pd.DataFrame(rows)


def prepare_market(project, snapshot=None):
    with project.lock("prepare"):
        return _prepare_market(project, snapshot)


def _prepare_market(project, snapshot=None):
    path = Path(snapshot) if snapshot else project.latest_snapshot()
    bars = pd.read_parquet(path)
    report_path = project.data / "contracts" / "download-report.json"
    if not report_path.exists():
        raise ValueError("Dated contract data required. Run sync-contracts first.")
    report = json.loads(report_path.read_text())
    direct_mode = report.get("mode") == "provider_continuous_direct"
    paths = [project.root / item for item in report["paths"]]
    contracts = []
    for contract_path in paths:
        manifest = json.loads((contract_path.parent / "manifest.json").read_text())
        if digest(contract_path) != manifest["sha256"]:
            raise ValueError("Contract snapshot checksum mismatch")
        contracts.append(pd.read_parquet(contract_path))
    inputs = {
        "snapshot_sha256": digest(path),
        "builder_sha256": digest(Path(__file__)),
        "contracts": [{"path": str(p.relative_to(project.root)), "sha256": digest(p)} for p in paths],
    }
    if direct_mode:
        inputs["mode"] = "provider_continuous_direct"
    version = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    directory = project.data / "derived" / version
    output = directory / "continuous.parquet"
    if (directory / "manifest.json").exists():
        quality = json.loads((directory / "manifest.json").read_text())
        if digest(output) != quality["sha256"]:
            raise ValueError("Derived snapshot checksum mismatch")
        write_json(path.parent / "continuous-manifest.json", quality)
        return output, quality
    directory.mkdir(parents=True, exist_ok=True)
    continuous = continuous_from_direct_bars(bars) if direct_mode else continuous_from_contracts(bars, contracts)
    temporary = output.with_suffix(".tmp.parquet")
    continuous.to_parquet(temporary, index=False)
    os.replace(temporary, output)
    source_basis = None
    source_manifest_path = path.parent / "manifest.json"
    if source_manifest_path.exists():
        source_basis = json.loads(source_manifest_path.read_text()).get("price_basis")
    quality = {
        "created_at": now(), "snapshot": str(path.relative_to(project.root)), "sha256": digest(output),
        "path": str(output.relative_to(project.root)), "inputs": inputs,
        "rows": len(continuous), "matched_rows": int(continuous.valid_contract.sum()),
        "unmatched_dates": continuous.loc[~continuous.valid_contract, "date"].tolist(),
        "rolls": int(continuous['roll'].sum()), "contract_snapshots": [{"path": str(p.relative_to(project.root)), "sha256": digest(p)} for p in paths],
        "price_basis": "same_contract_return_chain_rebased_to_forecast_close",
        "source_price_basis": source_basis,
        "vintage": "retrospective_provider_snapshot",
        "calendar_basis": "Provider session metadata; historical holiday corrections may be incomplete. Calendar gaps retained in source manifest; no prices are forward-filled.",
    }
    write_json(directory / "manifest.json", quality)
    write_json(path.parent / "continuous-manifest.json", quality)
    return output, quality


_ARTIFACT_DATA_REF_RE = re.compile(r"data/(snapshots|derived)/([0-9a-fA-F]{16,64})")


def prune_market_snapshots(
    project: Project,
    *,
    keep: int | None = 90,
    protect_snapshot_ids: set[str] | None = None,
) -> dict[str, list[str]]:
    """Prune old unreferenced ``data/snapshots`` and ``data/derived`` archives safely.

    Always retains the newest ``keep`` market snapshots and derived PIT archives
    (~4.5 months of daily syncs at ``keep=90``, exceeding 60-origin forward windows),
    plus every snapshot/derived archive referenced anywhere under ``artifacts/``
    (sealed studies, forward journals, PIT records, or predictions). Pass ``keep=0``
    or ``keep=None`` to disable pruning.
    """
    if keep is None or int(keep) <= 0:
        return {"pruned_snapshots": [], "pruned_derived": []}
    keep_n = int(keep)

    ref_snapshots: set[str] = set(protect_snapshot_ids or ())
    ref_derived: set[str] = set()
    if project.artifacts.is_dir():
        for pattern in ("**/*.json", "**/*.jsonl"):
            for art_file in project.artifacts.glob(pattern):
                if art_file.is_symlink() or not art_file.is_file():
                    continue
                try:
                    text = art_file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for kind, ident in _ARTIFACT_DATA_REF_RE.findall(text):
                    if kind == "snapshots":
                        ref_snapshots.add(ident)
                    else:
                        ref_derived.add(ident)

    pruned_snapshots: list[str] = []
    pruned_derived: list[str] = []

    with project.lock("sync"):
        with project.connect() as connection:
            rows = connection.execute(
                "SELECT id, path, created_at FROM snapshots ORDER BY created_at DESC, rowid DESC"
            ).fetchall()

        kept_snapshots: set[str] = set(ref_snapshots)
        for idx, (sid, _rel_path, _created_at) in enumerate(rows):
            if idx < keep_n:
                kept_snapshots.add(str(sid))

        latest_sid = str(rows[0][0]) if rows else None
        if latest_sid:
            kept_snapshots.add(latest_sid)

        derived_root = project.data / "derived"
        derived_entries: list[tuple[str, float, Path, str | None]] = []
        if derived_root.is_dir():
            for entry in derived_root.iterdir():
                if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
                    continue
                man_path = entry / "manifest.json"
                created_str = ""
                backing_sid: str | None = None
                try:
                    mtime = entry.stat().st_mtime
                except OSError:
                    mtime = 0.0
                if man_path.is_file():
                    try:
                        man = json.loads(man_path.read_text(encoding="utf-8"))
                        created_str = str(man.get("created_at") or "")
                        snap_rel = str(man.get("snapshot") or "")
                        m = re.search(r"snapshots/([0-9a-fA-F]{16,64})/", snap_rel)
                        if m:
                            backing_sid = m.group(1)
                    except Exception:
                        pass
                derived_entries.append((created_str, mtime, entry, backing_sid))

        derived_entries.sort(key=lambda item: (item[0], item[1], item[2].name), reverse=True)
        kept_derived: set[str] = set(ref_derived)
        for idx, (_c, _m, entry, backing_sid) in enumerate(derived_entries):
            if idx < keep_n or (latest_sid is not None and backing_sid == latest_sid):
                kept_derived.add(entry.name)
            if entry.name in kept_derived and backing_sid:
                kept_snapshots.add(backing_sid)

        # Also keep derived archives referenced by any kept snapshot's continuous-manifest.json
        snap_root = project.data / "snapshots"
        if snap_root.is_dir():
            for sid in list(kept_snapshots):
                cman = snap_root / sid / "continuous-manifest.json"
                if cman.is_file():
                    try:
                        cm = json.loads(cman.read_text(encoding="utf-8"))
                        m = re.search(r"derived/([0-9a-fA-F]{16,64})/", str(cm.get("path") or ""))
                        if m:
                            kept_derived.add(m.group(1))
                    except Exception:
                        pass

        for _c, _m, entry, _bsid in derived_entries:
            if entry.name not in kept_derived:
                shutil.rmtree(entry, ignore_errors=True)
                pruned_derived.append(entry.name)

        db_ids = {str(r[0]) for r in rows}
        ids_to_delete_sql: list[str] = []
        if snap_root.is_dir():
            for entry in snap_root.iterdir():
                if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
                    continue
                if entry.name not in kept_snapshots:
                    shutil.rmtree(entry, ignore_errors=True)
                    pruned_snapshots.append(entry.name)
                    if entry.name in db_ids:
                        ids_to_delete_sql.append(entry.name)

        for sid in db_ids:
            if sid not in kept_snapshots and not (snap_root / sid).exists():
                if sid not in ids_to_delete_sql:
                    ids_to_delete_sql.append(sid)

        if ids_to_delete_sql:
            with project.connect() as connection:
                connection.executemany(
                    "DELETE FROM snapshots WHERE id = ?",
                    [(sid,) for sid in ids_to_delete_sql],
                )
                connection.commit()

    return {
        "pruned_snapshots": sorted(pruned_snapshots),
        "pruned_derived": sorted(pruned_derived),
    }


def update_market(
    project=None,
    *,
    start="1999-01-01",
    end=None,
    full=False,
    refresh_contracts=False,
    settlement_as_close=False,
    max_workers=3,
    on_progress=None,
    sync_context: bool = True,
    retain_context_snapshots: int | None = 20,
    retain_market_snapshots: int | None = 90,
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    context_provider: ContextDataProvider | None = None,
    provider_dir: Path | str | None = None,
):
    """Run the full NQ1! data pipeline: sync -> dated contracts -> continuous chain -> validate.

    By default performs a fast incremental update using last-trade closes
    (`settlement_as_close=False`). Pass `full=True` to rebuild the entire history
    and refresh all dated contracts on a unified close basis.
    """
    if project is None:
        project = Project()
    elif not isinstance(project, Project):
        project = Project(project)
    end = end or exchange_today()
    settlement_as_close = bool(settlement_as_close)
    bundle = resolve_providers(
        provider,
        context_provider=context_provider,
        provider_dir=provider_dir,
    )
    source = sync(
        project,
        start=start,
        end=end,
        full=full,
        settlement_as_close=settlement_as_close,
        provider=bundle.market,
    )
    snapshot = project.data / "snapshots" / source["id"] / "bars.parquet"
    bars = pd.read_parquet(snapshot)
    contracts = download_contracts(
        project,
        bars,
        refresh=bool(refresh_contracts or full),
        settlement_as_close=settlement_as_close,
        max_workers=max_workers,
        on_progress=on_progress,
        provider=bundle.market,
    )
    continuous_path, continuous = prepare_market(project, snapshot)
    validation = validate_bars(bars)
    context_sync = None
    if sync_context:
        from .nq_context import sync_nq_context

        context_sync = sync_nq_context(
            project,
            start=start,
            end=end,
            refresh_peer_contracts=bool(refresh_contracts or full),
            settlement_as_close=settlement_as_close,
            retain_snapshots=retain_context_snapshots,
            provider=bundle,
            market_provider=bundle.market,
        )
    return {
        "mode": "full" if full else "incremental",
        "price_basis": source["price_basis"],
        "settlement_as_close": settlement_as_close,
        "snapshot_id": source["id"],
        "snapshot_path": str(snapshot.relative_to(project.root)),
        "continuous_path": str(continuous_path.relative_to(project.root)),
        "first_date": source["first_date"],
        "last_date": source["last_date"],
        "rows": source["rows"],
        "revised_dates": source["revised_dates"],
        "removed_dates": source["removed_dates"],
        "contracts_downloaded": len(contracts["paths"]),
        "contract_failures": contracts["failures"],
        "matched_rows": continuous["matched_rows"],
        "unmatched_dates": continuous["unmatched_dates"],
        "rolls": continuous["rolls"],
        "valid": validation["valid"],
        "warnings": validation["warnings"],
        "context_sync": context_sync,
        "pruned_market": prune_market_snapshots(
            project,
            keep=retain_market_snapshots,
            protect_snapshot_ids={source["id"]},
        ),
    }


def _local_market_last_date(project: Project) -> str | None:
    """Return last trading date in local continuous market data, or ``None`` if unavailable."""
    try:
        market_path = resolve_market_path(project)
        dates = pd.read_parquet(market_path, columns=["date"])
        if not dates.empty:
            return str(dates["date"].iloc[-1])
    except Exception:
        pass
    try:
        snap = project.latest_snapshot()
        man_path = snap.parent / "manifest.json"
        if man_path.is_file():
            last_dt = json.loads(man_path.read_text(encoding="utf-8")).get("last_date")
            if last_dt:
                return str(last_dt)
    except Exception:
        pass
    return None


def _format_pre_sync_note_zh(
    *,
    previous_last_date: str | None,
    synced_last_date: str,
    rows_added: int,
    offline_context: bool,
    session_status: dict,
) -> str:
    n_ctx = len(DOMAIN_CONTEXT_SPECS)
    scope_zh = (
        "纳指主连与到期合约（离线纯量价模式）"
        if offline_context
        else f"纳指主连、跨期合约及 {n_ctx} 源期权/宏观/宽度快照"
    )
    latest_completed = session_status.get("latest_completed_session")
    if previous_last_date is None:
        delta_zh = f"首次初始化同步至 `{synced_last_date}`"
    elif synced_last_date > previous_last_date:
        extra = f"，新增 {rows_added} 根完结日线" if rows_added > 0 else ""
        delta_zh = f"已从 `{previous_last_date}` 更新至最新完结美股交易日 `{synced_last_date}`{extra}"
    elif latest_completed and latest_completed > synced_last_date:
        delta_zh = (
            f"已实时联网核验，上游数据源尚未发布刚收盘场次 `{latest_completed}`，"
            f"当前最新可用完结日线仍为 `{synced_last_date}`"
        )
    else:
        delta_zh = f"已实时联网核验，当前最新完结美股交易日即为 `{synced_last_date}`"

    in_prog = session_status.get("in_progress_session")
    in_prog_bj = session_status.get("in_progress_close_beijing")
    next_sess = session_status.get("next_closing_session")
    next_bj = session_status.get("next_closing_beijing")
    bj_date = session_status.get("beijing_date")

    tail_zh = ""
    if in_prog and in_prog > synced_last_date:
        close_hint = f"（预计北京时间 {in_prog_bj} 收盘完结）" if in_prog_bj else ""
        tail_zh = f"；美股 `{in_prog}` 场次当前仍在盘中交易未收盘{close_hint}，未走完的半根 K 线严格不入库"
    elif bj_date and bj_date > synced_last_date and next_sess and next_bj:
        tail_zh = f"；下一美股完结日线 `{next_sess}` 将于北京时间 {next_bj} 收盘后产出"
    return f"前置同步已完成（{scope_zh}）：{delta_zh}{tail_zh}。"


def pre_forecast_sync(
    project=None,
    *,
    as_of: str = "latest",
    enabled: bool | None = None,
    offline_context: bool = False,
    market_override: pd.DataFrame | None = None,
    frozen_study: bool = False,
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    context_provider: ContextDataProvider | None = None,
    provider_dir: Path | str | None = None,
    on_progress=None,
    now_utc: datetime | None = None,
) -> dict:
    """Mandatory Stage-0 pre-forecast data synchronization workflow (`前置数据同步 fn`).

    Executed before every prediction entrypoint (``forecast_wave`` and ``predict_or_train``):
    - On live runs (``as_of='latest'``) without ``market_override`` or a frozen ``study``,
      automatically performs an incremental market + dated-contract + external-context sync
      unless explicitly disabled via ``enabled=False`` (CLI ``--no-sync``).
    - On historical ``as_of='YYYY-MM-DD'`` runs, automatically syncs if local data are missing
      or end earlier than ``as_of`` (gap-fill), while avoiding redundant network round-trips
      when local storage already covers ``as_of`` (unless ``enabled=True`` forces a sync).
    - Immediately verifies post-sync CME session freshness and returns structured provenance
      plus human-readable US/Beijing session completeness status.
    """
    if project is None:
        project = Project()
    elif not isinstance(project, Project):
        project = Project(project)

    today = exchange_today(now_utc)
    requested = today if as_of == "latest" else str(as_of)
    date.fromisoformat(requested)
    if market_override is None and requested > today:
        raise ValueError("Requested analysis date has not occurred")

    if market_override is not None:
        return {
            "executed": False,
            "reason": "market_override",
            "requested_as_of": as_of,
            "status_note_zh": None,
        }

    previous_last_date = _local_market_last_date(project)
    previous_rows = None
    if previous_last_date is not None:
        try:
            previous_rows = len(pd.read_parquet(resolve_market_path(project), columns=["date"]))
        except Exception:
            previous_rows = None

    if enabled is True:
        should_sync = True
        reason = "explicit_sync"
    elif enabled is False:
        should_sync = False
        reason = "disabled_by_caller"
    elif frozen_study:
        should_sync = False
        reason = "frozen_study"
    elif as_of == "latest":
        should_sync = True
        reason = "pre_forecast_auto_latest"
    elif previous_last_date is None or str(previous_last_date) < requested:
        should_sync = True
        reason = "pre_forecast_gap_fill"
    else:
        should_sync = False
        reason = "historical_already_covered"

    if not should_sync:
        session_status = resolve_exchange_session_status(project, now_utc=now_utc)
        return {
            "executed": False,
            "reason": reason,
            "requested_as_of": as_of,
            "previous_last_date": previous_last_date,
            "synced_last_date": previous_last_date,
            "advanced": False,
            "session_status": session_status,
            "status_note_zh": None,
        }

    sync_end = today if as_of == "latest" else max(today, requested)
    update_result = update_market(
        project,
        end=sync_end,
        sync_context=not offline_context,
        provider=provider,
        context_provider=context_provider,
        provider_dir=provider_dir,
        on_progress=on_progress,
    )
    synced_last_date = str(update_result["last_date"])
    rows_added = (
        max(0, int(update_result["rows"]) - int(previous_rows))
        if previous_rows is not None
        else int(update_result["rows"])
    )
    session_status = resolve_exchange_session_status(project, now_utc=now_utc)
    if as_of == "latest":
        check_market_staleness(
            project,
            synced_last_date,
            allow_missing_snapshot=False,
            now_utc=now_utc,
        )

    status_note_zh = _format_pre_sync_note_zh(
        previous_last_date=previous_last_date,
        synced_last_date=synced_last_date,
        rows_added=rows_added,
        offline_context=offline_context,
        session_status=session_status,
    )
    return {
        **update_result,
        "executed": True,
        "reason": reason,
        "requested_as_of": as_of,
        "previous_last_date": previous_last_date,
        "synced_last_date": synced_last_date,
        "rows_added": rows_added,
        "advanced": previous_last_date != synced_last_date,
        "session_status": session_status,
        "status_note_zh": status_note_zh,
    }
