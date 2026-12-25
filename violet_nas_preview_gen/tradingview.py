"""Read-only TradingView chart transport. No forecast logic from other projects."""

from datetime import date, datetime, time, timedelta, timezone
import gzip
import json
from pathlib import Path
import re
import secrets
import time as clock
from zoneinfo import ZoneInfo

import pandas as pd

from .providers.transport import (
    DEFAULT_TV_WS_ENDPOINT,
    _has_pysocks,
    _normalize_proxy_url,
    open_tradingview_websocket,
    resolve_proxy_config,
    urlopen_with_proxy,
    websocket_proxy_kwargs,
)

ENDPOINT = DEFAULT_TV_WS_ENDPOINT


def frames(message):
    if isinstance(message, bytes):
        message = message.decode()
    offset = 0
    while offset < len(message):
        if not message.startswith("~m~", offset):
            raise ValueError("Invalid TradingView frame prefix")
        boundary = message.index("~m~", offset + 3)
        size = int(message[offset + 3:boundary])
        start = boundary + 3
        end = start + size
        if end > len(message):
            raise ValueError("Truncated TradingView frame")
        yield message[start:end]
        offset = end


def session_calendar(metadata, start, end):
    """Resolve source session opening times to exchange trading dates."""
    zone = ZoneInfo(metadata["timezone"])
    subsessions = metadata.get("subsessions", [])
    selected = next((item for item in subsessions if item["id"] == metadata.get("subsession_id")), {})
    corrections = {}
    correction_text = selected.get("session-correction", metadata.get("session-correction", ""))
    for entry in correction_text.split(";"):
        if entry:
            schedule, dates = entry.split(":")
            for item in dates.split(","):
                corrections[datetime.strptime(item, "%Y%m%d").date()] = schedule
    holidays = set(metadata.get("session_holidays", "").split(","))
    result = {}
    day = start
    while day <= end:
        schedule = corrections.get(day, metadata["session"])
        closed = day.weekday() >= 5 or day.strftime("%Y%m%d") in holidays
        if schedule != "dayoff" and (not closed or day in corrections):
            openings, closings = [], []
            for window in schedule.split(","):
                match = re.fullmatch(r"(\d{2})(\d{2})(?:F(\d+))?-(\d{2})(\d{2})(?:F(\d+))?", window)
                if match is None:
                    raise ValueError(f"Unsupported source session {window}")
                sh, sm, sd, eh, em, ed = match.groups()
                start_offset = int(sd) if sd else int((sh, sm) >= (eh, em))
                end_offset = int(ed or 0)
                openings.append(datetime.combine(day - timedelta(days=start_offset), time(int(sh), int(sm)), zone))
                closings.append(datetime.combine(day - timedelta(days=end_offset), time(int(eh), int(em)), zone))
            stamp = int(min(openings).timestamp())
            if stamp in result:
                raise ValueError("Ambiguous exchange session")
            result[stamp] = (day, max(closings).astimezone(timezone.utc))
        day += timedelta(days=1)
    return result


def fetch(symbol, start, end, raw_path, initial_bars=8000, settlement_as_close=False):
    """Return unadjusted daily bars, metadata, and fetch provenance.

    Defaults to last-trade closes (`settlement-as-close=False`) so TradingView EOD
    history stays consistent across incremental updates.
    """
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if start > end:
        raise ValueError("Start must not follow end")
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    settlement_as_close = bool(settlement_as_close)
    request = {
        "symbol": symbol,
        "adjustment": "splits",
        "session": "extended",
        "settlement-as-close": settlement_as_close,
    }
    # Omitting backadjustment selects the provider's unadjusted series.
    session = "cs_" + secrets.token_hex(6)
    bars, metadata = {}, {}
    completed = False
    reason = "timeout"
    batches = 0
    minimum_before = None
    with gzip.open(raw_path, "wt", encoding="utf-8") as log:
        def record(direction, event):
            log.write(json.dumps({"received_at": datetime.now(timezone.utc).isoformat(), "direction": direction, "event": event}) + "\n")

        socket = open_tradingview_websocket(ENDPOINT, origin="https://www.tradingview.com", timeout=20)
        def send(method, values):
            event = {"m": method, "p": values}
            payload = json.dumps(event, separators=(",", ":"), ensure_ascii=True)
            record("out", event)
            socket.send(f"~m~{len(payload)}~m~{payload}")

        try:
            send("set_auth_token", ["unauthorized_user_token"])
            send("chart_create_session", [session, ""])
            send("resolve_symbol", [session, "symbol_1", "=" + json.dumps(request, separators=(",", ":"))])
            send("create_series", [session, "s1", "s1", "symbol_1", "1D", initial_bars, ""])
            send("switch_timezone", [session, "Etc/UTC"])
            deadline = clock.monotonic() + 120
            while not completed and clock.monotonic() < deadline:
                message = socket.recv()
                if not message:
                    raise ConnectionError("TradingView connection closed before series completion")
                for payload in frames(message):
                    if payload.startswith("~h~"):
                        socket.send(f"~m~{len(payload)}~m~{payload}")
                        continue
                    event = json.loads(payload)
                    record("in", event)
                    method, params = event.get("m"), event.get("p", [])
                    if method == "symbol_resolved":
                        metadata = params[2]
                    elif method == "timescale_update":
                        for item in params[1].get("s1", {}).get("s", []):
                            values = item["v"]
                            if len(values) >= 5 and values[0] is not None:
                                bars[int(values[0])] = values
                    elif method in {"series_error", "symbol_error", "critical_error", "protocol_error"}:
                        raise RuntimeError(f"TradingView {method}: {params}")
                    elif method == "series_completed":
                        if not bars:
                            raise ValueError(f"No bars for {symbol}")
                        batches += 1
                        earliest = min(bars)
                        if datetime.fromtimestamp(earliest, timezone.utc).date() <= start:
                            completed, reason = True, "requested_start_reached"
                        elif earliest == minimum_before or batches >= 20:
                            completed, reason = True, "source_history_limit"
                        else:
                            minimum_before = earliest
                            send("request_more_data", [session, "s1", 3000])
            if not completed:
                raise TimeoutError("Incomplete source download. Raw response retained for diagnosis.")
        finally:
            socket.close()
    if not metadata or not bars:
        raise ValueError("Source metadata or bars are missing")
    retrieved = datetime.now(timezone.utc)
    calendar = session_calendar(metadata, start - timedelta(days=10), end + timedelta(days=20))
    delay = max(0, int(metadata.get("delay") or 0))
    rows = []
    for stamp, values in sorted(bars.items()):
        utc_day = datetime.fromtimestamp(stamp, timezone.utc).date()
        if not start - timedelta(days=10) <= utc_day <= end + timedelta(days=10):
            continue
        if stamp not in calendar:
            raise ValueError(f"Cannot map source timestamp {stamp} to exchange session for {symbol}")
        trading_date, close_time = calendar[stamp]
        if start <= trading_date <= end:
            available = close_time + timedelta(seconds=delay)
            rows.append({
                "date": trading_date.isoformat(), "symbol": symbol,
                "timestamp": stamp, "session_end": close_time.isoformat(),
                "available_at": available.isoformat(), "retrieved_at": retrieved.isoformat(),
                "open": values[1], "high": values[2], "low": values[3], "close": values[4],
                "volume": values[5] if len(values) > 5 else None,
                "complete": available <= retrieved,
            })
    if not rows:
        raise ValueError(f"No {symbol} bars in requested date range")
    provenance = {
        "provider": "TradingView", "request": request, "endpoint": ENDPOINT,
        "requested_start": str(start), "requested_end": str(end),
        "retrieved_at": retrieved.isoformat(), "completion_reason": reason, "batches": batches,
        "price_basis": "unadjusted_settlement" if settlement_as_close else "unadjusted_last_trade",
        "availability_basis": "session_end_plus_declared_delay_estimate",
        "historical_vintage": "retrieved_snapshot_not_original_publication_vintage",
    }
    return pd.DataFrame(rows), metadata, provenance
