"""Concrete data-source adapters satisfying ``MarketDataProvider`` and ``ContextDataProvider``.

Includes:
1. ``TradingViewMarketAdapter`` — default live WebSocket OHLCV & quarterly contract adapter.
2. ``PublicMacroContextAdapter`` — default Cboe/FRED HTTP + injected ``MarketDataProvider`` adapter.
3. ``LocalDirectoryMarketAdapter`` & ``LocalDirectoryContextAdapter`` — vendor-agnostic local
   CSV/Parquet/JSON file adapters powered by ``BarFrameConverter`` & ``SeriesFrameConverter``.
4. ``CallbackMarketAdapter`` & ``CallbackContextAdapter`` — lightweight functional adapters for
   plugging in third-party Python SDKs (IBKR, Databento, Polygon, Wind, AkShare) in a few lines.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import secrets
import time as clock
from typing import Any, Callable
from urllib.request import Request

import pandas as pd

from .calendar import ProviderMetadataCalendar, RuleBasedCmeCalendar
from .converters import (
    BarColumnMapping,
    BarFrameConverter,
    DealerFlowColumnMapping,
    DealerFlowConverter,
    IntradaySummaryColumnMapping,
    IntradaySummaryConverter,
    SeriesColumnMapping,
    SeriesFrameConverter,
)
from .ports import (
    BarFetchResult,
    ContextDataProvider,
    ContextFetchResult,
    ContextSeriesSpec,
    InstrumentSpec,
    IntradayMicrostructureProvider,
    MarketDataProvider,
    OptionsDealerFlowProvider,
    SessionCalendarPort,
)

# Default domain -> TradingView (continuous_symbol, contract_prefix_or_None) mapping
# Note: NASDAQ:NDX, NASDAQ:NDXE, and NASDAQ:SOX trade US cash-equity regular sessions
# (09:30-16:00 ET) while advertising extended index dissemination windows, so
# TradingViewMarketAdapter requests session="regular" for them.
DEFAULT_TV_INSTRUMENT_MAP: dict[str, tuple[str, str | None]] = {
    "NQ": ("CME_MINI:NQ1!", "CME_MINI:NQ"),
    "ES": ("CME_MINI:ES1!", "CME_MINI:ES"),
    "YM": ("CBOT_MINI:YM1!", "CBOT_MINI:YM"),
    "RTY": ("CME_MINI:RTY1!", "CME_MINI:RTY"),
    "VXN": ("CBOE:VXN", None),
    "VIX": ("CBOE:VIX", None),
    "US10Y": ("TVC:US10Y", None),
    "US02Y": ("TVC:US02Y", None),
    "NDXE": ("NASDAQ:NDXE", None),
    "NDX": ("NASDAQ:NDX", None),
    "SOX": ("NASDAQ:SOX", None),
}

_TV_REGULAR_SESSION_SYMBOLS: frozenset[str] = frozenset(
    {
        "NASDAQ:NDX",
        "NASDAQ:NDXE",
        "NASDAQ:SOX",
        "TVC:SOX",
        "NASDAQ:QQQE",
        "NASDAQ:SMH",
        "NASDAQ:SOXX",
    }
)

DEFAULT_PUBLIC_CSV_URLS: dict[str, str] = {
    "vix": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "vxn_cboe": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VXN_History.csv",
    "vix3m": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "vix9d": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "skew": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
    "vvix": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
    "cor1m": "https://cdn.cboe.com/api/global/us_indices/daily_prices/COR1M_History.csv",
    "hy_oas": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2&cosd=1996-12-31",
    "baa10y": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y",
    "fed_walcl": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL",
    "fed_tga": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WTREGEN",
    "fed_rrp": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=RRPONTSYD",
}


def _fetch_tradingview_regular_session(
    symbol: str,
    start: str,
    end: str,
    raw_dir: Path,
    initial_bars: int = 8000,
    settlement_as_close: bool = False,
    *,
    attempt: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Fetch TradingView daily bars using ``session='regular'`` for equity indices/ETFs.

    Indices like ``NASDAQ:NDXE`` and ``NASDAQ:SOX`` advertise an extended premarket
    window (09:00-19:00) while stamping ``1D`` bar timestamps at the 09:30 regular open.
    Requesting ``session='regular'`` aligns metadata and bar timestamps 100%.
    """
    import websocket

    from ..tradingview import ENDPOINT, frames, session_calendar
    from .transport import open_tradingview_websocket

    start_d, end_d = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if start_d > end_d:
        raise ValueError("Start must not follow end")
    raw_path = Path(raw_dir) / f"regular-attempt-{int(attempt)}.jsonl.gz"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    settlement_as_close = bool(settlement_as_close)
    request = {
        "symbol": symbol,
        "adjustment": "splits",
        "session": "regular",
        "settlement-as-close": settlement_as_close,
    }
    session = "cs_" + secrets.token_hex(6)
    bars: dict[int, list[Any]] = {}
    metadata: dict[str, Any] = {}
    completed = False
    reason = "timeout"
    batches = 0
    minimum_before: int | None = None

    with gzip.open(raw_path, "wt", encoding="utf-8") as log:
        def record(direction: str, event: dict[str, Any]) -> None:
            log.write(
                json.dumps(
                    {"received_at": datetime.now(timezone.utc).isoformat(), "direction": direction, "event": event}
                )
                + "\n"
            )

        socket = open_tradingview_websocket(ENDPOINT, origin="https://www.tradingview.com", timeout=20)

        def send(method: str, values: list[Any]) -> None:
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
                        if datetime.fromtimestamp(earliest, timezone.utc).date() <= start_d:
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
    calendar = session_calendar(metadata, start_d - timedelta(days=10), end_d + timedelta(days=20))
    delay = max(0, int(metadata.get("delay") or 0))
    rows: list[dict[str, Any]] = []
    for stamp, values in sorted(bars.items()):
        utc_day = datetime.fromtimestamp(stamp, timezone.utc).date()
        if not start_d - timedelta(days=10) <= utc_day <= end_d + timedelta(days=10):
            continue
        if stamp not in calendar:
            raise ValueError(f"Cannot map source timestamp {stamp} to exchange session for {symbol}")
        trading_date, close_time = calendar[stamp]
        if start_d <= trading_date <= end_d:
            available = close_time + timedelta(seconds=delay)
            rows.append(
                {
                    "date": trading_date.isoformat(),
                    "symbol": symbol,
                    "timestamp": stamp,
                    "session_end": close_time.isoformat(),
                    "available_at": available.isoformat(),
                    "retrieved_at": retrieved.isoformat(),
                    "open": values[1],
                    "high": values[2],
                    "low": values[3],
                    "close": values[4],
                    "volume": values[5] if len(values) > 5 else None,
                    "complete": available <= retrieved,
                }
            )
    if not rows:
        raise ValueError(f"No {symbol} bars in requested date range")
    provenance = {
        "provider": "TradingView",
        "request": request,
        "endpoint": ENDPOINT,
        "requested_start": str(start_d),
        "requested_end": str(end_d),
        "retrieved_at": retrieved.isoformat(),
        "completion_reason": reason,
        "batches": batches,
        "price_basis": "unadjusted_settlement" if settlement_as_close else "unadjusted_last_trade",
        "availability_basis": "session_end_plus_declared_delay_estimate",
        "historical_vintage": "retrieved_snapshot_not_original_publication_vintage",
    }
    return pd.DataFrame(rows), metadata, provenance


def _fetch_tradingview_regular_session_retry(
    symbol: str,
    start: str,
    end: str,
    raw_dir: Path,
    initial_bars: int = 8000,
    settlement_as_close: bool = False,
    *,
    attempts: int = 3,
    backoff_base: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Retry wrapper around ``_fetch_tradingview_regular_session`` with exponential backoff."""
    from ..project import now as iso_now, write_json

    try:
        import websocket

        retryable: tuple[type[BaseException], ...] = (
            OSError,
            RuntimeError,
            ValueError,
            websocket.WebSocketException,
        )
    except ImportError:
        retryable = (OSError, RuntimeError, ValueError)

    directory = Path(raw_dir)
    max_attempts = max(1, int(attempts))
    for attempt in range(max_attempts):
        try:
            return _fetch_tradingview_regular_session(
                symbol,
                start,
                end,
                directory,
                initial_bars=initial_bars,
                settlement_as_close=settlement_as_close,
                attempt=attempt + 1,
            )
        except retryable as error:
            if isinstance(error, ValueError) and "Start must not follow end" in str(error):
                raise
            write_json(
                directory / f"regular-attempt-{attempt + 1}-error.json",
                {"error": str(error), "at": iso_now()},
            )
            if attempt == max_attempts - 1:
                raise
            delay = float(backoff_base) * (2 ** attempt)
            if delay > 0.0:
                clock.sleep(delay)
    raise RuntimeError(f"Exhausted regular-session retries for {symbol}")


class TradingViewMarketAdapter:
    """MarketDataProvider adapter for TradingView daily continuous & dated futures feeds."""

    name: str = "tradingview"
    supports_dated_contracts: bool = True

    def __init__(
        self,
        *,
        symbol_map: dict[str, tuple[str, str | None]] | None = None,
        transport: Callable[..., tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]] | None = None,
    ) -> None:
        self._symbol_map = {**DEFAULT_TV_INSTRUMENT_MAP, **(symbol_map or {})}
        self._transport = transport

    def resolve_symbol(self, spec: InstrumentSpec) -> str:
        key = spec.normalized_key
        if key not in self._symbol_map:
            if ":" in spec.key:
                return spec.key
            raise KeyError(f"Unknown TradingView instrument key {spec.key!r}")
        cont_sym, prefix = self._symbol_map[key]
        if spec.is_dated_contract:
            if not prefix:
                raise ValueError(f"Instrument {key!r} does not support dated quarterly contracts")
            assert spec.contract_month is not None and spec.contract_year is not None
            return f"{prefix}{spec.contract_month.strip().upper()}{int(spec.contract_year)}"
        return cont_sym

    def fetch_bars(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        raw_dir: Path,
        *,
        initial_bars: int = 8000,
        settlement_as_close: bool = False,
    ) -> BarFetchResult:
        tv_symbol = self.resolve_symbol(spec)
        transport = self._transport
        is_live_default_transport = False
        if transport is None:
            # Dynamic lookup preserves legacy monkeypatch.setattr(market, "fetch_retry", ...) test seams
            from .. import market as market_mod

            transport = market_mod.fetch_retry
            is_live_default_transport = (
                getattr(transport, "__module__", "") == "violet_nas_preview_gen.market"
                and getattr(transport, "__name__", "") == "fetch_retry"
            )
        if is_live_default_transport and tv_symbol in _TV_REGULAR_SESSION_SYMBOLS:
            bars, metadata, provenance = _fetch_tradingview_regular_session_retry(
                tv_symbol,
                start,
                end,
                raw_dir,
                initial_bars=initial_bars,
                settlement_as_close=settlement_as_close,
            )
            return BarFetchResult(bars=bars, metadata=metadata, provenance=provenance)
        try:
            bars, metadata, provenance = transport(
                tv_symbol,
                start,
                end,
                raw_dir,
                initial_bars,
                settlement_as_close=settlement_as_close,
            )
        except ValueError as exc:
            if is_live_default_transport and "Cannot map source timestamp" in str(exc):
                bars, metadata, provenance = _fetch_tradingview_regular_session_retry(
                    tv_symbol,
                    start,
                    end,
                    raw_dir,
                    initial_bars=initial_bars,
                    settlement_as_close=settlement_as_close,
                )
            else:
                raise
        return BarFetchResult(bars=bars, metadata=metadata, provenance=provenance)

    def calendar(self, metadata: dict[str, Any] | None = None) -> SessionCalendarPort:
        return ProviderMetadataCalendar(metadata=metadata)


class PublicMacroContextAdapter:
    """Default composite ContextDataProvider combining Cboe/FRED CSVs with an injected MarketDataProvider."""

    name: str = "public_macro"

    def __init__(
        self,
        *,
        market_provider: MarketDataProvider | None = None,
        csv_urls: dict[str, str] | None = None,
        http_opener: Callable[..., Any] | None = None,
        user_agent: str = "violet-nas-preview-gen/1.0",
        http_retries: int = 3,
        http_backoff_base: float = 0.5,
    ) -> None:
        self.market_provider: MarketDataProvider = market_provider or TradingViewMarketAdapter()
        self._csv_urls = csv_urls
        self._http_opener = http_opener
        self._user_agent = user_agent
        self._http_retries = max(1, int(http_retries))
        self._http_backoff_base = max(0.0, float(http_backoff_base))

    def _fetch_http_with_retry(self, opener: Callable[..., Any], url: str, *, timeout: float) -> bytes:
        from http.client import HTTPException
        from urllib.error import HTTPError, URLError
        from urllib.request import urlopen as _stdlib_urlopen

        from .transport import urlopen_with_proxy

        effective_call = urlopen_with_proxy if opener is _stdlib_urlopen else opener
        req = Request(url, headers={"User-Agent": self._user_agent})
        for attempt in range(self._http_retries):
            try:
                with effective_call(req, timeout=timeout) as resp:
                    data = resp.read()
                if not data:
                    raise ValueError(f"Empty response from {url}")
                return data
            except HTTPError as exc:
                retryable_status = exc.code in {408, 429} or exc.code >= 500
                if not retryable_status or attempt == self._http_retries - 1:
                    raise
            except (URLError, HTTPException, OSError, ValueError):
                if attempt == self._http_retries - 1:
                    raise
            delay = self._http_backoff_base * (2 ** attempt)
            if delay > 0.0:
                clock.sleep(delay)
        raise RuntimeError(f"Exhausted HTTP retries for {url}")

    def _resolve_url(self, spec: ContextSeriesSpec) -> str:
        if self._csv_urls and spec.key in self._csv_urls:
            return self._csv_urls[spec.key]
        if self._csv_urls and spec.storage_filename in self._csv_urls:
            return self._csv_urls[spec.storage_filename]
        # Respect module-level CBOE_URLS / FRED_URLS overrides if mutated
        from .. import nq_context as ctx_mod

        combined = {**ctx_mod.CBOE_URLS, **ctx_mod.FRED_URLS}
        if spec.storage_filename in combined:
            return combined[spec.storage_filename]
        if spec.key in DEFAULT_PUBLIC_CSV_URLS:
            return DEFAULT_PUBLIC_CSV_URLS[spec.key]
        raise KeyError(f"No configured URL for context series {spec.key!r}")

    def fetch_series(
        self,
        spec: ContextSeriesSpec,
        start: str,
        end: str,
        work_dir: Path,
        *,
        previous_bars: pd.DataFrame | None = None,
        full_refresh: bool = False,
        use_peer_contracts: bool = True,
        contract_cache_dir: Path | None = None,
        settlement_as_close: bool = False,
        timeout: float = 15.0,
    ) -> ContextFetchResult:
        if spec.kind == "macro_series":
            url = self._resolve_url(spec)
            opener = self._http_opener
            if opener is None:
                from .. import nq_context as ctx_mod

                opener = ctx_mod.urlopen
            data = self._fetch_http_with_retry(opener, url, timeout=timeout)
            return ContextFetchResult(
                key=spec.key,
                storage_filename=spec.storage_filename,
                raw_bytes=data,
                provenance={"provider": self.name, "url": url},
            )

        assert spec.peer_instrument is not None
        from .. import nq_context as ctx_mod

        inst_key = spec.peer_instrument
        inst_spec = InstrumentSpec(inst_key)
        resolved_sym = self.market_provider.resolve_symbol(inst_spec)

        if (
            spec.kind == "peer_futures"
            and use_peer_contracts
            and self.market_provider.supports_dated_contracts
            and contract_cache_dir is not None
        ):
            bars = ctx_mod._sync_peer_continuous(
                inst_key,
                resolved_sym,
                "",
                start,
                end,
                work_dir,
                contract_cache_dir,
                refresh_contracts=full_refresh,
                settlement_as_close=settlement_as_close,
                market_provider=self.market_provider,
            )
        else:
            bars = ctx_mod._fetch_market_with_incremental_cache(
                self.market_provider,
                inst_spec,
                start,
                end,
                work_dir / Path(spec.storage_filename).stem,
                previous_bars=previous_bars,
                full_refresh=full_refresh,
                settlement_as_close=settlement_as_close,
            )
        return ContextFetchResult(
            key=spec.key,
            storage_filename=spec.storage_filename,
            bars=bars,
            provenance={"provider": self.market_provider.name, "symbol": resolved_sym},
        )


def _find_local_data_file(base_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    if not base_dir.is_dir():
        return None
    lower_lookup: dict[str, Path] = {}
    for entry in base_dir.iterdir():
        if entry.is_file():
            lower_lookup.setdefault(entry.name.lower(), entry)
    for cand in candidates:
        direct = base_dir / cand
        if direct.is_file():
            return direct
        hit = lower_lookup.get(cand.lower())
        if hit is not None:
            return hit
    return None


class LocalDirectoryMarketAdapter:
    """Adapter loading OHLCV bars from local CSV/Parquet/JSON files via ``BarFrameConverter``.

    Drop ``nq.csv`` (or ``nq.parquet``) into ``root_dir`` with any standard OHLCV column
    headers (e.g. ``Date, Open, High, Low, Close, Volume``). If a ``contracts/`` subfolder
    containing dated contract files (``NQH2027.csv``, etc.) is present, dated contract
    roll verification runs automatically; otherwise single-file continuous mode is used.
    """

    name: str = "local_directory"

    def __init__(
        self,
        root_dir: Path | str,
        *,
        mapping: BarColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.converter = BarFrameConverter(mapping=mapping, calendar=self._calendar)

    @property
    def supports_dated_contracts(self) -> bool:
        contracts_dir = self.root_dir / "contracts"
        return contracts_dir.is_dir() and any(contracts_dir.iterdir())

    def resolve_symbol(self, spec: InstrumentSpec) -> str:
        return spec.canonical_symbol

    def _candidate_files(self, spec: InstrumentSpec) -> tuple[str, ...]:
        sym = spec.canonical_symbol
        low = sym.lower()
        exts = (".parquet", ".csv", ".json", ".jsonl")
        names: list[str] = []
        for stem in (low, sym, f"{low}1!", f"{sym}1!", f"tv_{low}"):
            for ext in exts:
                names.append(f"{stem}{ext}")
        return tuple(names)

    def fetch_bars(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        raw_dir: Path,
        *,
        initial_bars: int = 8000,
        settlement_as_close: bool = False,
    ) -> BarFetchResult:
        del initial_bars
        search_dir = (self.root_dir / "contracts") if spec.is_dated_contract else self.root_dir
        src_file = _find_local_data_file(search_dir, self._candidate_files(spec))
        if src_file is None:
            raise FileNotFoundError(
                f"No local data file found for {spec.canonical_symbol} under {search_dir} "
                f"(expected e.g. {spec.canonical_symbol.lower()}.csv or .parquet)"
            )
        raw_dir.mkdir(parents=True, exist_ok=True)
        bars = self.converter.convert(
            src_file,
            symbol=spec.canonical_symbol,
            start=start,
            end=end,
            calendar=self._calendar,
        )
        metadata = {
            "provider": self.name,
            "symbol": spec.canonical_symbol,
            "source_file": str(src_file),
            "delay": int(self.converter.mapping.default_delay_seconds),
        }
        provenance = {
            "provider": self.name,
            "source_file": str(src_file),
            "request": {
                "symbol": spec.canonical_symbol,
                "settlement-as-close": bool(settlement_as_close),
            },
            "requested_start": str(start),
            "requested_end": str(end),
            "retrieved_at": str(bars["retrieved_at"].iloc[-1]),
            "completion_reason": "local_file_converted",
            "batches": 1,
            "price_basis": "unadjusted_settlement" if settlement_as_close else "unadjusted_last_trade",
            "availability_basis": "cme_rule_calendar_close_or_explicit_column",
            "historical_vintage": "local_converted_dataset",
        }
        return BarFetchResult(bars=bars, metadata=metadata, provenance=provenance)

    def calendar(self, metadata: dict[str, Any] | None = None) -> SessionCalendarPort:
        del metadata
        return self._calendar


class LocalDirectoryContextAdapter:
    """Adapter converting local CSV/Parquet/JSON context files via ``SeriesFrameConverter`` & ``BarFrameConverter``."""

    name: str = "local_directory"

    def __init__(
        self,
        root_dir: Path | str,
        *,
        bar_mapping: BarColumnMapping | None = None,
        series_mapping: SeriesColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.bar_converter = BarFrameConverter(mapping=bar_mapping, calendar=self._calendar)
        self.series_converter = SeriesFrameConverter(mapping=series_mapping)

    def _candidates_for_spec(self, spec: ContextSeriesSpec) -> tuple[str, ...]:
        exts = (".csv", ".parquet", ".json", ".jsonl")
        cands: list[str] = list(spec.candidate_filenames)
        for base_key in (spec.key, (spec.peer_instrument or "").lower()):
            if not base_key:
                continue
            for ext in exts:
                fname = f"{base_key}{ext}"
                if fname not in cands:
                    cands.append(fname)
        return tuple(cands)

    def fetch_series(
        self,
        spec: ContextSeriesSpec,
        start: str,
        end: str,
        work_dir: Path,
        *,
        previous_bars: pd.DataFrame | None = None,
        full_refresh: bool = False,
        use_peer_contracts: bool = True,
        contract_cache_dir: Path | None = None,
        settlement_as_close: bool = False,
        timeout: float = 15.0,
    ) -> ContextFetchResult:
        del work_dir, previous_bars, full_refresh, use_peer_contracts, contract_cache_dir, settlement_as_close, timeout
        search_dirs = [self.root_dir / "context", self.root_dir / "latest", self.root_dir]
        src_file: Path | None = None
        for sdir in search_dirs:
            src_file = _find_local_data_file(sdir, self._candidates_for_spec(spec))
            if src_file is not None:
                break
        if src_file is None:
            raise FileNotFoundError(
                f"No local context file found for {spec.key!r} in {self.root_dir} "
                f"(tried {self._candidates_for_spec(spec)})"
            )

        if spec.kind == "macro_series":
            val_name = spec.value_columns[0] if spec.value_columns else "CLOSE"
            csv_bytes = self.series_converter.to_csv_bytes(
                src_file,
                value_columns=spec.value_columns,
                start=start,
                end=end,
                output_value_name=val_name,
            )
            return ContextFetchResult(
                key=spec.key,
                storage_filename=spec.storage_filename,
                raw_bytes=csv_bytes,
                provenance={"provider": self.name, "source_file": str(src_file)},
            )

        sym = spec.peer_instrument or spec.key.upper()
        bars = self.bar_converter.convert(
            src_file,
            symbol=sym,
            start=start,
            end=end,
            calendar=self._calendar,
        )
        return ContextFetchResult(
            key=spec.key,
            storage_filename=spec.storage_filename,
            bars=bars,
            provenance={"provider": self.name, "source_file": str(src_file), "symbol": sym},
        )


class CallbackMarketAdapter:
    """Functional ``MarketDataProvider`` wrapping any user callback through ``BarFrameConverter``.

    Ideal for plugging in third-party Python SDKs (IBKR, Databento, Polygon, Wind) by
    supplying ``loader(spec, start, end) -> pd.DataFrame`` without writing boilerplate.
    """

    def __init__(
        self,
        loader: Callable[[InstrumentSpec, str, str], pd.DataFrame | Path | str | bytes],
        *,
        name: str = "custom_callback",
        supports_dated_contracts: bool = False,
        mapping: BarColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self._loader = loader
        self.name = name
        self.supports_dated_contracts = bool(supports_dated_contracts)
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.converter = BarFrameConverter(mapping=mapping, calendar=self._calendar)

    def resolve_symbol(self, spec: InstrumentSpec) -> str:
        return spec.canonical_symbol

    def fetch_bars(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        raw_dir: Path,
        *,
        initial_bars: int = 8000,
        settlement_as_close: bool = False,
    ) -> BarFetchResult:
        del initial_bars
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_payload = self._loader(spec, start, end)
        bars = self.converter.convert(
            raw_payload,
            symbol=spec.canonical_symbol,
            start=start,
            end=end,
            calendar=self._calendar,
        )
        metadata = {"provider": self.name, "symbol": spec.canonical_symbol, "delay": 0}
        provenance = {
            "provider": self.name,
            "request": {"symbol": spec.canonical_symbol, "settlement-as-close": bool(settlement_as_close)},
            "requested_start": str(start),
            "requested_end": str(end),
            "retrieved_at": str(bars["retrieved_at"].iloc[-1]),
            "completion_reason": "callback_converted",
            "batches": 1,
            "price_basis": "unadjusted_settlement" if settlement_as_close else "unadjusted_last_trade",
            "availability_basis": "cme_rule_calendar_close_or_explicit_column",
            "historical_vintage": "callback_converted_dataset",
        }
        return BarFetchResult(bars=bars, metadata=metadata, provenance=provenance)

    def calendar(self, metadata: dict[str, Any] | None = None) -> SessionCalendarPort:
        del metadata
        return self._calendar


class CallbackContextAdapter:
    """Functional ``ContextDataProvider`` wrapping any user callback through format converters."""

    def __init__(
        self,
        loader: Callable[[ContextSeriesSpec, str, str], pd.DataFrame | Path | str | bytes],
        *,
        name: str = "custom_callback",
        bar_mapping: BarColumnMapping | None = None,
        series_mapping: SeriesColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self._loader = loader
        self.name = name
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.bar_converter = BarFrameConverter(mapping=bar_mapping, calendar=self._calendar)
        self.series_converter = SeriesFrameConverter(mapping=series_mapping)

    def fetch_series(
        self,
        spec: ContextSeriesSpec,
        start: str,
        end: str,
        work_dir: Path,
        *,
        previous_bars: pd.DataFrame | None = None,
        full_refresh: bool = False,
        use_peer_contracts: bool = True,
        contract_cache_dir: Path | None = None,
        settlement_as_close: bool = False,
        timeout: float = 15.0,
    ) -> ContextFetchResult:
        del work_dir, previous_bars, full_refresh, use_peer_contracts, contract_cache_dir, settlement_as_close, timeout
        raw_payload = self._loader(spec, start, end)
        if spec.kind == "macro_series":
            val_name = spec.value_columns[0] if spec.value_columns else "CLOSE"
            csv_bytes = self.series_converter.to_csv_bytes(
                raw_payload,
                value_columns=spec.value_columns,
                start=start,
                end=end,
                output_value_name=val_name,
            )
            return ContextFetchResult(
                key=spec.key,
                storage_filename=spec.storage_filename,
                raw_bytes=csv_bytes,
                provenance={"provider": self.name},
            )
        sym = spec.peer_instrument or spec.key.upper()
        bars = self.bar_converter.convert(
            raw_payload,
            symbol=sym,
            start=start,
            end=end,
            calendar=self._calendar,
        )
        return ContextFetchResult(
            key=spec.key,
            storage_filename=spec.storage_filename,
            bars=bars,
            provenance={"provider": self.name, "symbol": sym},
        )


INTRADAY_SUMMARY_FILENAMES: tuple[str, ...] = (
    "intraday_summary.parquet",
    "intraday_summary.csv",
    "intraday_summary.json",
    "intraday_summary.jsonl",
)

DEALER_FLOW_FILENAMES: tuple[str, ...] = (
    "dealer_flow.parquet",
    "dealer_flow.csv",
    "dealer_flow.json",
    "dealer_flow.jsonl",
)


def find_local_optional_file(root_dir: Path | str, candidates: tuple[str, ...]) -> Path | None:
    """Search ``context/``, ``latest/``, and ``root_dir`` for an optional local data file."""
    base = Path(root_dir).resolve()
    for sdir in (base / "context", base / "latest", base):
        found = _find_local_data_file(sdir, candidates)
        if found is not None:
            return found
    return None


class LocalDirectoryIntradayAdapter:
    """Adapter loading optional daily intraday microstructure summaries from local files."""

    name: str = "local_directory"

    def __init__(
        self,
        root_dir: Path | str,
        *,
        mapping: IntradaySummaryColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.converter = IntradaySummaryConverter(mapping=mapping, calendar=self._calendar)

    def _candidate_files(self, spec: InstrumentSpec) -> tuple[str, ...]:
        sym = spec.normalized_key.lower()
        exts = (".parquet", ".csv", ".json", ".jsonl")
        cands: list[str] = list(INTRADAY_SUMMARY_FILENAMES)
        for stem in (f"{sym}_intraday_summary", f"{sym}_intraday", f"intraday_{sym}"):
            for ext in exts:
                name = f"{stem}{ext}"
                if name not in cands:
                    cands.append(name)
        return tuple(cands)

    def fetch_intraday_summary(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        work_dir: Path,
    ) -> pd.DataFrame:
        del work_dir
        src_file = find_local_optional_file(self.root_dir, self._candidate_files(spec))
        if src_file is None:
            raise FileNotFoundError(
                f"No local intraday summary file found for {spec.canonical_symbol} under {self.root_dir}"
            )
        return self.converter.convert(src_file, start=start, end=end, calendar=self._calendar)


class LocalDirectoryDealerFlowAdapter:
    """Adapter loading optional daily options dealer-flow / GEX summaries from local files."""

    name: str = "local_directory"

    def __init__(
        self,
        root_dir: Path | str,
        *,
        mapping: DealerFlowColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.converter = DealerFlowConverter(mapping=mapping, calendar=self._calendar)

    def _candidate_files(self, spec: InstrumentSpec) -> tuple[str, ...]:
        sym = spec.normalized_key.lower()
        exts = (".parquet", ".csv", ".json", ".jsonl")
        cands: list[str] = list(DEALER_FLOW_FILENAMES)
        for stem in (f"{sym}_dealer_flow", f"dealer_flow_{sym}", f"{sym}_gex", "gex"):
            for ext in exts:
                name = f"{stem}{ext}"
                if name not in cands:
                    cands.append(name)
        return tuple(cands)

    def fetch_dealer_flow(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        work_dir: Path,
    ) -> pd.DataFrame:
        del work_dir
        src_file = find_local_optional_file(self.root_dir, self._candidate_files(spec))
        if src_file is None:
            raise FileNotFoundError(
                f"No local dealer flow file found for {spec.canonical_symbol} under {self.root_dir}"
            )
        return self.converter.convert(src_file, start=start, end=end, calendar=self._calendar)


class CallbackIntradayAdapter:
    """Functional ``IntradayMicrostructureProvider`` wrapping a user callback via ``IntradaySummaryConverter``."""

    def __init__(
        self,
        loader: Callable[[InstrumentSpec, str, str], pd.DataFrame | Path | str | bytes],
        *,
        name: str = "custom_callback",
        mapping: IntradaySummaryColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self._loader = loader
        self.name = name
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.converter = IntradaySummaryConverter(mapping=mapping, calendar=self._calendar)

    def fetch_intraday_summary(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        work_dir: Path,
    ) -> pd.DataFrame:
        del work_dir
        raw_payload = self._loader(spec, start, end)
        return self.converter.convert(raw_payload, start=start, end=end, calendar=self._calendar)


class CallbackDealerFlowAdapter:
    """Functional ``OptionsDealerFlowProvider`` wrapping a user callback via ``DealerFlowConverter``."""

    def __init__(
        self,
        loader: Callable[[InstrumentSpec, str, str], pd.DataFrame | Path | str | bytes],
        *,
        name: str = "custom_callback",
        mapping: DealerFlowColumnMapping | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self._loader = loader
        self.name = name
        self._calendar = calendar or RuleBasedCmeCalendar()
        self.converter = DealerFlowConverter(mapping=mapping, calendar=self._calendar)

    def fetch_dealer_flow(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        work_dir: Path,
    ) -> pd.DataFrame:
        del work_dir
        raw_payload = self._loader(spec, start, end)
        return self.converter.convert(raw_payload, start=start, end=end, calendar=self._calendar)
