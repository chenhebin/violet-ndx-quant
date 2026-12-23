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

from pathlib import Path
from typing import Any, Callable
from urllib.request import Request

import pandas as pd

from .calendar import ProviderMetadataCalendar, RuleBasedCmeCalendar
from .converters import BarColumnMapping, BarFrameConverter, SeriesColumnMapping, SeriesFrameConverter
from .ports import (
    BarFetchResult,
    ContextDataProvider,
    ContextFetchResult,
    ContextSeriesSpec,
    InstrumentSpec,
    MarketDataProvider,
    SessionCalendarPort,
)

# Default domain -> TradingView (continuous_symbol, contract_prefix_or_None) mapping
DEFAULT_TV_INSTRUMENT_MAP: dict[str, tuple[str, str | None]] = {
    "NQ": ("CME_MINI:NQ1!", "CME_MINI:NQ"),
    "ES": ("CME_MINI:ES1!", "CME_MINI:ES"),
    "YM": ("CBOT_MINI:YM1!", "CBOT_MINI:YM"),
    "RTY": ("CME_MINI:RTY1!", "CME_MINI:RTY"),
    "VXN": ("CBOE:VXN", None),
    "VIX": ("CBOE:VIX", None),
    "US10Y": ("TVC:US10Y", None),
    "US02Y": ("TVC:US02Y", None),
}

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
}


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
        if transport is None:
            # Dynamic lookup preserves legacy monkeypatch.setattr(market, "fetch_retry", ...) test seams
            from .. import market as market_mod

            transport = market_mod.fetch_retry
        bars, metadata, provenance = transport(
            tv_symbol,
            start,
            end,
            raw_dir,
            initial_bars,
            settlement_as_close=settlement_as_close,
        )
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
    ) -> None:
        self.market_provider: MarketDataProvider = market_provider or TradingViewMarketAdapter()
        self._csv_urls = csv_urls
        self._http_opener = http_opener
        self._user_agent = user_agent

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
            req = Request(url, headers={"User-Agent": self._user_agent})
            with opener(req, timeout=timeout) as resp:
                data = resp.read()
            if not data:
                raise ValueError(f"Empty response from {url}")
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
