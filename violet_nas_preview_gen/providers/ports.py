"""Domain ports (Protocols) and value objects for pluggable market & macro data sources.

This module defines the Inversion-of-Control (IoC) seams between external data
vendors (TradingView, Cboe, FRED, IBKR, Databento, Wind, or local CSV/Parquet
exports) and the canonical local Parquet storage consumed by feature engineering
and forecasting engines. Zero vendor transport modules are imported here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import pandas as pd


@dataclass(frozen=True)
class InstrumentSpec:
    """Vendor-neutral domain identifier for a market instrument or dated contract."""

    key: str
    asset_class: Literal["futures", "index", "yield", "credit"] = "futures"
    contract_month: str | None = None
    contract_year: int | None = None

    @property
    def normalized_key(self) -> str:
        return self.key.strip().upper()

    @property
    def is_dated_contract(self) -> bool:
        return bool(self.contract_month and self.contract_year is not None)

    @property
    def canonical_symbol(self) -> str:
        if self.is_dated_contract:
            assert self.contract_month is not None and self.contract_year is not None
            return f"{self.normalized_key}{self.contract_month.strip().upper()}{int(self.contract_year)}"
        return self.normalized_key


@dataclass(frozen=True)
class ContextSeriesSpec:
    """Vendor-neutral domain specification for one cross-market context series."""

    key: str
    storage_filename: str
    aliases: tuple[str, ...]
    kind: Literal["macro_series", "ohlcv_bars", "peer_futures"]
    required: bool = False
    value_columns: tuple[str, ...] = ("CLOSE", "VALUE")
    peer_instrument: str | None = None

    @property
    def candidate_filenames(self) -> tuple[str, ...]:
        seen: list[str] = []
        for name in (self.storage_filename, *self.aliases):
            if name and name not in seen:
                seen.append(name)
        return tuple(seen)


DOMAIN_CONTEXT_SPECS: tuple[ContextSeriesSpec, ...] = (
    ContextSeriesSpec("vix", "vix.csv", ("vix.parquet",), "macro_series", required=True, value_columns=("CLOSE", "VIX", "VALUE")),
    ContextSeriesSpec("vxn_cboe", "vxn_cboe.csv", ("vxn.csv", "vxn_cboe.parquet", "vxn.parquet"), "macro_series", required=False, value_columns=("CLOSE", "VXN", "VALUE")),
    ContextSeriesSpec("vix3m", "vix3m.csv", ("vix3m.parquet",), "macro_series", required=True, value_columns=("CLOSE", "VIX3M", "VALUE")),
    ContextSeriesSpec("vix9d", "vix9d.csv", ("vix9d.parquet",), "macro_series", required=False, value_columns=("CLOSE", "VIX9D", "VALUE")),
    ContextSeriesSpec("skew", "skew.csv", ("skew.parquet",), "macro_series", required=False, value_columns=("SKEW", "CLOSE", "VALUE")),
    ContextSeriesSpec("vvix", "vvix.csv", ("vvix.parquet",), "macro_series", required=False, value_columns=("VVIX", "CLOSE", "VALUE")),
    ContextSeriesSpec("cor1m", "cor1m.csv", ("cor1m.parquet",), "macro_series", required=False, value_columns=("CLOSE", "COR1M", "VALUE")),
    ContextSeriesSpec("hy_oas", "hy_oas.csv", ("hy_oas.parquet",), "macro_series", required=True, value_columns=("BAMLH0A0HYM2", "CLOSE", "VALUE")),
    ContextSeriesSpec("baa10y", "baa10y.csv", ("baa10y.parquet",), "macro_series", required=False, value_columns=("BAA10Y", "CLOSE", "VALUE")),
    ContextSeriesSpec("vxn_market", "tv_vxn.parquet", ("vxn.parquet", "vxn.csv"), "ohlcv_bars", required=True, value_columns=("CLOSE", "VXN", "VALUE"), peer_instrument="VXN"),
    ContextSeriesSpec("es", "tv_es.parquet", ("es.parquet", "es.csv"), "peer_futures", required=True, peer_instrument="ES"),
    ContextSeriesSpec("ym", "tv_ym.parquet", ("ym.parquet", "ym.csv"), "peer_futures", required=True, peer_instrument="YM"),
    ContextSeriesSpec("rty", "tv_rty.parquet", ("rty.parquet", "rty.csv"), "peer_futures", required=False, peer_instrument="RTY"),
    ContextSeriesSpec("us10y", "tv_us10y.parquet", ("us10y.parquet", "us10y.csv"), "ohlcv_bars", required=True, value_columns=("CLOSE", "US10Y", "DGS10", "VALUE"), peer_instrument="US10Y"),
    ContextSeriesSpec("us02y", "tv_us02y.parquet", ("us02y.parquet", "us02y.csv"), "ohlcv_bars", required=True, value_columns=("CLOSE", "US02Y", "DGS2", "VALUE"), peer_instrument="US02Y"),
    # Phase-2 Wave 1A optional macro liquidity & breadth/semiconductor series
    ContextSeriesSpec("fed_walcl", "fed_walcl.csv", ("fed_walcl.parquet", "walcl.csv"), "macro_series", required=False, value_columns=("WALCL", "CLOSE", "VALUE")),
    ContextSeriesSpec("fed_tga", "fed_tga.csv", ("fed_tga.parquet", "wtregen.csv"), "macro_series", required=False, value_columns=("WTREGEN", "CLOSE", "VALUE")),
    ContextSeriesSpec("fed_rrp", "fed_rrp.csv", ("fed_rrp.parquet", "rrpontsyd.csv"), "macro_series", required=False, value_columns=("RRPONTSYD", "CLOSE", "VALUE")),
    ContextSeriesSpec("ndx_equal", "tv_ndxe.parquet", ("ndxe.parquet", "ndxe.csv", "qqqe.parquet", "qqqe.csv"), "ohlcv_bars", required=False, peer_instrument="NDXE"),
    ContextSeriesSpec("ndx_cap", "tv_ndx.parquet", ("ndx.parquet", "ndx.csv", "qqq.parquet", "qqq.csv"), "ohlcv_bars", required=False, peer_instrument="NDX"),
    ContextSeriesSpec("semi_lead", "tv_sox.parquet", ("sox.parquet", "sox.csv", "smh.parquet", "smh.csv"), "ohlcv_bars", required=False, peer_instrument="SOX"),
)

INTRADAY_SUMMARY_COLUMNS: tuple[str, ...] = (
    "date",
    "overnight_ret",
    "rth_ret",
    "first30m_ret",
    "last60m_ret",
    "ofi_ratio",
    "volume_imbalance",
    "available_at",
)

DEALER_FLOW_COLUMNS: tuple[str, ...] = (
    "date",
    "net_gex",
    "gex_sign",
    "zero_dte_skew",
    "dealer_vanna",
    "available_at",
)

CONTEXT_SPECS_BY_KEY: dict[str, ContextSeriesSpec] = {spec.key: spec for spec in DOMAIN_CONTEXT_SPECS}
CONTEXT_SPECS_BY_STORAGE_FILE: dict[str, ContextSeriesSpec] = {
    spec.storage_filename: spec for spec in DOMAIN_CONTEXT_SPECS
}


@dataclass(frozen=True)
class BarFetchResult:
    """Normalized daily OHLCV bars plus provider session metadata and audit provenance."""

    bars: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContextFetchResult:
    """Normalized context series payload ready for immutable snapshot persistence."""

    key: str
    storage_filename: str
    bars: pd.DataFrame | None = None
    raw_bytes: bytes | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SessionCalendarPort(Protocol):
    """Port resolving trading sessions and UTC close timestamps for a date window."""

    def sessions(self, start: date, end: date) -> dict[int, tuple[date, datetime]]:
        """Map session opening epoch seconds -> ``(trading_date, session_close_utc)``."""
        ...


@runtime_checkable
class MarketDataProvider(Protocol):
    """Port for fetching primary and peer daily OHLCV bars (continuous or dated contracts)."""

    name: str
    supports_dated_contracts: bool

    def resolve_symbol(self, spec: InstrumentSpec) -> str:
        """Translate a vendor-neutral ``InstrumentSpec`` into provider symbol notation."""
        ...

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
        """Fetch canonical daily OHLCV bars in ``[start, end]``."""
        ...

    def calendar(self, metadata: dict[str, Any] | None = None) -> SessionCalendarPort:
        """Return a ``SessionCalendarPort`` for the fetched instrument."""
        ...


@runtime_checkable
class ContextDataProvider(Protocol):
    """Port for fetching cross-market volatility, credit, yield, and peer-index series."""

    name: str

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
        """Fetch one cross-market context series in canonical storage format."""
        ...


@runtime_checkable
class IntradayMicrostructureProvider(Protocol):
    """Optional Phase-3 port for daily aggregated intraday microstructure summaries."""

    name: str

    def fetch_intraday_summary(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        work_dir: Path,
    ) -> pd.DataFrame:
        """Fetch canonical columns:
        ``date, overnight_ret, rth_ret, first30m_ret, last60m_ret, ofi_ratio, volume_imbalance, available_at``.
        """
        ...


@runtime_checkable
class OptionsDealerFlowProvider(Protocol):
    """Optional Phase-3 port for daily options dealer positioning / gamma exposure summaries."""

    name: str

    def fetch_dealer_flow(
        self,
        spec: InstrumentSpec,
        start: str,
        end: str,
        work_dir: Path,
    ) -> pd.DataFrame:
        """Fetch canonical columns:
        ``date, net_gex, gex_sign, zero_dte_skew, dealer_vanna, available_at``.
        """
        ...
