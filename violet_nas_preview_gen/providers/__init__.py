"""Pluggable data-source Ports, Format Converters, Concrete Adapters, and IoC Registry."""

from .adapters import (
    CallbackContextAdapter,
    CallbackMarketAdapter,
    DEFAULT_PUBLIC_CSV_URLS,
    DEFAULT_TV_INSTRUMENT_MAP,
    LocalDirectoryContextAdapter,
    LocalDirectoryMarketAdapter,
    PublicMacroContextAdapter,
    TradingViewMarketAdapter,
)
from .calendar import (
    ProviderMetadataCalendar,
    RuleBasedCmeCalendar,
    cme_equity_full_close_holidays,
    resolve_session_calendar,
)
from .converters import (
    BarColumnMapping,
    BarFrameConverter,
    SeriesColumnMapping,
    SeriesFrameConverter,
)
from .ports import (
    BarFetchResult,
    CONTEXT_SPECS_BY_KEY,
    CONTEXT_SPECS_BY_STORAGE_FILE,
    ContextDataProvider,
    ContextFetchResult,
    ContextSeriesSpec,
    DOMAIN_CONTEXT_SPECS,
    InstrumentSpec,
    MarketDataProvider,
    SessionCalendarPort,
)
from .registry import (
    DEFAULT_PROVIDER_REGISTRY,
    ProviderBundle,
    ProviderRegistry,
    resolve_context_provider,
    resolve_market_provider,
    resolve_providers,
)

__all__ = [
    "BarColumnMapping",
    "BarFetchResult",
    "BarFrameConverter",
    "CONTEXT_SPECS_BY_KEY",
    "CONTEXT_SPECS_BY_STORAGE_FILE",
    "CallbackContextAdapter",
    "CallbackMarketAdapter",
    "ContextDataProvider",
    "ContextFetchResult",
    "ContextSeriesSpec",
    "DEFAULT_PROVIDER_REGISTRY",
    "DEFAULT_PUBLIC_CSV_URLS",
    "DEFAULT_TV_INSTRUMENT_MAP",
    "DOMAIN_CONTEXT_SPECS",
    "InstrumentSpec",
    "LocalDirectoryContextAdapter",
    "LocalDirectoryMarketAdapter",
    "MarketDataProvider",
    "ProviderBundle",
    "ProviderMetadataCalendar",
    "ProviderRegistry",
    "PublicMacroContextAdapter",
    "RuleBasedCmeCalendar",
    "SeriesColumnMapping",
    "SeriesFrameConverter",
    "SessionCalendarPort",
    "TradingViewMarketAdapter",
    "cme_equity_full_close_holidays",
    "resolve_context_provider",
    "resolve_market_provider",
    "resolve_providers",
    "resolve_session_calendar",
]
