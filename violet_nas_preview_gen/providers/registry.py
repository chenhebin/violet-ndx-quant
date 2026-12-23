"""Dependency-Injection (IoC) registry resolving named or custom provider bundles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .adapters import (
    LocalDirectoryContextAdapter,
    LocalDirectoryMarketAdapter,
    PublicMacroContextAdapter,
    TradingViewMarketAdapter,
)
from .ports import ContextDataProvider, MarketDataProvider


@dataclass(frozen=True)
class ProviderBundle:
    """Paired ``MarketDataProvider`` and ``ContextDataProvider`` injected into sync pipelines."""

    market: MarketDataProvider
    context: ContextDataProvider


ProviderFactory = Callable[..., ProviderBundle]


class ProviderRegistry:
    """Extensible IoC registry mapping provider names to ``ProviderBundle`` factories."""

    def __init__(self) -> None:
        self._factories: dict[str, ProviderFactory] = {}

    def register(self, name: str, factory: ProviderFactory, *, aliases: tuple[str, ...] = ()) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("Provider name must be non-empty")
        self._factories[key] = factory
        for alias in aliases:
            a_key = alias.strip().lower()
            if a_key:
                self._factories[a_key] = factory

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def create(self, name: str, **options: Any) -> ProviderBundle:
        key = name.strip().lower()
        if key not in self._factories:
            raise ValueError(
                f"Unknown data provider {name!r}. Registered providers: {', '.join(self.names())}"
            )
        return self._factories[key](**options)


def _build_default_tradingview_bundle(**_options: Any) -> ProviderBundle:
    mkt = TradingViewMarketAdapter()
    ctx = PublicMacroContextAdapter(market_provider=mkt)
    return ProviderBundle(market=mkt, context=ctx)


def _build_local_directory_bundle(
    *,
    provider_dir: Path | str | None = None,
    **options: Any,
) -> ProviderBundle:
    if provider_dir is None:
        raise ValueError(
            "Provider 'local' requires 'provider_dir' (--provider-dir /path/to/data_folder)"
        )
    mkt = LocalDirectoryMarketAdapter(
        provider_dir,
        mapping=options.get("bar_mapping"),
        calendar=options.get("calendar"),
    )
    ctx = LocalDirectoryContextAdapter(
        provider_dir,
        bar_mapping=options.get("bar_mapping"),
        series_mapping=options.get("series_mapping"),
        calendar=options.get("calendar"),
    )
    return ProviderBundle(market=mkt, context=ctx)


DEFAULT_PROVIDER_REGISTRY = ProviderRegistry()
DEFAULT_PROVIDER_REGISTRY.register(
    "tradingview",
    _build_default_tradingview_bundle,
    aliases=("default", "tv"),
)
DEFAULT_PROVIDER_REGISTRY.register(
    "local",
    _build_local_directory_bundle,
    aliases=("directory", "csv", "parquet", "file"),
)


def resolve_providers(
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    *,
    context_provider: ContextDataProvider | None = None,
    provider_dir: Path | str | None = None,
    registry: ProviderRegistry = DEFAULT_PROVIDER_REGISTRY,
    **options: Any,
) -> ProviderBundle:
    """Resolve CLI flags or injected objects into a ready-to-use ``ProviderBundle``."""
    if isinstance(provider, ProviderBundle):
        return (
            ProviderBundle(market=provider.market, context=context_provider)
            if context_provider is not None
            else provider
        )
    if provider is not None and not isinstance(provider, str):
        # Caller directly injected a MarketDataProvider instance
        mkt = provider
        ctx = context_provider or PublicMacroContextAdapter(market_provider=mkt)
        return ProviderBundle(market=mkt, context=ctx)

    name = (provider or ("local" if provider_dir is not None else "tradingview")).strip().lower()
    bundle = registry.create(name, provider_dir=provider_dir, **options)
    if context_provider is not None:
        return ProviderBundle(market=bundle.market, context=context_provider)
    return bundle


def resolve_market_provider(
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    *,
    provider_dir: Path | str | None = None,
    registry: ProviderRegistry = DEFAULT_PROVIDER_REGISTRY,
) -> MarketDataProvider:
    return resolve_providers(provider, provider_dir=provider_dir, registry=registry).market


def resolve_context_provider(
    provider: str | ProviderBundle | ContextDataProvider | None = None,
    *,
    market_provider: MarketDataProvider | None = None,
    provider_dir: Path | str | None = None,
    registry: ProviderRegistry = DEFAULT_PROVIDER_REGISTRY,
) -> ContextDataProvider:
    if isinstance(provider, ProviderBundle):
        return provider.context
    if provider is not None and not isinstance(provider, str):
        return provider
    if provider is None and provider_dir is None:
        return PublicMacroContextAdapter(market_provider=market_provider)
    name = (provider or "local").strip().lower()
    return registry.create(name, provider_dir=provider_dir).context
