"""Decoupled hexagonal profitability simulation & paper-portfolio domain package.

Architecture boundary:
- ``violet_nas_preview_gen.wave`` prediction models MUST NEVER import from ``sim``.
- ``sim`` consumes standardized ``SignalSnapshot`` and ``BarObservation`` DTOs via
  ``ports.py`` so offline historical backtests, daily append-only paper accounts,
  and future live brokerage adapters share identical sizing and risk contracts.
"""

from __future__ import annotations

from .ports import (
    AccountState,
    BarLegs,
    BarObservation,
    COST_STRESS_MULTIPLIERS,
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_PROFILES,
    ExecutionVenuePort,
    InstrumentProfile,
    MNQ_MICRO_FUTURES,
    PROFILES_BY_KEY,
    PositionSizingPolicy,
    QQQ_NORMALIZED_1X,
    STRATEGY_A_LONG_SHIELD,
    STRATEGY_B_VOL_CTA,
    STRATEGY_BENCHMARK_BH,
    STRATEGY_C_CARD_DISCIPLINE,
    STRATEGY_META,
    STRATEGY_ORDER,
    SignalSnapshot,
    StepFillResult,
    TargetOrder,
    compute_roll_free_bar_legs,
)

__all__ = [
    "AccountState",
    "BarLegs",
    "BarObservation",
    "COST_STRESS_MULTIPLIERS",
    "DEFAULT_INITIAL_CAPITAL",
    "DEFAULT_PROFILES",
    "ExecutionVenuePort",
    "InstrumentProfile",
    "MNQ_MICRO_FUTURES",
    "PROFILES_BY_KEY",
    "PositionSizingPolicy",
    "QQQ_NORMALIZED_1X",
    "STRATEGY_A_LONG_SHIELD",
    "STRATEGY_B_VOL_CTA",
    "STRATEGY_BENCHMARK_BH",
    "STRATEGY_C_CARD_DISCIPLINE",
    "STRATEGY_META",
    "STRATEGY_ORDER",
    "SignalSnapshot",
    "StepFillResult",
    "TargetOrder",
    "compute_roll_free_bar_legs",
]
