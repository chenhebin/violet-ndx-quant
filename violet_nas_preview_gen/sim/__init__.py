"""Decoupled hexagonal profitability simulation & paper-portfolio domain package.

Architecture boundary:
- ``violet_nas_preview_gen.wave`` prediction models MUST NEVER import from ``sim``.
- ``sim`` consumes standardized ``SignalSnapshot`` and ``BarObservation`` DTOs via
  ``ports.py`` so offline historical backtests, daily append-only paper accounts,
  and future live brokerage adapters share identical sizing and risk contracts.
"""

from __future__ import annotations

from .execution import NextOpenBarSimVenue
from .html_report import (
    render_embedded_sim_iframe_host,
    render_sim_header_pill,
    render_sim_workbench_section,
    render_standalone_sim_html,
)
from .metrics import (
    compute_yearly_attribution,
    downsample_strategy_curves,
    evaluate_custom_range_from_summary,
    evaluate_simulation_grid,
    simulate_policy_series,
    summarize_fills,
)
from .paper_ledger import (
    PAPER_PORTFOLIO_FILENAME,
    PAPER_PORTFOLIO_LEDGER_SCHEMA,
    PAPER_PORTFOLIO_SUMMARY_SCHEMA,
    load_paper_ledger_entries,
    reconcile_and_stage_paper_portfolio,
)
from .policies import (
    BenchmarkBuyAndHoldPolicy,
    CardDisciplinePolicy,
    LongOnlyRiskManagedPolicy,
    VolTargetCtaPolicy,
    build_default_policies,
)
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
from .study_runner import (
    SIM_CACHE_FILENAME,
    build_bar_observations,
    build_signal_snapshot_from_forecast_payload,
    build_signals_from_study_tables,
    compute_causal_realized_vol_20d,
    derive_card_stance_code,
    render_sim_terminal_report,
    resolve_study_directory,
    run_historical_simulation,
    sim_code_digest,
)
from .workbench import (
    generate_sim_workbench,
    prune_wave_sims,
)

__all__ = [
    "AccountState",
    "BarLegs",
    "BarObservation",
    "BenchmarkBuyAndHoldPolicy",
    "COST_STRESS_MULTIPLIERS",
    "CardDisciplinePolicy",
    "DEFAULT_INITIAL_CAPITAL",
    "DEFAULT_PROFILES",
    "ExecutionVenuePort",
    "InstrumentProfile",
    "LongOnlyRiskManagedPolicy",
    "MNQ_MICRO_FUTURES",
    "NextOpenBarSimVenue",
    "PAPER_PORTFOLIO_FILENAME",
    "PAPER_PORTFOLIO_LEDGER_SCHEMA",
    "PAPER_PORTFOLIO_SUMMARY_SCHEMA",
    "PROFILES_BY_KEY",
    "PositionSizingPolicy",
    "QQQ_NORMALIZED_1X",
    "SIM_CACHE_FILENAME",
    "STRATEGY_A_LONG_SHIELD",
    "STRATEGY_B_VOL_CTA",
    "STRATEGY_BENCHMARK_BH",
    "STRATEGY_C_CARD_DISCIPLINE",
    "STRATEGY_META",
    "STRATEGY_ORDER",
    "SignalSnapshot",
    "StepFillResult",
    "TargetOrder",
    "VolTargetCtaPolicy",
    "build_bar_observations",
    "build_default_policies",
    "build_signal_snapshot_from_forecast_payload",
    "build_signals_from_study_tables",
    "compute_causal_realized_vol_20d",
    "compute_roll_free_bar_legs",
    "compute_yearly_attribution",
    "derive_card_stance_code",
    "downsample_strategy_curves",
    "evaluate_custom_range_from_summary",
    "evaluate_simulation_grid",
    "generate_sim_workbench",
    "load_paper_ledger_entries",
    "prune_wave_sims",
    "reconcile_and_stage_paper_portfolio",
    "render_embedded_sim_iframe_host",
    "render_sim_header_pill",
    "render_sim_terminal_report",
    "render_sim_workbench_section",
    "render_standalone_sim_html",
    "resolve_study_directory",
    "run_historical_simulation",
    "sim_code_digest",
    "simulate_policy_series",
    "summarize_fills",
]
