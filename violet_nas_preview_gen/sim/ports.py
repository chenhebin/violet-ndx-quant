"""Hexagonal ports, immutable DTOs, instrument profiles, and roll-free bar math.

This module intentionally uses ONLY the Python standard library and has zero imports
from ``violet_nas_preview_gen.wave``, ``cli.py``, or UI renderers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Protocol, runtime_checkable

DEFAULT_INITIAL_CAPITAL: float = 100_000.0
COST_STRESS_MULTIPLIERS: tuple[float, ...] = (1.0, 2.0, 3.0)

STRATEGY_A_LONG_SHIELD = "long_only_risk_managed"
STRATEGY_B_VOL_CTA = "vol_target_cta"
STRATEGY_C_CARD_DISCIPLINE = "card_discipline"
STRATEGY_BENCHMARK_BH = "benchmark_bh"

STRATEGY_ORDER: tuple[str, ...] = (
    STRATEGY_A_LONG_SHIELD,
    STRATEGY_B_VOL_CTA,
    STRATEGY_C_CARD_DISCIPLINE,
    STRATEGY_BENCHMARK_BH,
)

STRATEGY_META: dict[str, dict[str, Any]] = {
    STRATEGY_A_LONG_SHIELD: {
        "id": STRATEGY_A_LONG_SHIELD,
        "label_zh": "方案 A · 顺势跟涨+破位防雷 ★",
        "short_zh": "方案A·顺势防雷",
        "featured": True,
        "allow_short": False,
        "color": "#34d399",
        "description_zh": "只买涨不买跌：平时顺着 1 周看涨信号拿仓位，遇到 1 日大跌警报就减到半仓躲大坑，止损线放在盘中防插针位外侧防被白白扫损。",
    },
    STRATEGY_B_VOL_CTA: {
        "id": STRATEGY_B_VOL_CTA,
        "label_zh": "方案 B · 按波动大小自动控仓",
        "short_zh": "方案B·按波动控仓",
        "featured": False,
        "allow_short": True,
        "color": "#38bdf8",
        "description_zh": "行情平稳时多拿、上蹿下跳时自动缩仓，明确看跌时可轻仓做空对冲，小幅波动忍住不动省手续费。",
    },
    STRATEGY_C_CARD_DISCIPLINE: {
        "id": STRATEGY_C_CARD_DISCIPLINE,
        "label_zh": "方案 C · 照着预测卡片档位做",
        "short_zh": "方案C·照卡片做",
        "featured": False,
        "allow_short": False,
        "color": "#fbbf24",
        "description_zh": "一比一照着预测卡片底部的「仓位与止损参考」执行（满仓 / 轻仓试多 / 半仓防雷 / 观望底仓 / 空仓休息）。",
    },
    STRATEGY_BENCHMARK_BH: {
        "id": STRATEGY_BENCHMARK_BH,
        "label_zh": "对照基准 · 一直满仓死拿不动",
        "short_zh": "对照·一直死拿",
        "featured": False,
        "allow_short": False,
        "color": "#94a3b8",
        "description_zh": "第一天开盘全仓买进后一直死拿不动（同样实扣买进费用和每季度期货换合约成本，用来检验模型到底有没有帮上忙）。",
    },
}


@dataclass(frozen=True)
class InstrumentProfile:
    """Execution venue & contract accounting specification."""

    key: str
    label_zh: str
    short_zh: str
    mode: Literal["normalized", "futures_contracts"]
    initial_capital: float = DEFAULT_INITIAL_CAPITAL
    point_value: float = 1.0
    tick_size: float = 0.01
    commission_bps: float = 0.4
    commission_per_contract: float = 0.85
    base_slippage_bps: float = 1.0
    base_slippage_ticks: float = 1.0
    roll_cost_bps: float = 1.5
    roll_ticks_per_contract: float = 2.0
    initial_margin_per_contract: float = 2_400.0
    maintenance_margin_per_contract: float = 2_180.0
    max_margin_utilization: float = 0.65
    max_long_weight: float = 1.0
    max_short_weight: float = 0.5

    @property
    def tick_value_usd(self) -> float:
        return float(self.point_value * self.tick_size)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


QQQ_NORMALIZED_1X = InstrumentProfile(
    key="qqq_1x",
    label_zh="普通1倍买指数 ($100k 无杠杆)",
    short_zh="普通1倍买指数",
    mode="normalized",
    initial_capital=DEFAULT_INITIAL_CAPITAL,
    point_value=1.0,
    tick_size=0.01,
    commission_bps=0.4,
    commission_per_contract=0.0,
    base_slippage_bps=1.0,
    base_slippage_ticks=0.0,
    roll_cost_bps=1.5,
    roll_ticks_per_contract=0.0,
    initial_margin_per_contract=0.0,
    maintenance_margin_per_contract=0.0,
    max_margin_utilization=1.0,
    max_long_weight=1.0,
    max_short_weight=0.5,
)

MNQ_MICRO_FUTURES = InstrumentProfile(
    key="mnq_futures",
    label_zh="微型纳指期货 MNQ ($2/点)",
    short_zh="MNQ 微型期货",
    mode="futures_contracts",
    initial_capital=DEFAULT_INITIAL_CAPITAL,
    point_value=2.0,
    tick_size=0.25,
    commission_bps=0.0,
    commission_per_contract=0.85,
    base_slippage_bps=0.0,
    base_slippage_ticks=1.0,
    roll_cost_bps=0.0,
    roll_ticks_per_contract=2.0,
    initial_margin_per_contract=2_400.0,
    maintenance_margin_per_contract=2_180.0,
    max_margin_utilization=0.65,
    max_long_weight=1.0,
    max_short_weight=0.5,
)

DEFAULT_PROFILES: tuple[InstrumentProfile, ...] = (QQQ_NORMALIZED_1X, MNQ_MICRO_FUTURES)
PROFILES_BY_KEY: dict[str, InstrumentProfile] = {p.key: p for p in DEFAULT_PROFILES}


@dataclass(frozen=True)
class SignalSnapshot:
    """Strictly causal end-of-day prediction snapshot emitted after ``date`` close."""

    date: str
    split: str
    anchor_close: float
    anchor_index_close: float
    realized_vol_20d: float
    h5_p_up: float
    h5_selective_action: str | None
    h5_meta_rank_tier: str | None
    h5_q10_price: float
    h5_q50_price: float
    h5_q90_price: float
    h5_path_low_q20_price: float | None
    h5_p_breach: float | None
    h5_breach_moderate_thr: float = 0.15
    h5_breach_elevated_thr: float = 0.30
    h5_dev_qualified: bool | None = True
    h5_holdout_verified: bool | None = True
    h5_conflict: bool = False
    h1_p_up: float = 0.5
    h1_p_breach: float | None = None
    h1_breach_moderate_thr: float = 0.15
    h1_breach_elevated_thr: float = 0.30
    h1_path_low_q20_price: float | None = None
    card_stance_code: str = "neutral_wait"
    radar_stage: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BarObservation:
    """Single daily OHLC + roll-free continuous index observation."""

    date: str
    open: float
    high: float
    low: float
    close: float
    index_open: float
    index_high: float
    index_low: float
    index_close: float
    roll: bool = False
    segment: int = 0
    contract: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TargetOrder:
    """Desired exposure and protective hard-stop emitted at ``signal_date`` close for next open."""

    signal_date: str
    strategy_id: str
    target_weight: float
    stop_return_from_signal_close: float | None = None
    stop_price_raw: float | None = None
    stance_label_zh: str = "观望"
    reason_zh: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AccountState:
    """Mark-to-market end-of-session virtual account state."""

    date: str
    equity_usd: float
    cash_usd: float
    weight: float
    contracts: int
    notional_usd: float
    margin_used_usd: float
    peak_equity_usd: float
    drawdown_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StepFillResult:
    """Audit record of executing one ``prev_bar -> next_bar`` session transition."""

    exec_date: str
    signal_date: str
    split: str
    strategy_id: str
    profile_key: str
    action: str
    exec_open_raw: float
    exec_close_raw: float
    prev_weight: float
    open_target_weight: float
    end_weight: float
    prev_contracts: int
    open_contracts: int
    end_contracts: int
    turnover_weight: float
    traded_contracts: int
    gross_pnl_usd: float
    commission_usd: float
    slippage_usd: float
    roll_cost_usd: float
    total_cost_usd: float
    net_pnl_usd: float
    net_return: float
    stop_triggered: bool
    gap_stop: bool
    stop_fill_price_raw: float | None
    margin_capped: bool
    rolled: bool
    state_after: AccountState
    note_zh: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BarLegs:
    """Roll-basis-free overnight and regular-session return & contract-point decomposition."""

    segment_break: bool
    rolled: bool
    prev_close_in_next_contract: float
    overnight_ret: float
    rth_ret: float
    full_close_to_close_ret: float
    low_ret_from_open: float
    high_ret_from_open: float
    overnight_points_raw: float
    rth_points_raw: float


def compute_roll_free_bar_legs(prev_bar: BarObservation, next_bar: BarObservation) -> BarLegs:
    """Decompose ``prev_bar`` Close -> ``next_bar`` Open -> ``next_bar`` Close without carry-roll jump.

    In ``continuous.parquet``, ``next_bar.open / prev_bar.close - 1`` on a quarterly roll day
    includes the new contract's carry basis (~+1.2%), which is NOT tradable PnL. Using
    ``index_open`` and ``index_close`` eliminates the roll basis jump identically for both
    normalized fractional weights and per-contract futures point accounting.
    """
    seg_break = (
        int(next_bar.segment) != int(prev_bar.segment)
        or not (math.isfinite(prev_bar.index_close) and prev_bar.index_close > 0.0)
        or not (math.isfinite(next_bar.index_open) and next_bar.index_open > 0.0)
        or not (math.isfinite(next_bar.index_close) and next_bar.index_close > 0.0)
        or not (math.isfinite(next_bar.open) and next_bar.open > 0.0)
    )
    if seg_break:
        rth_ret = (next_bar.close / next_bar.open - 1.0) if (next_bar.open > 0.0) else 0.0
        low_from_open = (next_bar.low / next_bar.open - 1.0) if (next_bar.open > 0.0) else 0.0
        high_from_open = (next_bar.high / next_bar.open - 1.0) if (next_bar.open > 0.0) else 0.0
        return BarLegs(
            segment_break=True,
            rolled=False,
            prev_close_in_next_contract=float(next_bar.open),
            overnight_ret=0.0,
            rth_ret=float(rth_ret),
            full_close_to_close_ret=float(rth_ret),
            low_ret_from_open=float(low_from_open),
            high_ret_from_open=float(high_from_open),
            overnight_points_raw=0.0,
            rth_points_raw=float(next_bar.close - next_bar.open),
        )

    scale_next = float(next_bar.open) / float(next_bar.index_open)
    prev_close_equiv = float(prev_bar.index_close) * scale_next
    ov_ret = float(next_bar.index_open) / float(prev_bar.index_close) - 1.0
    rth_ret = float(next_bar.index_close) / float(next_bar.index_open) - 1.0
    full_ret = float(next_bar.index_close) / float(prev_bar.index_close) - 1.0
    low_from_open = float(next_bar.index_low) / float(next_bar.index_open) - 1.0
    high_from_open = float(next_bar.index_high) / float(next_bar.index_open) - 1.0
    ov_pts = float(next_bar.open) - prev_close_equiv
    rth_pts = float(next_bar.close) - float(next_bar.open)
    return BarLegs(
        segment_break=False,
        rolled=bool(next_bar.roll),
        prev_close_in_next_contract=float(prev_close_equiv),
        overnight_ret=float(ov_ret),
        rth_ret=float(rth_ret),
        full_close_to_close_ret=float(full_ret),
        low_ret_from_open=float(low_from_open),
        high_ret_from_open=float(high_from_open),
        overnight_points_raw=float(ov_pts),
        rth_points_raw=float(rth_pts),
    )


@runtime_checkable
class PositionSizingPolicy(Protocol):
    """Port converting a standardized causal ``SignalSnapshot`` into a next-open ``TargetOrder``."""

    strategy_id: str
    label_zh: str

    def decide(
        self,
        signal: SignalSnapshot,
        prev_state: AccountState,
        profile: InstrumentProfile,
    ) -> TargetOrder:
        """Compute target exposure weight and hard-stop price for session t+1."""


@runtime_checkable
class ExecutionVenuePort(Protocol):
    """Hexagonal execution adapter port (offline bar simulator today; live broker API tomorrow)."""

    def initial_state(self, date: str, profile: InstrumentProfile) -> AccountState:
        """Create a flat initial ``$100,000`` account state prior to the first bar."""

    def step(
        self,
        prev_state: AccountState,
        prev_bar: BarObservation,
        next_bar: BarObservation,
        order: TargetOrder,
        profile: InstrumentProfile,
        *,
        realized_vol_20d: float = 0.20,
        cost_multiplier: float = 1.0,
        split: str = "holdout",
    ) -> StepFillResult:
        """Execute ``order`` at ``next_bar`` Open, enforce intraday/gap stops & margins, and mark to Close."""
