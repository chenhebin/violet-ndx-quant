"""Causal series runner, institutional KPI metrics, yearly attribution, and curve downsampling.

Architectural boundary:
- Imports ONLY standard library and sibling ``violet_nas_preview_gen.sim.*`` modules.
- Zero imports from ``violet_nas_preview_gen.wave`` or ``violet_nas_preview_gen.cli``.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

from violet_nas_preview_gen.sim.execution import NextOpenBarSimVenue
from violet_nas_preview_gen.sim.policies import build_default_policies
from violet_nas_preview_gen.sim.ports import (
    AccountState,
    BarObservation,
    COST_STRESS_MULTIPLIERS,
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_PROFILES,
    ExecutionVenuePort,
    InstrumentProfile,
    PositionSizingPolicy,
    STRATEGY_A_LONG_SHIELD,
    STRATEGY_BENCHMARK_BH,
    STRATEGY_META,
    STRATEGY_ORDER,
    SignalSnapshot,
    StepFillResult,
)

_SESSIONS_PER_YEAR: float = 252.0
_REGIME_FOCUS_YEARS: frozenset[str] = frozenset({"2008", "2020", "2022", "2025", "2026"})


def _safe_float(value: float, default: float = 0.0, ndigits: int | None = None) -> float:
    if not math.isfinite(value):
        return float(default)
    out = float(value)
    if ndigits is not None:
        return round(out, ndigits)
    return out


def _annualized_sharpe(returns: Sequence[float]) -> float:
    n = len(returns)
    if n <= 1:
        return 0.0
    mean_r = sum(returns) / n
    var = sum((r - mean_r) ** 2 for r in returns) / (n - 1)
    std = math.sqrt(max(0.0, var))
    if std <= 1e-12:
        return 0.0
    return _safe_float((mean_r / std) * math.sqrt(_SESSIONS_PER_YEAR))


def simulate_policy_series(
    signals: Sequence[SignalSnapshot],
    bars_by_date: Mapping[str, BarObservation],
    ordered_bar_dates: Sequence[str],
    policy: PositionSizingPolicy,
    venue: ExecutionVenuePort,
    profile: InstrumentProfile,
    *,
    cost_multiplier: float = 1.0,
) -> list[StepFillResult]:
    """Run a strictly causal simulation of ``policy`` over ``signals`` starting fresh at initial capital."""
    date_to_idx = {d: i for i, d in enumerate(ordered_bar_dates)}
    state: AccountState | None = None
    fills: list[StepFillResult] = []

    for sig in signals:
        idx = date_to_idx.get(sig.date)
        if idx is None or idx + 1 >= len(ordered_bar_dates):
            continue
        prev_bar = bars_by_date.get(ordered_bar_dates[idx])
        next_bar = bars_by_date.get(ordered_bar_dates[idx + 1])
        if prev_bar is None or next_bar is None:
            continue
        if state is None:
            state = venue.initial_state(prev_bar.date, profile)
        order = policy.decide(sig, state, profile)
        fill = venue.step(
            state,
            prev_bar,
            next_bar,
            order,
            profile,
            realized_vol_20d=sig.realized_vol_20d,
            cost_multiplier=cost_multiplier,
            split=sig.split,
        )
        fills.append(fill)
        state = fill.state_after

    return fills


def summarize_fills(
    fills: Sequence[StepFillResult],
    *,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    benchmark_cagr: float | None = None,
) -> dict[str, Any]:
    """Compute exact, finite, JSON-safe institutional metrics over a ``StepFillResult`` series."""
    init_cap = float(initial_capital)
    n = len(fills)
    if n == 0:
        active_cagr = (
            _safe_float(0.0 - float(benchmark_cagr))
            if (benchmark_cagr is not None and math.isfinite(benchmark_cagr))
            else 0.0
        )
        return {
            "ending_equity_usd": _safe_float(init_cap, ndigits=2),
            "net_profit_usd": 0.0,
            "total_return": 0.0,
            "cagr": 0.0,
            "active_cagr_vs_bh": _safe_float(active_cagr, ndigits=6),
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "max_underwater_days": 0,
            "annual_turnover": 0.0,
            "total_costs_usd": 0.0,
            "commission_usd": 0.0,
            "slippage_usd": 0.0,
            "roll_cost_usd": 0.0,
            "cost_drag_pct": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "stop_triggers": 0,
            "gap_stops": 0,
            "margin_caps": 0,
            "avg_exposure": 0.0,
        }

    ending_equity = float(fills[-1].state_after.equity_usd)
    net_profit = ending_equity - init_cap
    total_return = (ending_equity / init_cap - 1.0) if init_cap > 0.0 else 0.0

    years = n / _SESSIONS_PER_YEAR
    if init_cap <= 0.0 or ending_equity <= 0.0:
        cagr = -1.0
    else:
        log_growth = math.log(ending_equity / init_cap) / years
        if log_growth > 50.0:
            cagr = math.expm1(50.0)
        elif log_growth < -50.0:
            cagr = -1.0
        else:
            cagr = math.expm1(log_growth)

    cagr_r = _safe_float(cagr, ndigits=6)
    active_cagr = (
        cagr_r - _safe_float(float(benchmark_cagr), ndigits=6)
        if (benchmark_cagr is not None and math.isfinite(benchmark_cagr))
        else 0.0
    )

    rets = [float(f.net_return) for f in fills]
    mean_ret = sum(rets) / n
    sharpe = _annualized_sharpe(rets)

    downside_dev = math.sqrt(sum(min(0.0, r) ** 2 for r in rets) / n)
    sortino = (
        (mean_ret / downside_dev) * math.sqrt(_SESSIONS_PER_YEAR)
        if downside_dev > 1e-12
        else 0.0
    )

    peak = init_cap
    max_dd = 0.0
    cur_uw = 0
    max_uw = 0
    for f in fills:
        eq = float(f.state_after.equity_usd)
        if eq >= peak:
            peak = eq
            cur_uw = 0
        else:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw
            dd = (eq / peak - 1.0) if peak > 0.0 else 0.0
            if dd < max_dd:
                max_dd = dd

    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
    annual_turnover = sum(float(f.turnover_weight) for f in fills) * (_SESSIONS_PER_YEAR / n)

    commission_usd = sum(float(f.commission_usd) for f in fills)
    slippage_usd = sum(float(f.slippage_usd) for f in fills)
    roll_cost_usd = sum(float(f.roll_cost_usd) for f in fills)
    total_costs_usd = sum(float(f.total_cost_usd) for f in fills)
    cost_drag_pct = (total_costs_usd / init_cap) if init_cap > 0.0 else 0.0

    pos_pnl = sum(float(f.net_pnl_usd) for f in fills if f.net_pnl_usd > 0.0)
    neg_pnl = sum(-float(f.net_pnl_usd) for f in fills if f.net_pnl_usd < 0.0)
    if neg_pnl > 1e-12:
        profit_factor = pos_pnl / neg_pnl
    elif pos_pnl > 1e-12:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    active_fills = [f for f in fills if abs(f.net_pnl_usd) > 1e-12]
    win_rate = (
        sum(1 for f in active_fills if f.net_pnl_usd > 0.0) / len(active_fills)
        if active_fills
        else 0.0
    )

    stop_triggers = sum(1 for f in fills if f.stop_triggered)
    gap_stops = sum(1 for f in fills if f.gap_stop)
    margin_caps = sum(1 for f in fills if f.margin_capped)
    avg_exposure = sum(abs(float(f.open_target_weight)) for f in fills) / n

    return {
        "ending_equity_usd": _safe_float(ending_equity, ndigits=2),
        "net_profit_usd": _safe_float(net_profit, ndigits=2),
        "total_return": _safe_float(total_return, ndigits=6),
        "cagr": _safe_float(cagr, ndigits=6),
        "active_cagr_vs_bh": _safe_float(active_cagr, ndigits=6),
        "sharpe": _safe_float(sharpe, ndigits=4),
        "sortino": _safe_float(sortino, ndigits=4),
        "max_drawdown": _safe_float(min(0.0, max_dd), ndigits=6),
        "calmar": _safe_float(calmar, ndigits=4),
        "max_underwater_days": int(max_uw),
        "annual_turnover": _safe_float(annual_turnover, ndigits=4),
        "total_costs_usd": _safe_float(total_costs_usd, ndigits=2),
        "commission_usd": _safe_float(commission_usd, ndigits=2),
        "slippage_usd": _safe_float(slippage_usd, ndigits=2),
        "roll_cost_usd": _safe_float(roll_cost_usd, ndigits=2),
        "cost_drag_pct": _safe_float(cost_drag_pct, ndigits=6),
        "profit_factor": _safe_float(profit_factor, ndigits=4),
        "win_rate": _safe_float(win_rate, ndigits=4),
        "stop_triggers": int(stop_triggers),
        "gap_stops": int(gap_stops),
        "margin_caps": int(margin_caps),
        "avg_exposure": _safe_float(avg_exposure, ndigits=4),
    }


def compute_yearly_attribution(
    fills_by_strategy: Mapping[str, Sequence[StepFillResult]],
) -> list[dict[str, Any]]:
    """Aggregate return, max drawdown, and Sharpe per calendar year across all strategies."""
    years_set: set[str] = set()
    by_strat_year: dict[str, dict[str, list[StepFillResult]]] = {}

    for sid, strat_fills in fills_by_strategy.items():
        buckets: dict[str, list[StepFillResult]] = {}
        for f in strat_fills:
            yr = str(f.exec_date)[:4]
            years_set.add(yr)
            buckets.setdefault(yr, []).append(f)
        by_strat_year[sid] = buckets

    rows: list[dict[str, Any]] = []
    for yr in sorted(years_set):
        strat_payload: dict[str, dict[str, float]] = {}
        max_sessions = 0
        for sid in fills_by_strategy:
            yr_fills = by_strat_year[sid].get(yr, [])
            if len(yr_fills) > max_sessions:
                max_sessions = len(yr_fills)

            eq_rel = 1.0
            peak_rel = 1.0
            max_dd_yr = 0.0
            rets_yr: list[float] = []
            for f in yr_fills:
                r = float(f.net_return)
                rets_yr.append(r)
                eq_rel *= 1.0 + r
                if eq_rel > peak_rel:
                    peak_rel = eq_rel
                dd = (eq_rel / peak_rel - 1.0) if peak_rel > 0.0 else 0.0
                if dd < max_dd_yr:
                    max_dd_yr = dd

            yr_return = eq_rel - 1.0 if yr_fills else 0.0
            yr_sharpe = _annualized_sharpe(rets_yr)
            strat_payload[sid] = {
                "return": _safe_float(yr_return, ndigits=6),
                "max_drawdown": _safe_float(min(0.0, max_dd_yr), ndigits=6),
                "sharpe": _safe_float(yr_sharpe, ndigits=4),
            }

        rows.append(
            {
                "year": yr,
                "sessions": int(max_sessions),
                "is_regime_focus": yr in _REGIME_FOCUS_YEARS,
                "strategies": strat_payload,
            }
        )

    return rows


def downsample_strategy_curves(
    fills_by_strategy: Mapping[str, Sequence[StepFillResult]],
    *,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    max_points: int = 280,
) -> dict[str, Any]:
    """Downsample aligned equity, drawdown, and exposure curves while preserving exact MaxDD troughs."""
    sids = list(fills_by_strategy.keys())
    if not sids:
        return {"dates": [], "strategies": {}}

    ref_sid = next((sid for sid in sids if fills_by_strategy[sid]), None)
    if ref_sid is None:
        return {
            "dates": [],
            "strategies": {sid: {"equity": [], "drawdown": [], "exposure": []} for sid in sids},
        }

    ref_fills = fills_by_strategy[ref_sid]
    init_cap = float(initial_capital)
    full_dates = [str(ref_fills[0].signal_date)] + [str(f.exec_date) for f in ref_fills]
    n_total = len(full_dates)

    full_equity: dict[str, list[float]] = {}
    full_drawdown: dict[str, list[float]] = {}
    full_exposure: dict[str, list[float]] = {}
    trough_indices: set[int] = set()

    for sid in sids:
        s_fills = fills_by_strategy[sid]
        eq_list = [init_cap]
        dd_list = [0.0]
        exp_list = [0.0]
        min_dd = 0.0
        min_dd_idx = 0
        for step_idx, f in enumerate(s_fills, start=1):
            eq_val = float(f.state_after.equity_usd)
            dd_val = min(0.0, float(f.state_after.drawdown_pct))
            exp_val = float(f.state_after.weight)
            eq_list.append(eq_val)
            dd_list.append(dd_val)
            exp_list.append(exp_val)
            if dd_val < min_dd:
                min_dd = dd_val
                min_dd_idx = step_idx
        while len(eq_list) < n_total:
            eq_list.append(eq_list[-1])
            dd_list.append(dd_list[-1])
            exp_list.append(exp_list[-1])
        full_equity[sid] = eq_list[:n_total]
        full_drawdown[sid] = dd_list[:n_total]
        full_exposure[sid] = exp_list[:n_total]
        trough_indices.add(min_dd_idx)

    budget = max(2, int(max_points))
    if n_total <= budget:
        selected_indices = list(range(n_total))
    else:
        pinned: set[int] = {0, n_total - 1}
        for idx in sorted(trough_indices):
            if len(pinned) < budget:
                pinned.add(idx)

        selected: set[int] = set(pinned)
        remaining = budget - len(selected)
        if remaining > 0 and n_total > 2:
            primary_eq = full_equity[ref_sid]
            num_buckets = max(1, remaining // 2)
            interior_span = n_total - 2
            bucket_candidates: list[int] = []
            for b in range(num_buckets):
                start = 1 + (b * interior_span) // num_buckets
                end = 1 + ((b + 1) * interior_span) // num_buckets
                if start >= end:
                    continue
                min_idx = min(range(start, end), key=lambda i: primary_eq[i])
                max_idx = max(range(start, end), key=lambda i: primary_eq[i])
                if min_idx <= max_idx:
                    bucket_candidates.append(min_idx)
                    if max_idx != min_idx:
                        bucket_candidates.append(max_idx)
                else:
                    bucket_candidates.append(max_idx)
                    bucket_candidates.append(min_idx)

            for cand in bucket_candidates:
                if len(selected) >= budget:
                    break
                selected.add(cand)

        selected_indices = sorted(selected)

    return {
        "dates": [full_dates[i] for i in selected_indices],
        "strategies": {
            sid: {
                "equity": [_safe_float(full_equity[sid][i], ndigits=1) for i in selected_indices],
                "drawdown": [
                    _safe_float(full_drawdown[sid][i], ndigits=4) for i in selected_indices
                ],
                "exposure": [
                    _safe_float(full_exposure[sid][i], ndigits=4) for i in selected_indices
                ],
            }
            for sid in sids
        },
    }


def evaluate_simulation_grid(
    signals: Sequence[SignalSnapshot],
    bars: Sequence[BarObservation],
    *,
    study_id: str,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    profiles: Sequence[InstrumentProfile] = DEFAULT_PROFILES,
    cost_multipliers: Sequence[float] = COST_STRESS_MULTIPLIERS,
) -> dict[str, Any]:
    """Evaluate all strategies across profiles, cost stress multipliers, and isolated splits."""
    sorted_bars = sorted(bars, key=lambda b: b.date)
    bars_by_date: dict[str, BarObservation] = {b.date: b for b in sorted_bars}
    ordered_bar_dates: list[str] = [b.date for b in sorted_bars]

    sorted_signals = sorted(signals, key=lambda s: s.date)
    signals_by_split: dict[str, list[SignalSnapshot]] = {
        "holdout": [s for s in sorted_signals if s.split == "holdout"],
        "development": [s for s in sorted_signals if s.split == "development"],
        "full": list(sorted_signals),
    }

    policies = build_default_policies()
    venue = NextOpenBarSimVenue()
    init_cap = float(initial_capital)

    profiles_payload: dict[str, Any] = {}
    daily_dates: list[str] = []
    data_start = ""
    data_end = ""
    dev_sessions = 0
    holdout_sessions = 0
    metadata_captured = False

    for raw_profile in profiles:
        prof = (
            replace(raw_profile, initial_capital=init_cap)
            if float(raw_profile.initial_capital) != init_cap
            else raw_profile
        )
        by_cost: dict[str, Any] = {}
        daily_by_cost: dict[str, dict[str, Any]] = {}
        daily_activity_meta: dict[str, dict[str, Any]] = {}

        for cm in cost_multipliers:
            cm_val = float(cm)
            cm_key = f"{cm_val:.1f}"
            splits_payload: dict[str, Any] = {}

            for split_name in ("holdout", "development", "full"):
                split_signals = signals_by_split[split_name]
                fills_by_strategy: dict[str, list[StepFillResult]] = {
                    sid: simulate_policy_series(
                        split_signals,
                        bars_by_date,
                        ordered_bar_dates,
                        policies[sid],
                        venue,
                        prof,
                        cost_multiplier=cm_val,
                    )
                    for sid in STRATEGY_ORDER
                }

                bh_fills = fills_by_strategy[STRATEGY_BENCHMARK_BH]
                bh_metrics = summarize_fills(bh_fills, initial_capital=prof.initial_capital)
                bh_cagr = float(bh_metrics["cagr"])

                strategies_metrics: dict[str, dict[str, Any]] = {}
                for sid in STRATEGY_ORDER:
                    if sid == STRATEGY_BENCHMARK_BH:
                        strategies_metrics[sid] = bh_metrics
                    else:
                        strategies_metrics[sid] = summarize_fills(
                            fills_by_strategy[sid],
                            initial_capital=prof.initial_capital,
                            benchmark_cagr=bh_cagr,
                        )

                if bh_fills:
                    split_start = str(bh_fills[0].signal_date)
                    split_end = str(bh_fills[-1].exec_date)
                    split_sessions = len(bh_fills)
                else:
                    split_start = ""
                    split_end = ""
                    split_sessions = 0

                if not metadata_captured:
                    if split_name == "full":
                        data_start = split_start
                        data_end = split_end
                    elif split_name == "development":
                        dev_sessions = split_sessions
                    elif split_name == "holdout":
                        holdout_sessions = split_sessions

                max_pts = 320 if split_name == "full" else 260
                # Omit redundant downsampled curves on 2.0x/3.0x when exact daily_series is stored, keeping JSON lean
                keep_curves = (cm_key == "1.0") or (split_name == "holdout")
                splits_payload[split_name] = {
                    "start_date": split_start,
                    "end_date": split_end,
                    "sessions": int(split_sessions),
                    "strategies": strategies_metrics,
                    "yearly": compute_yearly_attribution(fills_by_strategy),
                    "curves": (
                        downsample_strategy_curves(
                            fills_by_strategy,
                            initial_capital=prof.initial_capital,
                            max_points=max_pts,
                        )
                        if keep_curves
                        else {"dates": [], "strategies": {}}
                    ),
                }

                if split_name == "full":
                    full_bh = fills_by_strategy[STRATEGY_BENCHMARK_BH]
                    if full_bh and not daily_dates:
                        daily_dates.append(str(full_bh[0].signal_date))
                        daily_dates.extend(str(f.exec_date) for f in full_bh)
                    daily_by_cost[cm_key] = {}
                    for sid in STRATEGY_ORDER:
                        s_fills = fills_by_strategy[sid]
                        eq_arr: list[float] = [_safe_float(prof.initial_capital, ndigits=1)]
                        cost_bps_arr: list[float] = [0.0]
                        cum_cbps = 0.0
                        prev_eq = float(prof.initial_capital)
                        for f in s_fills:
                            cur_eq = float(f.state_after.equity_usd)
                            eq_arr.append(_safe_float(cur_eq, ndigits=1))
                            if prev_eq > 0.0:
                                cum_cbps += (float(f.total_cost_usd) / prev_eq) * 10_000.0
                            cost_bps_arr.append(_safe_float(cum_cbps, ndigits=2))
                            prev_eq = cur_eq
                        daily_by_cost[cm_key][sid] = {
                            "eq": eq_arr,
                            "cost_bps_cum": cost_bps_arr,
                        }
                        if cm_key == "1.0" and sid not in daily_activity_meta:
                            turn_arr: list[float] = [0.0]
                            exp_arr: list[float] = [0.0]
                            stop_idxs: list[int] = []
                            gap_idxs: list[int] = []
                            cum_t = 0.0
                            cum_e = 0.0
                            for k_idx, f in enumerate(s_fills, start=1):
                                cum_t += float(f.turnover_weight)
                                cum_e += abs(float(f.open_target_weight))
                                turn_arr.append(_safe_float(cum_t, ndigits=3))
                                exp_arr.append(_safe_float(cum_e, ndigits=3))
                                if f.stop_triggered:
                                    stop_idxs.append(k_idx)
                                if f.gap_stop:
                                    gap_idxs.append(k_idx)
                            daily_activity_meta[sid] = {
                                "turn_cum": turn_arr,
                                "exp_cum": exp_arr,
                                "stop_idxs": stop_idxs,
                                "gap_idxs": gap_idxs,
                            }

            metadata_captured = True
            by_cost[cm_key] = {
                "cost_multiplier": cm_val,
                "splits": splits_payload,
            }

        profiles_payload[prof.key] = {
            "profile": prof.to_dict(),
            "by_cost": by_cost,
            "daily_series": {
                "by_cost": daily_by_cost,
                "activity": daily_activity_meta,
            },
        }

    return {
        "schema": "violet-nas-sim-v1",
        "study_id": str(study_id),
        "initial_capital_usd": _safe_float(init_cap, ndigits=2),
        "data_start": data_start,
        "data_end": data_end,
        "dev_sessions": int(dev_sessions),
        "holdout_sessions": int(holdout_sessions),
        "featured_strategy_id": STRATEGY_A_LONG_SHIELD,
        "strategy_order": list(STRATEGY_ORDER),
        "strategy_meta": {k: dict(v) for k, v in STRATEGY_META.items()},
        "daily_dates": daily_dates,
        "profiles": profiles_payload,
    }


def evaluate_custom_range_from_summary(
    sim_summary: Mapping[str, Any],
    start_date: str,
    end_date: str,
    *,
    profile_key: str = "qqq_1x",
    cost_multiplier: float = 1.0,
    initial_capital: float | None = None,
) -> dict[str, Any]:
    """Compute exact daily-resolution profit & risk metrics over any `[start_date, end_date]` window."""
    dates = [str(d) for d in (sim_summary.get("daily_dates") or [])]
    if len(dates) < 2:
        raise ValueError("Simulation summary lacks daily_dates for custom range calculation")

    s_req = str(start_date or dates[0]).strip()
    e_req = str(end_date or dates[-1]).strip()
    if s_req > e_req:
        raise ValueError(f"开始日期 ({s_req}) 不能晚于结束日期 ({e_req})")

    # Snap start_idx to first date >= s_req (or clamp), end_idx to last date <= e_req
    start_idx = next((i for i, d in enumerate(dates) if d >= s_req), len(dates) - 1)
    end_candidates = [i for i, d in enumerate(dates) if d <= e_req]
    end_idx = end_candidates[-1] if end_candidates else 0
    if end_idx <= start_idx:
        raise ValueError(f"所选区间 {s_req} ～ {e_req} 内不足 1 个完整交易日（可用范围 {dates[0]} ～ {dates[-1]}）")

    cap = float(
        initial_capital
        if (initial_capital is not None and initial_capital > 0)
        else (sim_summary.get("initial_capital_usd") or DEFAULT_INITIAL_CAPITAL)
    )
    prof_block = ((sim_summary.get("profiles") or {}).get(profile_key)) or {}
    d_series = prof_block.get("daily_series") or {}
    cost_key = f"{float(cost_multiplier):.1f}"
    cost_map = (d_series.get("by_cost") or {}).get(cost_key) or {}
    act_map = d_series.get("activity") or {}
    order = list(sim_summary.get("strategy_order") or STRATEGY_ORDER)

    sessions = end_idx - start_idx
    slice_dates = dates[start_idx : end_idx + 1]
    raw_metrics: dict[str, dict[str, Any]] = {}
    slice_curves: dict[str, dict[str, list[float]]] = {}

    for sid in order:
        s_block = cost_map.get(sid) or {}
        eq_full = s_block.get("eq") or []
        cbps_full = s_block.get("cost_bps_cum") or []
        if len(eq_full) <= end_idx or float(eq_full[start_idx]) <= 0.0:
            continue
        base_eq = float(eq_full[start_idx])
        rebased_eq = [cap * (float(eq_full[i]) / base_eq) for i in range(start_idx, end_idx + 1)]

        # Reconstruct exact daily net returns & dollar costs on rebased capital
        daily_rets: list[float] = []
        tot_cost_usd = 0.0
        peak = cap
        max_dd = 0.0
        cur_uw = 0
        max_uw = 0
        dd_curve: list[float] = [0.0]
        gross_win = 0.0
        gross_loss = 0.0
        wins = 0

        for step_i in range(1, len(rebased_eq)):
            prev_v = rebased_eq[step_i - 1]
            cur_v = rebased_eq[step_i]
            r_day = (cur_v / prev_v - 1.0) if prev_v > 0.0 else 0.0
            daily_rets.append(r_day)
            pnl_day = cur_v - prev_v
            if pnl_day > 0.0:
                wins += 1
                gross_win += pnl_day
            elif pnl_day < 0.0:
                gross_loss += abs(pnl_day)

            g_idx = start_idx + step_i
            if len(cbps_full) > g_idx:
                d_cbps = max(0.0, float(cbps_full[g_idx]) - float(cbps_full[g_idx - 1]))
                tot_cost_usd += prev_v * (d_cbps * 1e-4)

            if cur_v >= peak - 1e-9:
                peak = max(peak, cur_v)
                dd_v = 0.0
                cur_uw = 0
            else:
                dd_v = (cur_v / peak - 1.0) if peak > 0.0 else 0.0
                cur_uw += 1
                if cur_uw > max_uw:
                    max_uw = cur_uw
            if dd_v < max_dd:
                max_dd = dd_v
            dd_curve.append(_safe_float(dd_v, ndigits=4))

        end_eq = rebased_eq[-1]
        net_profit = end_eq - cap
        tot_ret = (end_eq / cap - 1.0) if cap > 0.0 else 0.0
        cagr = ((end_eq / cap) ** (252.0 / sessions) - 1.0) if (cap > 0.0 and end_eq > 0.0 and sessions > 0) else 0.0

        n_r = len(daily_rets)
        mean_r = sum(daily_rets) / n_r if n_r > 0 else 0.0
        var_r = sum((r - mean_r) ** 2 for r in daily_rets) / max(n_r - 1, 1) if n_r > 1 else 0.0
        std_r = math.sqrt(var_r)
        sharpe = (mean_r / std_r * math.sqrt(252.0)) if std_r > 1e-12 else 0.0
        down_sq = sum((min(0.0, r)) ** 2 for r in daily_rets) / max(n_r, 1)
        down_dev = math.sqrt(down_sq)
        sortino = (mean_r * math.sqrt(252.0) / down_dev) if down_dev > 1e-12 else 0.0
        calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
        pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0.0 else 0.0)
        win_rate = (wins / n_r) if n_r > 0 else 0.0

        act_s = act_map.get(sid) or {}
        turn_cum = act_s.get("turn_cum") or []
        exp_cum = act_s.get("exp_cum") or []
        stop_idxs = act_s.get("stop_idxs") or []
        gap_idxs = act_s.get("gap_idxs") or []

        ann_turn = (
            ((float(turn_cum[end_idx]) - float(turn_cum[start_idx])) / sessions) * 252.0
            if len(turn_cum) > end_idx and sessions > 0
            else 0.0
        )
        avg_exp = (
            (float(exp_cum[end_idx]) - float(exp_cum[start_idx])) / sessions
            if len(exp_cum) > end_idx and sessions > 0
            else 0.0
        )
        stops_n = sum(1 for k in stop_idxs if start_idx < int(k) <= end_idx)
        gaps_n = sum(1 for k in gap_idxs if start_idx < int(k) <= end_idx)

        raw_metrics[sid] = {
            "ending_equity_usd": _safe_float(end_eq, ndigits=2),
            "net_profit_usd": _safe_float(net_profit, ndigits=2),
            "total_return": _safe_float(tot_ret, ndigits=6),
            "cagr": _safe_float(cagr, ndigits=6),
            "active_cagr_vs_bh": 0.0,
            "sharpe": _safe_float(sharpe, ndigits=4),
            "sortino": _safe_float(sortino, ndigits=4),
            "max_drawdown": _safe_float(max_dd, ndigits=6),
            "calmar": _safe_float(calmar, ndigits=4),
            "max_underwater_days": int(max_uw),
            "annual_turnover": _safe_float(ann_turn, ndigits=4),
            "total_costs_usd": _safe_float(tot_cost_usd, ndigits=2),
            "cost_drag_pct": _safe_float(tot_cost_usd / cap if cap > 0 else 0.0, ndigits=6),
            "profit_factor": _safe_float(pf, ndigits=4),
            "win_rate": _safe_float(win_rate, ndigits=4),
            "stop_triggers": int(stops_n),
            "gap_stops": int(gaps_n),
            "avg_exposure": _safe_float(avg_exp, ndigits=4),
        }
        slice_curves[sid] = {
            "equity": [_safe_float(v, ndigits=1) for v in rebased_eq],
            "drawdown": dd_curve,
        }

    bh_cagr = float((raw_metrics.get(STRATEGY_BENCHMARK_BH) or {}).get("cagr") or 0.0)
    for sid, m in raw_metrics.items():
        m["active_cagr_vs_bh"] = _safe_float(float(m["cagr"]) - bh_cagr, ndigits=6)

    return {
        "requested_start": s_req,
        "requested_end": e_req,
        "start_date": slice_dates[0],
        "end_date": slice_dates[-1],
        "sessions": int(sessions),
        "initial_capital_usd": _safe_float(cap, ndigits=2),
        "profile_key": profile_key,
        "cost_multiplier": float(cost_multiplier),
        "strategies": raw_metrics,
        "curves": {
            "dates": slice_dates,
            "strategies": slice_curves,
        },
    }


__all__ = [
    "compute_yearly_attribution",
    "downsample_strategy_curves",
    "evaluate_custom_range_from_summary",
    "evaluate_simulation_grid",
    "simulate_policy_series",
    "summarize_fills",
]
