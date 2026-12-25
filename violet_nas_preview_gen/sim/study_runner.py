"""Historical simulation runner & live signal adapter for ``violet_nas_preview_gen.sim``.

Consumes sealed ``artifacts/wave-studies/<id>/h1-scored.parquet`` + ``h5-scored.parquet``
and ``continuous.parquet``, converts them into ``SignalSnapshot`` and ``BarObservation``
sequences, executes the multi-profile × cost-stress simulation grid, and caches
``sim-summary.json`` alongside the study.

Maintains strict hexagonal decoupling: zero imports from ``violet_nas_preview_gen.wave``
or ``violet_nas_preview_gen.cli``.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from violet_nas_preview_gen.market import resolve_market_path
from violet_nas_preview_gen.project import Project, frame_digest, now, write_json

from .ports import (
    BarObservation,
    COST_STRESS_MULTIPLIERS,
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_PROFILES,
    InstrumentProfile,
    STRATEGY_META,
    STRATEGY_ORDER,
    SignalSnapshot,
)

SIM_CACHE_FILENAME = "sim-summary.json"
_SIM_CODE_FILES: tuple[str, ...] = (
    "ports.py",
    "policies.py",
    "execution.py",
    "metrics.py",
    "study_runner.py",
)


def sim_code_digest() -> str:
    """Return deterministic SHA-256 digest of all core simulation engine files."""
    pkg_dir = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    for rel in _SIM_CODE_FILES:
        fpath = pkg_dir / rel
        hasher.update(f"===sim/{rel}===\n".encode("utf-8"))
        if fpath.is_file():
            hasher.update(fpath.read_bytes())
        hasher.update(b"\n")
    return hasher.hexdigest()


def _clean_opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _breach_tone_causal(
    prob: float | None,
    moderate_thr: float,
    elevated_thr: float,
) -> str:
    if prob is None or not math.isfinite(prob):
        return "neutral"
    if prob >= elevated_thr:
        return "bear"
    if prob >= moderate_thr:
        return "warn"
    return "bull"


def derive_card_stance_code(
    *,
    p_up: float,
    selective_action: str | None,
    meta_rank_tier: str | None,
    p_breach: float | None,
    moderate_thr: float,
    elevated_thr: float,
    h1_p_breach: float | None,
    h1_moderate_thr: float,
    h1_elevated_thr: float,
    dev_qualified: bool | None = True,
    holdout_verified: bool | None = None,
    conflict: bool = False,
    radar_stage: int = 0,
    is_month: bool = False,
) -> str:
    """Pure causal replica of ``wave.policy.build_horizon_execution_guidance`` stance code."""
    if conflict:
        return "conflict_flat"
    if bool(is_month or (dev_qualified is False) or (holdout_verified is False)):
        return "range_only"

    risk_tone = _breach_tone_causal(p_breach, moderate_thr, elevated_thr)
    h1_risk_tone = _breach_tone_causal(h1_p_breach, h1_moderate_thr, h1_elevated_thr)
    edge = abs(float(p_up) - 0.5)
    is_strong = (meta_rank_tier == "top30" and edge >= 0.05) or edge >= 0.08

    if risk_tone == "bear" or selective_action == "hedge_downside_risk":
        if (selective_action == "act_short" or (selective_action is None and p_up <= 0.47)) and edge >= 0.03:
            return "defensive_bear_high_risk"
        return "risk_cap_delever"

    if (selective_action == "act_long" or (selective_action is None and p_up >= 0.53)) and edge >= 0.03:
        short_term_caution = (h1_risk_tone == "bear") or (int(radar_stage) >= 3)
        if is_strong and not short_term_caution and risk_tone == "bull":
            return "standard_long"
        return "light_long"

    if (selective_action == "act_short" or (selective_action is None and p_up <= 0.47)) and edge >= 0.03:
        return "defensive_short" if is_strong else "light_defensive"

    return "neutral_wait"


def compute_causal_realized_vol_20d(market_df: pd.DataFrame) -> pd.Series:
    """Compute strictly causal trailing 20-session annualized volatility at each bar close."""
    if "return" in market_df.columns:
        rets = pd.to_numeric(market_df["return"], errors="coerce")
    else:
        idx_close = pd.to_numeric(market_df["index_close"], errors="coerce")
        rets = idx_close.pct_change()
    ann_vol = rets.rolling(window=20, min_periods=5).std(ddof=1) * math.sqrt(252.0)
    return ann_vol.fillna(0.20).clip(lower=0.06, upper=1.20)


def build_bar_observations(market_df: pd.DataFrame) -> list[BarObservation]:
    """Convert ``continuous.parquet`` rows into immutable ``BarObservation`` records."""
    bars: list[BarObservation] = []
    has_contract = "contract" in market_df.columns
    has_roll = "roll" in market_df.columns
    has_seg = "segment" in market_df.columns

    for row in market_df.itertuples(index=False):
        c_val = getattr(row, "contract", None) if has_contract else None
        r_val = bool(getattr(row, "roll", False)) if has_roll else False
        s_val = int(getattr(row, "segment", 0)) if has_seg else 0
        bars.append(
            BarObservation(
                date=str(row.date),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                index_open=float(row.index_open),
                index_high=float(row.index_high),
                index_low=float(row.index_low),
                index_close=float(row.index_close),
                roll=r_val,
                segment=s_val,
                contract=str(c_val) if c_val is not None and pd.notna(c_val) else None,
            )
        )
    return bars


def build_signal_snapshot_from_forecast_payload(
    payload: Mapping[str, Any],
    market_df: pd.DataFrame,
) -> SignalSnapshot:
    """Extract a live or historical ``SignalSnapshot`` from a ``forecast_wave`` payload dict."""
    eff_date = str(payload["effective_date"])
    anchor_close = float(payload["anchor_close"])
    anchor_idx_close = float(payload.get("anchor_index_close") or anchor_close)

    vol_series = compute_causal_realized_vol_20d(market_df)
    vol_val = float(vol_series.iloc[-1]) if len(vol_series) > 0 else 0.20

    horizons = payload.get("horizons") or {}
    h1 = horizons.get("1") or {}
    h5 = horizons.get("5") or {}
    radar = payload.get("fifth_extension_radar") or {}
    radar_stage = int(radar.get("stage") or 0)

    h5_bt = h5.get("backtest") if isinstance(h5.get("backtest"), dict) else {}
    dev_qual = h5.get("dev_qualified") if h5.get("dev_qualified") is not None else h5_bt.get("dev_qualified", True)
    ho_ver = h5_bt.get("holdout_verified")

    h5_p_up = float(h5.get("p_up") if h5.get("p_up") is not None else 0.5)
    h5_act = str(h5["selective_action"]) if h5.get("selective_action") else None
    h5_rank = str(h5["meta_rank_tier"]) if h5.get("meta_rank_tier") else None
    h5_p_breach = _clean_opt_float(h5.get("p_downside_breach"))
    h5_mod_thr = float(_clean_opt_float(h5.get("barrier_moderate_threshold")) or 0.15)
    h5_elev_thr = float(_clean_opt_float(h5.get("barrier_elevated_threshold")) or 0.30)
    h5_conflict = bool(h5.get("direction_median_conflict", False))

    h1_p_up = float(h1.get("p_up") if h1.get("p_up") is not None else 0.5)
    h1_p_breach = _clean_opt_float(h1.get("p_downside_breach"))
    h1_mod_thr = float(_clean_opt_float(h1.get("barrier_moderate_threshold")) or 0.15)
    h1_elev_thr = float(_clean_opt_float(h1.get("barrier_elevated_threshold")) or 0.30)

    exec_guide = h5.get("execution_guidance") if isinstance(h5.get("execution_guidance"), dict) else None
    stance_code = (
        str(exec_guide["stance_code"])
        if exec_guide and exec_guide.get("stance_code")
        else derive_card_stance_code(
            p_up=h5_p_up,
            selective_action=h5_act,
            meta_rank_tier=h5_rank,
            p_breach=h5_p_breach,
            moderate_thr=h5_mod_thr,
            elevated_thr=h5_elev_thr,
            h1_p_breach=h1_p_breach,
            h1_moderate_thr=h1_mod_thr,
            h1_elevated_thr=h1_elev_thr,
            dev_qualified=dev_qual,
            holdout_verified=ho_ver,
            conflict=h5_conflict,
            radar_stage=radar_stage,
        )
    )

    return SignalSnapshot(
        date=eff_date,
        split="live",
        anchor_close=anchor_close,
        anchor_index_close=anchor_idx_close,
        realized_vol_20d=vol_val,
        h5_p_up=h5_p_up,
        h5_selective_action=h5_act,
        h5_meta_rank_tier=h5_rank,
        h5_q10_price=float(_clean_opt_float(h5.get("q10_price")) or anchor_close * 0.97),
        h5_q50_price=float(_clean_opt_float(h5.get("q50_price")) or anchor_close),
        h5_q90_price=float(_clean_opt_float(h5.get("q90_price")) or anchor_close * 1.03),
        h5_path_low_q20_price=_clean_opt_float(h5.get("path_low_q20_price")),
        h5_p_breach=h5_p_breach,
        h5_breach_moderate_thr=h5_mod_thr,
        h5_breach_elevated_thr=h5_elev_thr,
        h5_dev_qualified=bool(dev_qual) if dev_qual is not None else None,
        h5_holdout_verified=bool(ho_ver) if ho_ver is not None else None,
        h5_conflict=h5_conflict,
        h1_p_up=h1_p_up,
        h1_p_breach=h1_p_breach,
        h1_breach_moderate_thr=h1_mod_thr,
        h1_breach_elevated_thr=h1_elev_thr,
        h1_path_low_q20_price=_clean_opt_float(h1.get("path_low_q20_price")),
        card_stance_code=stance_code,
        radar_stage=radar_stage,
    )


def build_signals_from_study_tables(
    market_df: pd.DataFrame,
    h1_scored: pd.DataFrame,
    h5_scored: pd.DataFrame,
    *,
    study_summary: Mapping[str, Any] | None = None,
) -> list[SignalSnapshot]:
    """Join ``h1-scored`` + ``h5-scored`` + ``market_df`` into strictly causal ``SignalSnapshot``s."""
    if h5_scored.empty:
        return []

    h5_arms = set(h5_scored["arm"].dropna().astype(str).unique()) if "arm" in h5_scored.columns else set()
    selected_arm = "nq_macro_wave" if "nq_macro_wave" in h5_arms else next(iter(sorted(h5_arms)), "")
    sub5 = h5_scored[h5_scored["arm"] == selected_arm].copy() if selected_arm else h5_scored.copy()
    sub5 = sub5.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    h1_arms = set(h1_scored["arm"].dropna().astype(str).unique()) if "arm" in h1_scored.columns else set()
    arm1 = "nq_macro_wave" if "nq_macro_wave" in h1_arms else next(iter(sorted(h1_arms)), "")
    sub1 = h1_scored[h1_scored["arm"] == arm1].copy() if (not h1_scored.empty and arm1) else h1_scored.copy()
    h1_by_date: dict[str, Any] = {}
    if not sub1.empty:
        sub1 = sub1.drop_duplicates(subset=["date"], keep="last")
        for r1 in sub1.itertuples(index=False):
            h1_by_date[str(r1.date)] = r1

    vol_series = compute_causal_realized_vol_20d(market_df)
    mkt_lookup: dict[str, tuple[float, float, float]] = {}
    for idx, row in enumerate(market_df.itertuples(index=False)):
        mkt_lookup[str(row.date)] = (
            float(row.close),
            float(row.index_close),
            float(vol_series.iloc[idx]),
        )

    h5_sum = ((study_summary or {}).get("horizons") or {}).get("5") or {}
    dev_qualified = bool(h5_sum.get("dev_qualified", True))

    signals: list[SignalSnapshot] = []
    for r5 in sub5.itertuples(index=False):
        dt = str(r5.date)
        mkt_entry = mkt_lookup.get(dt)
        if mkt_entry is None:
            continue
        close_px, idx_close_px, rvol = mkt_entry
        r1 = h1_by_date.get(dt)

        p_up5 = float(getattr(r5, "p_up", 0.5))
        act5_raw = getattr(r5, "selective_action", None)
        act5 = str(act5_raw) if (act5_raw is not None and pd.notna(act5_raw) and str(act5_raw)) else None
        rank5_raw = getattr(r5, "meta_rank_tier", None)
        rank5 = str(rank5_raw) if (rank5_raw is not None and pd.notna(rank5_raw) and str(rank5_raw)) else None

        q10_px = _clean_opt_float(getattr(r5, "q10_price", None))
        if q10_px is None:
            q10_ret = _clean_opt_float(getattr(r5, "q10_return", None))
            q10_px = close_px * (1.0 + (q10_ret if q10_ret is not None else -0.03))
        q50_px = _clean_opt_float(getattr(r5, "q50_price", None))
        if q50_px is None:
            q50_ret = _clean_opt_float(getattr(r5, "q50_return", None))
            q50_px = close_px * (1.0 + (q50_ret if q50_ret is not None else 0.0))
        q90_px = _clean_opt_float(getattr(r5, "q90_price", None))
        if q90_px is None:
            q90_ret = _clean_opt_float(getattr(r5, "q90_return", None))
            q90_px = close_px * (1.0 + (q90_ret if q90_ret is not None else 0.03))

        plow5_px = _clean_opt_float(getattr(r5, "path_low_q20_price", None))
        if plow5_px is None:
            plow5_ret = _clean_opt_float(getattr(r5, "path_low_q20_return", None))
            if plow5_ret is not None:
                plow5_px = close_px * (1.0 + plow5_ret)

        p_breach5 = _clean_opt_float(getattr(r5, "p_downside_breach", None))
        mod_thr5 = float(_clean_opt_float(getattr(r5, "barrier_moderate_threshold", None)) or 0.15)
        elev_thr5 = float(_clean_opt_float(getattr(r5, "barrier_elevated_threshold", None)) or 0.30)
        conflict5_raw = getattr(r5, "direction_median_conflict", False)
        conflict5 = bool(conflict5_raw) if pd.notna(conflict5_raw) else False

        p_up1 = float(_clean_opt_float(getattr(r1, "p_up", None)) or 0.5) if r1 is not None else 0.5
        p_breach1 = _clean_opt_float(getattr(r1, "p_downside_breach", None)) if r1 is not None else None
        mod_thr1 = (
            float(_clean_opt_float(getattr(r1, "barrier_moderate_threshold", None)) or 0.15)
            if r1 is not None
            else 0.15
        )
        elev_thr1 = (
            float(_clean_opt_float(getattr(r1, "barrier_elevated_threshold", None)) or 0.30)
            if r1 is not None
            else 0.30
        )
        plow1_px = _clean_opt_float(getattr(r1, "path_low_q20_price", None)) if r1 is not None else None

        split_str = str(getattr(r5, "split", "holdout") or "holdout")
        # Strictly causal qualification: never feed post-holdout `holdout_verified` into historical rules!
        causal_dev_qual = True if split_str == "development" else dev_qualified
        stance_code = derive_card_stance_code(
            p_up=p_up5,
            selective_action=act5,
            meta_rank_tier=rank5,
            p_breach=p_breach5,
            moderate_thr=mod_thr5,
            elevated_thr=elev_thr5,
            h1_p_breach=p_breach1,
            h1_moderate_thr=mod_thr1,
            h1_elevated_thr=elev_thr1,
            dev_qualified=causal_dev_qual,
            holdout_verified=None,
            conflict=conflict5,
            radar_stage=0,
        )

        signals.append(
            SignalSnapshot(
                date=dt,
                split=split_str,
                anchor_close=close_px,
                anchor_index_close=idx_close_px,
                realized_vol_20d=rvol,
                h5_p_up=p_up5,
                h5_selective_action=act5,
                h5_meta_rank_tier=rank5,
                h5_q10_price=float(q10_px),
                h5_q50_price=float(q50_px),
                h5_q90_price=float(q90_px),
                h5_path_low_q20_price=plow5_px,
                h5_p_breach=p_breach5,
                h5_breach_moderate_thr=mod_thr5,
                h5_breach_elevated_thr=elev_thr5,
                h5_dev_qualified=causal_dev_qual,
                h5_holdout_verified=None,
                h5_conflict=conflict5,
                h1_p_up=p_up1,
                h1_p_breach=p_breach1,
                h1_breach_moderate_thr=mod_thr1,
                h1_breach_elevated_thr=elev_thr1,
                h1_path_low_q20_price=plow1_px,
                card_stance_code=stance_code,
                radar_stage=0,
            )
        )
    return signals


def resolve_study_directory(project: Project, study_dir: Path | str | None = None) -> Path | None:
    """Resolve an explicit wave study directory or ``artifacts/wave-studies/latest``."""
    if study_dir is not None:
        candidate = Path(study_dir)
        if not candidate.is_dir():
            candidate = project.artifacts / "wave-studies" / str(study_dir)
        return candidate.resolve() if candidate.is_dir() else None
    latest = project.artifacts / "wave-studies" / "latest"
    if not latest.exists():
        return None
    try:
        resolved = latest.resolve()
        return resolved if resolved.is_dir() else None
    except OSError:
        return None


def run_historical_simulation(
    project: Project,
    market_df: pd.DataFrame | None = None,
    *,
    study_dir: Path | str | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    profiles: Sequence[InstrumentProfile] = DEFAULT_PROFILES,
    cost_multipliers: Sequence[float] = COST_STRESS_MULTIPLIERS,
    extra_h1_scored: pd.DataFrame | None = None,
    extra_h5_scored: pd.DataFrame | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
) -> dict[str, Any] | None:
    """Run or load cached multi-profile × cost-stress profitability simulation for a wave study."""
    from .metrics import evaluate_simulation_grid

    resolved_study = resolve_study_directory(project, study_dir)
    if resolved_study is None:
        return None

    h1_path = resolved_study / "h1-scored.parquet"
    h5_path = resolved_study / "h5-scored.parquet"
    sum_path = resolved_study / "summary.json"
    if not (h1_path.is_file() and h5_path.is_file()):
        return None

    study_summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}
    study_id = str(study_summary.get("study_id") or resolved_study.name)

    if market_df is None:
        market_df = pd.read_parquet(resolve_market_path(project)).reset_index(drop=True)
    else:
        market_df = market_df.reset_index(drop=True)

    code_sha = sim_code_digest()
    mkt_sha = frame_digest(market_df)
    cache_path = resolved_study / SIM_CACHE_FILENAME
    tail_last_date = (
        str(extra_h5_scored["date"].max())
        if (extra_h5_scored is not None and not extra_h5_scored.empty and "date" in extra_h5_scored.columns)
        else ""
    )
    expected_cache_key = {
        "study_id": study_id,
        "sim_code_sha256": code_sha,
        "market_sha256": mkt_sha,
        "tail_last_date": tail_last_date,
        "initial_capital_usd": float(initial_capital),
        "profiles": [p.key for p in profiles],
        "cost_multipliers": [float(c) for c in cost_multipliers],
    }

    if use_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_key") == expected_cache_key:
                return cached
        except Exception:
            pass

    h1_df = pd.read_parquet(h1_path)
    h5_df = pd.read_parquet(h5_path)
    if extra_h1_scored is not None and not extra_h1_scored.empty:
        h1_df = pd.concat([h1_df, extra_h1_scored], ignore_index=True)
    if extra_h5_scored is not None and not extra_h5_scored.empty:
        h5_df = pd.concat([h5_df, extra_h5_scored], ignore_index=True)
    bars = build_bar_observations(market_df)
    signals = build_signals_from_study_tables(market_df, h1_df, h5_df, study_summary=study_summary)
    if not signals or len(bars) < 2:
        return None

    sim_result = evaluate_simulation_grid(
        signals,
        bars,
        study_id=study_id,
        initial_capital=float(initial_capital),
        profiles=profiles,
        cost_multipliers=cost_multipliers,
    )
    sim_result["created_at"] = now()
    sim_result["sim_code_sha256"] = code_sha
    sim_result["cache_key"] = expected_cache_key
    sim_result["study_directory"] = str(resolved_study)

    if write_cache:
        try:
            write_json(cache_path, sim_result)
        except OSError:
            pass

    return sim_result


def render_sim_terminal_report(
    sim_summary: Mapping[str, Any],
    *,
    profile_key: str = "qqq_1x",
    cost_multiplier: float = 1.0,
) -> str:
    """Format a concise Chinese institutional summary table for CLI output."""
    prof_block = ((sim_summary.get("profiles") or {}).get(profile_key)) or {}
    prof_info = prof_block.get("profile") or {}
    cost_key = f"{float(cost_multiplier):.1f}"
    splits = (((prof_block.get("by_cost") or {}).get(cost_key)) or {}).get("splits") or {}

    lines = [
        f"=== 纳指 100 模拟账本：拿 $100,000 照着做能赚多少？ (研究 ID: {sim_summary.get('study_id')}) ===",
        f"怎么买：{prof_info.get('label_zh', profile_key)} ｜ 起步本金：${float(sim_summary.get('initial_capital_usd', 100000.0)):,.0f} ｜ 扣费标准：{cost_key}倍真实手续费滑点",
        "算账规矩：今天收盘出信号 -> 明天开盘价才成交 ｜ 已剔除期货换合约假跳空 ｜ 前18年老账与近2年真题分开独立算",
        "",
    ]
    for sp_key, sp_title in (
        ("holdout", "近 2 年真题实测（最真实 · 之前从未偷看过答案）"),
        ("development", "前 18 年历史老账（含 2008 金融危机 / 2020 熔断 / 2022 熊市）"),
        ("full", "20 年完整长跑总账"),
    ):
        sp = splits.get(sp_key)
        if not sp:
            continue
        lines.append(f"【{sp_title}】 {sp.get('start_date')} → {sp.get('end_date')} ({sp.get('sessions')} 交易日)")
        lines.append("  操作方案                     最后剩多少钱    平均每年赚   稳当分(夏普) 最多回吐   最久多久回本  一共扣掉费用")
        strats = sp.get("strategies") or {}
        for sid in sim_summary.get("strategy_order") or STRATEGY_ORDER:
            m = strats.get(sid)
            if not m:
                continue
            lbl = ((sim_summary.get("strategy_meta") or STRATEGY_META).get(sid) or {}).get("label_zh", sid)
            lines.append(
                f"  {lbl:<24} "
                f"${float(m['ending_equity_usd']):>11,.0f}   "
                f"{float(m['cagr']) * 100:>+7.2f}%    "
                f"{float(m['sharpe']):>6.2f}     "
                f"{float(m['max_drawdown']) * 100:>7.2f}%   "
                f"{int(m['max_underwater_days']):>4d}日    "
                f"${float(m['total_costs_usd']):>8,.0f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def render_custom_range_terminal_report(custom_slice: Mapping[str, Any], sim_summary: Mapping[str, Any]) -> str:
    """Format a plain-Chinese custom date-range profit report for CLI output."""
    p_key = str(custom_slice.get("profile_key") or "qqq_1x")
    prof_lbl = ((((sim_summary.get("profiles") or {}).get(p_key)) or {}).get("profile") or {}).get("label_zh", p_key)
    cap = float(custom_slice.get("initial_capital_usd") or 100000.0)
    lines = [
        f"=== 自定义时间区间利润测算：{custom_slice['start_date']} → {custom_slice['end_date']}（共 {custom_slice['sessions']} 个交易日） ===",
        f"买法：{prof_lbl} ｜ 投入本金：${cap:,.0f} ｜ 扣费标准：{float(custom_slice.get('cost_multiplier', 1.0)):.1f}倍",
        "  操作方案                     期末总金额      区间净赚亏       区间总涨跌   稳当分(夏普) 最多回吐   共扣费用",
    ]
    meta = sim_summary.get("strategy_meta") or STRATEGY_META
    strats = custom_slice.get("strategies") or {}
    for sid in sim_summary.get("strategy_order") or STRATEGY_ORDER:
        m = strats.get(sid)
        if not m:
            continue
        lbl = (meta.get(sid) or {}).get("label_zh", sid)
        lines.append(
            f"  {lbl:<24} "
            f"${float(m['ending_equity_usd']):>11,.0f}   "
            f"{float(m['net_profit_usd']):>+11,.0f}   "
            f"{float(m['total_return']) * 100:>+8.2f}%    "
            f"{float(m['sharpe']):>6.2f}     "
            f"{float(m['max_drawdown']) * 100:>7.2f}%   "
            f"${float(m['total_costs_usd']):>7,.0f}"
        )
    return "\n".join(lines)
