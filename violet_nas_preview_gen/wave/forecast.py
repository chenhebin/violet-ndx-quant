"""Live and historical as-of multi-horizon Elliott Wave forecaster orchestrator (1d, 1w, 1m)."""

from __future__ import annotations

from datetime import date as dt_date
import math
from pathlib import Path
from typing import Any
import uuid

import pandas as pd

from violet_nas_preview_gen.calibration import parse_avail_ns, validate_market_timeline
from violet_nas_preview_gen.market import (
    check_market_staleness,
    exchange_today,
    pre_forecast_sync,
    resolve_market_path,
)
from violet_nas_preview_gen.project import Project, digest, now, write_json
from violet_nas_preview_gen.providers import ContextDataProvider, MarketDataProvider, ProviderBundle
from violet_nas_preview_gen.sim import generate_sim_workbench, prune_wave_sims

from . import backtest as _bt_mod
from . import features as _feat_mod
from .artifacts import _context_fingerprint, _promote_wave_symlink, prune_wave_forecasts, prune_wave_studies
from .backtest import (
    backtest_wave,
    fit_wave_arm,
    predict_wave_arm,
    warm_nq_aci_for_live_origin,
    wave_code_digest,
)
from .constants import (
    ARM_LABELS_ZH,
    CALIBRATION_SESSIONS,
    DEGREE_ZH,
    EXT_STAGE_ZH,
    HOLDOUT_SESSIONS,
    HORIZON_LABELS_ZH,
    PATTERN_ZH,
    PHASE_ZH,
    TRAINING_SESSIONS,
    VOL_STATUS_ZH,
    WAVE_HORIZONS,
)
from .features import build_enriched_wave_features, build_wave_features, resolve_wave_context_dir
from .ledger import reconcile_forward_ledger, record_live_forecast
from .nq_arms import NQ_WAVE_ARMS, build_peer_panel_cache
from .sim_bridge import compute_tail_sim_predictions
from .parser import DegreeAnalysis, analyze_snapshot
from .playbook import (
    _build_strategy_playbooks,
    _fp,
    _future_trading_dates,
    _historical_analogs,
    _plain_wave_explanation,
    _project_wave_path,
    _serialize_count,
)
from .policy import _clean_float, _signal_label, build_horizon_execution_guidance
from .render import render_html_chart, render_markdown
from .swings import run_swings

_DEGREE_FOR_HORIZON: dict[int, tuple[str, str]] = {
    1: ("daily_minor", "daily_intermediate"),
    5: ("daily_intermediate", "daily_minor"),
    21: ("weekly_primary", "daily_major"),
}
_STEP_OFFSETS_MAP: dict[int, tuple[int, ...]] = {
    1: (1,),
    5: (1, 3, 5),
    21: (5, 10, 15, 21),
}


def _prepare_forecast_market(
    project: Project,
    as_of: str,
    market_override: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, str | None, str]:
    if market_override is not None:
        full_market = market_override.reset_index(drop=True)
        market_sha = None
    else:
        market_path = resolve_market_path(project)
        full_market = pd.read_parquet(market_path).reset_index(drop=True)
        market_sha = digest(market_path)

    today = exchange_today()
    requested = today if as_of == "latest" else as_of
    dt_date.fromisoformat(requested)
    if market_override is None and requested > today:
        raise ValueError("Requested analysis date has not occurred")

    market = full_market[full_market["date"] <= requested].reset_index(drop=True)
    if market.empty:
        raise ValueError("No market bars available at requested date")
    validate_market_timeline(market, require_monotonic_avail=True, allow_nat_avail=False)

    effective_date = str(market["date"].iloc[-1])
    if as_of == "latest" and market_override is None:
        check_market_staleness(project, effective_date, allow_missing_snapshot=True)
    return full_market, market, market_sha, effective_date


def _resolve_forecast_context(
    project: Project,
    market: pd.DataFrame,
    as_of: str,
    market_override: pd.DataFrame | None,
    offline_context: bool,
    context_dir: Path | str | None,
) -> tuple[Path | None, str, str | None, str | None]:
    context_mode = "standard"
    context_warning: str | None = None
    spot_ndx_warning: str | None = None
    if offline_context:
        resolved_ctx: Path | None = project.artifacts / ".offline-empty-context"
        context_mode = "offline_pure_nq"
        context_warning = "离线纯量价降级模式：已显式关闭外部期权/宏观风向标，自动切换至纳指纯量价+波浪模型（nq_pure_wave）。"
        return resolved_ctx, context_mode, context_warning, spot_ndx_warning

    lock_fn = getattr(_feat_mod, "lock_wave_context_snapshot", resolve_wave_context_dir)
    resolved_ctx = lock_fn(project, context_dir)
    if as_of == "latest" and market_override is None:
        from ..nq_context import check_context_freshness, check_spot_ndx_freshness

        freshness = check_context_freshness(market, resolved_ctx)
        if not freshness["fresh"]:
            raise ValueError(
                f"External NQ context data missing or stale "
                f"(missing={freshness['missing_sources']}, stale={list(freshness['stale_sources'])}). "
                f"Run './scripts/sync_nq.sh' (or pass '--sync'), or pass '--offline-context' "
                f"to degrade explicitly to pure-NQ mode."
            )
        spot_status = check_spot_ndx_freshness(market, resolved_ctx)
        if not spot_status["fresh"]:
            spot_ndx_warning = spot_status["warning_zh"]
    return resolved_ctx, context_mode, context_warning, spot_ndx_warning


def _forecast_single_horizon(
    h: int,
    *,
    market: pd.DataFrame,
    features: pd.DataFrame,
    analyses: dict[str, DegreeAnalysis],
    backtest_result: dict[str, Any] | None,
    offline_context: bool,
    training_sessions: int,
    calibration_sessions: int,
    peer_cache: Any,
    resolved_ctx: Path | None,
    anchor_close: float,
    price_scale: float,
    effective_date: str,
    future_dates: list[str],
) -> dict[str, Any]:
    last_feat = features.iloc[-1]
    di_primary = analyses["daily_intermediate"].primary
    chosen_arm = "nq_macro_wave"
    bt_h: dict[str, Any] | None = None
    if backtest_result is not None:
        bt_h = backtest_result["summary"]["horizons"][str(h)]
        chosen_arm = bt_h["selected_wave_arm"]
    if offline_context and chosen_arm == "nq_macro_wave":
        chosen_arm = "nq_pure_wave"

    sched_fn = getattr(_bt_mod, "predict_scheduled_wave_horizon", None)
    if sched_fn is not None:
        pred_wave = sched_fn(
            market,
            features,
            h,
            chosen_arm,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            fit_intervals=True,
            peer_cache=peer_cache,
            context_dir=resolved_ctx,
            aci_checkpoints=(backtest_result.get("aci_checkpoints") if backtest_result is not None else None),
        )
        pred_freq = sched_fn(
            market,
            features,
            h,
            "frequency",
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            fit_intervals=False,
        )
    else:
        fitted_wave = fit_wave_arm(
            market,
            features,
            h,
            chosen_arm,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            fit_intervals=True,
            _peer_cache=peer_cache,
            context_dir=resolved_ctx,
        )
        fitted_freq = fit_wave_arm(
            market,
            features,
            h,
            "frequency",
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            fit_intervals=False,
        )
        live_aci = (
            warm_nq_aci_for_live_origin(
                market,
                features,
                h,
                chosen_arm,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                peer_cache=peer_cache,
                context_dir=resolved_ctx,
            )
            if chosen_arm in NQ_WAVE_ARMS
            else None
        )
        pred_wave = predict_wave_arm(fitted_wave, last_feat, anchor_close, aci=live_aci)
        pred_freq = predict_wave_arm(fitted_freq, last_feat, anchor_close)

    direction_median_conflict = bool(pred_wave.get("direction_median_conflict", False))
    sig_zh, sig_tier = (
        ("方向与中轴分歧，先观望", "neutral")
        if direction_median_conflict
        else _signal_label(pred_wave["p_up"])
    )
    primary_deg, secondary_deg = _DEGREE_FOR_HORIZON[h]
    active_count = analyses[primary_deg].primary
    if active_count.phase == "unresolved":
        active_count = analyses[secondary_deg].primary
    is_wk = primary_deg == "weekly_primary" and active_count.degree == "weekly_primary"

    path = _project_wave_path(
        active_count,
        anchor_close,
        price_scale,
        pred_wave["q10_price"],
        pred_wave["q50_price"],
        pred_wave["q90_price"],
        pred_wave["p_up"],
        _STEP_OFFSETS_MAP[h],
        effective_date,
        future_dates,
        is_weekly=is_wk,
    )
    analogs = _historical_analogs(market, features, di_primary.phase, di_primary.direction, h)

    bt_compact = None
    barrier_verified: bool | None = None
    selective_verified: bool | None = None
    dev_qualified = (
        bool(bt_h["dev_qualified"])
        if (bt_h is not None and bt_h.get("dev_qualified") is not None)
        else None
    )
    bar_ho: dict[str, Any] = {}
    if bt_h is not None:
        ho_w = bt_h["holdout"][chosen_arm]
        ho_u = bt_h["holdout"]["always_up"]
        ho_f = bt_h["holdout"]["frequency"]
        dev_w = bt_h["development"][chosen_arm]
        holdout_verified = bool(
            ho_w.get("brier") is not None
            and ho_f.get("brier") is not None
            and ho_w["brier"] < ho_f["brier"]
            and ho_w.get("accuracy", 0.0) > ho_u.get("accuracy", 0.0)
        )
        bar_ho = ho_w.get("downside_barrier") or ho_w.get("barrier") or {}
        bar_auc = bar_ho.get("roc_auc")
        bar_br = bar_ho.get("brier")
        bar_base = bar_ho.get("baseline_brier")
        if bar_base is None:
            bar_base = bar_ho.get("base_brier")
        if (
            bar_auc is not None
            and bar_br is not None
            and bar_base is not None
            and math.isfinite(float(bar_auc))
            and math.isfinite(float(bar_br))
            and math.isfinite(float(bar_base))
        ):
            barrier_verified = bool(float(bar_auc) >= 0.55 and float(bar_br) < float(bar_base))
        else:
            barrier_verified = False
        sel50 = ((ho_w.get("selective") or {}).get("buckets") or {}).get("50%") or {}
        sel_gain = sel50.get("gain_vs_always_up")
        selective_verified = bool(sel_gain is not None and math.isfinite(float(sel_gain)) and float(sel_gain) > 0.0)
        bt_compact = {
            "selected_arm": chosen_arm,
            "selected_arm_zh": ARM_LABELS_ZH[chosen_arm],
            "dev_qualified": dev_qualified,
            "holdout_verified": holdout_verified,
            "dev_accuracy": _clean_float(dev_w.get("accuracy")),
            "dev_down_recall": _clean_float(dev_w.get("down_recall")),
            "holdout_accuracy": _clean_float(ho_w.get("accuracy")),
            "holdout_always_up_accuracy": _clean_float(ho_u.get("accuracy")),
            "holdout_frequency_accuracy": _clean_float(ho_f.get("accuracy")),
            "holdout_down_recall": _clean_float(ho_w.get("down_recall")),
            "holdout_brier": _clean_float(ho_w.get("brier")),
            "holdout_frequency_brier": _clean_float(ho_f.get("brier")),
            "holdout_interval_coverage_80": _clean_float((ho_w.get("interval") or {}).get("coverage")),
            "holdout_path_low_coverage_90": _clean_float((ho_w.get("interval") or {}).get("path_low_coverage")),
            "holdout_path_low_coverage_80": _clean_float((ho_w.get("interval") or {}).get("path_low_coverage")),
            "holdout_barrier_precision": _clean_float(bar_ho.get("high_risk_precision")),
        }
    else:
        holdout_verified = False

    honesty_note = (
        "实话实说：在过去 2 年真题闭卷测试里，这个周期的波浪判断确实比「闭眼一直猜涨」更准、更稳，可以重点参考。"
        if holdout_verified
        else "实话实说：如果天天都按它猜涨跌，近 2 年整体成绩还没稳定跑赢「闭眼一直猜涨」；所以别把涨跌概率当必中秘籍，重点看它的「到期收盘范围」「剧本切换边界」，以及把握较大的少数日子。"
    )
    return {
        "horizon": h,
        "label": HORIZON_LABELS_ZH[h],
        "target_date": future_dates[h - 1],
        "anchor_degree": active_count.degree,
        "anchor_degree_zh": DEGREE_ZH.get(active_count.degree, active_count.degree),
        "model_arm": chosen_arm,
        "model_arm_zh": ARM_LABELS_ZH[chosen_arm],
        "dev_qualified": dev_qualified,
        "direction_median_conflict": direction_median_conflict,
        "signal_zh": sig_zh,
        "signal_tier": sig_tier,
        "p_up": _clean_float(pred_wave["p_up"]),
        "p_down": _clean_float(pred_wave["p_down"]),
        "frequency_p_up": _clean_float(pred_freq["p_up"]),
        "meta_confidence": _clean_float(pred_wave.get("meta_confidence")),
        "meta_q50": _clean_float(pred_wave.get("meta_q50")),
        "meta_q70": _clean_float(pred_wave.get("meta_q70")),
        "meta_rank_tier": pred_wave.get("meta_rank_tier"),
        "confidence_tier": pred_wave.get("confidence_tier"),
        "selective_action": pred_wave.get("selective_action"),
        "p_downside_breach": _clean_float(pred_wave.get("p_downside_breach")),
        "barrier_stop_return": _clean_float(pred_wave.get("barrier_stop_return")),
        "barrier_stop_price": _clean_float(pred_wave.get("barrier_stop_price")),
        "barrier_target_mode": pred_wave.get("barrier_target_mode"),
        "barrier_moderate_threshold": _clean_float(pred_wave.get("barrier_moderate_threshold")),
        "barrier_elevated_threshold": _clean_float(pred_wave.get("barrier_elevated_threshold")),
        "barrier_cal_precision": _clean_float(pred_wave.get("barrier_cal_precision")),
        "barrier_verified": barrier_verified,
        "selective_verified": selective_verified,
        "q10_price": _clean_float(pred_wave["q10_price"]),
        "q50_price": _clean_float(pred_wave["q50_price"]),
        "q90_price": _clean_float(pred_wave["q90_price"]),
        "q10_return": _clean_float(pred_wave["q10_return"]),
        "q50_return": _clean_float(pred_wave["q50_return"]),
        "q90_return": _clean_float(pred_wave["q90_return"]),
        "path_low_q20_return": _clean_float(pred_wave.get("path_low_q20_return")),
        "path_low_q20_price": _clean_float(pred_wave.get("path_low_q20_price")),
        "invalidation_raw_price": _clean_float(active_count.invalidation_raw_price),
        "invalidation_reason": active_count.invalidation_reason,
        "target_zone_raw": (
            [_clean_float(active_count.target_zone_raw[0]), _clean_float(active_count.target_zone_raw[1])]
            if active_count.target_zone_raw is not None
            else None
        ),
        "projected_path": path,
        "historical_analogs": analogs,
        "backtest": bt_compact,
        "honesty_note": honesty_note,
        "fit_date": pred_wave["fit_date"],
        "latest_label_date": pred_wave["latest_label_date"],
    }


def _deliver_forecast_artifacts(
    project: Project,
    payload: dict[str, Any],
    *,
    market: pd.DataFrame,
    engine: Any,
    out_dir: Path,
    run_id: str,
    as_of: str,
    market_override: pd.DataFrame | None,
    effective_date: str,
    write_sidecar_files: bool,
    retain_forecasts: int | None,
    retain_studies: int | None,
) -> dict[str, Any]:
    if as_of == "latest" and market_override is None:
        ledger_status = record_live_forecast(project, payload)
    else:
        ledger_status = {"recorded": False, "reason": "historical_or_override_run"}
    ledger_summary = reconcile_forward_ledger(project, market, as_of_date=effective_date)
    payload["ledger_record_status"] = ledger_status
    payload["forward_ledger_summary"] = ledger_summary

    is_live_run = as_of == "latest" and market_override is None
    sim_study_dir = (
        Path(str(payload["backtest_report_path"])).parent if payload.get("backtest_report_path") else None
    )
    tail_h1, tail_h5 = (
        compute_tail_sim_predictions(project, market, sim_study_dir)
        if sim_study_dir is not None
        else (None, None)
    )
    sim_bundle = generate_sim_workbench(
        project,
        market,
        as_of=effective_date,
        study_dir=sim_study_dir,
        forecast_payload=payload,
        extra_h1_scored=tail_h1,
        extra_h5_scored=tail_h5,
        include_historical_sim=(sim_study_dir is not None),
        allow_persist_ledger=is_live_run,
        promote_latest=is_live_run,
        retain_sims=retain_forecasts,
    )
    payload["sim_id"] = sim_bundle["sim_id"]
    payload["sim_html_path"] = sim_bundle["sim_html_path"]
    payload["simulation_summary"] = sim_bundle["simulation_summary"]
    payload["paper_portfolio"] = sim_bundle["paper_portfolio"]

    chart_path = out_dir / "chart.html"
    payload["output_dir"] = str(out_dir)
    payload["chart_path"] = str(chart_path)
    payload["report_path"] = None
    payload["json_path"] = None

    weekly_df = engine.weekly.completed_weeks_frame(include_live=True)
    chart_path.write_text(
        render_html_chart(payload, market, weekly_df, embedded_sim_html=sim_bundle["sim_html"]),
        encoding="utf-8",
    )

    if write_sidecar_files:
        report_path = out_dir / "report.md"
        json_path = out_dir / "forecast.json"
        report_path.write_text(render_markdown(payload), encoding="utf-8")
        payload["report_path"] = str(report_path)
        payload["json_path"] = str(json_path)
        write_json(json_path, payload)
        write_json(
            out_dir / "seal.json",
            {
                "sealed_at": now(),
                "files": {
                    "forecast.json": digest(json_path),
                    "report.md": digest(report_path),
                    "chart.html": digest(chart_path),
                },
            },
        )
    if as_of == "latest" and market_override is None:
        _promote_wave_symlink(project.artifacts / "wave-forecasts", run_id)
    prune_wave_forecasts(project, keep=retain_forecasts, protect_ids={run_id})
    prune_wave_sims(project, keep=retain_forecasts, protect_ids={str(sim_bundle["sim_id"])})
    prune_wave_studies(project, keep=retain_studies)
    return payload


def forecast_wave(
    project: Project,
    as_of: str = "latest",
    *,
    market_override: pd.DataFrame | None = None,
    sync_first: bool | None = None,
    offline_context: bool = False,
    run_backtest: bool = True,
    refresh_backtest: bool = False,
    training_sessions: int = TRAINING_SESSIONS,
    calibration_sessions: int = CALIBRATION_SESSIONS,
    holdout_sessions: int = HOLDOUT_SESSIONS,
    context_dir: Path | str | None = None,
    retain_forecasts: int | None = 60,
    retain_studies: int | None = 10,
    provider: str | ProviderBundle | MarketDataProvider | None = None,
    context_provider: ContextDataProvider | None = None,
    provider_dir: Path | str | None = None,
    write_sidecar_files: bool = False,
) -> dict[str, Any]:
    """Generate 1-day, 1-week (5d), and 1-month (21d) Elliott Wave forecasts, report, and HTML/SVG chart."""
    if not run_backtest and refresh_backtest:
        raise ValueError("refresh_backtest=True cannot be combined with run_backtest=False")

    sync_info = pre_forecast_sync(
        project,
        as_of=as_of,
        enabled=sync_first,
        offline_context=offline_context,
        market_override=market_override,
        provider=provider,
        context_provider=context_provider,
        provider_dir=provider_dir,
    )
    full_market, market, market_sha, effective_date = _prepare_forecast_market(
        project, as_of, market_override
    )
    anchor_close = float(market["close"].iloc[-1])
    anchor_index_close = float(market["index_close"].iloc[-1])
    price_scale = anchor_close / anchor_index_close

    resolved_ctx, context_mode, context_warning, spot_ndx_warning = _resolve_forecast_context(
        project, market, as_of, market_override, offline_context, context_dir
    )

    engine, snaps = run_swings(market)
    analyses: dict[str, DegreeAnalysis] = analyze_snapshot(snaps, ordinary_control=False)
    base_features = build_wave_features(market, ordinary_control=False)
    features = build_enriched_wave_features(market, context_dir=resolved_ctx, base_wave=base_features)
    if not bool(features["eligible"].iloc[-1]):
        raise ValueError("Latest bar lacks >= 252 continuous verified contract sessions")
    peer_cache = build_peer_panel_cache(market, horizons=WAVE_HORIZONS, context_dir=resolved_ctx)

    future_dates, calendar_source = _future_trading_dates(project, effective_date, count=25)
    calendar_fallback_warning = (
        "交易日历回退提示：未命中 CME 节假日日历元数据，未来到期日按工作日估算，节假日前后请留意实际结算顺延。"
        if calendar_source == "business_day_fallback"
        else None
    )
    latest_completed = ((sync_info or {}).get("session_status") or {}).get("latest_completed_session")
    upstream_lag_warning = (
        f"刚收盘场次（{latest_completed}）上游行情尚在结算宽限期内未入库，本次预判仍基于上一完结场次（{effective_date}）收盘价。"
        if (
            as_of == "latest"
            and market_override is None
            and latest_completed
            and str(latest_completed) > effective_date
        )
        else None
    )

    backtest_result: dict[str, Any] | None = None
    if run_backtest:
        backtest_result = backtest_wave(
            project,
            market,
            market_sha256=(
                market_sha
                if len(market) == len(full_market) and effective_date == str(full_market["date"].iloc[-1])
                else None
            ),
            as_of=effective_date,
            force=bool(refresh_backtest),
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            holdout_sessions=holdout_sessions,
            context_dir=resolved_ctx,
            promote_latest=(as_of == "latest" and market_override is None),
            allow_epoch_reuse=bool(not refresh_backtest and as_of == "latest" and market_override is None),
            retain_studies=retain_studies,
        )

    horizons_out = {
        str(h): _forecast_single_horizon(
            h,
            market=market,
            features=features,
            analyses=analyses,
            backtest_result=backtest_result,
            offline_context=offline_context,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            peer_cache=peer_cache,
            resolved_ctx=resolved_ctx,
            anchor_close=anchor_close,
            price_scale=price_scale,
            effective_date=effective_date,
            future_dates=future_dates,
        )
        for h in WAVE_HORIZONS
    }

    degrees_out: dict[str, Any] = {}
    top_radar: dict[str, Any] | None = None
    for deg_name in ("daily_minor", "daily_intermediate", "daily_major", "weekly_primary"):
        ana = analyses[deg_name]
        is_wk = deg_name == "weekly_primary"
        cur_idx = snaps[deg_name].bar_index
        pri = _serialize_count(ana.primary, price_scale, cur_idx, future_dates, is_weekly=is_wk)
        alt = (
            _serialize_count(ana.alternate, price_scale, cur_idx, future_dates, is_weekly=is_wk)
            if ana.alternate is not None
            else None
        )
        degrees_out[deg_name] = {
            "degree": deg_name,
            "degree_zh": DEGREE_ZH[deg_name],
            "timeframe": ana.timeframe,
            "log_scale": ana.log_scale,
            "live_direction": int(ana.live.direction),
            "live_extreme_date": ana.live.extreme_date,
            "live_extreme_raw_price": _clean_float(ana.live.extreme_index_price * price_scale)
            if math.isfinite(ana.live.extreme_index_price)
            else None,
            "live_pullback_atr": _clean_float(ana.live.pullback_atr),
            "primary": pri,
            "alternate": alt,
        }
        ext_d = pri["extension_alert"]
        if top_radar is None or ext_d["stage"] > top_radar["stage"]:
            top_radar = {**ext_d, "source_degree": deg_name, "source_degree_zh": DEGREE_ZH[deg_name]}

    radar_stage_val = int((top_radar or {}).get("stage") or 0)
    h1_ref = horizons_out.get("1")
    for h_s in ("1", "5", "21"):
        if h_s in horizons_out:
            horizons_out[h_s]["execution_guidance"] = build_horizon_execution_guidance(
                horizons_out[h_s],
                h1_item=h1_ref,
                radar_stage=radar_stage_val,
                is_month=(h_s == "21"),
            )

    latest_vol = float(market["volume"].iloc[-1]) if pd.notna(market["volume"].iloc[-1]) else 0.0
    volume_warning = (
        "最新这一天的成交量交易所还没同步过来（显示为 0），系统已自动跳过成交量判断，不会误报成缩量。"
        if latest_vol <= 0.0
        else None
    )

    run_id = uuid.uuid4().hex[:16]
    out_dir = project.artifacts / "wave-forecasts" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    playbooks, checklist = _build_strategy_playbooks(anchor_close, horizons_out, degrees_out)

    payload: dict[str, Any] = {
        "id": run_id,
        "created_at": now(),
        "requested_as_of": as_of,
        "effective_date": effective_date,
        "contract": str(market["contract"].iloc[-1]) if "contract" in market.columns else None,
        "anchor_close": _clean_float(anchor_close),
        "anchor_index_close": _clean_float(anchor_index_close),
        "price_scale": _clean_float(price_scale),
        "latest_volume": _clean_float(latest_vol),
        "volume_warning": volume_warning,
        "calendar_source": calendar_source,
        "calendar_fallback_warning": calendar_fallback_warning,
        "upstream_lag_warning": upstream_lag_warning,
        "spot_ndx_warning": spot_ndx_warning,
        "wave_code_sha256": wave_code_digest(),
        "context_fingerprint": _context_fingerprint(resolved_ctx),
        "context_mode": context_mode,
        "context_warning": context_warning,
        "market_sha256": market_sha,
        "sync_info": sync_info,
        "horizons": horizons_out,
        "degrees": degrees_out,
        "fifth_extension_radar": top_radar,
        "strategy_playbooks": playbooks,
        "turning_point_checklist": checklist,
        "backtest_summary": backtest_result["summary"] if backtest_result is not None else None,
        "backtest_event_stats": backtest_result["event_stats"] if backtest_result is not None else None,
        "backtest_report_path": backtest_result["report_path"] if backtest_result is not None else None,
        "backtest_reused_epoch": bool(backtest_result.get("reused_epoch_study", False)) if backtest_result is not None else False,
        "backtest_study_lag_sessions": int(backtest_result.get("study_lag_sessions", 0)) if backtest_result is not None else 0,
    }
    return _deliver_forecast_artifacts(
        project,
        payload,
        market=market,
        engine=engine,
        out_dir=out_dir,
        run_id=run_id,
        as_of=as_of,
        market_override=market_override,
        effective_date=effective_date,
        write_sidecar_files=write_sidecar_files,
        retain_forecasts=retain_forecasts,
        retain_studies=retain_studies,
    )


__all__ = [
    "DEGREE_ZH",
    "EXT_STAGE_ZH",
    "PATTERN_ZH",
    "PHASE_ZH",
    "VOL_STATUS_ZH",
    "_build_strategy_playbooks",
    "_fp",
    "_future_trading_dates",
    "_historical_analogs",
    "_plain_wave_explanation",
    "_project_wave_path",
    "_serialize_count",
    "forecast_wave",
    "prune_wave_forecasts",
]
