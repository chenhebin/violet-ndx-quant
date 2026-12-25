"""Command-line entry points for the complete local research workflow."""

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import uuid
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from .features import build_features_for_config, resolve_project_context_dir
from .market import (
    check_market_staleness,
    download_contracts,
    exchange_today,
    load_continuous_market as load_market,
    pre_forecast_sync,
    prepare_market,
    sync,
    update_market,
    validate_bars,
)
from .models import ModelConfig
from .engine import default_start, scheduled_forecast
from .project import Project, ROOT, code_digest, digest, now, write_json
from .research import create_study, develop, holdout, report
from .study import open_study
from .tradingview import session_calendar


def selected_config(study, horizon, as_of, project=None):
    if study is None:
        window = "expanding" if int(horizon) == 1 else "rolling"
        return (
            ModelConfig(group="nq_enhanced", estimator="nq_calibrated", window=window),
            "default_nq_calibrated_configuration",
        )
    handle = open_study(project or Project(), study, require_selection=True)
    directory, protocol = handle.directory, handle.protocol
    if as_of < protocol["holdout_start"]:
        raise ValueError("Selected configuration used later development data. Choose an as-of date after development.")
    selection = handle.selection
    return ModelConfig(**selection["selections"][str(horizon)]["config"]), str(directory.resolve())


def predict_or_train(
    project,
    as_of,
    study=None,
    training_only=False,
    *,
    sync_first=None,
    offline_context=False,
    provider=None,
    provider_dir=None,
):
    sync_info = pre_forecast_sync(
        project,
        as_of=as_of,
        enabled=sync_first,
        offline_context=offline_context,
        frozen_study=(study is not None),
        provider=provider,
        provider_dir=provider_dir,
    )
    with project.lock("forecast"):
        return _predict_or_train(
            project,
            as_of,
            study,
            training_only,
            offline_context=offline_context,
            sync_info=sync_info,
        )


def _predict_or_train(project, as_of, study=None, training_only=False, *, offline_context=False, sync_info=None):
    handle = open_study(project, study, require_selection=True) if study is not None else None
    today = exchange_today()
    requested = today if as_of == "latest" else as_of
    datetime.strptime(requested, "%Y-%m-%d")
    if requested > today:
        raise ValueError("Requested analysis date has not occurred")
    path = load_market(project)
    market = pd.read_parquet(path, filters=[("date", "<=", requested)]).reset_index(drop=True)
    if market.empty:
        raise ValueError("No data at the requested time")
    effective = market.date.iloc[-1]
    if handle is not None:
        handle.validate_prediction_market(market)
    if as_of == "latest":
        check_market_staleness(project, str(effective), allow_missing_snapshot=False)

    chosen_configs = {h: selected_config(study, h, effective, project) for h in (1, 5)}
    uses_nq_context = any(cfg.group == "nq_enhanced" for cfg, _ in chosen_configs.values())
    resolved_ctx = resolve_project_context_dir(project)
    context_mode = "standard"
    context_warning = None
    if uses_nq_context:
        if offline_context:
            resolved_ctx = project.artifacts / ".offline-empty-context"
            context_mode = "offline_pure_nq"
            context_warning = "离线纯量价降级模式：已显式关闭外部期权/宏观风向标，仅使用纳指纯量价特征运行。"
        elif as_of == "latest":
            from .nq_context import check_context_freshness

            freshness = check_context_freshness(market, resolved_ctx)
            if not freshness["fresh"]:
                raise ValueError(
                    f"External NQ context data missing or stale "
                    f"(missing={freshness['missing_sources']}, stale={list(freshness['stale_sources'])}). "
                    f"Run './scripts/sync_nq.sh' (or pass '--sync'), or pass '--offline-context' "
                    f"to degrade explicitly to pure-NQ mode."
                )

    run_id = uuid.uuid4().hex
    directory = project.artifacts / "predictions" / run_id
    directory.mkdir(parents=True)
    feat_cache = {}
    results, models = [], []
    for horizon in (1, 5):
        config, selection_source = chosen_configs[horizon]
        features = build_features_for_config(market, config, context_dir=resolved_ctx, cache=feat_cache)
        if not bool(features.eligible.iloc[-1]):
            raise ValueError("Latest data lack a continuous verified contract history")
        if handle is None:
            start = default_start(config)
        else:
            matches = market.index[market.date == handle.protocol["holdout_start"]]
            if not len(matches):
                raise ValueError("Forecast schedule origin is missing from market history")
            start = int(matches[0])
        bundle, prediction, state = scheduled_forecast(project, market, features, config, horizon, start,
                                                      handle.selection_sha256 if handle else None)
        model_path = directory / f"h{horizon}.joblib"
        joblib.dump(bundle, model_path)
        metadata = {"created_at": now(), "fit_date": bundle.fit_date, "latest_label_date": bundle.latest_label_date,
                    "config": asdict(config), "code_sha256": code_digest(), "market_sha256": digest(path),
                    "model_sha256": digest(model_path), "selection_source": selection_source,
                    "selection_sha256": handle.selection_sha256 if handle else None,
                    "schedule_start": state["request"]["schedule_start"],
                    "next_fit_index": state["next_fit_index"], "state_restored": state["restored"]}
        write_json(directory / f"h{horizon}-manifest.json", metadata)
        models.append(str(model_path))
        if not training_only:
            result = prediction
            result["geometry"] = {name: float(features.iloc[-1][name]) for name in
                                  ["s1_impulse_up", "s1_impulse_down", "s1_abc_zigzag", "s1_abc_flat", "s1_unresolved"]}
            results.append(result)
    payload = {"id": run_id, "created_at": now(), "requested_as_of": as_of, "effective_date": effective,
               "data_available_at": market.available_at.iloc[-1], "data_vintage": "retrospective_provider_snapshot",
               "context_mode": context_mode, "context_warning": context_warning, "sync_info": sync_info,
               "models": models, "forecasts": results, "market_sha256": digest(path), "code_sha256": code_digest(),
               "selection_sha256": handle.selection_sha256 if handle else None,
               "validation_status": "unvalidated_configuration" if handle is None else "frozen_study_configuration"}
    if handle is not None and handle.protocol.get("research_context", {}).get("kind") == "downside_optimization":
        payload["validation_status"] = "research_only_no_independent_forward_validation"
    write_json(directory / "prediction.json", payload)
    lines = ["# 纳指期货走势概率", "", f"有效数据截止交易日 {effective}。", "",
             "概率以非零收益为条件，价格区间使用剔除换月价差的连续分析口径。", ""]
    sync_note = (sync_info or {}).get("status_note_zh")
    if sync_note:
        lines += [f"> 🔄 **{sync_note}**", ""]
    if context_warning:
        lines += [f"> ⚠️ **{context_warning}**", ""]
    if payload["validation_status"] == "research_only_no_independent_forward_validation":
        lines += ["本版本仅完成历史研究，尚未通过新的独立前向验证；未通过开发期门槛时使用频率基线。", ""]
    for item in results:
        tier = item.get("confidence_tier", "neutral")
        lines += [f"## 未来{item['horizon']}个交易日", "",
                  f"上涨概率 {item['p_up']:.1%}，下跌概率 {item['p_down']:.1%}（把握分级：`{tier}`）。",
                  f"80%价格区间 {item['q10_price']:.2f} 至 {item['q90_price']:.2f}，中位数 {item['q50_price']:.2f}。",
                  f"特征组 `{item['feature_group']}`，模型拟合日期 {item['fit_date']}。", ""]
    (directory / "report.md").write_text("\n".join(lines))
    project.register_experiment(run_id, "train" if training_only else "prediction", "completed", {"as_of": as_of}, directory)
    return {"output": str(directory), **payload}


def parser():
    command = argparse.ArgumentParser(description="纳指100期货因果预测研究")
    command.add_argument("--root", type=Path, default=ROOT, help="Project-local data/artifact root")
    sub = command.add_subparsers(dest="command", required=True)
    def _add_provider_flags(target) -> None:
        target.add_argument(
            "--provider",
            default=None,
            help="Registered data provider adapter (e.g. 'tradingview' default, 'local' for CSV/Parquet directory)",
        )
        target.add_argument(
            "--provider-dir",
            type=Path,
            default=None,
            help="Local directory containing vendor CSV/Parquet files when using --provider local",
        )

    download = sub.add_parser("sync", help="Fetch or incrementally update NQ1 daily data")
    download.add_argument("--start", default="1999-01-01")
    download.add_argument("--end", default=None)
    download.add_argument("--full", action="store_true")
    download.add_argument("--settlement-as-close", action="store_true", help="Request settlement closes instead of last-trade closes")
    _add_provider_flags(download)
    contracts = sub.add_parser("sync-contracts", help="Fetch actual dated contracts for rollover verification")
    contracts.add_argument("--refresh", action="store_true")
    contracts.add_argument("--settlement-as-close", action="store_true", help="Request settlement closes instead of last-trade closes")
    contracts.add_argument("--workers", type=int, default=3, help="Concurrent contract downloads")
    _add_provider_flags(contracts)
    sub.add_parser("prepare-data", help="Build a contract-verified continuous return chain")
    sub.add_parser("validate-data", help="Inspect local data quality and contract coverage")
    update = sub.add_parser("update-data", help="One-shot pipeline: sync NQ1!, update dated contracts, build continuous chain, validate, and sync NQ context")
    update.add_argument("--start", default="1999-01-01")
    update.add_argument("--end", default=None)
    update.add_argument("--full", action="store_true", help="Rebuild full history and refresh all dated contracts")
    update.add_argument("--refresh-contracts", action="store_true", help="Force refresh dated contracts even on incremental sync")
    update.add_argument("--settlement-as-close", action="store_true", help="Request settlement closes instead of last-trade closes")
    update.add_argument("--workers", type=int, default=3, help="Concurrent contract downloads")
    update.add_argument("--skip-context", action="store_true", help="Skip external NQ option/macro/peer context sync")
    update.add_argument("--keep-snapshots", type=int, default=20, help="Number of recent context snapshots to retain (0 disables pruning)")
    update.add_argument("--keep-market-snapshots", type=int, default=90, help="Number of recent NQ market/derived snapshots to retain (0 disables pruning)")
    _add_provider_flags(update)
    ctx_cmd = sub.add_parser("sync-context", help="Sync versioned external NQ option, macro, and roll-safe peer futures context snapshot")
    ctx_cmd.add_argument("--start", default="1999-01-01")
    ctx_cmd.add_argument("--end", default=None)
    ctx_cmd.add_argument("--full", action="store_true", help="Refresh dated peer quarterly contracts as well")
    ctx_cmd.add_argument("--settlement-as-close", action="store_true", help="Request settlement closes instead of last-trade closes")
    ctx_cmd.add_argument("--keep-snapshots", type=int, default=20, help="Number of recent context snapshots to retain (0 disables pruning)")
    _add_provider_flags(ctx_cmd)
    study = sub.add_parser("register-study", help="Freeze candidates, data version, and a 504-origin holdout")
    study.add_argument("--development-sessions", type=int, default=None)
    for name in ("backtest", "holdout", "report"):
        entry = sub.add_parser(name)
        entry.add_argument("--study", type=Path, required=True)
    def _add_pre_sync_flags(target) -> None:
        sync_grp = target.add_mutually_exclusive_group()
        sync_grp.add_argument(
            "--sync",
            dest="sync",
            action="store_true",
            default=None,
            help="Run pre-forecast data sync before execution (enabled automatically by default on live forecasts)",
        )
        sync_grp.add_argument(
            "--no-sync",
            dest="sync",
            action="store_false",
            help="Skip automatic pre-forecast data sync and run strictly on existing local snapshots",
        )

    for name in ("train", "predict"):
        entry = sub.add_parser(name)
        entry.add_argument("--as-of", default="latest")
        entry.add_argument("--study", type=Path)
        _add_pre_sync_flags(entry)
        entry.add_argument("--offline-context", action="store_true", help="Degrade explicitly to pure-NQ mode without external context")
        _add_provider_flags(entry)
    wf = sub.add_parser("wave-forecast", help="Run 1-day, 1-week (5d), and 1-month (21d) Elliott Wave forecast and HTML chart")
    wf.add_argument("--as-of", default="latest", help="Analysis cutoff date YYYY-MM-DD or latest")
    _add_pre_sync_flags(wf)
    wf.add_argument("--offline-context", action="store_true", help="Degrade explicitly to pure-NQ wave mode without external context")
    wf.add_argument("--skip-backtest", action="store_true", help="Skip 27-year historical accuracy verification")
    wf.add_argument(
        "--refresh-backtest",
        action="store_true",
        help="Force full 27-year backtest recomputation instead of reusing active 21-day epoch study",
    )
    wf.add_argument("--keep-forecasts", type=int, default=60, help="Number of recent wave-forecasts folders to retain (0 disables pruning)")
    wf.add_argument("--keep-studies", type=int, default=10, help="Number of recent wave-studies folders to retain (0 disables pruning)")
    _add_provider_flags(wf)
    wf.add_argument("--open", dest="open_chart", action="store_true", help="Open generated interactive chart.html in browser")
    wf.add_argument("--json", dest="as_json", action="store_true", help="Print JSON payload instead of Chinese summary")
    wb = sub.add_parser("wave-backtest", help="Run 27-year strictly causal walk-forward accuracy test for 1d, 1w, and 1m")
    wb.add_argument("--as-of", default="latest", help="Cutoff date YYYY-MM-DD or latest")
    wb.add_argument("--sync", action="store_true", help="Sync latest market and context data before running backtest")
    wb.add_argument("--offline-context", action="store_true", help="Run backtest in pure-NQ offline mode without external context")
    wb.add_argument("--force", action="store_true", help="Recompute instead of reusing sealed cache")
    wb.add_argument("--keep-studies", type=int, default=10, help="Number of recent wave-studies folders to retain (0 disables pruning)")
    _add_provider_flags(wb)
    wb.add_argument("--json", dest="as_json", action="store_true", help="Print full JSON summary")
    ws = sub.add_parser("wave-sim", help="Generate standalone Virtual Account & Profitability Workbench HTML (sim.html)")
    ws.add_argument("--as-of", default="latest", help="Cutoff date YYYY-MM-DD or latest")
    ws.add_argument("--start-date", default=None, help="Optional custom range start date YYYY-MM-DD for profit calculation")
    ws.add_argument("--end-date", default=None, help="Optional custom range end date YYYY-MM-DD for profit calculation")
    ws.add_argument("--study", type=Path, default=None, help="Explicit wave-studies/<id> directory (defaults to latest)")
    ws.add_argument("--initial-capital", type=float, default=100_000.0, help="Starting account equity in USD")
    ws.add_argument("--profile", choices=("qqq_1x", "mnq_futures", "both"), default="both", help="Account profile to display in terminal")
    ws.add_argument("--cost-mult", type=float, choices=(1.0, 2.0, 3.0), default=1.0, help="Transaction friction stress multiplier")
    ws.add_argument("--no-cache", action="store_true", help="Recompute instead of reusing sim-summary.json")
    ws.add_argument("--keep-sims", type=int, default=60, help="Number of recent wave-sims HTML folders to retain")
    ws.add_argument("--open", dest="open_sim", action="store_true", help="Open generated standalone sim.html in browser")
    ws.add_argument("--json", dest="as_json", action="store_true", help="Print JSON simulation payload")
    return command


def main():
    args = parser().parse_args()
    project = Project(args.root)
    try:
        if args.command == "sync":
            end = args.end or exchange_today()
            result = sync(
                project,
                args.start,
                end,
                args.full,
                settlement_as_close=args.settlement_as_close,
                provider=args.provider,
                provider_dir=args.provider_dir,
            )
        elif args.command == "sync-contracts":
            result = download_contracts(
                project,
                pd.read_parquet(project.latest_snapshot()),
                args.refresh,
                settlement_as_close=args.settlement_as_close,
                max_workers=args.workers,
                provider=args.provider,
                provider_dir=args.provider_dir,
            )
        elif args.command == "prepare-data":
            path, quality = prepare_market(project)
            result = {"output": str(path), **quality}
        elif args.command == "validate-data":
            source = project.latest_snapshot()
            result = {"bars": validate_bars(pd.read_parquet(source)), "source": json.loads((source.parent / "manifest.json").read_text())}
            prepared = source.parent / "continuous-manifest.json"
            if prepared.exists():
                result["contracts"] = json.loads(prepared.read_text())
        elif args.command == "update-data":
            result = update_market(
                project,
                start=args.start,
                end=args.end,
                full=args.full,
                refresh_contracts=args.refresh_contracts,
                settlement_as_close=args.settlement_as_close,
                max_workers=args.workers,
                sync_context=not args.skip_context,
                retain_context_snapshots=args.keep_snapshots,
                retain_market_snapshots=args.keep_market_snapshots,
                provider=args.provider,
                provider_dir=args.provider_dir,
            )
        elif args.command == "sync-context":
            from .nq_context import sync_nq_context

            result = sync_nq_context(
                project,
                start=args.start,
                end=args.end,
                refresh_peer_contracts=args.full,
                settlement_as_close=args.settlement_as_close,
                retain_snapshots=args.keep_snapshots,
                provider=args.provider,
                provider_dir=args.provider_dir,
            )
        elif args.command == "register-study":
            result = {"study": str(create_study(project, load_market(project), args.development_sessions))}
        elif args.command == "backtest":
            result = develop(project, args.study)
        elif args.command == "holdout":
            result = holdout(project, args.study)
        elif args.command == "report":
            handle = open_study(project, args.study, current_code=False)
            if handle.protocol.get("research_context", {}).get("kind") == "downside_optimization":
                from .optimization import optimization_report
                result = {"report": str(optimization_report(project, args.study))}
            else:
                result = {"report": str(report(args.study, project))}
        elif args.command == "wave-forecast":
            import webbrowser
            from .wave.forecast import forecast_wave
            from .wave.render import render_terminal_summary

            if args.skip_backtest and args.refresh_backtest:
                raise ValueError("--skip-backtest and --refresh-backtest cannot be used together")
            result = forecast_wave(
                project,
                as_of=args.as_of,
                sync_first=args.sync,
                offline_context=args.offline_context,
                run_backtest=not args.skip_backtest,
                refresh_backtest=args.refresh_backtest,
                retain_forecasts=args.keep_forecasts,
                retain_studies=args.keep_studies,
                provider=args.provider,
                provider_dir=args.provider_dir,
            )
            if args.open_chart and result.get("chart_path"):
                webbrowser.open(Path(result["chart_path"]).resolve().as_uri())
            if args.as_json:
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(render_terminal_summary(result))
            return
        elif args.command == "wave-backtest":
            from .wave.backtest import backtest_wave, render_backtest_markdown

            if args.sync:
                pre_forecast_sync(
                    project,
                    as_of=args.as_of,
                    enabled=True,
                    offline_context=args.offline_context,
                    provider=args.provider,
                    provider_dir=args.provider_dir,
                )
            market_path = load_market(project)
            market_df = pd.read_parquet(market_path).reset_index(drop=True)
            cutoff = exchange_today() if args.as_of == "latest" else args.as_of
            ctx_override = (project.artifacts / ".offline-empty-context") if args.offline_context else None
            result = backtest_wave(
                project,
                market_df,
                market_sha256=digest(market_path) if cutoff >= str(market_df["date"].iloc[-1]) else None,
                as_of=cutoff,
                force=args.force,
                context_dir=ctx_override,
                retain_studies=args.keep_studies,
            )
            if args.as_json:
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(render_backtest_markdown(result["summary"], result["event_stats"]))
                print(f"回测报告已保存至：{result['report_path']}")
            return
        elif args.command == "wave-sim":
            import webbrowser
            from .sim import evaluate_custom_range_from_summary, generate_sim_workbench, render_sim_terminal_report
            from .sim.html_report import format_sim_terminal_line
            from .sim.study_runner import render_custom_range_terminal_report
            from .wave.sim_bridge import compute_tail_sim_predictions

            market_df = pd.read_parquet(load_market(project)).reset_index(drop=True)
            eff_mkt = (
                market_df[market_df["date"] <= str(args.as_of)].reset_index(drop=True)
                if args.as_of != "latest"
                else market_df
            )
            tail_h1, tail_h5 = compute_tail_sim_predictions(
                project, eff_mkt, args.study, use_cache=not args.no_cache
            )
            sim_bundle = generate_sim_workbench(
                project,
                market_df if args.as_of != "latest" else None,
                as_of=args.as_of,
                study_dir=args.study,
                initial_capital=args.initial_capital,
                extra_h1_scored=tail_h1,
                extra_h5_scored=tail_h5,
                use_cache=not args.no_cache,
                allow_persist_ledger=(args.as_of == "latest"),
                promote_latest=(args.as_of == "latest"),
                retain_sims=args.keep_sims,
            )
            if args.open_sim and sim_bundle.get("sim_html_path"):
                webbrowser.open(Path(sim_bundle["sim_html_path"]).resolve().as_uri())
            sim_res = sim_bundle.get("simulation_summary")
            p_keys = ("qqq_1x", "mnq_futures") if args.profile == "both" else (args.profile,)
            custom_slices = (
                {
                    pk: evaluate_custom_range_from_summary(
                        sim_res,
                        args.start_date or str(sim_res.get("data_start") or ""),
                        args.end_date or str(sim_res.get("data_end") or ""),
                        profile_key=pk,
                        cost_multiplier=args.cost_mult,
                        initial_capital=args.initial_capital,
                    )
                    for pk in p_keys
                }
                if (sim_res is not None and (args.start_date or args.end_date))
                else None
            )
            if args.as_json:
                out_json = {k: v for k, v in sim_bundle.items() if k != "sim_html"}
                if custom_slices is not None:
                    out_json["custom_range"] = custom_slices
                print(json.dumps(out_json, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                if sim_res is not None:
                    if custom_slices is not None:
                        print(
                            "\n\n".join(
                                render_custom_range_terminal_report(custom_slices[pk], sim_res) for pk in p_keys
                            )
                        )
                    else:
                        print(
                            "\n\n".join(
                                render_sim_terminal_report(sim_res, profile_key=pk, cost_multiplier=args.cost_mult)
                                for pk in p_keys
                            )
                        )
                order_line = format_sim_terminal_line(None, sim_bundle.get("paper_portfolio"))
                if order_line:
                    print(f"\n{order_line}")
                print(f"虚拟工作台与模拟盈利报告（独立单文件 HTML）：{sim_bundle['sim_html_path']}")
            return
        else:
            result = predict_or_train(
                project,
                args.as_of,
                args.study,
                args.command == "train",
                sync_first=args.sync,
                offline_context=args.offline_context,
                provider=args.provider,
                provider_dir=args.provider_dir,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
