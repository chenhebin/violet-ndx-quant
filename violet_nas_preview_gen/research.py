"""Pre-registered development comparisons and a once-revealed holdout."""

from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from .evaluation import reality_check, score
from .features import build_features_for_config, resolve_project_context_dir
from .models import ModelConfig

LEARNED_ESTIMATORS = ("logistic", "boosting", "nq_calibrated")
GROUP_ORDER = (
    "basic",
    "downside",
    "downside_structure",
    "geometry",
    "wave",
    "ratios",
    "ordinary_control",
    "context",
    "nq_enhanced",
)
from .project import Project, code_digest, content_digest, digest, frame_digest, now, write_json
from .replay import replay
from .study import open_study
from .engine import default_start


def configs():
    candidates = [ModelConfig(estimator=name) for name in ("frequency", "always_up", "momentum")]
    for group in ("basic", "geometry", "wave", "ratios", "context", "ordinary_control"):
        for estimator in ("logistic", "boosting"):
            for window in ("rolling", "expanding"):
                candidates.append(ModelConfig(group=group, estimator=estimator, window=window))
    for group in ("basic", "context", "nq_enhanced"):
        for window in ("rolling", "expanding"):
            candidates.append(ModelConfig(group=group, estimator="nq_calibrated", window=window))
    return candidates


def create_study(project, market_path, development_sessions=None, candidate_configs=None, research_context=None, selection_rule=None):
    registered = list(candidate_configs) if candidate_configs is not None else configs()
    if not registered or len({config.key for config in registered}) != len(registered):
        raise ValueError("Candidate configurations must be nonempty and unique")
    for config in registered:
        config.validate()
    market_path = Path(market_path).resolve()
    market = pd.read_parquet(market_path)
    last_origin = len(market) - 6
    holdout_start = last_origin - 503
    development_end = holdout_start - 6
    # 252 feature warmup, 1260 training, 252 calibration, and both label gaps.
    first_origin = max(default_start(config) for config in registered)
    if development_sessions is not None:
        if development_sessions < 21:
            raise ValueError("Use at least 21 development sessions")
        first_origin = max(first_origin, development_end - development_sessions + 1)
    if first_origin > development_end:
        raise ValueError("Insufficient history for training, development, and a 504-origin holdout")
    study_id = uuid.uuid4().hex
    directory = project.artifacts / "studies" / study_id
    directory.mkdir(parents=True)
    protocol = {
        "id": study_id, "schema_version": 2, "created_at": now(), "status": "registered",
        "market_path": str(market_path.relative_to(project.root)), "market_sha256": digest(market_path),
        "code_sha256": code_digest(), "horizons": [1, 5], "holdout_sessions": 504,
        "development_start": market.date.iloc[first_origin], "development_end": market.date.iloc[development_end],
        "holdout_start": market.date.iloc[holdout_start], "holdout_end": market.date.iloc[last_origin],
        "data_end": market.date.iloc[-1], "configs": [asdict(config) for config in registered],
        "selection": selection_rule or "Highest development accuracy among learned models with Brier below frequency baseline; ties use Brier then fewer feature groups. If none qualify, keep frequency baseline and report unproven skill.",
        "research_context": research_context or {},
        "scope": "Historical causal replay on a retrospective provider snapshot; pre-existing research exposure is acknowledged.",
        "flat_rule": "Exclude exact zero returns from direction metrics; report count; probabilities conditional on nonzero return.",
        "special_ratios": [0.236, 0.382, 0.5, 0.618, 0.763],
        "special_ratio_provenance": "0.763 is preserved as supplied screenshot hypothesis; 0.318 illustration conflicts with 0.382 text; use text value 0.382.",
        "bootstrap": {"block": 20, "repeats": 1000, "seed": 73142},
        "schedule": "First prediction origin anchors cadence; replay and CLI share ForecastEngine.",
    }
    write_json(directory / "protocol.json", protocol)
    write_json(directory / "study-seal.json", {"protocol_sha256": digest(directory / "protocol.json")})
    project.register_experiment(study_id, "study", "registered", protocol, directory)
    return directory


def load_protocol(project, directory):
    study = open_study(project, directory)
    return study.directory, study.protocol, study.market_path


def run_candidate(project, directory, market, features, config, horizon, first, last, intervals):
    request = {"config": asdict(config), "horizon": horizon, "first": first, "last": last,
               "intervals": intervals, "market_sha256": frame_digest(market),
               "features_sha256": frame_digest(features), "code_sha256": code_digest()}
    identity = content_digest(request)
    target = Path(directory) / f"h{horizon}" / f"{config.key}-{identity}"
    lock_id = content_digest(str(target.resolve()))
    with project.lock(f"candidate-{lock_id}"):
        return _run_candidate(project, Path(directory), target, request, market, features,
                              config, horizon, first, last, intervals)


def _run_candidate(project, directory, target, request, market, features, config, horizon, first, last, intervals):
    target.mkdir(parents=True, exist_ok=True)
    result_path = target / "metrics.json"
    complete = target / "completion.json"
    if complete.exists():
        manifest = json.loads(complete.read_text())
        if manifest["request"] != request:
            raise ValueError("Cached candidate request changed")
        for name, expected in manifest["files"].items():
            if digest(target / name) != expected:
                raise ValueError(f"Sealed candidate artifact changed: {name}")
        return json.loads(result_path.read_text())
    identity = content_digest({"request": request, "directory": str(directory.resolve())})
    project.register_experiment(identity, "candidate", "running", asdict(config), target)
    try:
        with (target / "predictions.jsonl").open("w") as handle:
            def save(record):
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()
            predictions, skipped = replay(market, features, config, horizon, first, last, intervals, save)
        prediction_path = target / "predictions.parquet"
        predictions.to_parquet(prediction_path, index=False)
        write_json(target / "prediction-seal.json", {"sealed_at": now(), "sha256": digest(prediction_path)})
        metrics, evaluated = score(predictions, market, horizon)
        metrics.update({"config": asdict(config), "key": config.key, "skipped": len(skipped),
                        "artifact": str(target.relative_to(directory)),
                        "requested_origins": last - first + 1, "coverage": len(predictions) / (last - first + 1)})
        evaluated.to_parquet(target / "scored.parquet", index=False)
        write_json(target / "skipped.json", skipped)
        write_json(result_path, metrics)
        write_json(complete, {"request": request, "files": {name: digest(target / name) for name in
                   ("predictions.parquet", "prediction-seal.json", "metrics.json", "scored.parquet", "skipped.json")}})
        project.register_experiment(identity, "candidate", "completed", asdict(config), target)
        return metrics
    except Exception as error:
        write_json(target / "failure.json", {"error": str(error), "at": now()})
        project.register_experiment(identity, "candidate", "failed", asdict(config), target)
        raise


def develop(project, directory):
    with project.lock("research"):
        directory, protocol, market_path = load_protocol(project, directory)
        if protocol.get("research_context", {}).get("kind") == "downside_optimization":
            raise ValueError("Use scripts/run_optimization.py for the registered optimization workflow")
        if (directory / "holdout-access.json").exists():
            raise ValueError("Holdout has been opened. This study is frozen for further development.")
        market = pd.read_parquet(market_path, filters=[("date", "<", protocol["holdout_start"])]).reset_index(drop=True)
        resolved_ctx = resolve_project_context_dir(project)
        feat_cache = {}
        for config_dict in protocol["configs"]:
            build_features_for_config(market, ModelConfig(**config_dict), context_dir=resolved_ctx, cache=feat_cache)
        first = int(np.flatnonzero(market.date >= protocol["development_start"])[0])
        last = int(np.flatnonzero(market.date <= protocol["development_end"])[-1])
        learned_set = set(LEARNED_ESTIMATORS)
        order = {name: i for i, name in enumerate(GROUP_ORDER)}
        selections, summaries = {}, {}
        for horizon in protocol["horizons"]:
            results = []
            with ThreadPoolExecutor(max_workers=3) as executor:
                pending = {}
                for config_dict in protocol["configs"]:
                    config = ModelConfig(**config_dict)
                    feature_frame = build_features_for_config(market, config, context_dir=resolved_ctx, cache=feat_cache)
                    future = executor.submit(run_candidate, project, directory / "development", market,
                                             feature_frame, config, horizon, first, last, False)
                    pending[future] = config
                for future in as_completed(pending):
                    metrics = future.result()
                    results.append(metrics)
                    print(json.dumps({"phase": "development", "horizon": horizon, "candidate": pending[future].key,
                                      "accuracy": metrics.get("accuracy"), "n": metrics.get("n")}), flush=True)
            results.sort(key=lambda item: [ModelConfig(**c).key for c in protocol["configs"]].index(item["key"]))
            baseline = next(item for item in results if item["config"]["estimator"] == "frequency")
            qualified = [item for item in results if item["config"]["estimator"] in learned_set
                         and item.get("brier", float("inf")) < baseline.get("brier", float("inf"))
                         and item.get("coverage") == baseline.get("coverage")]
            selected = min(
                qualified,
                key=lambda item: (
                    -item["accuracy"],
                    item["brier"],
                    order.get(item["config"]["group"], len(GROUP_ORDER)),
                    item["key"],
                ),
            ) if qualified else baseline
            selections[str(horizon)] = {"config": selected["config"], "key": selected["key"], "qualified": bool(qualified)}
            base_path = directory / "development" / baseline["artifact"] / "scored.parquet"
            base_frame = pd.read_parquet(base_path)
            base_frame = base_frame[base_frame.realized_return.notna() & (base_frame.realized_return != 0)].set_index("date")
            base_loss = (base_frame.p_up - (base_frame.realized_return > 0)) ** 2
            differences = []
            for candidate in results:
                if candidate["config"]["estimator"] not in learned_set:
                    continue
                frame = pd.read_parquet(directory / "development" / candidate["artifact"] / "scored.parquet").set_index("date")
                frame = frame.reindex(base_frame.index)
                differences.append(base_loss - (frame.p_up - (frame.realized_return > 0)) ** 2)
            aligned = pd.concat(differences, axis=1).dropna()
            summaries[str(horizon)] = {"results": results, "selection": selections[str(horizon)],
                                       "multiple_comparison_diagnostic": reality_check(aligned.to_numpy())}
        freeze = {"frozen_at": now(), "code_sha256": protocol["code_sha256"], "market_sha256": protocol["market_sha256"], "selections": selections}
        write_json(directory / "development-summary.json", summaries)
        write_json(directory / "selection.json", freeze)
        write_json(directory / "selection-seal.json", {"sha256": digest(directory / "selection.json")})
        project.register_experiment(protocol["id"], "study", "selection_frozen", protocol, directory)
        return freeze


def holdout(project, directory):
    with project.lock("research"):
        study = open_study(project, directory, require_selection=True)
        if study.protocol.get("research_context", {}).get("kind") == "downside_optimization":
            raise ValueError("This comparison period is already exposed; use the retrospective optimization workflow")
        directory, protocol, path = study.directory, study.protocol, study.market_path
        completed = study.completed_holdout()
        if completed is not None:
            return completed
        selection_path = directory / "selection.json"
        if not selection_path.exists():
            raise ValueError("Complete development and freeze model selection first")
        selected = json.loads(selection_path.read_text())
        access_path = directory / "holdout-access.json"
        if access_path.exists():
            access = json.loads(access_path.read_text())
            if access["selection_sha256"] != digest(selection_path):
                raise ValueError("Selection changed after holdout access")
        else:
            write_json(access_path, {"opened_at": now(), "selection_sha256": digest(selection_path), "code_sha256": code_digest()})
        market = pd.read_parquet(path)
        resolved_ctx = resolve_project_context_dir(project)
        feat_cache = {}
        standard = build_features_for_config(market, ModelConfig(), context_dir=resolved_ctx, cache=feat_cache)
        first = int(np.flatnonzero(market.date == protocol["holdout_start"])[0])
        last = int(np.flatnonzero(market.date == protocol["holdout_end"])[0])
        summary = {}
        for horizon in protocol["horizons"]:
            config = ModelConfig(**selected["selections"][str(horizon)]["config"])
            features = build_features_for_config(market, config, context_dir=resolved_ctx, cache=feat_cache)
            chosen = run_candidate(project, directory / "holdout", market, features, config, horizon, first, last, True)
            baselines = {}
            for estimator in ("frequency", "always_up", "momentum"):
                baseline_config = ModelConfig(estimator=estimator)
                # Keep interval-enabled frequency selection and its baseline consistent.
                baseline = run_candidate(project, directory / "holdout", market, standard, baseline_config, horizon, first, last, config.estimator == estimator)
                baselines[estimator] = baseline
            gain = chosen.get("accuracy_gain_ci95", [None, None])[0]
            summary[str(horizon)] = {"selected": chosen, "baselines": baselines,
                "target_band_reached": 0.5 <= chosen.get("accuracy", 0) <= 0.6,
                "evidence_above_always_up": gain is not None and gain > 0,
                "beats_frequency_brier": chosen.get("brier", 1) < baselines["frequency"].get("brier", 0)}
        write_json(directory / "holdout-summary.json", summary)
        write_json(directory / "holdout-seal.json", {"summary_sha256": digest(directory / "holdout-summary.json"),
                   "selection_sha256": study.selection_sha256})
        project.register_experiment(protocol["id"], "study", "holdout_scored", protocol, directory)
        return summary


def report(directory, project=None):
    directory = Path(directory).resolve()
    project = project or Project(directory.parents[2])
    study = open_study(project, directory, current_code=False)
    protocol = study.protocol
    lines = ["# 纳指期货预测研究报告", "", f"数据截至 {protocol['data_end']}。历史来源为下载时的供应商版本。",
             "", f"开发期 {protocol['development_start']} 至 {protocol['development_end']}。",
             f"留出期 {protocol['holdout_start']} 至 {protocol['holdout_end']}，预登记504个预测起点。", ""]
    if protocol["code_sha256"] != code_digest():
        lines += ["归档研究：以下结果属于历史代码版本，不代表当前修复后的模型表现。", ""]
    summary_path = directory / "holdout-summary.json"
    if summary_path.exists():
        summary = study.completed_holdout()
        for horizon, result in summary.items():
            metrics = result["selected"]
            lines += [f"## 未来{horizon}个交易日", "", f"采用 `{metrics['key']}`，有效方向样本 {metrics['n']}。",
                      f"方向正确率 {metrics['accuracy']:.2%}，始终上涨基线 {metrics['always_up_accuracy']:.2%}。",
                      f"方向正确率95%区间 {metrics['accuracy_ci95'][0]:.2%} 至 {metrics['accuracy_ci95'][1]:.2%}。",
                      f"相对始终上涨的差值 {metrics['accuracy_gain']:.2%}，差值95%区间 {metrics['accuracy_gain_ci95'][0]:.2%} 至 {metrics['accuracy_gain_ci95'][1]:.2%}。",
                      f"Brier score {metrics['brier']:.4f}，log loss {metrics['log_loss']:.4f}。", ""]
            if "interval" in metrics:
                interval = metrics["interval"]
                lines += [f"标称80%预测区间的实际覆盖率 {interval['coverage']:.2%}，平均收益区间宽度 {interval['mean_width_return']:.2%}。", ""]
            lines += [f"方向正确率达到50%至60%区间 {'是' if result['target_band_reached'] else '否'}。",
                      f"相对始终上涨的改善得到本次区块置信区间支持 {'是' if result['evidence_above_always_up'] else '否'}。", ""]
    else:
        lines += ["留出评估尚未完成。", ""]
    lines += ["## 评价口径", "", "涨跌概率以非零收益为条件，平盘单列。价格区间以预测日结算价为基准，使用同合约收益连接后的连续分析口径。",
              "历史回放采用逐日数据输入和标签成熟检查。历史供应商修订版本与当时发布版本的差异仍需通过今后的逐日前向归档进一步检验。",
              "波浪变量来自预登记的几何候选规则。方向正确率描述预测质量，交易盈利能力需要另行定义执行规则与成本。", ""]
    destination = project.artifacts / "reports" / f"{protocol['id']}-{uuid.uuid4().hex}.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines))
    return destination
