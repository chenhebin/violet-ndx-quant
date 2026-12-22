"""Registered downside experiments with unchanged targets and exposed-period comparisons."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .evaluation import direction_diagnostics, reality_check
from .features import build_features
from .models import ModelConfig
from .project import code_digest, digest, now, write_json
from .research import create_study, run_candidate
from .study import open_study


def experiment_configs():
    baselines = [
        ModelConfig(estimator=name) for name in ("frequency", "always_up", "momentum")
    ]
    learning = [
        ModelConfig(group=group, estimator=estimator)
        for group in ("basic", "downside", "downside_structure")
        for estimator in ("logistic", "boosting")
    ]
    learning += [
        ModelConfig(group="wave", estimator="boosting", window="expanding"),
        ModelConfig(estimator="boosting", calibration_sessions=126),
        ModelConfig(
            group="downside_structure", estimator="boosting", calibration_sessions=126
        ),
    ]
    return baselines + learning


def is_challenger(config):
    return (
        config["group"] in {"downside", "downside_structure"}
        or config["calibration_sessions"] == 126
    )


def registered_study(project, market_path, diagnosis):
    diagnosis = Path(diagnosis)
    context = {
        "kind": "downside_optimization",
        "diagnosis": str(diagnosis.relative_to(project.root)),
        "diagnosis_sha256": digest(diagnosis / "summary.json"),
        "comparison_status": "previously_exposed_retrospective_comparison_not_new_blind_test",
        "contract": {
            "horizons": [1, 5],
            "decision_threshold": 0.5,
            "flat_rule": "exclude_exact_zero_only",
            "sampling": "all_same_original_origins_no_abstention",
            "return": "same_contract_return_chain",
        },
        "development_gates": {
            "down_recall": 0.2,
            "balanced_accuracy": 0.52,
            "paired_brier_ci_lower": 0.0,
            "balanced_gain_ci_lower": 0.0,
            "down_precision_above_prevalence": True,
        },
        "trial_selection": "Highest development balanced accuracy among new feature or shorter-calibration candidates; tie lower Brier then key. Freeze before comparison. Does not imply deployment approval.",
        "forward_plan": {
            "first_unseen_origin": "2026-11-17",
            "minimum_mature_origins": 252,
            "minimum_actual_down": 100,
            "evaluation": "fixed scheduled checkpoint; insufficient evidence if sample/CI gates fail",
        },
        "historical_reference": "artifacts/studies/2bf5b61188114be88165feea603e5b1e",
    }
    rule = "All-sample 0.5 direction unchanged. Deploy only a learned model passing all registered development gates; otherwise frequency baseline. Freeze a separate challenger for honest before/after comparison."
    directory = create_study(
        project,
        market_path,
        candidate_configs=experiment_configs(),
        research_context=context,
        selection_rule=rule,
    )
    protocol = json.loads((directory / "protocol.json").read_text())
    original = json.loads(
        (project.root / context["historical_reference"] / "protocol.json").read_text()
    )
    for key in (
        "market_sha256",
        "development_start",
        "development_end",
        "holdout_start",
        "holdout_end",
    ):
        if protocol[key] != original[key]:
            raise ValueError(
                f"Optimization must retain original comparison contract: {key}"
            )
    shutil.copytree(
        project.root / "violet_nas_preview_gen",
        directory / "source",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(project.root / "pyproject.toml", directory / "pyproject.toml")
    shutil.copy2(
        project.root / "requirements-lock.txt", directory / "requirements-lock.txt"
    )
    shutil.copy2(
        project.root / "scripts/run_optimization.py", directory / "run_optimization.py"
    )
    write_json(
        directory / "forward-plan.json",
        {
            **context["forward_plan"],
            "status": "registered_pending_future_data",
            "code_sha256": protocol["code_sha256"],
            "horizons": [1, 5],
            "decision_threshold": 0.5,
            "retrain_sessions": 21,
            "models": "Freeze challengers.json plus selection.json before comparison access",
            "checkpoint": "Evaluate once both horizons have 252 matured origins from first_unseen_origin; if either has fewer than 100 down outcomes, mark insufficient evidence without extending to chase success",
            "data_rules": "Append-only prediction journal, reject changed historical inputs, no resampling or metric changes",
        },
    )
    return directory


def directional_rows(frame):
    return frame.loc[
        frame.realized_return.notna() & frame.realized_return.ne(0)
    ].set_index("date")


def paired_uncertainty(frame, reference, repeats=1000, block=20, seed=73142):
    frame, reference = directional_rows(frame), directional_rows(reference)
    if not frame.index.equals(reference.index):
        raise ValueError(
            "Comparison origins differ; refusing to change the denominator"
        )
    if not np.array_equal(
        frame.realized_return.to_numpy(), reference.realized_return.to_numpy()
    ):
        raise ValueError("Comparison labels differ")
    y = frame.realized_return.to_numpy() > 0
    p = frame.p_up.to_numpy()
    q = reference.p_up.to_numpy()
    down = p < 0.5
    actual_down = ~y
    n = len(y)
    if n < 2 or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError(
            "Paired inference requires finite probabilities and at least two outcomes"
        )
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(repeats, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(repeats, -1)[:, :n]
    actual_dn = actual_down[idx].sum(axis=1)
    actual_up = y[idx].sum(axis=1)
    hit_dn = (actual_down & down)[idx].sum(axis=1)
    hit_up = (y & ~down)[idx].sum(axis=1)
    alerts = down[idx].sum(axis=1)

    def ratio(a, b):
        return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)

    def interval(v):
        v = v[np.isfinite(v)]
        return np.quantile(v, [0.025, 0.975]).tolist() if len(v) else [None, None]

    ba = (ratio(hit_dn, actual_dn) + ratio(hit_up, actual_up)) / 2
    return {
        "balanced_accuracy_ci95": interval(ba),
        "balanced_gain_ci95": interval(ba - 0.5),
        "down_recall_ci95": interval(ratio(hit_dn, actual_dn)),
        "down_precision_ci95": interval(ratio(hit_dn, alerts)),
        "brier_improvement_vs_frequency": float(
            (((q - y) ** 2) - ((p - y) ** 2)).mean()
        ),
        "brier_improvement_ci95": interval(
            (((q - y) ** 2) - ((p - y) ** 2))[idx].mean(axis=1)
        ),
        "accuracy_gain_vs_frequency_ci95": interval(
            (((p >= 0.5) == y).astype(float) - ((q >= 0.5) == y))[idx].mean(axis=1)
        ),
    }


def passes_gates(metrics):
    d, u = metrics["direction_diagnostics"], metrics["uncertainty"]
    return bool(
        d["down_recall"] >= 0.2
        and d["balanced_accuracy"] >= 0.52
        and d["down_precision"] is not None
        and d["down_precision"] > d["actual_down"] / d["n"]
        and u["balanced_gain_ci95"][0] is not None
        and u["balanced_gain_ci95"][0] > 0
        and u["brier_improvement_ci95"][0] is not None
        and u["brier_improvement_ci95"][0] > 0
        and metrics["coverage"] == 1.0
    )


def load_scored(directory, phase, metrics):
    return pd.read_parquet(
        Path(directory) / phase / metrics["artifact"] / "scored.parquet"
    )


def develop_optimization(project, directory):
    with project.lock("research"):
        study = open_study(project, directory)
        directory = study.directory
        protocol = study.protocol
        if (directory / "comparison-access.json").exists():
            raise ValueError("Comparison opened; development is frozen")
        if (directory / "optimization-development.json").exists():
            seal = json.loads(
                (directory / "optimization-development-seal.json").read_text()
            )
            if digest(directory / "optimization-development.json") != seal["sha256"]:
                raise ValueError("Development summary changed")
            return json.loads((directory / "optimization-development.json").read_text())
        market = pd.read_parquet(
            study.market_path, filters=[("date", "<", protocol["holdout_start"])]
        ).reset_index(drop=True)
        features = build_features(market)
        first = int(market.index[market.date == protocol["development_start"]][0])
        last = int(market.index[market.date == protocol["development_end"]][0])
        all_results = {}
        selections = {}
        challengers = {}
        for h in (1, 5):
            results = []
            with ThreadPoolExecutor(max_workers=3) as pool:
                pending = {
                    pool.submit(
                        run_candidate,
                        project,
                        directory / "development",
                        market,
                        features,
                        ModelConfig(**c),
                        h,
                        first,
                        last,
                        False,
                    ): c
                    for c in protocol["configs"]
                }
                for future in as_completed(pending):
                    m = future.result()
                    results.append(m)
                    print(
                        json.dumps(
                            {
                                "phase": "development",
                                "horizon": h,
                                "key": m["key"],
                                "metrics": m["direction_diagnostics"],
                            }
                        ),
                        flush=True,
                    )
            results.sort(key=lambda m: m["key"])
            baseline = next(
                m for m in results if m["config"]["estimator"] == "frequency"
            )
            reference = load_scored(directory, "development", baseline)
            for m in results:
                frame = load_scored(directory, "development", m)
                m["uncertainty"] = paired_uncertainty(frame, reference)
            learning = [
                m
                for m in results
                if m["config"]["estimator"] in {"logistic", "boosting"}
            ]
            ranking = lambda m: (
                -m["direction_diagnostics"]["balanced_accuracy"],
                m["brier"],
                m["key"],
            )
            qualified = [m for m in learning if passes_gates(m)]
            deploy = min(qualified, key=ranking) if qualified else baseline
            challenger = min(
                [m for m in learning if is_challenger(m["config"])], key=ranking
            )
            selections[str(h)] = {
                "config": deploy["config"],
                "key": deploy["key"],
                "qualified": bool(qualified),
            }
            challengers[str(h)] = {
                "config": challenger["config"],
                "key": challenger["key"],
                "passes_development_gates": passes_gates(challenger),
            }
            reference_rows = directional_rows(reference)
            differences = []
            for m in learning:
                f = directional_rows(load_scored(directory, "development", m))
                if not f.index.equals(reference_rows.index):
                    raise ValueError("Mismatched candidate dates")
                y = (f.realized_return > 0).astype(float)
                differences.append(
                    ((reference_rows.p_up - y) ** 2 - (f.p_up - y) ** 2).to_numpy()
                )
            all_results[str(h)] = {
                "results": results,
                "challenger": challengers[str(h)],
                "deployment": selections[str(h)],
                "multiple_comparison_diagnostic": reality_check(
                    np.column_stack(differences)
                ),
            }
        open_study(project, directory)
        write_json(directory / "optimization-development.json", all_results)
        write_json(
            directory / "optimization-development-seal.json",
            {"sha256": digest(directory / "optimization-development.json")},
        )
        base = {
            "frozen_at": now(),
            "code_sha256": protocol["code_sha256"],
            "market_sha256": protocol["market_sha256"],
        }
        write_json(directory / "selection.json", {**base, "selections": selections})
        write_json(
            directory / "selection-seal.json",
            {"sha256": digest(directory / "selection.json")},
        )
        write_json(directory / "challengers.json", {**base, "selections": challengers})
        write_json(
            directory / "challengers-seal.json",
            {"sha256": digest(directory / "challengers.json")},
        )
        project.register_experiment(
            protocol["id"],
            "downside_optimization",
            "selection_frozen",
            protocol,
            directory,
        )
        return all_results


def compare_optimization(project, directory):
    with project.lock("research"):
        study = open_study(project, directory, require_selection=True)
        directory = study.directory
        protocol = study.protocol
        trial_path = directory / "challengers.json"
        if (
            digest(trial_path)
            != json.loads((directory / "challengers-seal.json").read_text())["sha256"]
        ):
            raise ValueError("Challenger selection changed")
        challengers = json.loads(trial_path.read_text())["selections"]
        access = {
            "selection_sha256": study.selection_sha256,
            "challengers_sha256": digest(trial_path),
            "code_sha256": code_digest(),
        }
        if (directory / "comparison-access.json").exists():
            previous = json.loads((directory / "comparison-access.json").read_text())
            if any(previous[k] != v for k, v in access.items()):
                raise ValueError("Comparison choices changed")
        else:
            write_json(
                directory / "comparison-access.json", {"opened_at": now(), **access}
            )
        if (directory / "comparison-summary.json").exists():
            if (
                digest(directory / "comparison-summary.json")
                != json.loads((directory / "comparison-seal.json").read_text())[
                    "sha256"
                ]
            ):
                raise ValueError("Comparison summary changed")
            return json.loads((directory / "comparison-summary.json").read_text())
        market = pd.read_parquet(study.market_path)
        features = build_features(market)
        first = int(market.index[market.date == protocol["holdout_start"]][0])
        last = int(market.index[market.date == protocol["holdout_end"]][0])
        summary = {}
        for h in (1, 5):
            before = (
                ModelConfig(group="wave", estimator="boosting", window="expanding")
                if h == 1
                else ModelConfig(estimator="frequency")
            )
            choices = {
                "before": before,
                "after": ModelConfig(**challengers[str(h)]["config"]),
                "frequency": ModelConfig(estimator="frequency"),
                "always_up": ModelConfig(estimator="always_up"),
                "deployment": ModelConfig(
                    **study.selection["selections"][str(h)]["config"]
                ),
            }
            results = {}
            for role, c in choices.items():
                # Always interval-enabled to make identical configs share identical cache requests.
                results[role] = run_candidate(
                    project,
                    directory / "comparison",
                    market,
                    features,
                    c,
                    h,
                    first,
                    last,
                    True,
                )
                print(
                    json.dumps(
                        {
                            "phase": "comparison",
                            "horizon": h,
                            "role": role,
                            "metrics": results[role]["direction_diagnostics"],
                        }
                    ),
                    flush=True,
                )
            reference = load_scored(directory, "comparison", results["frequency"])
            for role, m in results.items():
                frame = load_scored(directory, "comparison", m)
                m["uncertainty"] = paired_uncertainty(frame, reference)
                rows = directional_rows(frame)
                # An explicit risk-policy diagnostic, never substituted for headline direction.
                m["prior_policy_diagnostic"] = direction_diagnostics(
                    rows.realized_return > 0, rows.p_up, rows.recent_up_frequency
                )
                if role == "after":
                    cols = [
                        "date",
                        "realized_return",
                        "p_up",
                        "raw_p_up",
                        "fit_date",
                        "recent_up_frequency",
                    ]
                    misses = rows.loc[
                        (rows.realized_return < 0) & (rows.p_up >= 0.5)
                    ].reset_index()
                    misses[cols].to_csv(
                        directory / f"h{h}-missed-down.csv", index=False
                    )
                    curve = []
                    for cutoff in np.linspace(0, 1, 101):
                        alerts = (1 - rows.p_up) >= cutoff
                        truth = rows.realized_return < 0
                        curve.append(
                            {
                                "down_probability_threshold": float(cutoff),
                                "alert_count": int(alerts.sum()),
                                "recall": float((truth & alerts).sum() / truth.sum()),
                                "precision": float(
                                    (truth & alerts).sum() / alerts.sum()
                                )
                                if alerts.sum()
                                else None,
                            }
                        )
                    write_json(directory / f"h{h}-down-pr-curve.json", curve)
            summary[str(h)] = {
                "roles": results,
                "after_passes_gates": passes_gates(results["after"]),
                "deployment_is_learned": study.selection["selections"][str(h)][
                    "qualified"
                ],
                "status": "exposed_retrospective_comparison_not_independent_validation",
            }
        open_study(project, directory, require_selection=True)
        write_json(directory / "comparison-summary.json", summary)
        write_json(
            directory / "comparison-seal.json",
            {"sha256": digest(directory / "comparison-summary.json")},
        )
        project.register_experiment(
            protocol["id"],
            "downside_optimization",
            "compared_retrospectively",
            protocol,
            directory,
        )
        return summary


def optimization_report(project, directory):
    study = open_study(project, directory, require_selection=True, current_code=False)
    directory = study.directory
    protocol = study.protocol
    path = directory / "comparison-summary.json"
    if (
        digest(path)
        != json.loads((directory / "comparison-seal.json").read_text())["sha256"]
    ):
        raise ValueError("Comparison summary changed")
    summary = json.loads(path.read_text())
    original = project.root / protocol["research_context"]["historical_reference"]
    old_summary = json.loads((original / "holdout-summary.json").read_text())
    lines = [
        "# 下跌识别优化：同口径对比",
        "",
        "本报告使用已被查看的历史比较期，不构成新的独立盲测。所有方向结果继续使用原始收益标签、全样本、非零收益条件和0.5阈值。",
        f"开发期：{protocol['development_start']} 至 {protocol['development_end']}。比较期：{protocol['holdout_start']} 至 {protocol['holdout_end']}，各504个起点。",
        "",
    ]
    for h, item in summary.items():
        roles = item["roles"]
        old = old_summary[h]["selected"]
        old_frame = pd.read_parquet(
            original / "holdout" / f"h{h}" / old["key"] / "scored.parquet"
        )
        old_rows = directional_rows(old_frame)
        new_rows = directional_rows(
            load_scored(directory, "comparison", roles["after"])
        )
        if not old_rows.index.equals(new_rows.index) or not np.array_equal(
            old_rows.realized_return.to_numpy(), new_rows.realized_return.to_numpy()
        ):
            raise ValueError("Historical comparison samples or labels changed")
        old_diag = direction_diagnostics(old_rows.realized_return > 0, old_rows.p_up)
        lines += [
            f"## 未来{h}日",
            "",
            f"新候选：`{roles['after']['key']}`。由开发期规则冻结后，再运行以下比较。",
            "",
            "| 版本 | 样本 | 正确率 | 下跌召回率 | 下跌精确率 | 看跌次数 | 平衡正确率 | Brier |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        rows = [
            ("原0.1版", old_diag),
            ("修复后固定基线", roles["before"]["direction_diagnostics"]),
            ("新候选", roles["after"]["direction_diagnostics"]),
            ("历史频率基线", roles["frequency"]["direction_diagnostics"]),
        ]
        for label, m in rows:
            precision = (
                f"{m['down_precision']:.2%}"
                if m["down_precision"] is not None
                else "无看跌样本"
            )
            lines.append(
                f"| {label} | {m['n']} | {m['accuracy']:.2%} | {m['down_recall']:.2%} | {precision} | {m['predicted_down']} | {m['balanced_accuracy']:.2%} | {m['brier']:.6f} |"
            )
        u = roles["after"]["uncertainty"]
        d = roles["after"]["direction_diagnostics"]
        lines += [
            "",
            f"新候选误报率（上涨被判为下跌）：{d['false_alarm_rate']:.2%}。",
            f"平衡正确率95%区块区间：{u['balanced_accuracy_ci95'][0]:.2%} 至 {u['balanced_accuracy_ci95'][1]:.2%}。",
            f"相对频率基线Brier改善95%区间：{u['brier_improvement_ci95'][0]:.6f} 至 {u['brier_improvement_ci95'][1]:.6f}（正值为改善）。",
            f"新候选在本历史比较期满足全部门槛：{'是' if item['after_passes_gates'] else '否'}。",
            f"开发期允许替代频率基线的学习模型：{'有' if item['deployment_is_learned'] else '无；保留频率基线，不把未通过候选当作已验证模型'}。",
            "",
        ]
        for role in ("before", "after"):
            interval = roles[role].get("interval")
            if interval:
                lines.append(
                    f"{role}标称80%区间实际覆盖率：{interval['coverage']:.2%}，平均收益区间宽度：{interval['mean_width_return']:.2%}。"
                )
        warning = roles["after"]["prior_policy_diagnostic"]
        lines += [
            "",
            f"单列的历史频率阈值预警诊断：下跌召回率{warning['down_recall']:.2%}，平衡正确率{warning['balanced_accuracy']:.2%}。该政策没有替换上表的0.5阈值方向结果。",
            "",
        ]
    lines += [
        "## 验证边界",
        "",
        "候选、比较时期、目标和选型规则在比较前冻结；未通过的结果也完整保留。开发期仍存在多候选选择偏差，因此报告保存最大统计量诊断及所有候选。",
        "已有比较期被查看过，不能宣称修复或调参后重新获得了独立盲测。新的前向验证按照登记计划执行；未来252个成熟起点无法在本次历史研究中提前完成。",
        "预测状态机继续按21个观测日重训；参数、特征、概率校准和方向口径未在比较期调整。",
        "",
    ]
    report = project.artifacts / "reports" / f"optimization-{protocol['id']}.md"
    content = "\n".join(lines)
    if report.exists() and report.read_text() != content:
        raise ValueError("Refusing to overwrite an existing optimization report")
    report.parent.mkdir(parents=True, exist_ok=True)
    if not report.exists():
        report.write_text(content)
    return report
