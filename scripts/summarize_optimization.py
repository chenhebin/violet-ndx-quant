"""Read-only analysis of registered results; never changes model selection."""

import json
from pathlib import Path

from violet_nas_preview_gen.optimization import load_scored, paired_uncertainty
from violet_nas_preview_gen.project import Project, digest, write_json
from violet_nas_preview_gen.study import open_study


def main():
    project = Project()
    directory = Path(
        json.loads(
            (project.root / ".cache/optimization/study-location.json").read_text()
        )["directory"]
    )
    handle = open_study(project, directory, require_selection=True)
    development_path = directory / "optimization-development.json"
    comparison_path = directory / "comparison-summary.json"
    assert (
        digest(development_path)
        == json.loads((directory / "optimization-development-seal.json").read_text())[
            "sha256"
        ]
    )
    assert (
        digest(comparison_path)
        == json.loads((directory / "comparison-seal.json").read_text())["sha256"]
    )
    development = json.loads(development_path.read_text())
    comparison = json.loads(comparison_path.read_text())
    lines = [
        "# v0.3 完整候选与消融分析",
        "",
        "以下全部是研究结果。方向口径保持非零收益、0.5阈值和原始全部日期；开发期并非新盲测。",
        f"研究ID：`{handle.protocol['id']}`。",
        "",
    ]
    ablations = {}
    for h, item in development.items():
        lines += [
            f"## 未来{h}日：开发期全部配置",
            "",
            "| 特征 / 算法 / 窗口 / 校准日数 | 正确率 | 下跌召回 | 下跌精确率 | 平衡正确率 | AUC | Brier | 全部门槛 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        from violet_nas_preview_gen.optimization import passes_gates

        for m in item["results"]:
            c = m["config"]
            d = m["direction_diagnostics"]
            name = f"{c['group']} / {c['estimator']} / {c['window']} / {c['calibration_sessions']}"
            precision = (
                f"{d['down_precision']:.2%}"
                if d["down_precision"] is not None
                else "无看跌"
            )
            lines.append(
                f"| {name} | {d['accuracy']:.2%} | {d['down_recall']:.2%} | {precision} | {d['balanced_accuracy']:.2%} | {d['roc_auc']:.4f} | {d['brier']:.6f} | {'通过' if passes_gates(m) else '未通过'} |"
            )
        lines += [
            "",
            "多候选最大统计量诊断：`"
            + json.dumps(item["multiple_comparison_diagnostic"], ensure_ascii=False)
            + "`。",
            "",
            "### 成对消融（开发期）",
            "",
            "正Brier改善表示比表内对照更好；区间跨0时不宣称已证明改善。特征组实验只能归因于整组，不能据此认定每个变量有效。",
            "",
            "| 实验相对对照 | 下跌召回变化 | 平衡正确率变化 | Brier改善 | Brier改善95%区块区间 |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        ablations[h] = []
        for m in item["results"]:
            c = m["config"]
            if (
                c["group"] not in ("downside", "downside_structure")
                and c["calibration_sessions"] != 126
            ):
                continue
            reference_config = dict(c)
            if c["calibration_sessions"] == 126:
                reference_config["calibration_sessions"] = 252
            else:
                reference_config["group"] = (
                    "basic" if c["group"] == "downside" else "downside"
                )
            ref = next(v for v in item["results"] if v["config"] == reference_config)
            u = paired_uncertainty(
                load_scored(directory, "development", m),
                load_scored(directory, "development", ref),
            )
            d = m["direction_diagnostics"]
            r = ref["direction_diagnostics"]
            row = {
                "candidate": m["key"],
                "reference": ref["key"],
                "down_recall_change": d["down_recall"] - r["down_recall"],
                "balanced_accuracy_change": d["balanced_accuracy"]
                - r["balanced_accuracy"],
                "brier_improvement": u["brier_improvement_vs_frequency"],
                "brier_improvement_ci95": u["brier_improvement_ci95"],
            }
            ablations[h].append(row)
            label = f"{c['estimator']} {c['group']}/{c['calibration_sessions']} vs {reference_config['group']}/{reference_config['calibration_sessions']}"
            ci = row["brier_improvement_ci95"]
            lines.append(
                f"| {label} | {row['down_recall_change']:+.2%} | {row['balanced_accuracy_change']:+.2%} | {row['brier_improvement']:+.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] |"
            )
        after = comparison[h]["roles"]["after"]
        lines += [
            "",
            "### 已暴露历史比较期：分层表现",
            "",
            "| 分组 | 样本 | 实际下跌 | 下跌召回 | 看跌精确率 | 平衡正确率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, m in {**after["regimes"], **after["yearly"]}.items():
            d = m["direction_diagnostics"]
            precision = (
                f"{d['down_precision']:.2%}"
                if d["down_precision"] is not None
                else "无看跌"
            )
            lines.append(
                f"| {name} | {d['n']} | {d['actual_down']} | {d['down_recall']:.2%} | {precision} | {d['balanced_accuracy']:.2%} |"
            )
        raw = after["raw_direction_diagnostics"]
        cal = after["direction_diagnostics"]
        lines += [
            "",
            f"新候选原始/校准后AUC：{raw['roc_auc']:.4f} / {cal['roc_auc']:.4f}；Brier：{raw['brier']:.6f} / {cal['brier']:.6f}。",
            "",
        ]
        for name in ("before", "after"):
            m = comparison[h]["roles"][name]
            lines += [
                f"{name}：log loss={m['log_loss']:.6f}；概率可靠性分箱、80%区间评分、年度与换月结果保存在 `comparison-summary.json`。"
            ]
        frame = load_scored(directory, "comparison", after)
        down = frame.loc[frame.realized_return < 0]
        coverage = (
            (down.realized_return >= down.q10_return)
            & (down.realized_return <= down.q90_return)
        ).mean()
        lines += [
            "",
            f"新候选在真实下跌样本中的80%收益区间覆盖率：{coverage:.2%}。这不等于方向召回率。",
            "",
        ]
    output = directory / "ablation-analysis.json"
    if output.exists():
        assert json.loads(output.read_text()) == ablations
    else:
        write_json(output, ablations)
    path = project.root / "docs/optimization-ablation-v0.3.md"
    content = "\n".join(lines)
    if path.exists() and path.read_text() != content:
        raise ValueError("Refusing to overwrite existing analysis")
    if not path.exists():
        path.write_text(content)
    print(path)


if __name__ == "__main__":
    main()
