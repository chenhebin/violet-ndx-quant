"""Read-only integrity review and report of the registered mechanism experiment.

Run from root: PYTHONPATH=. .venv/bin/python scripts/report_mechanism_v0_4.py
"""

import gzip
import json

import numpy as np
import pandas as pd

from experiments.v0_4.run import (
    ARMS,
    OLD,
    ROOT,
    open_protocol,
    verify,
    verify_originals,
)
from violet_nas_preview_gen.project import content_digest, digest, write_json


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Refusing to overwrite {path}")
    else:
        write_json(path, value)


def assert_identical(a, b, fields):
    if a.date.tolist() != b.date.tolist():
        raise AssertionError("Origin mismatch")
    for field in fields:
        if not np.array_equal(a[field].to_numpy(), b[field].to_numpy(), equal_nan=True):
            raise AssertionError(f"Changed legacy values: {field}")


def review(directory):
    protocol = open_protocol(directory)
    market = pd.read_parquet(ROOT / protocol["market_path"])
    olddev = json.loads((OLD / "optimization-development.json").read_text())
    oldcomparison = json.loads((OLD / "comparison-summary.json").read_text())
    results = {
        "legacy_equivalence": [],
        "ledger_checks": [],
        "all_arms_same_origins_labels": True,
    }
    for phase in ("development", "comparison"):
        for h in (1, 5):
            target = directory / phase / f"h{h}"
            verify(target)
            prediction_seal = json.loads((target / "prediction-seal.json").read_text())
            for filename, checksum in prediction_seal["files"].items():
                assert digest(target / filename) == checksum
            reference = pd.read_parquet(target / "frequency-scored.parquet")
            for arm in ARMS:
                frame = pd.read_parquet(target / f"{arm}-scored.parquet")
                assert_identical(frame, reference, ["realized_return"])
                assert frame.p_up.between(0, 1).all()
            for arm, estimator in (("A", "logistic"), ("frequency", "frequency")):
                if phase == "comparison" and arm == "A":
                    continue  # No prior BASIC-logistic comparison artifact; tested against fit_bundle.
                if phase == "development":
                    entry = next(
                        r
                        for r in olddev[str(h)]["results"]
                        if r["config"]["group"] == "basic"
                        and r["config"]["estimator"] == estimator
                        and r["config"]["calibration_sessions"] == 252
                    )
                else:
                    entry = oldcomparison[str(h)]["roles"]["frequency"]
                old = pd.read_parquet(
                    OLD / phase / entry["artifact"] / "scored.parquet"
                )
                new = pd.read_parquet(target / f"{arm}-scored.parquet")
                assert_identical(new, old, ["p_up", "realized_return"])
                results["legacy_equivalence"].append(
                    {
                        "phase": phase,
                        "horizon": h,
                        "arm": arm,
                        "origins": len(new),
                        "probabilities_and_labels_exact": True,
                    }
                )
            with gzip.open(target / "calibration-audit.json.gz", "rt") as handle:
                calibrations = json.load(handle)
            for base in ("stale", "fresh"):
                ledger = pd.read_parquet(target / f"{base}-raw-ledger.parquet")
                lookup = {}
                previous = "genesis"
                for row in ledger.to_dict("records"):
                    checksum = row.pop("row_hash")
                    assert row["previous_hash"] == previous
                    assert content_digest(row) == checksum
                    previous = checksum
                    assert row["training_end"] < row["date"]
                    assert (
                        row["latest_training_outcome"] <= row["fit_date"] <= row["date"]
                    )
                    lookup[checksum] = row
                pairs = 0
                for calibration in calibrations:
                    if calibration["base"] != base:
                        continue
                    for example in calibration["examples"]:
                        issued = lookup[example["row_hash"]]
                        assert example["probability"] == issued["probability"]
                        assert example["model_id"] == issued["model_id"]
                        assert example["date"] < calibration["fit_date"]
                        assert example["outcome_date"] <= calibration["fit_date"]
                        end = issued["index"] + h
                        assert example["outcome_date"] == market.date.iloc[end]
                        realized = (
                            market.index_close.iloc[end]
                            / market.index_close.iloc[issued["index"]]
                            - 1
                        )
                        assert (
                            realized != 0 and bool(realized > 0) == example["actual_up"]
                        )
                        pairs += 1
                results["ledger_checks"].append(
                    {
                        "phase": phase,
                        "horizon": h,
                        "base": base,
                        "raw_rows": len(ledger),
                        "calibration_pairs_checked": pairs,
                        "chain_and_information_times_valid": True,
                    }
                )
    results["protected_original_files_unchanged"] = verify_originals(directory)
    return results


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def write_report(directory, audit):
    lines = [
        "# v0.4 训练时效与校准机制实验",
        "",
        f"研究编号：`{directory.name}`。实验是已暴露历史的机制诊断，不是新的独立盲测。",
        "",
        "## 冻结范围",
        "",
        "同一6925日日线快照、同合约收益链、未来1/5日、非零收益条件、0.5方向阈值、全样本、1260日训练容量、252日校准容量、21观测日重训、原逻辑回归参数。没有调参搜索，没有按照比较期选赢家。",
        "",
        "A=旧训练+静态校准；B=同一旧模型原始概率；C=旧训练+历史样本外账本校准；D=最新成熟标签训练的原始概率；E=新训练+账本校准。C/E记录的是历次实际发出的概率，绝不使用当前模型回算历史概率。",
        "",
        "本阶段只研究概率和方向，未重训或重新评价收益区间模型。生产默认及旧版代码保持不变。学习模型5组×2期限；基线3组×2期限；每组在开发及暴露比较期运行，不隐藏失败实验。",
        "",
    ]
    for phase, title in (
        ("development", "开发期：2006-06-20—2024-10-30"),
        ("comparison", "固定比较期：2024-11-07—2026-11-09"),
    ):
        lines += [f"## {title}", ""]
        for h in (1, 5):
            target = directory / phase / f"h{h}"
            summary = json.loads((target / "summary.json").read_text())
            contrasts = json.loads((target / "contrasts.json").read_text())
            lines += [
                f"### 未来{h}日",
                "",
                "| 组 | 非零样本 | 正确率 | 下跌召回 | 下跌精确率 | 看跌次数 | 平衡正确率 | AUC | Brier↓ | 全部门槛 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
            for arm in ARMS:
                m = summary[arm]
                d = m["direction_diagnostics"]
                lines.append(
                    f"| {arm} | {d['n']} | {pct(d['accuracy'])} | {pct(d['down_recall'])} | {pct(d['down_precision'])} | {d['predicted_down']} | {pct(d['balanced_accuracy'])} | {d['roc_auc']:.4f} | {d['brier']:.6f} | {'通过' if m['passes_gates'] else '未通过'} |"
                )
            e = summary["E"]
            ci = e["uncertainty"]["brier_improvement_ci95"]
            lines += [
                "",
                f"共同起点{e['predictions']}，零收益{e['flat_cases']}，未成熟{e['immature_cases']}；各组覆盖100%。E相对频率Brier改善95%区间：[{ci[0]:.6f}, {ci[1]:.6f}]。",
                "",
                "| 对照（后者减去前者的改进） | Brier改善 | Brier改善95%区间 | 平衡正确率改善95%区间 |",
                "|---|---:|---|---|",
            ]
            for name, item in contrasts.items():
                bc, ac = (
                    item["brier_improvement_ci95"],
                    item["balanced_accuracy_improvement_ci95"],
                )
                lines.append(
                    f"| {name} | {item['brier_improvement']:.6f} | [{bc[0]:.6f}, {bc[1]:.6f}] | [{pct(ac[0])}, {pct(ac[1])}] |"
                )
            lines += [
                "",
                "| 组 | 训练最新起点落后拟合日 | 负校准斜率拟合数/总数 | 校准冷启动回退起点 | 平均上涨概率 |",
                "|---|---|---|---:|---:|",
            ]
            for arm in "ABCDE":
                m = summary[arm]
                lines.append(
                    f"| {arm} | {m['training_origin_age_at_fit']} | {m['negative_slope_fits']}/{m['total_fits']} | {m['fallback_origins']} | {pct(m['mean_probability'])} |"
                )
            reality = json.loads((target / "reality-check.json").read_text())
            lines += [
                "",
                f"五组学习机制相对频率基线的最大统计量诊断p={reality['bootstrap_p']:.4f}。年度、趋势/波动状态、可靠性分箱、拟合窗口内排序均在各组JSON中完整保存，不能挑好年份替代主表。",
                "",
            ]
    lines += [
        "## 与上一轮候选对照（不同特征，仅用于版本对比）",
        "",
        "| 期限 | 版本 | 正确率 | 下跌召回 | 看跌次数 | 平衡正确率 | Brier |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    prior = json.loads((OLD / "comparison-summary.json").read_text())
    for h in (1, 5):
        new = json.loads(
            (directory / "comparison" / f"h{h}" / "summary.json").read_text()
        )
        for label, m in (
            ("v0.3下跌结构候选", prior[str(h)]["roles"]["after"]),
            ("v0.4 E", new["E"]),
            ("频率基线", new["frequency"]),
        ):
            d = m["direction_diagnostics"]
            lines.append(
                f"| {h}日 | {label} | {pct(d['accuracy'])} | {pct(d['down_recall'])} | {d['predicted_down']} | {pct(d['balanced_accuracy'])} | {d['brier']:.6f} |"
            )
    lines += [
        "",
        "## 数据及后续阶段边界",
        "",
        "内部审计通过；独立供应商价格核验及当年实际发布时间仍未建立。历史available_at来自盘后加供应商声明延迟的估计，既有数据、标签和截止时刻未修改。这限定了结论，不能把同源合约匹配说成独立验真。6条零成交量记录继续保留。",
        "",
        "数据审计补充：6911条为常规16:10芝加哥时间，另14条为来源日历声明的提前收盘加10分钟；不是所有日期都用同一个时刻。注册时审计字段对常规盘的简述由data-audit-supplement.json补充说明，实际计算始终读取每条原始available_at，没有修改数据。49个规则抽样的独立价格核验仍待数据访问条件；CME官方历史结算渠道涉及登录与数据授权，未擅自购买。",
        "",
        "校准样本差异：A在最近252个有效起点中排除零收益；C/E按登记协议收集252个非零、已成熟的样本外概率—结果对，实际日历跨度可能稍长。因此A→C是整个校准协议对照，不声称训练校准样本数值及日期完全相同。所有评分的日期、零收益规则和分母不变。",
        "",
        "已登记普通、换月、零成交量、极端波动、长假间隔样本供独立核验。没有经验证的30分钟历史数据，尚不能执行P/C/W组合实验；不以较短时期或日OHLC伪造的路径替代。TradingView的Replay历史深度不等同于可批量导出的历史覆盖。",
        "",
        "本轮刻意固定BASIC特征，目的是隔离训练时效与校准，不是重新检验波浪。波浪的多尺度背景、未完成腿、竞争结构与失效信息仍为下一阶段待验证假设，当前成绩不能宣称已经证明或否定它们。",
        "",
        "## 验收与复现",
        "",
        f"旧文件{audit['protected_original_files_unchanged']}个逐项哈希未变；A开发期、频率开发及比较期与既有实验的逐行概率/标签完全一致。校准账本每条哈希链、历史概率来源、结果成熟时间、训练时间边界已独立复核。",
        "",
        "新增9项工程测试包含正/负合成对照、1/5日成熟边界、零收益、冷启动、旧A等价、不可回写、未来扰动、状态保存恢复。真实数据在重训边界连续23个日期逐字段验证日常step/回放一致，每期每期限均执行。",
        "",
        "研究引擎位于experiments/v0_4，旧生产包版本仍为0.3.0。它是实验实现，不是已替换的正式预测模型；持久化日常step与回放共用同一状态机。未来独立验证尚未发生，不把历史重新切分当成新盲测。",
        "",
        f"复核缓存：`python -m experiments.v0_4.run --study artifacts/studies/{directory.name}`。",
        "",
        "依据：[预序贯预测](https://www.statslab.cam.ac.uk/~apd25/preqdot.pdf)、[独立概率校准](https://scikit-learn.org/stable/modules/calibration.html)、[CME结算时间变更](https://www.cmegroup.com/notices/ser/2020/09/SER-8591.pdf)、[TradingView历史日内限制](https://www.tradingview.com/support/solutions/43000480679-historical-intraday-data-bars-and-limits-explained/)、[Replay历史范围](https://www.tradingview.com/support/solutions/43000692816-how-much-data-is-available-for-bar-replay/)。文献支撑方法原则，不保证对NQ有效。",
        "",
    ]
    path = directory / "results.md"
    content = "\n".join(lines)
    if path.exists() and path.read_text() != content:
        raise ValueError("Report already sealed with different content")
    if not path.exists():
        path.write_text(content)
    return path


def main():
    location = json.loads((ROOT / ".cache/mechanism-v0.4-location.json").read_text())
    directory = ROOT / location["study"]
    result = review(directory)
    immutable_json(directory / "independent-review.json", result)
    report = write_report(directory, result)
    print(json.dumps({"report": str(report), "review": result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
