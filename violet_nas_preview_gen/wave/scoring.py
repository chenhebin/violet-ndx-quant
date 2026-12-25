"""Walk-forward statistical evaluation, event stratification, and Markdown backtest reporting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from violet_nas_preview_gen.evaluation import (
    block_interval,
    direction_diagnostics,
    selective_classification_diagnostics,
)
from violet_nas_preview_gen.features import matured_labels

from ..barrier_risk import compute_support_breach_labels
from ..calibration import compute_holding_period_low_returns, compute_triple_barrier_labels, parse_avail_ns
from .constants import ARMS, ARM_LABELS_ZH, SEED


def _score_arm(
    predictions: pd.DataFrame,
    market: pd.DataFrame,
    horizon: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    block = max(20, 2 * horizon)
    truth = pd.DataFrame(
        {
            "date": market["date"],
            "realized_return": matured_labels(market, horizon),
            "matured_date": market["date"].shift(-horizon),
        }
    )
    past_ret = market["index_close"].pct_change(20, fill_method=None)
    past_vol = market["index_close"].pct_change(fill_method=None).rolling(20).std()
    vol_med = past_vol.rolling(252, min_periods=60).median()
    truth["trend_state"] = np.where(past_ret >= 0.0, "rising", "falling")
    truth["volatility_state"] = np.where(past_vol >= vol_med, "high", "low")

    merged = predictions.merge(truth, on="date", validate="one_to_one")
    mature = merged[merged["realized_return"].notna()].copy()
    directional = mature[mature["realized_return"] != 0.0].copy()
    if directional.empty:
        return {"status": "empty", "n": 0}, merged

    actual = (directional["realized_return"] > 0.0).to_numpy()
    prob = directional["p_up"].to_numpy(dtype=float)
    correct = (prob >= 0.5) == actual
    always_up = actual.astype(float)
    brier = (prob - actual) ** 2
    diag = direction_diagnostics(actual, prob)

    yearly: dict[str, Any] = {}
    for year, grp in directional.groupby(directional["date"].str[:4]):
        y_act = (grp["realized_return"] > 0.0).to_numpy()
        y_pr = grp["p_up"].to_numpy(dtype=float)
        yearly[str(year)] = {
            "n": int(len(grp)),
            "accuracy": float(((y_pr >= 0.5) == y_act).mean()),
            "always_up_accuracy": float(y_act.mean()),
            "brier": float(((y_pr - y_act) ** 2).mean()),
        }

    regimes: dict[str, Any] = {}
    for col in ("trend_state", "volatility_state"):
        for state, grp in directional.groupby(col):
            r_act = (grp["realized_return"] > 0.0).to_numpy()
            r_pr = grp["p_up"].to_numpy(dtype=float)
            regimes[f"{col}:{state}"] = {
                "n": int(len(grp)),
                "accuracy": float(((r_pr >= 0.5) == r_act).mean()),
                "always_up_accuracy": float(r_act.mean()),
                "brier": float(((r_pr - r_act) ** 2).mean()),
            }

    summary: dict[str, Any] = {
        "status": "scored",
        "n": int(len(directional)),
        "flat_cases": int((mature["realized_return"] == 0.0).sum()),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": block_interval(correct, seed=SEED, block=block),
        "always_up_accuracy": float(actual.mean()),
        "accuracy_gain_vs_always_up": float((correct - always_up).mean()),
        "accuracy_gain_vs_always_up_ci95": block_interval(correct - always_up, seed=SEED, block=block),
        "balanced_accuracy": diag["balanced_accuracy"],
        "down_recall": diag["down_recall"],
        "down_precision": diag["down_precision"],
        "actual_down": diag["actual_down"],
        "correct_down": diag["correct_down"],
        "predicted_down": diag["predicted_down"],
        "roc_auc": diag["roc_auc"],
        "brier": float(brier.mean()),
        "selective": selective_classification_diagnostics(
            actual,
            prob,
            directional["meta_confidence"].to_numpy(dtype=float)
            if "meta_confidence" in directional.columns
            else None,
            block=block,
        ),
        "yearly": yearly,
        "regimes": regimes,
    }

    if "q10_return" in mature.columns and mature["q10_return"].notna().any():
        iv = mature[mature["q10_return"].notna()]
        y_v = iv["realized_return"].to_numpy(dtype=float)
        lo = iv["q10_return"].to_numpy(dtype=float)
        hi = iv["q90_return"].to_numpy(dtype=float)
        iv_score = hi - lo + 10.0 * np.maximum(lo - y_v, 0.0) + 10.0 * np.maximum(y_v - hi, 0.0)
        summary["interval"] = {
            "nominal_coverage": 0.80,
            "coverage": float(((y_v >= lo) & (y_v <= hi)).mean()),
            "mean_width_return": float((hi - lo).mean()),
            "interval_score": float(iv_score.mean()),
        }

    if (
        "path_low_q20_return" in mature.columns
        and mature["path_low_q20_return"].notna().any()
        and (
            {"index_close", "index_low"}.issubset(market.columns)
            or {"close", "low"}.issubset(market.columns)
        )
    ):
        mkt_reset_low = market.reset_index(drop=True)
        if {"index_close", "index_low"}.issubset(mkt_reset_low.columns):
            c_col_l, l_col_l = "index_close", "index_low"
        else:
            c_col_l, l_col_l = "close", "low"
        seg_arr_l = mkt_reset_low["segment"].to_numpy() if "segment" in mkt_reset_low.columns else None
        avail_ns_mkt_l = (
            parse_avail_ns(mkt_reset_low["available_at"])
            if "available_at" in mkt_reset_low.columns
            else None
        )
        real_low_arr = compute_holding_period_low_returns(
            mkt_reset_low[c_col_l].to_numpy(dtype=float),
            mkt_reset_low[l_col_l].to_numpy(dtype=float),
            horizon,
            segments=seg_arr_l,
            avail_ns=avail_ns_mkt_l,
            fit_idx=len(mkt_reset_low) - 1,
        )
        low_truth = pd.DataFrame(
            {"date": mkt_reset_low["date"], "realized_min_low_return": real_low_arr}
        )
        pl_merged = mature.loc[
            mature["path_low_q20_return"].notna(), ["date", "path_low_q20_return"]
        ].merge(low_truth, on="date", validate="one_to_one")
        pl_valid = pl_merged[pl_merged["realized_min_low_return"].notna()]
        if not pl_valid.empty:
            real_low = pl_valid["realized_min_low_return"].to_numpy(dtype=float)
            pred_low = pl_valid["path_low_q20_return"].to_numpy(dtype=float)
            summary.setdefault("interval", {})
            summary["interval"]["path_low_nominal_coverage"] = 0.90
            summary["interval"]["path_low_coverage"] = float(np.mean(real_low >= pred_low))

    if (
        "p_downside_breach" in predictions.columns
        and predictions["p_downside_breach"].notna().any()
        and (
            {"index_close", "index_high", "index_low"}.issubset(market.columns)
            or {"close", "high", "low"}.issubset(market.columns)
        )
    ):
        mkt_reset = market.reset_index(drop=True)
        if {"index_close", "index_high", "index_low"}.issubset(mkt_reset.columns):
            c_col, h_col, l_col = "index_close", "index_high", "index_low"
        else:
            c_col, h_col, l_col = "close", "high", "low"
        seg_arr = mkt_reset["segment"].to_numpy() if "segment" in mkt_reset.columns else None
        avail_ns_mkt = parse_avail_ns(mkt_reset["available_at"]) if "available_at" in mkt_reset.columns else None
        if "barrier_target_mode" in predictions.columns:
            row_modes = predictions["barrier_target_mode"].fillna("triple_barrier").astype(str)
        else:
            row_modes = pd.Series("triple_barrier", index=predictions.index)
        has_support = bool((row_modes == "support_breach").any())
        has_triple = bool((row_modes != "support_breach").any())
        if "barrier_elevated_threshold" in predictions.columns:
            pred_thr_series = pd.to_numeric(predictions["barrier_elevated_threshold"], errors="coerce")
        else:
            pred_thr_series = pd.Series(0.30, index=predictions.index, dtype=float)
        preds_br = predictions.assign(_barrier_elevated_threshold=pred_thr_series)

        truth_parts: list[pd.DataFrame] = []
        if has_support:
            sb = compute_support_breach_labels(
                mkt_reset[c_col].to_numpy(dtype=float),
                mkt_reset[l_col].to_numpy(dtype=float),
                horizon,
                sl_mult=1.10,
                segments=seg_arr,
                avail_ns=avail_ns_mkt,
                fit_idx=len(mkt_reset) - 1,
            )
            sb_df = pd.DataFrame({"date": mkt_reset["date"], "downside_breach": sb["support_breach"]})
            sup_preds = preds_br.loc[
                row_modes == "support_breach",
                ["date", "p_downside_breach", "_barrier_elevated_threshold"],
            ]
            truth_parts.append(sup_preds.merge(sb_df, on="date", validate="one_to_one"))
        if has_triple:
            tb_preds = preds_br.loc[row_modes != "support_breach"]
            if "barrier_stop_return" in tb_preds.columns and tb_preds["barrier_stop_return"].notna().any():
                stop_map = pd.Series(
                    -tb_preds["barrier_stop_return"].to_numpy(dtype=float) / 1.10,
                    index=tb_preds["date"].to_numpy(),
                )
                vol_scale_mkt = mkt_reset["date"].map(stop_map).to_numpy(dtype=float)
            else:
                close_s = mkt_reset[c_col].astype(float)
                high_s = mkt_reset[h_col].astype(float)
                low_s = mkt_reset[l_col].astype(float)
                prev_s = close_s.shift(1)
                tr_s = pd.concat(
                    [high_s - low_s, (high_s - prev_s).abs(), (low_s - prev_s).abs()], axis=1
                ).max(axis=1)
                vol_scale_mkt = (tr_s.rolling(14, min_periods=14).mean() / close_s).to_numpy(dtype=float) * np.sqrt(
                    float(horizon)
                )
            tb = compute_triple_barrier_labels(
                mkt_reset[c_col].to_numpy(dtype=float),
                mkt_reset[h_col].to_numpy(dtype=float),
                mkt_reset[l_col].to_numpy(dtype=float),
                vol_scale_mkt,
                horizon,
                pt_mult=1.35,
                sl_mult=1.10,
                segments=seg_arr,
                avail_ns=avail_ns_mkt,
                fit_idx=len(mkt_reset) - 1,
            )
            tb_df = pd.DataFrame({"date": mkt_reset["date"], "downside_breach": tb["downside_breach"]})
            truth_parts.append(
                tb_preds[["date", "p_downside_breach", "_barrier_elevated_threshold"]].merge(
                    tb_df, on="date", validate="one_to_one"
                )
            )

        if has_support and has_triple:
            barrier_mode_label = "mixed"
        elif has_support:
            barrier_mode_label = "support_breach"
        else:
            barrier_mode_label = "triple_barrier"

        br_merged = (
            pd.concat(truth_parts, ignore_index=True)
            if truth_parts
            else pd.DataFrame(
                columns=["date", "p_downside_breach", "_barrier_elevated_threshold", "downside_breach"]
            )
        )
        br_valid = br_merged[
            br_merged["p_downside_breach"].notna() & br_merged["downside_breach"].notna()
        ]
        if not br_valid.empty:
            y_b = br_valid["downside_breach"].to_numpy(dtype=float)
            p_b = br_valid["p_downside_breach"].to_numpy(dtype=float)
            ev_rate = float(np.mean(y_b))
            brier_b = float(np.mean((p_b - y_b) ** 2))
            base_brier = float(np.mean((ev_rate - y_b) ** 2))
            auc_b = float(roc_auc_score(y_b > 0.5, p_b)) if np.unique(y_b > 0.5).size == 2 else None
            breach_mask = y_b > 0.5
            thr_raw = br_valid["_barrier_elevated_threshold"].to_numpy(dtype=float)
            thr_arr = np.where(np.isfinite(thr_raw), thr_raw, 0.30)
            flagged = p_b >= thr_arr
            high_risk_recall = float(np.mean(flagged[breach_mask])) if np.any(breach_mask) else None
            high_risk_precision = float(np.mean(breach_mask[flagged])) if np.any(flagged) else None
            summary["downside_barrier"] = {
                "n": int(len(br_valid)),
                "target_mode": barrier_mode_label,
                "event_rate": ev_rate,
                "brier": brier_b,
                "baseline_brier": base_brier,
                "roc_auc": auc_b,
                "high_risk_recall": high_risk_recall,
                "high_risk_precision": high_risk_precision,
                "mean_elevated_threshold": float(np.mean(thr_arr)),
                "alerts_fired": int(np.sum(flagged)),
                "true_breaches": int(np.sum(breach_mask)),
            }
    return summary, merged


def _summarize_bucket(df: pd.DataFrame, horizon: int) -> dict[str, Any]:
    block = max(20, 2 * horizon)
    sub = df[df["realized_return"].notna() & (df["realized_return"] != 0.0)]
    if sub.empty:
        return {
            "n_days": 0,
            "distinct_episodes": 0,
            "observed_up_rate": None,
            "model_hit_rate": None,
            "hit_rate_ci95": [None, None],
            "mean_return": None,
            "median_return": None,
            "low_sample": True,
        }
    actual = (sub["realized_return"] > 0.0).to_numpy()
    pred_up = (sub["p_up"] >= 0.5).to_numpy()
    hits = (pred_up == actual).astype(float)
    episodes = int(sub.loc[sub["meta_di_episode_id"] != "unresolved", "meta_di_episode_id"].nunique())
    if episodes == 0:
        episodes = int(sub["meta_di_episode_id"].nunique())
    rets = sub["realized_return"].to_numpy(dtype=float)
    return {
        "n_days": int(len(sub)),
        "distinct_episodes": episodes,
        "observed_up_rate": float(actual.mean()),
        "model_hit_rate": float(hits.mean()),
        "hit_rate_ci95": block_interval(hits, seed=SEED, block=block) if len(hits) >= 4 else [None, None],
        "mean_return": float(np.mean(rets)),
        "median_return": float(np.median(rets)),
        "low_sample": episodes < 15,
    }


def compute_event_stats(
    scored_arm: pd.DataFrame,
    features_with_date: pd.DataFrame,
    horizon: int,
) -> dict[str, Any]:
    """Evaluate accuracy stratified by model confidence tier and Elliott Wave structural events."""
    joined = scored_arm.merge(features_with_date, on="date", validate="one_to_one")
    edge = (joined["p_up"] - 0.5).abs()
    tiers = {
        "high": _summarize_bucket(joined[edge >= 0.08], horizon),
        "moderate": _summarize_bucket(joined[(edge >= 0.03) & (edge < 0.08)], horizon),
        "neutral": _summarize_bucket(joined[edge < 0.03], horizon),
    }

    events = {
        "multi_degree_aligned": _summarize_bucket(joined[joined["degree_alignment"].abs() >= 0.60], horizon),
        "anchored_retracement_zone": _summarize_bucket(joined[joined["anchored_ret_hit"].abs() >= 0.50], horizon),
        "channel_extreme_or_break": _summarize_bucket(
            joined[(joined["ch_throw_over_di"].abs() > 0.0) | (joined["ch_breakdown_di"].abs() > 0.0)],
            horizon,
        ),
        "ext5_active_stage2plus": _summarize_bucket(joined[joined["meta_ext5_stage"].abs() >= 2], horizon),
        "ext5_irregular_b_live": _summarize_bucket(joined[joined["meta_ext5_stage"].abs() == 3], horizon),
        "anchored_time_window_hit": _summarize_bucket(
            joined[(joined["anchored_fib_time_hit"].abs() >= 0.50) | (joined["anchored_lucas_time_hit"].abs() >= 0.50)],
            horizon,
        ),
    }

    by_phase: dict[str, Any] = {}
    for phase, grp in joined.groupby("meta_di_phase", sort=True):
        by_phase[str(phase)] = _summarize_bucket(grp, horizon)

    return {"confidence_tiers": tiers, "structural_events": events, "by_phase": by_phase}


def render_backtest_markdown(summary: dict[str, Any], event_stats: dict[str, Any]) -> str:
    lines = [
        "# 纳指 100 期货（NQ1!）波浪预测 27 年历史考试成绩单（大白话版）",
        "",
        "这份成绩单回答一个最实在的问题：**这套波浪预测方法，放在过去 27 年真实行情里到底准不准？**",
        "",
        f"- **用了多少年真实数据**：`{summary['data_start']}` 到 `{summary['data_end']}`（共 {summary['rows']:,} 个交易日，已去掉期货换合约造成的假跳空）",
        f"- **前 18 年模拟考**（用来挑哪套打分方法更好）：`{summary['development_start']}` 到 `{summary['development_end']}`",
        f"- **近 2 年闭卷真题考**（真正算数的实战成绩）：`{summary['holdout_start']}` 到 `{summary['holdout_end']}`（{summary['holdout_sessions']} 天，和前面故意隔开 1 个月，绝不偷看未来答案）",
        "- **怎么看懂下面的数字**：",
        "  1. **猜对率**：猜涨跌猜对了多少，重点看有没有超过「闭眼一直猜涨」（因为纳指长期牛市，光闭眼猜涨就有五成多正确率）。",
        "  2. **大跌预警率**：市场真的跌了的时候，它提前猜到下跌的比例。",
        "  3. **概率准不准**：打分越低越靠谱（意思是它说 60% 涨，事后真的差不多六成涨，不吹牛）。",
        "",
    ]
    for h_str in tuple(summary["horizons"].keys()):
        item = summary["horizons"][h_str]
        best = item["selected_wave_arm"]
        ho = item["holdout"]
        dev = item["development"]
        verdict = (
            "近 2 年闭卷考通过：比「闭眼一直猜涨」更准、概率也更靠谱"
            if item["holdout_verified"]
            else "近 2 年每天硬猜整体没稳赢「闭眼一直猜涨」；建议别天天猜，重点看价格波动范围、止损红线和把握大的少数日子"
        )
        lines += [
            f"## {item['label']}",
            "",
            f"- **大白话结论**：当前选用的打分方式是「{ARM_LABELS_ZH[best]}」—— {verdict}。",
            "",
            "### 1. 所有交易日混在一起考的成绩",
            "",
            "| 对比方法 | 前18年猜对率 | 前18年大跌预警率 | 近2年真题猜对率 | 近2年大跌预警率 | 近2年概率准不准(越低越好) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            dm = dev[arm]
            hm = ho[arm]
            d_acc = f"{dm['accuracy']:.2%}" if dm.get("accuracy") is not None else "—"
            d_dr = f"{dm['down_recall']:.1%}" if dm.get("down_recall") is not None else "—"
            h_acc = f"{hm['accuracy']:.2%}" if hm.get("accuracy") is not None else "—"
            h_dr = f"{hm['down_recall']:.1%}" if hm.get("down_recall") is not None else "—"
            h_br = f"{hm['brier']:.4f}" if hm.get("brier") is not None else "—"
            mark = " ★主力" if arm == best else ""
            lines.append(f"| {ARM_LABELS_ZH[arm]}{mark} | {d_acc} | {d_dr} | {h_acc} | {h_dr} | {h_br} |")

        iv = ho[best].get("interval")
        if iv:
            pl_note = (
                f"（盘中防插针单侧 90% 目标实际守住率 **{iv['path_low_coverage']:.1%}**）"
                if iv.get("path_low_coverage") is not None
                else ""
            )
            lines += [
                "",
                f"- **八成价格范围准不准**：系统画出来的「八成可能落入的价格范围」，近 2 年实际有 **{iv['coverage']:.1%}** 的时间真的落在了范围里（范围平均宽约 {iv['mean_width_return']:.2%}）{pl_note}。",
            ]
        sel = ho[best].get("selective")
        if sel and sel.get("n", 0) > 0:
            b50 = (sel.get("buckets") or {}).get("50%")
            if b50:
                aurc_txt = f"{sel['aurc']:.4f}" if sel.get("aurc") is not None else "—"
                lines.append(
                    f"- **高把握出手 vs 观望（精选前 50% 交易日）**：50% 覆盖率猜对率 **{b50['accuracy']:.2%}**，"
                    f"相对同期「闭眼一直猜涨」（{b50['always_up_accuracy']:.2%}）净胜率 **{b50['gain_vs_always_up']:+.2%}**，"
                    f"风险-覆盖面积 AURC = `{aurc_txt}`（越低越好）。"
                )
        db_stat = ho[best].get("downside_barrier")
        if db_stat and db_stat.get("n", 0) > 0:
            auc_txt = f"{db_stat['roc_auc']:.3f}" if db_stat.get("roc_auc") is not None else "—"
            rec_txt = f"{db_stat['high_risk_recall']:.1%}" if db_stat.get("high_risk_recall") is not None else "—"
            prec_txt = (
                f"，高危精确率 {db_stat['high_risk_precision']:.1%}"
                if db_stat.get("high_risk_precision") is not None
                else ""
            )
            mode_zh = (
                "结构支撑+非对称左尾"
                if db_stat.get("target_mode") == "support_breach"
                else "三重障碍"
            )
            lines.append(
                f"- **路径防暴跌破位预警（{mode_zh}）**：近 2 年路径跌破支撑破位轨频率 {db_stat['event_rate']:.1%}，"
                f"预警 Brier = **{db_stat['brier']:.4f}**（基准 {db_stat['baseline_brier']:.4f}），"
                f"区分度 ROC-AUC = `{auc_txt}`，高危预警召回率 {rec_txt}{prec_txt}。"
            )

        ev = event_stats[h_str]["development"]
        ev_ho = event_stats[h_str]["holdout"]
        lines += [
            "",
            "### 2. 拆开来看：哪些情况下更准、哪些情况别信？",
            "",
            "| 什么情况 / 出现什么波浪信号 | 前18年遇到几次 | 前18年猜对率 | 近2年遇到几次 | 近2年猜对率 | 够不够有说服力 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        bucket_labels = [
            ("confidence_tiers", "high", "模型最有把握的日子（看涨/看跌 ≥ 58%）"),
            ("confidence_tiers", "moderate", "模型有点把握的日子（53%～58%）"),
            ("confidence_tiers", "neutral", "模棱两可的日子（五五开，建议观望）"),
            ("structural_events", "multi_degree_aligned", "短期（日线）和大趋势（周线）方向一致"),
            ("structural_events", "anchored_retracement_zone", "回调刚好跌/涨到黄金分割关键位"),
            ("structural_events", "channel_extreme_or_break", "价格冲出轨道上沿，或跌破轨道下沿"),
            ("structural_events", "ext5_active_stage2plus", "拉过头（第5浪延长）后开始回头防雷"),
            ("structural_events", "ext5_irregular_b_live", "拉过头回落后又「假突破」创新高/新低"),
            ("structural_events", "anchored_time_window_hit", "正好走到经典变盘时间点附近"),
        ]
        for group, key, label in bucket_labels:
            db = ev[group][key]
            hb = ev_ho[group][key]
            d_hit = f"{db['model_hit_rate']:.1%}" if db["model_hit_rate"] is not None else "—"
            h_hit = f"{hb['model_hit_rate']:.1%}" if hb["model_hit_rate"] is not None else "—"
            note = "遇到次数较少（<15轮），仅供参考" if db["low_sample"] else "历史次数充足"
            lines.append(
                f"| {label} | {db['n_days']}天（{db['distinct_episodes']}轮） | {d_hit} | {hb['n_days']}天（{hb['distinct_episodes']}轮） | {h_hit} | {note} |"
            )
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "_score_arm",
    "_summarize_bucket",
    "compute_event_stats",
    "render_backtest_markdown",
]
