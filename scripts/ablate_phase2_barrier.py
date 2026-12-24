"""27-year real NQ walk-forward ablation for Wave 2B Asymmetric Barrier Risk Engine.

Evaluates strictly causally on the local 6,951-row NQ dataset using the exact
backtest Dev (2006-08-07..2024-10-22) and Holdout (2024-11-21..2026-11-23)
splits for horizons h in (1, 5, 21).

Compares BOTH:
1. Target A (Exact Existing Vol-Scaled Triple-Barrier Breach, zero target change):
   Old NqBarrierRiskModel vs New AsymmetricBarrierRiskModel (direct & orthogonalized).
2. Target B (GJR-Asymmetric & Support-Distance Left-Tail Breach):
   Old NqBarrierRiskModel vs New AsymmetricBarrierRiskModel (direct & orthogonalized).

Strictly inspects univariate feature signs ONLY on the Development split (never
peeking at Holdout for sign or hyperparameter selection) and reports an honest
pass/fail verdict per horizon against the positive-gain gate:
    Holdout ROC-AUC >= 0.55 AND Holdout Brier < base_brier
    (backed by positive Dev ROC-AUC > 0.50 and Dev Brier < dev_base_brier).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from violet_nas_preview_gen.barrier_risk import (
    BARRIER_EXTRA_FEATURES,
    build_barrier_risk_features,
    compute_support_breach_labels,
    fit_asymmetric_barrier_model,
)
from violet_nas_preview_gen.calibration import (
    NAT_NS,
    compute_triple_barrier_labels,
    matured_label_mask,
    parse_avail_ns,
)
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.intraday_proxy import build_intraday_proxy_features
from violet_nas_preview_gen.market import prepare_market
from violet_nas_preview_gen.nq_context import (
    build_nq_macro_breadth_features,
    build_peer_panel_frames,
)
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.regime import build_jump_model_features
from violet_nas_preview_gen.wave.backtest import (
    CALIBRATION_SESSIONS,
    HOLDOUT_SESSIONS,
    RETRAIN_CADENCE,
    TRAINING_SESSIONS,
    WAVE_HORIZONS,
)
from violet_nas_preview_gen.wave.features import (
    WAVE_MACRO_FEATURES,
    build_enriched_wave_features,
)
from violet_nas_preview_gen.wave.nq_arms import (
    _AFML_HALF_LIFE,
    _BARRIER_PT_MULT,
    _BARRIER_SL_MULT,
    _LAMBDA_BASE,
    _fit_barrier_risk_model,
    compute_nq_vol_scale,
)


def _compute_split_metrics(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    thr_pred: np.ndarray,
    indices: np.ndarray,
) -> dict[str, Any]:
    y_s = y_true[indices]
    p_s = p_pred[indices]
    t_s = thr_pred[indices]
    ok = np.isfinite(y_s) & np.isfinite(p_s)
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {
            "n": 0,
            "rate": math.nan,
            "auc": math.nan,
            "brier": math.nan,
            "base_brier": math.nan,
            "brier_gain": math.nan,
            "hr_prec": math.nan,
            "hr_recall": math.nan,
            "hr_count": 0,
            "top20_prec": math.nan,
        }
    yv = y_s[ok]
    pv = p_s[ok]
    tv = np.where(np.isfinite(t_s[ok]), t_s[ok], 0.30)
    rate = float(np.mean(yv))
    brier = float(np.mean((pv - yv) ** 2))
    base_brier = float(np.mean((rate - yv) ** 2))
    auc = float(roc_auc_score(yv > 0.5, pv)) if np.unique(yv > 0.5).size == 2 else math.nan

    flagged = pv >= tv
    n_flagged = int(np.sum(flagged))
    hr_prec = float(np.mean(yv[flagged])) if n_flagged > 0 else math.nan
    pos_mask = yv > 0.5
    hr_recall = float(np.mean(flagged[pos_mask])) if np.any(pos_mask) else math.nan

    q80 = float(np.quantile(pv, 0.80))
    top20 = pv >= q80
    top20_prec = float(np.mean(yv[top20])) if np.any(top20) else math.nan

    return {
        "n": n_ok,
        "rate": rate,
        "auc": auc,
        "brier": brier,
        "base_brier": base_brier,
        "brier_gain": base_brier - brier,
        "hr_prec": hr_prec,
        "hr_recall": hr_recall,
        "hr_count": n_flagged,
        "top20_prec": top20_prec,
    }


def _print_dev_feature_diagnostics(
    barrier_df: pd.DataFrame,
    y_target_a: dict[int, np.ndarray],
    y_target_b: dict[int, np.ndarray],
    dev_idx: np.ndarray,
) -> None:
    print("=" * 108)
    print("STAGE 1: STRICTLY DEV-ONLY EMPIRICAL FEATURE CORRELATION & SIGN DIAGNOSTICS (2006-08-07..2024-10-22)")
    print("  (Holdout 2024-11-21..2026-11-23 is NEVER inspected here)")
    print("=" * 108)
    for label, y_map in [
        ("Target A (Existing Vol-Scaled Triple-Barrier Breach)", y_target_a),
        ("Target B (GJR-Asymmetric & Support-Distance Left-Tail Breach)", y_target_b),
    ]:
        print(f"\n--- {label} ---")
        for h in WAVE_HORIZONS:
            yb = y_map[h][dev_idx]
            ok = np.isfinite(yb)
            print(f"  h={h:2d} | Dev breach rate = {np.mean(yb[ok]):.3%} (n={int(ok.sum())})")
            rows: list[tuple[float, str, float, float]] = []
            for col in BARRIER_EXTRA_FEATURES:
                xv = barrier_df[col].to_numpy(dtype=np.float64)[dev_idx]
                m_ok = ok & np.isfinite(xv)
                if int(m_ok.sum()) < 100 or float(np.std(xv[m_ok])) < 1e-12:
                    continue
                corr = float(np.corrcoef(xv[m_ok], yb[m_ok])[0, 1])
                auc = float(roc_auc_score(yb[m_ok] > 0.5, xv[m_ok]))
                rows.append((abs(auc - 0.5), col, corr, auc))
            rows.sort(reverse=True)
            top_str = " | ".join(
                f"{col}({corr:+.3f}, AUC={auc:.3f})" for _, col, corr, auc in rows[:6]
            )
            print(f"    Top-6: {top_str}")


def _walk_forward_models(
    *,
    horizon: int,
    market: pd.DataFrame,
    feats: pd.DataFrame,
    barrier_df: pd.DataFrame,
    scale_macro: np.ndarray,
    eval_ranges: Sequence[tuple[int, int]],
    avail_ns: np.ndarray,
    full_ret_labels: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run strictly causal walk-forward evaluation over specified [start, end] index ranges."""
    n = len(market)
    c = market["index_close"].to_numpy(dtype=np.float64)
    hi = market["index_high"].to_numpy(dtype=np.float64)
    lo = market["index_low"].to_numpy(dtype=np.float64)
    seg = market["segment"].to_numpy()
    eligible = feats["eligible"].fillna(False).to_numpy(dtype=bool) & (avail_ns != NAT_NS)

    x_old = feats[list(WAVE_MACRO_FEATURES)].to_numpy(dtype=np.float64)
    x_new = barrier_df[list(BARRIER_EXTRA_FEATURES)].to_numpy(dtype=np.float64)

    hl_old = _AFML_HALF_LIFE.get(horizon, 1260.0)
    lam_old = _LAMBDA_BASE.get(horizon, 180.0)

    model_keys = (
        "old_triple_barrier",
        "new_triple_barrier_direct",
        "new_triple_barrier_ortho",
        "new_support_breach_direct",
        "new_support_breach_ortho",
    )
    preds = {k: np.full(n, np.nan, dtype=np.float64) for k in model_keys}
    thrs = {k: np.full(n, np.nan, dtype=np.float64) for k in model_keys}

    with threadpool_limits(limits=1):
        for r_start, r_end in eval_ranges:
            pos = r_start
            while pos <= r_end:
                if not eligible[pos]:
                    pos += 1
                    continue
                stop = min(r_end + 1, pos + RETRAIN_CADENCE)
                batch_idx = np.arange(pos, stop)
                batch_idx = batch_idx[eligible[batch_idx]]
                if len(batch_idx) == 0:
                    pos = stop
                    continue

                # Select directional calibration indices exactly as in wave/backtest.py for Old model
                y_dir = np.where(
                    matured_label_mask(pos + 1, horizon, pos, avail_ns[: pos + 1]),
                    full_ret_labels[: pos + 1],
                    np.nan,
                )
                usable_dir = eligible[: pos + 1] & np.isfinite(y_dir) & (avail_ns[: pos + 1] != NAT_NS)
                elig_dir = np.flatnonzero(usable_dir)
                cal_dir = elig_dir[-CALIBRATION_SESSIONS:] if len(elig_dir) >= CALIBRATION_SESSIONS else elig_dir

                # 1. Old NqBarrierRiskModel (exact existing implementation from wave/nq_arms.py)
                bm_old = _fit_barrier_risk_model(
                    horizon=horizon,
                    columns=WAVE_MACRO_FEATURES,
                    x_arm=x_old[: pos + 1],
                    scale_full=scale_macro[: pos + 1],
                    market_close=c[: pos + 1],
                    market_high=hi[: pos + 1],
                    market_low=lo[: pos + 1],
                    market_segments=seg[: pos + 1],
                    eligible=eligible[: pos + 1],
                    calibration=cal_dir,
                    avail_prefix=avail_ns[: pos + 1],
                    fit_idx=pos,
                    hl=hl_old,
                    lam_r=lam_old,
                    use_asymmetric=False,
                )
                if bm_old is not None:
                    preds["old_triple_barrier"][batch_idx] = bm_old.predict_proba(x_old[batch_idx])
                    thrs["old_triple_barrier"][batch_idx] = bm_old.elevated_threshold

                # 2-5. New AsymmetricBarrierRiskModel on Target A & Target B (direct & orthogonalized)
                for key, t_mode, use_ortho in (
                    ("new_triple_barrier_direct", "triple_barrier", False),
                    ("new_triple_barrier_ortho", "triple_barrier", True),
                    ("new_support_breach_direct", "support_breach", False),
                    ("new_support_breach_ortho", "support_breach", True),
                ):
                    bm_new = fit_asymmetric_barrier_model(
                        horizon=horizon,
                        columns=BARRIER_EXTRA_FEATURES,
                        x_matrix=x_new[: pos + 1],
                        market_close=c[: pos + 1],
                        market_high=hi[: pos + 1],
                        market_low=lo[: pos + 1],
                        eligible=eligible[: pos + 1],
                        calibration=cal_dir,
                        scale_full=scale_macro[: pos + 1] if t_mode == "triple_barrier" else None,
                        market_segments=seg[: pos + 1],
                        avail_prefix=avail_ns[: pos + 1],
                        fit_idx=pos,
                        sl_mult=_BARRIER_SL_MULT,
                        pt_mult=_BARRIER_PT_MULT,
                        target_mode=t_mode,
                        use_orthogonalizer=use_ortho,
                    )
                    if bm_new is not None:
                        preds[key][batch_idx] = bm_new.predict_proba(x_new[batch_idx])
                        thrs[key][batch_idx] = bm_new.elevated_threshold

                pos = stop

    return {k: (preds[k], thrs[k]) for k in model_keys}


def _fmt_num(val: float, fmt: str = ".4f") -> str:
    return "—" if not math.isfinite(val) else format(val, fmt)


def _fmt_pct(val: float) -> str:
    return "—" if not math.isfinite(val) else f"{val:.1%}"


def _gate_verdict(dev_m: dict[str, Any], ho_m: dict[str, Any]) -> str:
    dev_ok = (
        math.isfinite(dev_m["auc"])
        and dev_m["auc"] > 0.50
        and math.isfinite(dev_m["brier"])
        and dev_m["brier"] < dev_m["base_brier"]
    )
    ho_ok = (
        math.isfinite(ho_m["auc"])
        and ho_m["auc"] >= 0.55
        and math.isfinite(ho_m["brier"])
        and ho_m["brier"] < ho_m["base_brier"]
    )
    if dev_ok and ho_ok:
        return "PASS"
    if ho_ok and not dev_ok:
        return "FAIL (Dev)"
    if dev_ok and not ho_ok:
        return "FAIL (Holdout)"
    return "FAIL"


def main() -> None:
    t0 = time.perf_counter()
    project = Project()
    mkt_path, _ = prepare_market(project)
    market = pd.read_parquet(mkt_path).reset_index(drop=True)
    ctx_dir = project.root / "data" / "context" / "latest"

    max_h = max(WAVE_HORIZONS)
    last_origin = len(market) - max_h - 1
    holdout_first = last_origin - HOLDOUT_SESSIONS + 1
    dev_last = holdout_first - max_h - 1
    dev_first = 252 + TRAINING_SESSIONS + CALIBRATION_SESSIONS + 2 * max_h + 2

    print("=" * 108)
    print("WAVE 2B (M2): ASYMMETRIC LEFT-TAIL & SUPPORT-DISTANCE BARRIER RISK — 27-YEAR REAL NQ ABLATION")
    print("=" * 108)
    print(f"Dataset rows : {len(market):,} ({market['date'].iloc[0]} .. {market['date'].iloc[-1]})")
    print(f"Dev split    : [{dev_first}..{dev_last}] {market['date'].iloc[dev_first]} .. {market['date'].iloc[dev_last]}")
    print(
        f"Holdout split: [{holdout_first}..{last_origin}] "
        f"{market['date'].iloc[holdout_first]} .. {market['date'].iloc[last_origin]} (purged gap={holdout_first - dev_last - 1}d)"
    )

    # Build strictly causal feature blocks once
    feats = build_enriched_wave_features(market, context_dir=ctx_dir)
    macro_df = build_nq_macro_breadth_features(market, context_dir=ctx_dir)
    jm_df = build_jump_model_features(market, context_df=feats)
    peers = build_peer_panel_frames(market, context_dir=ctx_dir)
    intraday_df = build_intraday_proxy_features(market, peer_frames=peers)
    barrier_df = build_barrier_risk_features(
        market,
        context_df=feats,
        macro_breadth_df=macro_df,
        jm_df=jm_df,
        intraday_df=intraday_df,
    )

    c = market["index_close"].to_numpy(dtype=np.float64)
    hi = market["index_high"].to_numpy(dtype=np.float64)
    lo = market["index_low"].to_numpy(dtype=np.float64)
    seg = market["segment"].to_numpy()
    avail_ns = parse_avail_ns(market["available_at"])

    scale_by_h: dict[int, np.ndarray] = {}
    y_target_a: dict[int, np.ndarray] = {}
    y_target_b: dict[int, np.ndarray] = {}
    for h in WAVE_HORIZONS:
        sc = compute_nq_vol_scale(
            feats["atr_frac"].to_numpy(dtype=np.float64),
            feats["gk_vol_20"].to_numpy(dtype=np.float64),
            feats["vol_ratio_5_20"].to_numpy(dtype=np.float64),
            feats["vxn_daily_vol_l1"].to_numpy(dtype=np.float64),
            h,
            use_implied_vol=True,
        )
        scale_by_h[h] = sc
        y_target_a[h] = compute_triple_barrier_labels(
            c,
            hi,
            lo,
            sc,
            h,
            pt_mult=_BARRIER_PT_MULT,
            sl_mult=_BARRIER_SL_MULT,
            segments=seg,
            avail_ns=avail_ns,
            fit_idx=len(market) - 1,
        )["downside_breach"]
        y_target_b[h] = compute_support_breach_labels(
            c,
            lo,
            h,
            support_window=5,
            sl_mult=_BARRIER_SL_MULT,
            segments=seg,
            avail_ns=avail_ns,
            fit_idx=len(market) - 1,
        )["support_breach"]

    dev_idx = np.arange(dev_first, dev_last + 1)
    ho_idx = np.arange(holdout_first, last_origin + 1)

    _print_dev_feature_diagnostics(barrier_df, y_target_a, y_target_b, dev_idx)

    print("\n" + "=" * 108)
    print("STAGE 2: STRICTLY CAUSAL 27-YEAR WALK-FORWARD ABLATION (Dev + Purged Holdout)")
    print("Gate: Holdout ROC-AUC >= 0.55 AND Holdout Brier < base_brier (backed by Dev AUC > 0.50 & Dev Brier < base)")
    print("=" * 108)

    results_by_h: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for h in WAVE_HORIZONS:
        full_ret = matured_labels(market, h).to_numpy(dtype=np.float64)
        results_by_h[h] = _walk_forward_models(
            horizon=h,
            market=market,
            feats=feats,
            barrier_df=barrier_df,
            scale_macro=scale_by_h[h],
            eval_ranges=((dev_first, dev_last), (holdout_first, last_origin)),
            avail_ns=avail_ns,
            full_ret_labels=full_ret,
        )

    header = (
        f"{'Horizon':7s} | {'Model':30s} | {'Dev AUC':7s} | {'Dev Brier (Base)':17s} | "
        f"{'HO AUC':6s} | {'HO Brier (Base)':17s} | {'HO HR-Prec (Top20%)':19s} | {'Gate':14s}"
    )

    print("\n[TABLE A] Exact Existing Vol-Scaled Triple-Barrier Breach (Zero Target Change — 100% Apples-to-Apples)")
    print(header)
    print("-" * len(header))
    summary_verdicts_a_l2: dict[int, str] = {}
    summary_verdicts_a_ortho: dict[int, str] = {}
    for h in WAVE_HORIZONS:
        res = results_by_h[h]
        for label, key in (
            ("Old NqBarrierRiskModel", "old_triple_barrier"),
            ("New AsymmetricBarrier (L2)", "new_triple_barrier_direct"),
            ("New AsymmetricBarrier (Ortho)", "new_triple_barrier_ortho"),
        ):
            p_arr, t_arr = res[key]
            dm = _compute_split_metrics(y_target_a[h], p_arr, t_arr, dev_idx)
            hm = _compute_split_metrics(y_target_a[h], p_arr, t_arr, ho_idx)
            v = _gate_verdict(dm, hm)
            if key == "new_triple_barrier_direct":
                summary_verdicts_a_l2[h] = v
            elif key == "new_triple_barrier_ortho":
                summary_verdicts_a_ortho[h] = v
            print(
                f"h={h:<5d} | {label:30s} | {_fmt_num(dm['auc']):7s} | "
                f"{_fmt_num(dm['brier'])} ({_fmt_num(dm['base_brier'])})   | "
                f"{_fmt_num(hm['auc']):6s} | "
                f"{_fmt_num(hm['brier'])} ({_fmt_num(hm['base_brier'])})   | "
                f"{_fmt_pct(hm['hr_prec']):>7s} ({_fmt_pct(hm['top20_prec']):>6s})   | {v:14s}"
            )
        if h != WAVE_HORIZONS[-1]:
            print("-" * len(header))

    print("\n[TABLE B] GJR-Asymmetric & Support-Distance Left-Tail Breach (min(5d low, close*(1 - 1.1*med_vol*sqrt(h))))")
    print(header)
    print("-" * len(header))
    summary_verdicts_b_l2: dict[int, str] = {}
    summary_verdicts_b_ortho: dict[int, str] = {}
    for h in WAVE_HORIZONS:
        res = results_by_h[h]
        for label, key in (
            ("Old NqBarrier (scored on B)", "old_triple_barrier"),
            ("New AsymmetricSupport (L2)", "new_support_breach_direct"),
            ("New AsymmetricSupport (Ortho)", "new_support_breach_ortho"),
        ):
            p_arr, t_arr = res[key]
            dm = _compute_split_metrics(y_target_b[h], p_arr, t_arr, dev_idx)
            hm = _compute_split_metrics(y_target_b[h], p_arr, t_arr, ho_idx)
            v = _gate_verdict(dm, hm)
            if key == "new_support_breach_direct":
                summary_verdicts_b_l2[h] = v
            elif key == "new_support_breach_ortho":
                summary_verdicts_b_ortho[h] = v
            print(
                f"h={h:<5d} | {label:30s} | {_fmt_num(dm['auc']):7s} | "
                f"{_fmt_num(dm['brier'])} ({_fmt_num(dm['base_brier'])})   | "
                f"{_fmt_num(hm['auc']):6s} | "
                f"{_fmt_num(hm['brier'])} ({_fmt_num(hm['base_brier'])})   | "
                f"{_fmt_pct(hm['hr_prec']):>7s} ({_fmt_pct(hm['top20_prec']):>6s})   | {v:14s}"
            )
        if h != WAVE_HORIZONS[-1]:
            print("-" * len(header))

    print("\n" + "=" * 108)
    print("HONEST GATE SUMMARY (Holdout AUC >= 0.55 AND Holdout Brier < base_brier, backed by positive Dev)")
    print("=" * 108)
    for h in WAVE_HORIZONS:
        print(
            f"  h={h:2d}: Target A [L2={summary_verdicts_a_l2[h]:<4s}, Ortho={summary_verdicts_a_ortho[h]:<4s}] | "
            f"Target B [L2={summary_verdicts_b_l2[h]:<14s}, Ortho={summary_verdicts_b_ortho[h]:<4s}]"
        )
    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
