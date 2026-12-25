"""V3 Wave 2A parity, snapshot locking, spot NDX h1/h5 expert, causal barrier, and path-low tests."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from test_wave_engine import synthetic_ohlcv
from violet_nas_preview_gen.calibration import parse_avail_ns
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.nq_context import _resolve_file
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.wave.backtest import (
    FittedArm,
    _predict_batch,
    _score_arm,
    _walk_forward_arm,
    backtest_wave,
    default_schedule_anchor,
    fit_wave_arm,
    predict_scheduled_wave_horizon,
    predict_wave_arm,
)
from violet_nas_preview_gen.wave.features import (
    ALL_WAVE_FEATURES,
    SPOT_INTRADAY_PROXY_BASE_FEATURES,
    WAVE_MACRO_FEATURES,
    WAVE_PURE_FEATURES,
    build_enriched_wave_features,
    lock_wave_context_snapshot,
)
from violet_nas_preview_gen.wave.nq_arms import (
    NQ_WAVE_ARMS,
    _H1_SPOT_OVERNIGHT_RTH_COLS,
    _H5_SPOT_OVERNIGHT_RTH_COLS,
    _OrthoRszExpert,
    build_peer_panel_cache,
    compute_nq_vol_scale,
)


def _write_v3_context(
    ctx_dir: Path,
    dates: pd.Series,
    *,
    seed: int = 73142,
    include_spot_ndx: bool = True,
) -> None:
    ctx_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(dates)
    vix = np.clip(16.0 + np.cumsum(rng.normal(0.0, 0.4, n)), 10.0, 45.0)
    vxn = vix * (1.18 + rng.normal(0.0, 0.03, n))
    cor = np.clip(30.0 + np.cumsum(rng.normal(0.0, 0.6, n)), 10.0, 80.0)

    pd.DataFrame({"DATE": dates, "CLOSE": vix}).to_csv(ctx_dir / "vix.csv", index=False)
    pd.DataFrame({"DATE": dates, "CLOSE": vxn}).to_csv(ctx_dir / "vxn_cboe.csv", index=False)
    pd.DataFrame({"DATE": dates, "CLOSE": vix * 1.05}).to_csv(ctx_dir / "vix3m.csv", index=False)
    pd.DataFrame({"DATE": dates, "CLOSE": cor}).to_csv(ctx_dir / "cor1m.csv", index=False)

    es_close = 4000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.010, n)))
    pd.DataFrame(
        {
            "date": dates,
            "open": es_close * (1.0 + rng.normal(0.0, 0.003, n)),
            "high": es_close * 1.008,
            "low": es_close * 0.992,
            "close": es_close,
            "volume": np.full(n, 500_000.0),
            "complete": np.ones(n, dtype=bool),
        }
    ).to_parquet(ctx_dir / "tv_es.parquet", index=False)

    pd.DataFrame(
        {
            "date": dates,
            "open": np.full(n, 4.0),
            "high": np.full(n, 4.1),
            "low": np.full(n, 3.9),
            "close": 4.0 + np.cumsum(rng.normal(0.0, 0.02, n)),
            "volume": np.ones(n),
            "complete": np.ones(n, dtype=bool),
        }
    ).to_parquet(ctx_dir / "tv_us10y.parquet", index=False)

    if include_spot_ndx:
        # Distinct regular-session cash-index OHLC with non-trivial overnight gaps vs RTH moves
        ndx_close = 15000.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
        ndx_open = np.empty(n, dtype=float)
        ndx_open[0] = ndx_close[0] * 0.999
        ndx_open[1:] = ndx_close[:-1] * np.exp(rng.normal(0.0002, 0.006, n - 1))
        ndx_high = np.maximum(ndx_open, ndx_close) * (1.0 + np.abs(rng.normal(0.003, 0.002, n)))
        ndx_low = np.minimum(ndx_open, ndx_close) * (1.0 - np.abs(rng.normal(0.003, 0.002, n)))
        pd.DataFrame(
            {
                "date": dates,
                "open": ndx_open,
                "high": ndx_high,
                "low": ndx_low,
                "close": ndx_close,
                "volume": np.full(n, 1_000_000.0),
                "complete": np.ones(n, dtype=bool),
            }
        ).to_parquet(ctx_dir / "tv_ndx.parquet", index=False)


def _assert_close_or_none(a: Any, b: Any, *, tol: float = 1e-12, label: str = "") -> None:
    a_is_na = a is None or (isinstance(a, (float, np.floating)) and not math.isfinite(float(a)))
    b_is_na = b is None or (isinstance(b, (float, np.floating)) and not math.isfinite(float(b)))
    if a_is_na and b_is_na:
        return
    assert not a_is_na and not b_is_na, f"{label}: mismatch None/NaN ({a!r} vs {b!r})"
    assert abs(float(a) - float(b)) < tol, f"{label}: |{a} - {b}| = {abs(float(a) - float(b))} >= {tol}"


# ---------------------------------------------------------------------------
# V3-01: Backtest-vs-Scheduled-Live Parity (< 1e-12) & len(market) Invariance
# ---------------------------------------------------------------------------


def test_v3_01_backtest_vs_scheduled_live_parity_and_len_invariance(tmp_path: Path) -> None:
    market_long = synthetic_ohlcv(555, seed=2026)
    market = market_long.iloc[:540].reset_index(drop=True)
    ctx_dir = tmp_path / "ctx"
    _write_v3_context(ctx_dir, market_long["date"], seed=2026, include_spot_ndx=True)

    proj = Project(tmp_path / "proj_540")
    bt = backtest_wave(
        proj,
        market,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=35,
        retrain_cadence=21,
        context_dir=ctx_dir,
    )
    assert bt["cached"] is False
    assert "aci_checkpoints" in bt
    study_dir = Path(bt["directory"])
    assert (study_dir / "aci-checkpoints.json").is_file()
    seal = json.loads((study_dir / "seal.json").read_text(encoding="utf-8"))
    assert "aci-checkpoints.json" in seal["files"]

    # Cached round-trip returns identical checkpoints
    bt_cached = backtest_wave(
        proj,
        market,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=35,
        retrain_cadence=21,
        context_dir=ctx_dir,
    )
    assert bt_cached["cached"] is True
    assert bt_cached["aci_checkpoints"] == bt["aci_checkpoints"]

    feats_full = build_enriched_wave_features(market, context_dir=ctx_dir)
    date_to_idx = {str(d): i for i, d in enumerate(market["date"])}
    anchor = default_schedule_anchor(80, 30, max_horizon=21)

    numeric_keys = (
        "p_up",
        "q10_return",
        "q50_return",
        "q90_return",
        "path_low_q20_return",
        "p_downside_breach",
        "barrier_elevated_threshold",
        "meta_confidence",
    )
    exact_str_keys = ("meta_rank_tier", "selective_action")

    for h in (1, 5, 21):
        scored_df = pd.read_parquet(study_dir / f"h{h}-scored.parquet")
        ho_df = scored_df[scored_df["split"] == "holdout"].reset_index(drop=True)
        assert not ho_df.empty
        selected_arm = bt["summary"]["horizons"][str(h)]["selected_wave_arm"]

        # Verify V3-04 coherence & V3-08 path-low bound on all Holdout rows when NQ arm selected
        if selected_arm in NQ_WAVE_ARMS:
            p_arr = ho_df["p_up"].to_numpy(dtype=float)
            q50_arr = ho_df["q50_return"].to_numpy(dtype=float)
            q10_arr = ho_df["q10_return"].to_numpy(dtype=float)
            q10_p = ho_df["q10_price"].to_numpy(dtype=float)
            pl_r = ho_df["path_low_q20_return"].to_numpy(dtype=float)
            pl_p = ho_df["path_low_q20_price"].to_numpy(dtype=float)
            assert np.all((p_arr - 0.5) * q50_arr >= -1e-15)
            assert np.all(pl_r <= q10_arr + 1e-15)
            assert np.all(pl_p <= q10_p + 1e-12)
            assert not ho_df["direction_median_conflict"].any()

            ho_iv = bt["summary"]["horizons"][str(h)]["holdout"][selected_arm]["interval"]
            assert ho_iv["path_low_nominal_coverage"] == 0.80
            assert 0.0 <= ho_iv["path_low_coverage"] <= 1.0

        # Pick epoch-boundary, mid-epoch, and last Holdout rows
        ho_indices = [date_to_idx[str(d)] for d in ho_df["date"]]
        boundary_candidates = [idx for idx in ho_indices if (idx - anchor) % 21 == 0]
        mid_candidates = [idx for idx in ho_indices if (idx - anchor) % 21 == 10]
        chosen_indices: list[int] = []
        if boundary_candidates:
            chosen_indices.append(boundary_candidates[0])
        if mid_candidates:
            chosen_indices.append(mid_candidates[0])
        chosen_indices.append(ho_indices[-1])
        # Ensure at least 3 distinct holdout rows checked
        for idx in (ho_indices[0], ho_indices[len(ho_indices) // 2], ho_indices[-1]):
            if idx not in chosen_indices:
                chosen_indices.append(idx)

        ho_by_date = ho_df.set_index("date")
        for t in chosen_indices[:3]:
            d_str = str(market["date"].iloc[t])
            bt_row = ho_by_date.loc[d_str]
            mkt_trunc = market.iloc[: t + 1].copy()
            feats_trunc = feats_full.iloc[: t + 1].copy()

            pred_ckpt = predict_scheduled_wave_horizon(
                mkt_trunc,
                feats_trunc,
                h,
                selected_arm,
                training_sessions=80,
                calibration_sessions=30,
                retrain_cadence=21,
                fit_intervals=True,
                context_dir=ctx_dir,
                aci_checkpoints=bt["aci_checkpoints"],
            )
            pred_no_ckpt = predict_scheduled_wave_horizon(
                mkt_trunc,
                feats_trunc,
                h,
                selected_arm,
                training_sessions=80,
                calibration_sessions=30,
                retrain_cadence=21,
                fit_intervals=True,
                context_dir=ctx_dir,
                aci_checkpoints=None,
            )

            for pred_label, pred in (("with_ckpt", pred_ckpt), ("no_ckpt", pred_no_ckpt)):
                assert pred["fit_date"] == bt_row["fit_date"], f"h={h} t={t} {pred_label} fit_date mismatch"
                for k in numeric_keys:
                    if k in bt_row.index:
                        _assert_close_or_none(
                            pred.get(k), bt_row[k], tol=1e-12, label=f"h={h} t={t} {pred_label} {k}"
                        )
                for k in exact_str_keys:
                    if k in bt_row.index and pd.notna(bt_row[k]):
                        assert pred.get(k) == bt_row[k], f"h={h} t={t} {pred_label} {k} mismatch"

    # Also test parity explicitly for BOTH NQ_WAVE_ARMS and a non-NQ arm on a chosen Holdout origin
    t_check = date_to_idx[str(pd.read_parquet(study_dir / "h1-scored.parquet").iloc[-1]["date"])]
    avail_ns = parse_avail_ns(market["available_at"])

    for arm in ("nq_pure_wave", "nq_macro_wave", "wave_faithful_boost"):
        for h in (1, 5):
            full_lbl = matured_labels(market, h).to_numpy(dtype=float)
            pc = build_peer_panel_cache(market, horizons=(h,), context_dir=ctx_dir) if arm == "nq_macro_wave" else None
            wf_df = _walk_forward_arm(
                market,
                feats_full,
                h,
                arm,
                anchor,
                t_check,
                training_sessions=80,
                calibration_sessions=30,
                retrain_cadence=21,
                fit_intervals=True,
                avail_ns=avail_ns,
                full_labels=full_lbl,
                peer_cache=pc,
                context_dir=ctx_dir,
                schedule_anchor=anchor,
            )
            wf_row = wf_df.iloc[-1]
            live_pred = predict_scheduled_wave_horizon(
                market.iloc[: t_check + 1].copy(),
                feats_full.iloc[: t_check + 1].copy(),
                h,
                arm,
                training_sessions=80,
                calibration_sessions=30,
                retrain_cadence=21,
                fit_intervals=True,
                context_dir=ctx_dir,
                aci_checkpoints=bt["aci_checkpoints"] if arm in NQ_WAVE_ARMS else None,
            )
            _assert_close_or_none(live_pred["p_up"], wf_row["p_up"], tol=1e-12, label=f"{arm} h={h} p_up")
            _assert_close_or_none(
                live_pred["q10_return"], wf_row["q10_return"], tol=1e-12, label=f"{arm} h={h} q10"
            )
            _assert_close_or_none(
                live_pred["q50_return"], wf_row["q50_return"], tol=1e-12, label=f"{arm} h={h} q50"
            )
            _assert_close_or_none(
                live_pred["q90_return"], wf_row["q90_return"], tol=1e-12, label=f"{arm} h={h} q90"
            )
            if arm in NQ_WAVE_ARMS:
                _assert_close_or_none(
                    live_pred["path_low_q20_return"],
                    wf_row["path_low_q20_return"],
                    tol=1e-12,
                    label=f"{arm} h={h} path_low",
                )
            else:
                assert live_pred["path_low_q20_return"] is None
                assert live_pred["path_low_q20_price"] is None

    # Verify len(market) invariance: appending 15 new bars does NOT shift Holdout predictions on prior dates!
    proj_555 = Project(tmp_path / "proj_555")
    bt_555 = backtest_wave(
        proj_555,
        market_long,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=35,
        retrain_cadence=21,
        context_dir=ctx_dir,
    )
    study_dir_555 = Path(bt_555["directory"])
    for h in (1, 5, 21):
        arm_540 = bt["summary"]["horizons"][str(h)]["selected_wave_arm"]
        arm_555 = bt_555["summary"]["horizons"][str(h)]["selected_wave_arm"]
        df_540 = pd.read_parquet(study_dir / f"h{h}-scored.parquet")
        df_555 = pd.read_parquet(study_dir_555 / f"h{h}-scored.parquet")
        ho_540 = df_540[df_540["split"] == "holdout"].set_index("date")
        ho_555 = df_555[df_555["split"] == "holdout"].set_index("date")
        overlap_dates = sorted(set(ho_540.index) & set(ho_555.index))
        assert len(overlap_dates) >= 15
        if arm_540 == arm_555:
            for d in overlap_dates:
                assert ho_540.loc[d, "fit_date"] == ho_555.loc[d, "fit_date"]
                for k in ("p_up", "q10_return", "q50_return", "q90_return"):
                    if k in ho_540.columns and k in ho_555.columns:
                        _assert_close_or_none(
                            ho_540.loc[d, k], ho_555.loc[d, k], tol=1e-12, label=f"len_inv h={h} {d} {k}"
                        )
        else:
            # Even if dev selection changed across different dev windows, the same arm's anchored walk is invariant
            feats_long = build_enriched_wave_features(market_long, context_dir=ctx_dir)
            d_sample = overlap_dates[-1]
            t_sample = date_to_idx[d_sample]
            p_from_540 = predict_scheduled_wave_horizon(
                market.iloc[: t_sample + 1].copy(),
                feats_full.iloc[: t_sample + 1].copy(),
                h,
                arm_540,
                training_sessions=80,
                calibration_sessions=30,
                retrain_cadence=21,
                context_dir=ctx_dir,
                aci_checkpoints=bt["aci_checkpoints"],
            )
            p_from_555 = predict_scheduled_wave_horizon(
                market_long.iloc[: t_sample + 1].copy(),
                feats_long.iloc[: t_sample + 1].copy(),
                h,
                arm_540,
                training_sessions=80,
                calibration_sessions=30,
                retrain_cadence=21,
                context_dir=ctx_dir,
                aci_checkpoints=bt_555["aci_checkpoints"],
            )
            for k in ("p_up", "q10_return", "q50_return", "q90_return", "path_low_q20_return"):
                _assert_close_or_none(p_from_540.get(k), p_from_555.get(k), tol=1e-12)


# ---------------------------------------------------------------------------
# V3-03: Causal Barrier Thresholds in _score_arm (no ex-post 1.15 * ev_rate)
# ---------------------------------------------------------------------------


def test_v3_03_causal_barrier_thresholds_in_score_arm() -> None:
    market = synthetic_ohlcv(160, seed=303)
    # Construct 40 post-warmup prediction rows where per-row causal thresholds differ from 1.15 * ev_rate.
    sub = market.iloc[80:120].reset_index(drop=True)
    # Set barrier_stop_return = -0.005 so many rows breach, then assign custom per-row causal thresholds:
    # first 20 rows have threshold 0.90 (never flagged since p_b = 0.40),
    # next 20 rows have threshold 0.25 (always flagged since p_b = 0.40).
    p_b = np.full(len(sub), 0.40, dtype=float)
    thr = np.concatenate([np.full(20, 0.90, dtype=float), np.full(20, 0.25, dtype=float)])
    preds = pd.DataFrame(
        {
            "date": sub["date"],
            "available_at": sub["available_at"],
            "p_up": np.full(len(sub), 0.55),
            "p_down": np.full(len(sub), 0.45),
            "raw_p_up": np.full(len(sub), 0.55),
            "prior_up": np.full(len(sub), 0.52),
            "direction": ["up"] * len(sub),
            "p_downside_breach": p_b,
            "barrier_target_mode": ["support_breach"] * len(sub),
            "barrier_elevated_threshold": thr,
        }
    )

    summary, _ = _score_arm(preds, market, horizon=5)
    db = summary["downside_barrier"]
    assert db["n"] == len(sub)
    # With ex-post 1.15 * ev_rate, ALL 40 rows (or 0 rows) would be flagged identically since p_b is constant 0.40.
    # With causal per-row thresholds, EXACTLY the second 20 rows (0.40 >= 0.25) are flagged!
    assert db["alerts_fired"] == 20
    assert db["mean_elevated_threshold"] == pytest.approx(0.575, abs=1e-12)
    assert isinstance(db["true_breaches"], int)
    assert 0 <= db["true_breaches"] <= db["n"]
    # Verify default 0.30 fallback when barrier_elevated_threshold column is omitted
    preds_no_thr = preds.drop(columns=["barrier_elevated_threshold"])
    summary_fb, _ = _score_arm(preds_no_thr, market, horizon=5)
    assert summary_fb["downside_barrier"]["mean_elevated_threshold"] == pytest.approx(0.30, abs=1e-12)
    assert summary_fb["downside_barrier"]["alerts_fired"] == 40


# ---------------------------------------------------------------------------
# V3-04: Direction-Median Coherence & Conflict Guard (Single + Batch)
# ---------------------------------------------------------------------------


class _ConstClassifier:
    def __init__(self, p_up: float) -> None:
        self._p = float(p_up)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        p = np.full(n, self._p, dtype=float)
        return np.column_stack([1.0 - p, p])


class _ConstRegressor:
    def __init__(self, val: float) -> None:
        self._val = float(val)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self._val, dtype=float)


def test_v3_04_direction_median_conflict_guard_single_and_batch() -> None:
    market = synthetic_ohlcv(300, seed=404)
    feats = build_enriched_wave_features(market)
    row_idx = len(market) - 1

    for p_up, q50_unit, expect_conflict in (
        (0.72, -1.2, True),   # bullish prob vs negative median -> conflict -> abstain
        (0.28, +1.2, True),   # bearish prob vs positive median -> conflict -> abstain
        (0.72, +1.2, False),  # coherent bullish -> no conflict
        (0.28, -1.2, False),  # coherent bearish -> no conflict
    ):
        fitted = FittedArm(
            arm="wave_faithful_boost",
            horizon=5,
            columns=ALL_WAVE_FEATURES,
            classifier=_ConstClassifier(p_up),
            calibrator=None,
            prior_up=0.52,
            fit_date=str(market["date"].iloc[row_idx]),
            training_start=str(market["date"].iloc[0]),
            training_end=str(market["date"].iloc[row_idx - 30]),
            calibration_start=str(market["date"].iloc[row_idx - 25]),
            calibration_end=str(market["date"].iloc[row_idx - 6]),
            latest_label_date=str(market["date"].iloc[row_idx - 1]),
            calibration_samples=20,
            quantiles=[
                _ConstRegressor(q50_unit - 1.0),
                _ConstRegressor(q50_unit),
                _ConstRegressor(q50_unit + 1.0),
            ],
            nq_interval=None,
        )

        pred_single = predict_wave_arm(fitted, feats.iloc[row_idx], float(market["close"].iloc[row_idx]))
        assert pred_single["direction_median_conflict"] is expect_conflict
        assert pred_single["path_low_q20_return"] is None
        assert pred_single["path_low_q20_price"] is None
        if expect_conflict:
            assert pred_single["selective_action"] == "abstain"

        b_idx = np.array([row_idx - 2, row_idx], dtype=int)
        batch_rows = _predict_batch(
            fitted,
            feats[list(ALL_WAVE_FEATURES)].to_numpy(dtype=float)[b_idx],
            feats[list(ALL_WAVE_FEATURES)].to_numpy(dtype=float)[b_idx],
            feats["atr_frac"].to_numpy(dtype=float)[b_idx],
            market["close"].to_numpy(dtype=float)[b_idx],
            market["date"].to_numpy()[b_idx],
            market["available_at"].to_numpy()[b_idx],
        )
        last_b = batch_rows[-1]
        assert last_b["direction_median_conflict"] is expect_conflict
        assert last_b["path_low_q20_return"] is None
        assert last_b["path_low_q20_price"] is None
        assert last_b["q50_return"] == pred_single["q50_return"]
        if expect_conflict:
            assert last_b["selective_action"] == "abstain"


# ---------------------------------------------------------------------------
# V3-05 & V3-03 & V3-08: 0.0-ULP Single-vs-Batch Identity for NQ Arms
# ---------------------------------------------------------------------------


def test_v3_05_single_vs_batch_zero_ulp_parity_meta_barrier_path_low(tmp_path: Path) -> None:
    market = synthetic_ohlcv(520, seed=505)
    ctx_dir = tmp_path / "ctx"
    _write_v3_context(ctx_dir, market["date"], seed=505, include_spot_ndx=True)
    feats = build_enriched_wave_features(market, context_dir=ctx_dir)
    pc = build_peer_panel_cache(market, horizons=(1, 5, 21), context_dir=ctx_dir)
    row_idx = len(market) - 1
    b_idx = np.array([row_idx - 5, row_idx - 2, row_idx], dtype=int)

    for arm in NQ_WAVE_ARMS:
        for h in (1, 5, 21):
            fitted = fit_wave_arm(
                market,
                feats,
                h,
                arm,
                training_sessions=80,
                calibration_sessions=30,
                fit_intervals=True,
                _peer_cache=pc if arm == "nq_macro_wave" else None,
                context_dir=ctx_dir,
            )
            pred_single = predict_wave_arm(fitted, feats.iloc[row_idx], float(market["close"].iloc[row_idx]))
            sc_full = compute_nq_vol_scale(
                feats["atr_frac"].to_numpy(dtype=float),
                feats["gk_vol_20"].to_numpy(dtype=float),
                feats["vol_ratio_5_20"].to_numpy(dtype=float),
                feats["vxn_daily_vol_l1"].to_numpy(dtype=float),
                h,
                use_implied_vol=(arm == "nq_macro_wave"),
            )
            batch_rows = _predict_batch(
                fitted,
                feats[list(fitted.columns)].to_numpy(dtype=float)[b_idx],
                feats[list(ALL_WAVE_FEATURES)].to_numpy(dtype=float)[b_idx],
                feats["atr_frac"].to_numpy(dtype=float)[b_idx],
                market["close"].to_numpy(dtype=float)[b_idx],
                market["date"].to_numpy()[b_idx],
                market["available_at"].to_numpy()[b_idx],
                batch_indices=b_idx,
                x_panel_batch=pc.nq_panel[b_idx] if arm == "nq_macro_wave" else None,
                nq_scale_batch=sc_full[b_idx],
                support_stop_ret_batch=feats[f"support_stop_ret_h{h}"].to_numpy(dtype=float)[b_idx],
            )
            last_b = batch_rows[-1]

            shared_fields = (
                "p_up",
                "p_down",
                "raw_p_up",
                "prior_up",
                "direction",
                "p_downside_breach",
                "barrier_target_mode",
                "barrier_moderate_threshold",
                "barrier_elevated_threshold",
                "barrier_cal_precision",
                "barrier_stop_return",
                "barrier_stop_price",
                "meta_confidence",
                "meta_q50",
                "meta_q70",
                "meta_rank_tier",
                "confidence_tier",
                "selective_action",
                "q10_return",
                "q50_return",
                "q90_return",
                "q10_price",
                "q50_price",
                "q90_price",
                "path_low_q20_return",
                "path_low_q20_price",
                "direction_median_conflict",
            )
            for k in shared_fields:
                assert k in pred_single and k in last_b, f"Missing key {k} on {arm} h={h}"
                assert last_b[k] == pred_single[k], f"0.0-ULP mismatch on {arm} h={h} {k}: {last_b[k]} vs {pred_single[k]}"

            assert pred_single["meta_rank_tier"] in {"top30", "top50", "bottom50"}
            assert pred_single["confidence_tier"] in {"low", "medium", "high"}
            assert pred_single["selective_action"] in {"act_long", "act_short", "hedge_downside_risk", "abstain"}
            assert pred_single["barrier_moderate_threshold"] < pred_single["barrier_elevated_threshold"]
            assert pred_single["path_low_q20_return"] <= pred_single["q10_return"]
            assert pred_single["path_low_q20_price"] <= pred_single["q10_price"]
            assert (pred_single["p_up"] - 0.5) * pred_single["q50_return"] >= -1e-15
            assert pred_single["direction_median_conflict"] is False


# ---------------------------------------------------------------------------
# V3-06: Snapshot Symlink Locking & Non-Symlink Hybrid Preservation
# ---------------------------------------------------------------------------


def test_v3_06_snapshot_symlink_locking_and_hybrid_layout(tmp_path: Path) -> None:
    ctx = tmp_path / "ctx"
    snap_a = ctx / "snapshots" / "snap_a"
    snap_b = ctx / "snapshots" / "snap_b"
    snap_a.mkdir(parents=True)
    snap_b.mkdir(parents=True)

    pd.DataFrame({"DATE": ["2024-01-02"], "CLOSE": [14.5]}).to_csv(snap_a / "vix.csv", index=False)
    pd.DataFrame({"DATE": ["2024-01-02"], "CLOSE": [39.9]}).to_csv(snap_b / "vix.csv", index=False)

    latest_link = ctx / "latest"
    os.symlink(snap_a, latest_link)

    pinned = lock_wave_context_snapshot(None, ctx)
    assert pinned == snap_a.resolve()

    # Atomically repoint latest -> snap_b while pinned must continue reading snap_a!
    tmp_link = ctx / ".latest.tmp"
    os.symlink(snap_b, tmp_link)
    os.replace(tmp_link, latest_link)

    resolved_pinned = _resolve_file("vix.csv", context_dir=pinned)
    resolved_live = _resolve_file("vix.csv", context_dir=ctx)
    assert resolved_pinned is not None and resolved_live is not None
    assert float(pd.read_csv(resolved_pinned)["CLOSE"].iloc[0]) == pytest.approx(14.5)
    assert float(pd.read_csv(resolved_live)["CLOSE"].iloc[0]) == pytest.approx(39.9)

    # Non-symlink hybrid layout: primary/ + primary/latest/ must return primary unchanged
    hybrid = tmp_path / "primary"
    (hybrid / "latest").mkdir(parents=True)
    assert not (hybrid / "latest").is_symlink()
    assert lock_wave_context_snapshot(None, hybrid) == hybrid


# ---------------------------------------------------------------------------
# V3-07: Spot NDX Activation on nq_macro_wave (h=1,5) & Pure-NQ Isolation
# ---------------------------------------------------------------------------


def test_v3_07_spot_ndx_activation_h1_h5_and_pure_nq_isolation(tmp_path: Path) -> None:
    for col in SPOT_INTRADAY_PROXY_BASE_FEATURES:
        assert col in WAVE_MACRO_FEATURES
        assert col not in WAVE_PURE_FEATURES

    # Empty market DataFrame initializes spot_* columns cleanly
    empty_mkt = synthetic_ohlcv(20, seed=707).iloc[:0].copy()
    empty_feats = build_enriched_wave_features(empty_mkt)
    for col in SPOT_INTRADAY_PROXY_BASE_FEATURES:
        assert col in empty_feats.columns

    market = synthetic_ohlcv(520, seed=707)
    ctx_with_ndx = tmp_path / "ctx_with_ndx"
    ctx_no_ndx = tmp_path / "ctx_no_ndx"
    _write_v3_context(ctx_with_ndx, market["date"], seed=707, include_spot_ndx=True)
    _write_v3_context(ctx_no_ndx, market["date"], seed=707, include_spot_ndx=False)

    feats_with = build_enriched_wave_features(market, context_dir=ctx_with_ndx)
    feats_without = build_enriched_wave_features(market, context_dir=ctx_no_ndx)

    # Spot NDX columns differ from futures proxy columns when tv_ndx.parquet is present
    valid_both = feats_with["spot_overnight_ret_1"].notna() & feats_with["overnight_ret_1"].notna()
    assert valid_both.sum() > 200
    assert not np.allclose(
        feats_with.loc[valid_both, "spot_overnight_ret_1"].to_numpy(),
        feats_with.loc[valid_both, "overnight_ret_1"].to_numpy(),
    )

    # nq_macro_wave activates overnight_rth _OrthoRszExpert at h=1 and h=5 (using spot_* cols), NOT h=21
    pc_with = build_peer_panel_cache(market, horizons=(1, 5, 21), context_dir=ctx_with_ndx)
    for h in (1, 5, 21):
        fitted_macro = fit_wave_arm(
            market,
            feats_with,
            h,
            "nq_macro_wave",
            training_sessions=80,
            calibration_sessions=30,
            fit_intervals=True,
            _peer_cache=pc_with,
            context_dir=ctx_with_ndx,
        )
        ortho_experts = [e for e in fitted_macro.classifier.experts if isinstance(e, _OrthoRszExpert)]
        if h in (1, 5):
            assert len(ortho_experts) == 1, f"Expected 1 overnight_rth _OrthoRszExpert at h={h}"
            used_col_names = tuple(fitted_macro.columns[i] for i in ortho_experts[0].extra_cols)
            expected_cols = _H1_SPOT_OVERNIGHT_RTH_COLS if h == 1 else _H5_SPOT_OVERNIGHT_RTH_COLS
            assert used_col_names == expected_cols
        else:
            assert len(ortho_experts) == 0, "overnight_rth must NOT activate at h=21"

    # nq_pure_wave stays 100% pure-NQ: never activates _OrthoRszExpert and is bit-for-bit identical w/ or w/o tv_ndx
    row_idx = len(market) - 1
    for h in (1, 5, 21):
        fit_pure_with = fit_wave_arm(
            market,
            feats_with,
            h,
            "nq_pure_wave",
            training_sessions=80,
            calibration_sessions=30,
            fit_intervals=True,
            context_dir=ctx_with_ndx,
        )
        fit_pure_without = fit_wave_arm(
            market,
            feats_without,
            h,
            "nq_pure_wave",
            training_sessions=80,
            calibration_sessions=30,
            fit_intervals=True,
            context_dir=ctx_no_ndx,
        )
        assert not any(isinstance(e, _OrthoRszExpert) for e in fit_pure_with.classifier.experts)
        p_with = predict_wave_arm(fit_pure_with, feats_with.iloc[row_idx], float(market["close"].iloc[row_idx]))
        p_without = predict_wave_arm(
            fit_pure_without, feats_without.iloc[row_idx], float(market["close"].iloc[row_idx])
        )
        assert p_with == p_without, f"nq_pure_wave h={h} changed when tv_ndx.parquet was added"


# ---------------------------------------------------------------------------
# V3-08: Path-Low Drawdown Bound & _score_arm Coverage Metric
# ---------------------------------------------------------------------------


def test_v3_08_path_low_drawdown_bound_and_scoring(tmp_path: Path) -> None:
    market = synthetic_ohlcv(520, seed=808)
    ctx_dir = tmp_path / "ctx"
    _write_v3_context(ctx_dir, market["date"], seed=808, include_spot_ndx=True)
    feats = build_enriched_wave_features(market, context_dir=ctx_dir)
    avail_ns = parse_avail_ns(market["available_at"])

    for h in (1, 5, 21):
        full_lbl = matured_labels(market, h).to_numpy(dtype=float)
        wf = _walk_forward_arm(
            market,
            feats,
            h,
            "nq_pure_wave",
            440,
            490,
            training_sessions=80,
            calibration_sessions=30,
            retrain_cadence=21,
            fit_intervals=True,
            avail_ns=avail_ns,
            full_labels=full_lbl,
            context_dir=ctx_dir,
            schedule_anchor=420,
        )
        assert not wf.empty
        assert (wf["path_low_q20_return"] <= wf["q10_return"] + 1e-15).all()
        assert (wf["path_low_q20_price"] <= wf["q10_price"] + 1e-12).all()

        summary, _ = _score_arm(wf, market, h)
        assert "interval" in summary
        assert summary["interval"]["path_low_nominal_coverage"] == 0.80
        assert 0.0 <= summary["interval"]["path_low_coverage"] <= 1.0
