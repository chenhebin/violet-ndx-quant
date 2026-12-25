"""Integration, PIT zero-leakage, monotonic calibration, and delayed-ACI tests for NQ wave arms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from test_wave_engine import synthetic_ohlcv
from violet_nas_preview_gen import nq_context
from violet_nas_preview_gen.calibration import AdaptiveConformalInterval, NAT_NS, parse_avail_ns
from violet_nas_preview_gen.wave import backtest, nq_arms
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.wave.backtest import (
    ARMS,
    _score_arm,
    _walk_forward_arm,
    fit_wave_arm,
    predict_wave_arm,
)
from violet_nas_preview_gen.wave.features import build_enriched_wave_features
from violet_nas_preview_gen.wave.forecast import forecast_wave
from violet_nas_preview_gen.wave.render import render_markdown, render_terminal_summary


def _write_synthetic_context(ctx_dir, dates: pd.Series, seed: int = 73142) -> None:
    ctx_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(dates)
    vix = 16.0 + np.cumsum(rng.normal(0.0, 0.4, n))
    vix = np.clip(vix, 10.0, 45.0)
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
            "open": es_close * 0.998,
            "high": es_close * 1.006,
            "low": es_close * 0.994,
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


def test_nq_wave_arms_registered_and_monotonic_slope_non_negative(tmp_path) -> None:
    assert "nq_pure_wave" in ARMS
    assert "nq_macro_wave" in ARMS

    market = synthetic_ohlcv(520, seed=313)
    ctx_dir = tmp_path / "ctx"
    _write_synthetic_context(ctx_dir, market["date"])
    feats = build_enriched_wave_features(market, context_dir=ctx_dir)

    for arm in ("nq_pure_wave", "nq_macro_wave"):
        for h in (1, 5, 21):
            fitted = fit_wave_arm(
                market,
                feats,
                h,
                arm,
                training_sessions=80,
                calibration_sessions=30,
                fit_intervals=True,
                context_dir=ctx_dir,
            )
            assert fitted.calibrator.slope >= 0.0
            pred = predict_wave_arm(fitted, feats.iloc[-1], float(market["close"].iloc[-1]))
            assert 0.0 < pred["p_up"] < 1.0
            assert pred["q10_price"] <= pred["q50_price"] <= pred["q90_price"]


def test_nq_macro_wave_strict_future_invariance_market_and_context(tmp_path) -> None:
    market = synthetic_ohlcv(560, seed=409)
    cutoff_idx = 490
    cutoff_date = str(market["date"].iloc[cutoff_idx])

    ctx_clean = tmp_path / "ctx_clean"
    _write_synthetic_context(ctx_clean, market["date"], seed=17)

    ctx_mut = tmp_path / "ctx_mut"
    _write_synthetic_context(ctx_mut, market["date"], seed=17)
    # Mutate CBOE VXN & VIX ON cutoff_date itself (Lag-1 must ignore same-day!) AND all future dates > cutoff_date!
    for fname in ("vix.csv", "vxn_cboe.csv", "cor1m.csv"):
        df_c = pd.read_csv(ctx_mut / fname)
        df_c.loc[cutoff_idx:, "CLOSE"] = df_c.loc[cutoff_idx:, "CLOSE"] * 8.5 + 35.0
        df_c.to_csv(ctx_mut / fname, index=False)
    # Mutate ES strictly AFTER cutoff_date (> cutoff_idx)
    df_es = pd.read_parquet(ctx_mut / "tv_es.parquet")
    for col in ("open", "high", "low", "close"):
        df_es.loc[cutoff_idx + 1 :, col] *= 12.0
    df_es.to_parquet(ctx_mut / "tv_es.parquet", index=False)

    market_mut = market.copy()
    for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
        market_mut.loc[cutoff_idx + 1 :, col] *= 11.0

    p1 = Project(tmp_path / "p1")
    p2 = Project(tmp_path / "p2")
    out_clean = forecast_wave(
        p1,
        as_of=cutoff_date,
        market_override=market.iloc[: cutoff_idx + 1].copy(),
        run_backtest=False,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=40,
        context_dir=ctx_clean,
    )
    out_mut = forecast_wave(
        p2,
        as_of=cutoff_date,
        market_override=market_mut,
        run_backtest=False,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=40,
        context_dir=ctx_mut,
    )

    for h_str in ("1", "5", "21"):
        h1 = out_clean["horizons"][h_str]
        h2 = out_mut["horizons"][h_str]
        assert h1["model_arm"] == "nq_macro_wave"
        assert h1["p_up"] == pytest.approx(h2["p_up"], abs=1e-12)
        assert h1["q10_price"] == pytest.approx(h2["q10_price"], abs=1e-9)
        assert h1["q50_price"] == pytest.approx(h2["q50_price"], abs=1e-9)
        assert h1["q90_price"] == pytest.approx(h2["q90_price"], abs=1e-9)


def test_delayed_aci_never_peeks_at_unmatured_labels(tmp_path) -> None:
    market = synthetic_ohlcv(540, seed=521)
    feats = build_enriched_wave_features(market, context_dir=tmp_path / "empty_ctx")
    avail_ns = parse_avail_ns(market["available_at"])
    labels_true = matured_labels(market, 21).to_numpy(dtype=float)

    # Corrupt realized 21d labels for origins >= 490 (which do NOT mature until >= 511!)
    labels_corrupt_unmatured = labels_true.copy()
    labels_corrupt_unmatured[490:] = -0.75

    df1 = _walk_forward_arm(
        market,
        feats,
        21,
        "nq_pure_wave",
        470,
        510,
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        fit_intervals=True,
        avail_ns=avail_ns,
        full_labels=labels_true,
        context_dir=tmp_path / "empty_ctx",
    )
    df2 = _walk_forward_arm(
        market,
        feats,
        21,
        "nq_pure_wave",
        470,
        510,
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        fit_intervals=True,
        avail_ns=avail_ns,
        full_labels=labels_corrupt_unmatured,
        context_dir=tmp_path / "empty_ctx",
    )
    # Predictions up through index 510 can only ever observe matured origins <= 510 - 21 = 489!
    np.testing.assert_allclose(df1["q10_return"].to_numpy(), df2["q10_return"].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(df1["q90_return"].to_numpy(), df2["q90_return"].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(df1["p_up"].to_numpy(), df2["p_up"].to_numpy(), rtol=0, atol=1e-12)


def test_damped_aci_skips_unknown_cutoffs_and_drains_out_of_order() -> None:
    aci = AdaptiveConformalInterval.for_horizon(3, alpha=0.20, mode="symmetric")
    avail = np.array([0, 1, 2, 9, NAT_NS, 5, NAT_NS, 9])
    for i in range(3):
        aci.record_prediction(i, -0.1, 0.1)
    realized = np.array([1.0, 1.0, 0.0])
    aci.update_matured(5, realized, 3, avail)
    assert [row[0] for row in aci._pending] == [0, 1]
    assert aci.alpha_sym > aci.alpha
    prev = aci.alpha_sym
    aci.update_matured(6, realized, 3, avail)
    assert aci.alpha_sym == prev and len(aci._pending) == 2
    aci.update_matured(7, realized, 3, avail)
    assert [row[0] for row in aci._pending] == [1]
    assert aci.alpha_sym < prev


def test_fit_origin_rejects_nat_and_skips_unavailable_labels() -> None:
    market = synthetic_ohlcv(340)
    eligible = np.arange(len(market)) >= 252
    labels = np.ones(len(market))
    avail = np.arange(len(market))
    # First possible fit is 303 (missing cutoff). With late calibration endpoints 301..302
    # maturing at 305, 304 lacks enough matured calibration labels and 305 is earliest.
    avail_cal_late = avail.copy()
    avail_cal_late[303] = NAT_NS
    avail_cal_late[301:303] = 305
    assert backtest._earliest_fit_origin(eligible, labels, 1, 30, 20, 320, avail_cal_late) == 305

    # When timestamps 253..254 are delayed until 305 (>= avail[cal_start]), dual timestamp purge
    # removes origins 252..253 (late endpoint) AND origin 254 (late origin), advancing earliest origin to 308.
    avail_tr_late = avail.copy()
    avail_tr_late[303] = NAT_NS
    avail_tr_late[253:255] = 305
    assert backtest._earliest_fit_origin(eligible, labels, 1, 30, 20, 320, avail_tr_late) == 308
    with pytest.raises(ValueError, match="purge"):
        backtest._select_matured_indices(
            market.iloc[:307], eligible[:307], 1, 30, 20, avail_ns=avail_tr_late, labels_prefix=labels[:307]
        )
    tr_ok, cal_ok, _ = backtest._select_matured_indices(
        market.iloc[:309], eligible[:309], 1, 30, 20, avail_ns=avail_tr_late, labels_prefix=labels[:309]
    )
    assert len(tr_ok) == 30 and len(cal_ok) == 20
    with pytest.raises(ValueError, match="available_at"):
        backtest._select_matured_indices(market.iloc[:304], eligible[:304], 1, 30, 20, avail_ns=avail_tr_late)


def _wave_inputs(market, arm="nq_macro_wave"):
    n = len(market)
    h = 5
    columns = backtest.arm_feature_columns(arm)
    return dict(
        arm=arm, horizon=h, columns=columns,
        x_arm=np.random.default_rng(73).normal(size=(n, len(columns))),
        atr_frac=np.full(n, 0.01), gk_vol_20=np.full(n, 0.012),
        vol_ratio_5_20=np.ones(n), vxn_daily_vol_l1=None,
        y=matured_labels(market, h).to_numpy(dtype=float).copy(),
        eligible=np.ones(n, dtype=bool), training_roll=np.arange(n - 120, n - 40),
        calibration=np.arange(n - 35, n - 5), fit_intervals=True, seed=17,
        avail_ns=parse_avail_ns(market["available_at"]).copy(),
    )


@pytest.mark.parametrize("unknown", [NAT_NS, np.iinfo(np.int64).max])
def test_full_label_mask_precedes_expanded_and_interval_training(monkeypatch, unknown) -> None:
    market = synthetic_ohlcv(360)
    args = _wave_inputs(market)
    # The early label precedes rolling training. The next two fall into the
    # expanded interval calibration window and directional calibration.
    origins = np.array([30, 270, 335])
    args["avail_ns"][origins + 5] = unknown
    args["y"][origins] = 1000.0
    tr, cal, masked = backtest._select_matured_indices(
        market, args["eligible"], 5, 80, 30, avail_ns=args["avail_ns"], labels_prefix=args["y"],
    )
    excluded = np.r_[origins, origins + 5]
    assert np.isnan(masked[excluded]).all()
    assert not np.intersect1d(np.r_[tr, cal], excluded).size
    assert np.isfinite(masked[29])
    assert len(tr) == 80 and len(cal) == 30

    original_weights = nq_arms.compute_afml_sample_weights
    original_quantile = nq_arms.weighted_quantiles
    expanded, interval_training = [], []

    def weights(*w_args, **w_kwargs):
        pos = w_kwargs.get("positions")
        if pos is not None:
            expanded.append(np.asarray(pos, dtype=int).copy())
        return original_weights(*w_args, **w_kwargs)

    def quantile(vals, *q_args, **q_kwargs):
        interval_training.append(np.asarray(vals, dtype=float).copy())
        return original_quantile(vals, *q_args, **q_kwargs)

    monkeypatch.setattr(nq_arms, "compute_afml_sample_weights", weights)
    monkeypatch.setattr(nq_arms, "weighted_quantiles", quantile)
    # Deliberately supply unmasked labels and unfiltered rolling/calibration indices.
    clf, calibrator, _, iv = nq_arms.fit_nq_wave_components(**args)
    valid = np.flatnonzero(np.isfinite(masked))
    np.testing.assert_array_equal(expanded[0], valid[valid + 5 < args["calibration"][0]])
    for batch in expanded:
        assert not np.intersect1d(batch, excluded).size
    cal_iv = valid[-(len(valid) // 3):]
    tr_iv = valid[valid + 5 < cal_iv[0]]
    scale = nq_arms.compute_nq_vol_scale(
        args["atr_frac"], args["gk_vol_20"], args["vol_ratio_5_20"], None, 5, use_implied_vol=True,
    )
    np.testing.assert_array_equal(interval_training[0], masked[tr_iv] / scale[tr_iv])
    z = masked[cal_iv] / scale[cal_iv]
    raw_p_iv = clf.predict_proba(args["x_arm"][cal_iv])[:, 1]
    p_cal_iv = calibrator.predict_proba(raw_p_iv)
    mu_cal = iv.conditional_median_norm(p_cal_iv)
    np.testing.assert_array_equal(
        iv.cal_scores_sym,
        np.maximum((mu_cal + iv.q10_eps) - z, z - (mu_cal + iv.q90_eps)),
    )


@pytest.mark.parametrize("peer", ["ES", "YM", "RTY"])
def test_panel_excludes_late_bars_and_purges_by_peer_timestamp(tmp_path, monkeypatch, peer) -> None:
    market = synthetic_ohlcv(360)
    args = _wave_inputs(market)
    raw = market[["date", "open", "high", "low", "close", "volume", "available_at"]].copy()
    raw["available_at"] = pd.to_datetime(raw["available_at"], utc=True)
    raw.loc[100, "available_at"] += pd.Timedelta(hours=1)
    raw.to_parquet(tmp_path / f"tv_{peer.lower()}.parquet")
    cache = nq_arms.build_peer_panel_cache(market, horizons=(5,), context_dir=tmp_path)
    x_peer, times, returns = cache.peers[0]
    assert times[100] > args["avail_ns"][100]
    assert np.isnan(returns[5][[95, 100]]).all()
    # Inject finite cached labels to test the independent pooling guard.
    times = times.copy()
    times[150] = args["avail_ns"][args["calibration"][0]]
    times[160] = NAT_NS
    times[170] = args["avail_ns"][-1] + 1
    cache.peers[0] = x_peer, times, returns
    original = nq_arms.compute_afml_sample_weights
    batches = []

    def capture(*w_args, **w_kwargs):
        pos = w_kwargs.get("positions")
        if pos is not None:
            batches.append(np.asarray(pos, dtype=int).copy())
        return original(*w_args, **w_kwargs)

    monkeypatch.setattr(nq_arms, "compute_afml_sample_weights", capture)
    nq_arms.fit_nq_wave_components(**args, peer_cache=cache)
    nq_idx, pooled = batches[0], batches[1]
    assert {94, 95, 100, 145, 155, 160, 165}.issubset(nq_idx)
    assert {94, 144, 154, 164}.issubset(pooled)
    assert not {95, 100, 145, 155, 160, 165}.intersection(pooled)
    for inner_peer in batches[3::2]:
        assert not {95, 100, 145, 155, 160, 165}.intersection(inner_peer)


@pytest.mark.parametrize("arm", nq_arms.NQ_WAVE_ARMS)
def test_calibration_outcomes_do_not_change_raw_classifier(arm, tmp_path) -> None:
    market = synthetic_ohlcv(360)
    args = _wave_inputs(market, arm)
    features = pd.DataFrame(args["x_arm"], columns=args["columns"])
    features["eligible"] = True
    features["atr_frac"] = 0.01
    labels = args["y"]
    raw, calibrated = [], []
    for sign in (1, -1):
        labels[args["calibration"]] = sign * 0.01
        fitted = fit_wave_arm(
            market, features, 5, arm, training_sessions=80, calibration_sessions=30,
            _labels_prefix=labels, context_dir=tmp_path,
        )
        x = features[list(fitted.columns)].tail(10).to_numpy()
        raw.append(fitted.classifier.predict_proba(x)[:, 1])
        calibrated.append(fitted.calibrator.predict_proba(raw[-1]))
        assert fitted.prior_up == fitted.calibrator.prior_prob
    np.testing.assert_array_equal(raw[0], raw[1])
    assert np.all(calibrated[0] > calibrated[1])


def test_fingerprints_track_resolved_bytes_and_calibration_code(tmp_path, monkeypatch) -> None:
    primary = tmp_path / "primary"
    latest = primary / "latest"
    latest.mkdir(parents=True)
    monkeypatch.setattr(nq_context, "DEFAULT_CONTEXT_DIR", primary)
    (primary / "aligned_ctx.parquet").write_bytes(b"ignored")
    assert backtest._context_fingerprint(None) == "offline"
    (latest / "vix.csv").write_bytes(b"10")
    (primary / "hy_oas.csv").write_bytes(b"11")
    (primary / "tv_es.parquet").write_bytes(b"12")
    for path in (latest / "vix.csv", primary / "hy_oas.csv", primary / "tv_es.parquet"):
        before = backtest._context_fingerprint(None)
        path.write_bytes(b"20")
        assert backtest._context_fingerprint(None) != before
    before = backtest._context_fingerprint(None)
    (primary / "vix.csv").write_bytes(b"shadowed")
    assert backtest._context_fingerprint(None) == before
    digest_val = backtest.wave_code_digest()
    monkeypatch.setattr(backtest, "_PARENT_MODEL_FILES", ("nq_context.py",))
    assert backtest.wave_code_digest() != digest_val


def test_fit_nq_wave_components_always_masks_tail_when_avail_ns_is_none(monkeypatch) -> None:
    market = synthetic_ohlcv(360, seed=601)
    args_a = _wave_inputs(market, arm="nq_pure_wave")
    args_a["avail_ns"] = None
    # Deliberately include impossible tail indices (> fit_idx - horizon) in calibration & training_roll
    # and assign finite poisoned returns to those tail rows.
    n = len(market)
    h = args_a["horizon"]
    args_a["y"][n - h :] = 500.0
    args_a["calibration"] = np.arange(n - 35, n)
    args_a["training_roll"] = np.r_[np.arange(n - 120, n - 40), np.arange(n - h, n)]

    args_b = {**args_a, "y": args_a["y"].copy()}
    args_b["y"][n - h :] = -900.0

    seen_indices: list[np.ndarray] = []
    orig_weights = nq_arms.compute_afml_sample_weights

    def capture_weights(*w_args, **w_kwargs):
        pos = w_kwargs.get("positions")
        if pos is not None:
            seen_indices.append(np.asarray(pos, dtype=int).copy())
        return orig_weights(*w_args, **w_kwargs)

    monkeypatch.setattr(nq_arms, "compute_afml_sample_weights", capture_weights)
    clf_a, cal_a, prior_a, iv_a = nq_arms.fit_nq_wave_components(**args_a)
    clf_b, cal_b, prior_b, iv_b = nq_arms.fit_nq_wave_components(**args_b)

    assert all(int(idx.max()) <= n - 1 - h for idx in seen_indices if len(idx))
    assert prior_a == prior_b
    assert cal_a.slope == cal_b.slope and cal_a.intercept == cal_b.intercept
    np.testing.assert_array_equal(
        clf_a.predict_proba(args_a["x_arm"][-10:]),
        clf_b.predict_proba(args_b["x_arm"][-10:]),
    )
    assert iv_a is not None and iv_b is not None
    assert (iv_a.q10_norm, iv_a.q50_norm, iv_a.q90_norm) == (iv_b.q10_norm, iv_b.q50_norm, iv_b.q90_norm)
    np.testing.assert_array_equal(iv_a.cal_scores_sym, iv_b.cal_scores_sym)


def test_dual_timestamp_purge_in_select_earliest_and_nq_wave_components(monkeypatch) -> None:
    market = synthetic_ohlcv(360, seed=607)
    args = _wave_inputs(market, arm="nq_pure_wave")
    h = args["horizon"]
    cal_start = int(args["calibration"][0])  # 325

    # Delay endpoint of index j = cal_start - h - 1 (which satisfies j + h < cal_start)
    # so its timestamp equals avail_ns[cal_start] (while remaining <= avail_ns[-1]).
    j_delayed = cal_start - h - 1  # 319 -> endpoint 324
    avail = args["avail_ns"].copy()
    avail[j_delayed + h] = avail[cal_start]

    # 1) _select_matured_indices must purge j_delayed by timestamp.
    tr, cal, _ = backtest._select_matured_indices(
        market, args["eligible"], h, 80, 30, avail_ns=avail, labels_prefix=args["y"],
    )
    assert int(cal[0]) == cal_start
    assert j_delayed not in tr
    assert (avail[tr + h] < avail[cal[0]]).all()

    # 2) _earliest_fit_origin must respect dual timestamp purge.
    eligible_e = np.arange(len(market)) >= 252
    labels_e = np.ones(len(market), dtype=float)
    avail_e = np.arange(len(market), dtype=np.int64)
    # Without delay, h=1, tr=30, cal=20 -> first valid origin is 303 (tr=252..281, cal=283..302).
    assert backtest._earliest_fit_origin(eligible_e, labels_e, 1, 30, 20, 320, avail_e) == 303
    # Delay endpoint of origin 281 (index 282) to equal avail_e[283] -> 281 is purged, so 303 fails!
    avail_e_delay = avail_e.copy()
    avail_e_delay[282] = avail_e_delay[283]
    assert backtest._earliest_fit_origin(eligible_e, labels_e, 1, 30, 20, 320, avail_e_delay) == 304

    # 3) fit_nq_wave_components must dual-purge training_roll, train_exp, AND interval tr_iv!
    # Also delay endpoint of interval training boundary k_iv (where cal_iv starts at n - 5 - (n-5)//3).
    valid_all = np.flatnonzero(args["eligible"] & np.isfinite(args["y"]))
    cal_iv_start = int(valid_all[-(len(valid_all) // 3)])
    k_iv_delayed = cal_iv_start - h - 1
    avail[k_iv_delayed + h] = avail[cal_iv_start]
    args["avail_ns"] = avail
    args["training_roll"] = np.arange(cal_start - 90, cal_start - h)

    captured_exp: list[np.ndarray] = []
    captured_iv_vals: list[np.ndarray] = []
    orig_weights = nq_arms.compute_afml_sample_weights
    orig_quantile = nq_arms.weighted_quantiles

    def cap_weights(*w_args, **w_kwargs):
        pos = w_kwargs.get("positions")
        if pos is not None:
            captured_exp.append(np.asarray(pos, dtype=int).copy())
        return orig_weights(*w_args, **w_kwargs)

    def cap_quantile(vals, *q_args, **q_kwargs):
        captured_iv_vals.append(np.asarray(vals, dtype=float).copy())
        return orig_quantile(vals, *q_args, **q_kwargs)

    monkeypatch.setattr(nq_arms, "compute_afml_sample_weights", cap_weights)
    monkeypatch.setattr(nq_arms, "weighted_quantiles", cap_quantile)

    # Also test invariance to mutating y/x at j_delayed (proves training_roll GBDT also purged it)
    args_mut = {**args, "x_arm": args["x_arm"].copy(), "y": args["y"].copy()}
    args_mut["x_arm"][j_delayed] = 9999.0
    args_mut["y"][j_delayed] = -args_mut["y"][j_delayed]

    clf_1, _, _, _ = nq_arms.fit_nq_wave_components(**args)
    exp_idx = captured_exp[0]
    iv_vals = captured_iv_vals[0]
    clf_2, _, _, _ = nq_arms.fit_nq_wave_components(**args_mut)

    assert j_delayed not in exp_idx
    assert (avail[exp_idx + h] < avail[cal_start]).all()
    np.testing.assert_array_equal(
        clf_1.predict_proba(args["x_arm"][-10:]),
        clf_2.predict_proba(args["x_arm"][-10:]),
    )
    # Check interval training excluded k_iv_delayed
    scale = nq_arms.compute_nq_vol_scale(
        args["atr_frac"], args["gk_vol_20"], args["vol_ratio_5_20"], None, h, use_implied_vol=False,
    )
    expected_tr_iv = valid_all[(valid_all + h < cal_iv_start) & (avail[valid_all + h] < avail[cal_iv_start])]
    assert k_iv_delayed not in expected_tr_iv
    np.testing.assert_array_equal(iv_vals, args["y"][expected_tr_iv] / scale[expected_tr_iv])


def test_decreasing_or_nat_available_at_rejected_in_walk_forward_warmup_backtest_and_aci(tmp_path) -> None:
    # 1) Stateful AdaptiveConformalInterval rejects decreasing valid cutoff (even across NAT_NS)
    aci = AdaptiveConformalInterval.for_horizon(3, alpha=0.20, mode="symmetric")
    avail_seq = np.array([10, 20, 30, 40, 50, NAT_NS, 45, 60], dtype=np.int64)
    for i in range(3):
        aci.record_prediction(i, -0.1, 0.1)
    realized = np.array([1.0, 0.0, 0.0])
    aci.update_matured(4, realized, 3, avail_seq)
    aci.update_matured(5, realized, 3, avail_seq)  # NAT_NS ignored
    snap_alpha = aci.alpha_sym
    snap_pending = list(aci._pending)
    with pytest.raises(ValueError, match="available_at cutoff must be non-decreasing"):
        aci.update_matured(6, realized, 3, avail_seq)
    assert aci.alpha_sym == snap_alpha and list(aci._pending) == snap_pending

    # 2) _walk_forward_arm, warm_nq_aci_for_live_origin, and backtest_wave reject NAT_NS and decreasing cutoffs
    market = synthetic_ohlcv(420, seed=613)
    feats = build_enriched_wave_features(market, context_dir=tmp_path / "empty_ctx")
    labels = matured_labels(market, 1).to_numpy(dtype=float)

    for mode in ("nat", "decreasing"):
        bad_market = market.copy()
        bad_market["available_at"] = bad_market["available_at"].astype(object)
        if mode == "nat":
            bad_market.loc[300, "available_at"] = pd.NaT
        else:
            bad_market.loc[300, "available_at"] = bad_market.loc[290, "available_at"]
        bad_avail_ns = parse_avail_ns(bad_market["available_at"])

        with pytest.raises(ValueError, match="available_at must be valid and non-decreasing"):
            _walk_forward_arm(
                bad_market, feats, 1, "nq_pure_wave", 380, 400,
                training_sessions=60, calibration_sessions=25, retrain_cadence=21,
                fit_intervals=False, avail_ns=bad_avail_ns, full_labels=labels,
                context_dir=tmp_path / "empty_ctx",
            )

        with pytest.raises(ValueError, match="available_at must be valid and non-decreasing"):
            backtest.warm_nq_aci_for_live_origin(
                bad_market, feats, 1, "nq_pure_wave",
                training_sessions=60, calibration_sessions=25,
                context_dir=tmp_path / "empty_ctx",
            )

        with pytest.raises(ValueError, match="available_at must be valid and non-decreasing"):
            backtest.backtest_wave(
                Project(tmp_path / f"proj_{mode}"),
                bad_market,
                training_sessions=50,
                calibration_sessions=20,
                holdout_sessions=20,
                horizons=(1,),
                context_dir=tmp_path / "empty_ctx",
            )


@pytest.mark.parametrize("arm", nq_arms.NQ_WAVE_ARMS)
@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_raw_p_up_invariant_to_flat_zero_calibration_outcomes(arm, horizon, tmp_path) -> None:
    market = synthetic_ohlcv(380, seed=619)
    columns = backtest.arm_feature_columns(arm)
    n = len(market)
    x_arm = np.random.default_rng(73 + horizon).normal(size=(n, len(columns)))
    x_arm[:, list(columns).index("p_stress")] = np.linspace(0.1, 0.9, n)
    y_base = matured_labels(market, horizon).to_numpy(dtype=float).copy()
    cal = np.arange(n - horizon - 35, n - horizon)
    # Ensure baseline calibration has no zeros, then flip 10 rows to exact 0.0 (flat) while leaving 25 non-flat.
    y_base[cal] = np.where(y_base[cal] == 0.0, 0.01, y_base[cal])
    y_flat = y_base.copy()
    y_flat[cal[:10]] = 0.0

    peer_cache = None
    if arm == "nq_macro_wave":
        _write_synthetic_context(tmp_path, market["date"], seed=619)
        peer_cache = nq_arms.build_peer_panel_cache(market, horizons=(horizon,), context_dir=tmp_path)

    common = dict(
        arm=arm,
        horizon=horizon,
        columns=columns,
        x_arm=x_arm,
        atr_frac=np.full(n, 0.01),
        gk_vol_20=np.full(n, 0.012),
        vol_ratio_5_20=np.ones(n),
        vxn_daily_vol_l1=None,
        eligible=np.ones(n, dtype=bool),
        training_roll=np.arange(n - horizon - 120, n - horizon - 40),
        calibration=cal,
        fit_intervals=False,
        seed=17,
        peer_cache=peer_cache,
        avail_ns=parse_avail_ns(market["available_at"]),
    )
    clf_base, _, _, _ = nq_arms.fit_nq_wave_components(y=y_base, **common)
    clf_flat, _, _, _ = nq_arms.fit_nq_wave_components(y=y_flat, **common)

    x_eval = x_arm[-12:]
    x_panel_eval = peer_cache.nq_panel[-12:] if peer_cache is not None else None
    np.testing.assert_array_equal(
        clf_base.predict_proba(x_eval, x_panel=x_panel_eval),
        clf_flat.predict_proba(x_eval, x_panel=x_panel_eval),
    )


def test_backtest_wave_fallback_hash_invalidates_cache_on_available_at_mutation(tmp_path) -> None:
    from violet_nas_preview_gen.project import frame_digest

    market = synthetic_ohlcv(470, seed=631)
    project = Project(tmp_path / "proj_hash")
    ctx = tmp_path / "empty_ctx"
    ctx.mkdir()

    bt1 = backtest.backtest_wave(
        project,
        market,
        training_sessions=60,
        calibration_sessions=25,
        retrain_cadence=21,
        holdout_sessions=20,
        context_dir=ctx,
    )
    assert bt1["cached"] is False
    assert bt1["summary"]["market_sha256"] == frame_digest(market.reset_index(drop=True))

    # Mutate available_at (keeping rows, first date, last date, and index_close.sum() identical!)
    market_mut = market.copy()
    market_mut["available_at"] = (
        pd.to_datetime(market_mut["available_at"], utc=True) + pd.Timedelta(minutes=15)
    ).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    assert len(market_mut) == len(market)
    assert market_mut["date"].iloc[0] == market["date"].iloc[0]
    assert market_mut["date"].iloc[-1] == market["date"].iloc[-1]
    assert market_mut["index_close"].sum() == market["index_close"].sum()

    bt2 = backtest.backtest_wave(
        project,
        market_mut,
        training_sessions=60,
        calibration_sessions=25,
        retrain_cadence=21,
        holdout_sessions=20,
        context_dir=ctx,
    )
    assert bt2["cached"] is False
    assert bt2["study_id"] != bt1["study_id"]
    assert bt2["summary"]["market_sha256"] == frame_digest(market_mut.reset_index(drop=True))


def test_tail_validation_single_horizon_markdown_historical_analogs_and_wave_features_guards(tmp_path) -> None:
    from violet_nas_preview_gen.wave.features import build_wave_features
    from violet_nas_preview_gen.wave.forecast import _historical_analogs

    market = synthetic_ohlcv(440, seed=641)
    ctx = tmp_path / "empty_ctx"
    ctx.mkdir()

    # 1) build_wave_features rejects unsorted dates and available_at < date
    m_unsorted = market.copy()
    m_unsorted.loc[[5, 6], "date"] = m_unsorted.loc[[6, 5], "date"].to_numpy()
    with pytest.raises(ValueError, match="dates must be valid, unique and strictly increasing"):
        build_wave_features(m_unsorted)

    m_predate = market.copy()
    m_predate.loc[12, "available_at"] = (
        pd.Timestamp(m_predate.loc[12, "date"], tz="UTC") - pd.Timedelta(hours=1)
    ).isoformat()
    with pytest.raises(ValueError, match="available_at cannot precede session date"):
        build_wave_features(m_predate)

    # 2) backtest_wave rejects NaT or decreasing available_at in trailing max_h rows, and fit_wave_arm rejects decreasing
    m_tail_nat = market.copy()
    m_tail_nat["available_at"] = m_tail_nat["available_at"].astype(object)
    m_tail_nat.loc[len(m_tail_nat) - 1, "available_at"] = pd.NaT
    with pytest.raises(ValueError, match="available_at must be valid and non-decreasing"):
        backtest.backtest_wave(
            Project(tmp_path / "proj_tail_nat"),
            m_tail_nat,
            training_sessions=50,
            calibration_sessions=20,
            holdout_sessions=20,
            horizons=(5,),
            context_dir=ctx,
        )

    feats = build_enriched_wave_features(market, context_dir=ctx)
    m_back = market.copy()
    m_back.loc[200, "available_at"] = m_back.loc[190, "available_at"]
    with pytest.raises(ValueError, match="available_at must be valid and non-decreasing"):
        fit_wave_arm(m_back, feats, 5, "nq_pure_wave", training_sessions=60, calibration_sessions=25, context_dir=ctx)

    # 3) Single-horizon backtest_wave renders markdown cleanly without KeyError
    bt_single = backtest.backtest_wave(
        Project(tmp_path / "proj_single_h"),
        market,
        training_sessions=50,
        calibration_sessions=20,
        retrain_cadence=21,
        holdout_sessions=20,
        horizons=(21,),
        context_dir=ctx,
    )
    assert list(bt_single["summary"]["horizons"].keys()) == ["21"]

    # 4) _historical_analogs excludes unmatured / late endpoints according to available_at
    phase = str(feats["meta_di_phase"].iloc[300])
    direction = int(feats["meta_di_dir"].iloc[300])
    m_late_all = market.copy()
    m_late_all["available_at"] = "2099-01-01T00:00:00+00:00"
    m_late_all.loc[len(m_late_all) - 1, "available_at"] = market["available_at"].iloc[-1]
    analogs_late = _historical_analogs(m_late_all, feats, phase, direction, 5)
    assert analogs_late["n_days"] == 0

    # 5) _fit_rsz_expert handles empty y_tr and single-class y_tr cleanly with zero weights
    x_dummy = np.ones((10, 3), dtype=float)
    exp_empty, z_empty = nq_arms._fit_rsz_expert(
        x_dummy, (0, 1, 2), np.empty(0, dtype=int), np.empty(0, dtype=float), np.empty(0, dtype=float), np.array([8, 9]), 10.0
    )
    assert np.all(exp_empty.beta == 0.0) and np.all(z_empty == 0.0)
    exp_const, z_const = nq_arms._fit_rsz_expert(
        x_dummy, (0, 1, 2), np.arange(6), np.ones(6, dtype=float), np.ones(6, dtype=float), np.array([8, 9]), 10.0
    )
    assert np.all(exp_const.beta == 0.0) and np.all(z_const == 0.0)

    # 6) wave_code_digest tracks parent features.py and forecast_wave payload includes context_fingerprint
    from violet_nas_preview_gen.wave.forecast import forecast_wave

    assert "features.py" in backtest._PARENT_MODEL_FILES
    fc = forecast_wave(
        Project(tmp_path / "proj_fc"),
        as_of=str(market["date"].iloc[-1]),
        market_override=market,
        run_backtest=False,
        training_sessions=50,
        calibration_sessions=20,
        holdout_sessions=20,
        context_dir=ctx,
    )
    assert fc["context_fingerprint"] == "offline"

    # 7) fit_nq_wave_components purges delayed training origins across NQ, peer panel, and interval training
    args_orig = _wave_inputs(market, arm="nq_macro_wave")
    _write_synthetic_context(tmp_path / "ctx_orig", market["date"], seed=647)
    peer_cache = nq_arms.build_peer_panel_cache(market, horizons=(5,), context_dir=tmp_path / "ctx_orig")
    cal0 = int(args_orig["calibration"][0])
    avail_o = args_orig["avail_ns"].copy()
    j_orig_late = cal0 - 10  # endpoint j_orig_late + 5 < cal0, but origin itself delayed to cal0!
    avail_o[j_orig_late] = avail_o[cal0]
    xp, pt, pr = peer_cache.peers[0]
    pt_mod = avail_o.copy() if pt is None else pt.copy()
    pt_mod[140] = avail_o[cal0]  # delay peer origin 140
    peer_cache.peers[0] = (xp, pt_mod, pr)
    args_orig["avail_ns"] = avail_o
    args_orig_mut = {**args_orig, "x_arm": args_orig["x_arm"].copy(), "y": args_orig["y"].copy()}
    args_orig_mut["x_arm"][j_orig_late] = -9999.0
    args_orig_mut["y"][j_orig_late] = -50.0
    c1, _, _, iv1 = nq_arms.fit_nq_wave_components(**args_orig, peer_cache=peer_cache)
    c2, _, _, iv2 = nq_arms.fit_nq_wave_components(**args_orig_mut, peer_cache=peer_cache)
    np.testing.assert_array_equal(
        c1.predict_proba(args_orig["x_arm"][-5:], x_panel=peer_cache.nq_panel[-5:]),
        c2.predict_proba(args_orig_mut["x_arm"][-5:], x_panel=peer_cache.nq_panel[-5:]),
    )
    assert iv1 is not None and iv2 is not None
    assert (iv1.q10_norm, iv1.q50_norm, iv1.q90_norm) == (iv2.q10_norm, iv2.q50_norm, iv2.q90_norm)


def test_wave_code_digest_tracks_forecast_py(monkeypatch) -> None:
    assert "forecast.py" in backtest._MODEL_FILES
    base = backtest.wave_code_digest()
    without_forecast = tuple(name for name in backtest._MODEL_FILES if name != "forecast.py")
    monkeypatch.setattr(backtest, "_MODEL_FILES", without_forecast)
    assert backtest.wave_code_digest() != base


def test_forecast_wave_freshness_gate_and_offline_context_degradation(tmp_path, monkeypatch) -> None:
    from violet_nas_preview_gen import cli

    market = synthetic_ohlcv(480, seed=709)
    market_path = tmp_path / "continuous.parquet"
    market.to_parquet(market_path, index=False)
    monkeypatch.setattr(cli, "load_market", lambda _proj: market_path)

    # Write stale context files lagging by 10 trading days (> 5 session freshness limit)
    stale_ctx = tmp_path / "stale_ctx"
    stale_dates = market["date"].iloc[:-10].reset_index(drop=True)
    _write_synthetic_context(stale_ctx, stale_dates, seed=709)
    pd.DataFrame({"DATE": stale_dates, "BAMLH0A0HYM2": np.full(len(stale_dates), 3.8)}).to_csv(
        stale_ctx / "hy_oas.csv", index=False
    )
    pd.DataFrame(
        {
            "date": stale_dates,
            "open": np.full(len(stale_dates), 35000.0),
            "high": np.full(len(stale_dates), 35200.0),
            "low": np.full(len(stale_dates), 34800.0),
            "close": np.full(len(stale_dates), 35100.0),
            "volume": np.full(len(stale_dates), 150_000.0),
            "complete": np.ones(len(stale_dates), dtype=bool),
        }
    ).to_parquet(stale_ctx / "tv_ym.parquet", index=False)
    pd.DataFrame(
        {
            "date": stale_dates,
            "open": np.full(len(stale_dates), 4.2),
            "high": np.full(len(stale_dates), 4.3),
            "low": np.full(len(stale_dates), 4.1),
            "close": np.full(len(stale_dates), 4.25),
            "volume": np.ones(len(stale_dates)),
            "complete": np.ones(len(stale_dates), dtype=bool),
        }
    ).to_parquet(stale_ctx / "tv_us02y.parquet", index=False)

    proj = Project(tmp_path / "proj_fresh")
    with pytest.raises(ValueError, match="External NQ context data missing or stale") as exc_info:
        forecast_wave(
            proj,
            as_of="latest",
            sync_first=False,
            run_backtest=False,
            training_sessions=60,
            calibration_sessions=25,
            holdout_sessions=20,
            context_dir=stale_ctx,
        )
    assert "--offline-context" in str(exc_info.value)

    # Explicit offline_context=True degrades cleanly to nq_pure_wave with warning banner & metadata
    out = forecast_wave(
        proj,
        as_of="latest",
        sync_first=False,
        offline_context=True,
        run_backtest=False,
        training_sessions=60,
        calibration_sessions=25,
        holdout_sessions=20,
        context_dir=stale_ctx,
    )
    assert out["context_mode"] == "offline_pure_nq"
    assert out["context_warning"] and "离线纯量价降级模式" in out["context_warning"]
    for h_str in ("1", "5", "21"):
        item = out["horizons"][h_str]
        assert item["model_arm"] == "nq_pure_wave"
        assert item["meta_confidence"] is not None and 0.0 < item["meta_confidence"] < 1.0
        assert item["selective_action"] in {"act_long", "act_short", "hedge_downside_risk", "abstain"}
        assert item["p_downside_breach"] is not None and 0.0 < item["p_downside_breach"] < 1.0
        assert item["barrier_stop_price"] is not None and item["barrier_stop_price"] < out["anchor_close"]

    term = render_terminal_summary(out)
    md = render_markdown(out)
    assert "离线降级告警" in term and "今日出手建议" in term and "路径破位警报率" in term
    assert "离线降级告警" in md and "今日出手建议" in md and "路径破位警报率" in md


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_barrier_meta_selective_and_downside_barrier_zero_ulp_future_invariance(tmp_path, horizon) -> None:
    market = synthetic_ohlcv(520, seed=719 + horizon)
    cutoff_idx = 460

    ctx_clean = tmp_path / f"ctx_clean_h{horizon}"
    ctx_mut = tmp_path / f"ctx_mut_h{horizon}"
    _write_synthetic_context(ctx_clean, market["date"], seed=719)
    _write_synthetic_context(ctx_mut, market["date"], seed=719)

    # Mutate all market bars strictly AFTER cutoff_idx (10x shock)
    market_mut = market.copy()
    for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
        market_mut.loc[cutoff_idx + 1 :, col] *= 10.0
    # Mutate CBOE context ON cutoff_idx and AFTER (Lag-1 must ignore) and ES strictly AFTER cutoff_idx
    for fname in ("vix.csv", "vxn_cboe.csv", "cor1m.csv"):
        df_c = pd.read_csv(ctx_mut / fname)
        df_c.loc[cutoff_idx:, "CLOSE"] = df_c.loc[cutoff_idx:, "CLOSE"] * 6.0 + 25.0
        df_c.to_csv(ctx_mut / fname, index=False)
    df_es = pd.read_parquet(ctx_mut / "tv_es.parquet")
    for col in ("open", "high", "low", "close"):
        df_es.loc[cutoff_idx + 1 :, col] *= 9.0
    df_es.to_parquet(ctx_mut / "tv_es.parquet", index=False)

    feats_clean = build_enriched_wave_features(market, context_dir=ctx_clean)
    feats_mut = build_enriched_wave_features(market_mut, context_dir=ctx_mut)
    pc_clean = nq_arms.build_peer_panel_cache(market, horizons=(horizon,), context_dir=ctx_clean)
    pc_mut = nq_arms.build_peer_panel_cache(market_mut, horizons=(horizon,), context_dir=ctx_mut)

    # 1) Point-in-time single-origin fit + predict (barrier + meta + regime prior + DMSPE)
    fit_a = fit_wave_arm(
        market.iloc[: cutoff_idx + 1],
        feats_clean.iloc[: cutoff_idx + 1],
        horizon,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        fit_intervals=True,
        _peer_cache=pc_clean,
        context_dir=ctx_clean,
    )
    fit_b = fit_wave_arm(
        market_mut.iloc[: cutoff_idx + 1],
        feats_mut.iloc[: cutoff_idx + 1],
        horizon,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        fit_intervals=True,
        _peer_cache=pc_mut,
        context_dir=ctx_mut,
    )
    assert fit_a.classifier.barrier_model is not None
    assert fit_a.classifier.meta_model is not None
    if horizon == 21:
        assert fit_a.classifier.regime_prior is not None
    pred_a = predict_wave_arm(fit_a, feats_clean.iloc[cutoff_idx], float(market["close"].iloc[cutoff_idx]))
    pred_b = predict_wave_arm(fit_b, feats_mut.iloc[cutoff_idx], float(market_mut["close"].iloc[cutoff_idx]))

    for key in (
        "p_up",
        "raw_p_up",
        "meta_confidence",
        "p_downside_breach",
        "barrier_stop_return",
        "barrier_stop_price",
        "q10_return",
        "q50_return",
        "q90_return",
    ):
        assert pred_a[key] == pred_b[key], f"0.0-ULP mismatch on {key} for h={horizon}"
    assert pred_a["selective_action"] == pred_b["selective_action"]
    assert pred_a["confidence_tier"] == pred_b["confidence_tier"]

    # 2) Walk-forward + _score_arm (selective AURC & downside_barrier) 0.0-ULP invariance for origins maturing <= cutoff_idx
    last_matured_origin = cutoff_idx - horizon
    first_origin = last_matured_origin - 35
    avail_a = parse_avail_ns(market["available_at"])
    avail_b = parse_avail_ns(market_mut["available_at"])
    labels_a = matured_labels(market, horizon).to_numpy(dtype=float)
    labels_b = matured_labels(market_mut, horizon).to_numpy(dtype=float)

    wf_a = _walk_forward_arm(
        market,
        feats_clean,
        horizon,
        "nq_macro_wave",
        first_origin,
        last_matured_origin,
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        fit_intervals=True,
        avail_ns=avail_a,
        full_labels=labels_a,
        peer_cache=pc_clean,
        context_dir=ctx_clean,
    )
    wf_b = _walk_forward_arm(
        market_mut,
        feats_mut,
        horizon,
        "nq_macro_wave",
        first_origin,
        last_matured_origin,
        training_sessions=80,
        calibration_sessions=30,
        retrain_cadence=21,
        fit_intervals=True,
        avail_ns=avail_b,
        full_labels=labels_b,
        peer_cache=pc_mut,
        context_dir=ctx_mut,
    )
    sum_a, _ = _score_arm(wf_a, market, horizon)
    sum_b, _ = _score_arm(wf_b, market_mut, horizon)

    assert "selective" in sum_a and sum_a["selective"]["n"] > 0
    assert sum_a["selective"]["aurc"] == sum_b["selective"]["aurc"]
    assert sum_a["selective"]["full_risk"] == sum_b["selective"]["full_risk"]
    assert sum_a["selective"]["e_aurc"] == sum_b["selective"]["e_aurc"]
    assert sum_a["selective"]["buckets"]["50%"] == sum_b["selective"]["buckets"]["50%"]

    assert "downside_barrier" in sum_a and sum_a["downside_barrier"]["n"] > 0
    assert sum_a["downside_barrier"] == sum_b["downside_barrier"]


def test_peer_panel_segment_boundary_and_rsz_sign_constraints(tmp_path) -> None:
    market = synthetic_ohlcv(260, seed=733)
    raw_es = market[["date", "open", "high", "low", "close", "volume", "available_at"]].copy()
    raw_es["index_open"] = raw_es["open"]
    raw_es["index_high"] = raw_es["high"]
    raw_es["index_low"] = raw_es["low"]
    raw_es["index_close"] = raw_es["close"]
    raw_es["segment"] = np.where(np.arange(len(raw_es)) < 120, 0, 1)
    raw_es["valid_contract"] = True
    raw_es["complete"] = True
    raw_es.to_parquet(tmp_path / "tv_es.parquet", index=False)

    cache = nq_arms.build_peer_panel_cache(market, horizons=(5,), context_dir=tmp_path)
    _, _, ret_map = cache.peers[0]
    # Origins 115..119 cross from segment 0 into segment 1 over h=5 -> must be NaN
    assert np.isnan(ret_map[5][115:120]).all()
    assert np.isfinite(ret_map[5][114])
    assert np.isfinite(ret_map[5][120])

    # Campbell-Thompson sign constraints clamp wrong-sign RSZ betas to 0.0
    rng = np.random.default_rng(733)
    x_tr = rng.normal(size=(120, 3))
    # Construct y positively correlated with col 0 and negatively correlated with col 1
    y_tr = (x_tr[:, 0] - x_tr[:, 1] > 0.0).astype(float)
    exp_c, _ = nq_arms._fit_rsz_expert(
        x_tr,
        (0, 1, 2),
        np.arange(100),
        y_tr[:100],
        np.ones(100),
        np.arange(100, 120),
        shrink_lam=10.0,
        sign_constraints=(-1, 1, 0),
    )
    assert exp_c.beta[0] == 0.0
    assert exp_c.beta[1] == 0.0


def test_rsz_empty_cal_short_peer_cache_and_partial_nan_selective() -> None:
    from violet_nas_preview_gen.evaluation import selective_classification_diagnostics

    rng = np.random.default_rng(901)
    x_mat = rng.normal(size=(80, 4))
    y_bin = (x_mat[:, 0] > 0.0).astype(float)
    exp_empty, z_empty = nq_arms._fit_rsz_expert(
        x_mat, (0, 1, 2, 3), np.arange(60), y_bin[:60], np.ones(60), np.empty(0, dtype=int), shrink_lam=10.0
    )
    assert z_empty.size == 0
    pred_z = exp_empty.predict_z(x_mat[60:])
    assert np.isfinite(pred_z).all()

    # Partial-NaN meta_confidence must fall back per-row rather than silently dropping rows
    actual = np.array([True, False, True, True, False, True])
    probs = np.array([0.65, 0.35, 0.58, 0.52, 0.41, 0.70])
    mc_partial = np.array([0.62, np.nan, 0.55, np.nan, 0.60, np.nan])
    sel = selective_classification_diagnostics(actual, probs, mc_partial)
    assert sel["n"] == 6
    assert sel["aurc"] is not None


def test_short_window_meta_fallback_monotonic_actions_and_breakdown_sign() -> None:
    assert nq_arms._BARRIER_RISK_SIGNS["ch_breakdown_di"] == -1

    market = synthetic_ohlcv(420, seed=917)
    enriched = build_enriched_wave_features(market, context_dir=None)

    # Short calibration window (20 rows at h=21) forces Stage-2 short-window fallback
    fitted = fit_wave_arm(
        market,
        enriched,
        21,
        "nq_pure_wave",
        training_sessions=60,
        calibration_sessions=20,
        fit_intervals=False,
    )
    clf = fitted.classifier
    cal = fitted.calibrator
    assert clf is not None and cal is not None and clf.meta_model is not None
    meta_cal = clf.meta_model.calibrator
    assert clf.meta_model.use_edge_fallback is True
    assert clf.meta_model.q70_conf > clf.meta_model.q50_conf >= 0.53
    assert "intercept_" not in meta_cal.__dict__
    assert "slope_" not in meta_cal.__dict__

    cols = fitted.columns
    x_high = np.zeros((1, len(cols)), dtype=float)
    x_low = np.zeros((1, len(cols)), dtype=float)
    p_stress_idx = cols.index("p_stress")
    x_high[0, p_stress_idx] = 0.05
    x_low[0, p_stress_idx] = 0.95

    mc_hi, act_hi, _ = clf.meta_model.predict_meta(
        np.array([0.75]), np.array([0.02]), x_high, p_downside_breach=np.array([0.05])
    )
    mc_lo_calm, act_lo_calm, _ = clf.meta_model.predict_meta(
        np.array([0.501]), np.array([1.20]), x_low, p_downside_breach=np.array([0.05])
    )
    mc_lo_breach, act_lo_breach, _ = clf.meta_model.predict_meta(
        np.array([0.501]), np.array([1.20]), x_low, p_downside_breach=np.array([0.95])
    )
    assert float(mc_hi[0]) > float(mc_lo_calm[0])
    assert act_hi[0] == "act_long"
    assert act_lo_calm[0] == "abstain"
    assert act_lo_breach[0] == "hedge_downside_risk"


def test_forecast_wave_rejects_stale_local_market_and_cli_default_uses_nq_calibrated(
    tmp_path, monkeypatch
) -> None:
    import json
    from violet_nas_preview_gen import cli
    import violet_nas_preview_gen.wave.forecast as wf_mod

    # 1) CLI default selected_config(None, ...) uses upgraded nq_enhanced / nq_calibrated
    cfg_h1, src_h1 = cli.selected_config(None, 1, "2026-12-21")
    cfg_h5, src_h5 = cli.selected_config(None, 5, "2026-12-21")
    assert cfg_h1.group == "nq_enhanced" and cfg_h1.estimator == "nq_calibrated" and cfg_h1.window == "expanding"
    assert cfg_h5.group == "nq_enhanced" and cfg_h5.estimator == "nq_calibrated" and cfg_h5.window == "rolling"
    assert src_h1 == "default_nq_calibrated_configuration" and src_h5 == "default_nq_calibrated_configuration"

    # 2) forecast_wave(as_of="latest") rejects stale local NQ1! bars when CME calendar has newer completed sessions
    market = synthetic_ohlcv(320, seed=923)
    # synthetic_ohlcv ends in 2023, which is years behind current completed CME sessions
    proj = Project(tmp_path / "proj_stale_mkt")
    snap_dir = proj.data / "snapshots" / "snap001"
    snap_dir.mkdir(parents=True, exist_ok=True)
    bars_path = snap_dir / "bars.parquet"
    market.to_parquet(bars_path, index=False)
    (snap_dir / "symbol.json").write_text(
        json.dumps(
            {
                "timezone": "America/Chicago",
                "session": "1700-1600",
                "session_holidays": "",
                "delay": 0,
            }
        ),
        encoding="utf-8",
    )
    with proj.connect() as conn:
        conn.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "snap001",
                "CME_MINI:NQ1!",
                "2023-05-01T00:00:00+00:00",
                str(bars_path.relative_to(proj.root)),
                wf_mod.digest(bars_path),
                str(market["date"].iloc[0]),
                str(market["date"].iloc[-1]),
                len(market),
            ),
        )
    cont_path = tmp_path / "continuous_stale.parquet"
    market.to_parquet(cont_path, index=False)
    monkeypatch.setattr(cli, "load_market", lambda _proj: cont_path)

    with pytest.raises(ValueError, match="Market data are stale") as exc_info:
        wf_mod.forecast_wave(
            proj,
            as_of="latest",
            sync_first=False,
            offline_context=True,
            run_backtest=False,
            training_sessions=60,
            calibration_sessions=25,
            holdout_sessions=20,
        )
    assert "sync_nq.sh" in str(exc_info.value)


def test_quant_wave_divergence_callout_and_intuitive_conviction_rendering() -> None:
    """When ML selective action is bullish while Elliott Wave Plan A is bearish, render explicit divergence & star rank."""
    from violet_nas_preview_gen.wave.forecast import _build_strategy_playbooks
    from violet_nas_preview_gen.wave.render import render_html_chart, render_markdown, render_terminal_summary

    def _mk_horizon(h: int, action: str, p_up: float, rank_tier: str, deg: str) -> dict:
        return {
            "horizon": h,
            "label": f"未来 {h} 天",
            "target_date": "2026-12-30",
            "anchor_degree": deg,
            "anchor_degree_zh": deg,
            "model_arm": "nq_pure_wave",
            "model_arm_zh": "纳指纯量价+波浪校准版",
            "signal_zh": "稍微偏涨（把握不大）",
            "signal_tier": "moderate",
            "p_up": p_up,
            "p_down": 1.0 - p_up,
            "frequency_p_up": 0.50,
            "meta_confidence": 0.39,
            "meta_q50": 0.36,
            "meta_q70": 0.42,
            "meta_rank_tier": rank_tier,
            "confidence_tier": "medium",
            "selective_action": action,
            "p_downside_breach": 0.14,
            "barrier_stop_return": -0.05,
            "barrier_stop_price": 26370.0,
            "q10_price": 26420.0,
            "q50_price": 28100.0,
            "q90_price": 29520.0,
            "q10_return": -0.05,
            "q50_return": 0.008,
            "q90_return": 0.058,
            "invalidation_raw_price": 31945.0,
            "invalidation_reason": "测试红线",
            "target_zone_raw": [26670.0, 27560.0],
            "projected_path": {
                "primary": [{"offset": 0, "date": "2026-12-22", "price": 27882.25}],
                "alternate": [{"offset": 0, "date": "2026-12-22", "price": 27882.25}],
            },
            "historical_analogs": {"n_days": 10, "distinct_episodes": 5, "low_sample": True},
            "backtest": None,
            "honesty_note": "测试说明",
            "fit_date": "2026-12-22",
            "latest_label_date": "2026-12-22",
        }

    def _mk_deg(deg: str, phase: str, direction: int) -> dict:
        return {
            "degree": deg,
            "degree_zh": deg,
            "timeframe": "1W" if deg == "weekly_primary" else "1D",
            "log_scale": deg == "weekly_primary",
            "live_direction": direction,
            "live_extreme_date": "2026-12-22",
            "live_extreme_raw_price": 27882.25,
            "live_pullback_atr": 0.5,
            "primary": {
                "phase": phase,
                "phase_zh": "第 4 浪（中段休整）",
                "pattern": "impulse",
                "pattern_zh": "五浪",
                "direction": direction,
                "active_leg_direction": -direction,
                "invalidation_raw_price": 31945.0 if direction < 0 else 25800.0,
                "target_zone_raw": [26670.0, 27560.0],
                "channel": {"direction": direction, "channel_position": -0.15, "now_target_raw": 27000.0},
                "extension_alert": {"active": False, "stage": 0, "stage_zh": "安全", "volume_status_zh": "正常"},
                "upcoming_time_windows": [],
                "pivots": [],
            },
            "alternate": None,
        }

    horizons_out = {
        "1": _mk_horizon(1, "abstain", 0.488, "bottom50", "daily_minor"),
        "5": _mk_horizon(5, "act_long", 0.541, "top50", "daily_intermediate"),
        "21": _mk_horizon(21, "act_long", 0.562, "top30", "weekly_primary"),
    }
    degrees_out = {
        "daily_minor": _mk_deg("daily_minor", "in_w5", 1),
        "daily_intermediate": _mk_deg("daily_intermediate", "in_w4", -1),  # Bearish wave Plan A vs bullish ML act_long!
        "daily_major": _mk_deg("daily_major", "in_w5", 1),
        "weekly_primary": _mk_deg("weekly_primary", "in_w5", 1),
    }

    playbooks, checklist = _build_strategy_playbooks(27882.25, horizons_out, degrees_out)
    assert playbooks["5"]["quant_wave_divergence"] is True
    assert playbooks["1"]["quant_wave_divergence"] is False
    assert playbooks["21"]["quant_wave_divergence"] is False
    assert "剧本 B（多头反转）" in playbooks["5"]["divergence_note"]

    payload = {
        "id": "divtest",
        "effective_date": "2026-12-22",
        "anchor_close": 27882.25,
        "price_scale": 1.0,
        "context_warning": None,
        "volume_warning": None,
        "fifth_extension_radar": {"active": False, "stage": 0, "stage_zh": "安全", "volume_status_zh": "正常"},
        "horizons": horizons_out,
        "degrees": degrees_out,
        "strategy_playbooks": playbooks,
        "turning_point_checklist": checklist,
        "backtest_summary": None,
        "backtest_event_stats": None,
        "backtest_report_path": None,
    }
    term = render_terminal_summary(payload)
    md = render_markdown(payload)
    mkt = synthetic_ohlcv(80)
    from violet_nas_preview_gen.wave.swings import run_swings

    eng, _ = run_swings(mkt)
    html_out = render_html_chart(payload, mkt, eng.weekly.completed_weeks_frame(include_live=True))

    # No longer shows misleading raw "把握度：39.0%" paired with "高把握出手"
    assert "把握度：" not in md and "把握度" not in term
    assert "★★☆ 精选试多（轻仓偏多）" in md and "历史前50%精选档" in md
    assert "★★★ 强信号出手（偏多）" in md and "历史前30%强信号档" in md
    assert "分歧提醒" in md and "量价与数浪分歧" in term and "量价与数浪分歧" in html_out


def test_wave_forecast_and_study_pruning_preserves_latest_and_referenced(tmp_path: Path) -> None:
    """Pruning wave-forecasts and wave-studies retains latest symlinks and cross-referenced studies."""
    import json
    from violet_nas_preview_gen.project import Project
    from violet_nas_preview_gen.wave.backtest import _promote_wave_symlink, prune_wave_studies
    from violet_nas_preview_gen.wave.forecast import prune_wave_forecasts

    proj = Project(tmp_path / "proj_prune_wave")
    wf_root = proj.artifacts / "wave-forecasts"
    ws_root = proj.artifacts / "wave-studies"

    for idx in range(5):
        sdir = ws_root / f"study_{idx:02d}"
        sdir.mkdir(parents=True, exist_ok=True)
        seal = sdir / "seal.json"
        seal.write_text("{}", encoding="utf-8")

        fdir = wf_root / f"fc_{idx:02d}"
        fdir.mkdir(parents=True, exist_ok=True)
        # Verify both legacy forecast.json and new single-HTML chart.html data-backtest-study-id protect studies!
        ref_sid = "study_00" if idx == 4 else f"study_{idx:02d}"
        if idx == 4:
            (fdir / "chart.html").write_text(
                f'<!DOCTYPE html><section data-role="audit-trail" data-backtest-study-id="{ref_sid}"></section>',
                encoding="utf-8",
            )
        else:
            (fdir / "seal.json").write_text("{}", encoding="utf-8")
            (fdir / "forecast.json").write_text(
                json.dumps({"backtest_summary": {"study_id": ref_sid}}),
                encoding="utf-8",
            )

    _promote_wave_symlink(wf_root, "fc_04")
    _promote_wave_symlink(ws_root, "study_04")

    pruned_fc = prune_wave_forecasts(proj, keep=2)
    assert len(pruned_fc) == 3
    assert (wf_root / "latest").is_symlink() and (wf_root / "latest").resolve().name == "fc_04"
    assert (wf_root / "fc_04").is_dir() and (wf_root / "fc_03").is_dir()

    pruned_st = prune_wave_studies(proj, keep=2)
    # study_04 & study_03 are top-2, AND study_00 is referenced by retained fc_04 -> all 3 must survive!
    assert (ws_root / "study_04").is_dir()
    assert (ws_root / "study_03").is_dir()
    assert (ws_root / "study_00").is_dir()
    assert set(pruned_st) == {"study_01", "study_02"}


def test_review_fixes_checklist_chronology_meta_edge_guardrail_and_barrier_honesty() -> None:
    """Verify C1 chronological date ordering, B2 absolute edge guardrails for stars, and B3 barrier honesty label."""
    from violet_nas_preview_gen.calibration import MonotonicShrinkageCalibrator
    from violet_nas_preview_gen.wave.forecast import _build_strategy_playbooks
    from violet_nas_preview_gen.wave.nq_arms import NqMetaFilterModel
    from violet_nas_preview_gen.wave.render import (
        _conviction_detail_zh,
        _selective_action_zh,
        render_html_chart,
        render_markdown,
        render_terminal_summary,
    )
    from violet_nas_preview_gen.wave.swings import run_swings

    # B2: NqMetaFilterModel must abstain when |p - 0.5| < 0.03 even if meta_conf >= q50_conf
    cal = MonotonicShrinkageCalibrator(inputs_are_logits=True)
    cal.prior_prob = 0.60
    cal.intercept = 0.4
    cal.slope = 0.3
    cal.logit_center = 0.0
    cal.logit_scale = 0.5
    mm = NqMetaFilterModel(calibrator=cal, q50_conf=0.50, q70_conf=0.55)
    _, actions, _ = mm.predict_meta(
        np.array([0.519, 0.542, 0.575, 0.425]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        np.zeros((4, 2)),
    )
    assert actions == ["abstain", "act_long", "act_long", "act_short"]

    # B2 rendering: p_up=0.519 never shows ★★★; p_up=0.542 with top30 caps at ★★☆; p_up=0.562 with top30 gets ★★★
    assert "建议观望" in _selective_action_zh("act_long", meta_rank_tier="top30", p_up=0.519)
    assert _selective_action_zh("act_long", meta_rank_tier="top30", p_up=0.542) == "★★☆ 精选试多（轻仓偏多）"
    assert _selective_action_zh("act_long", meta_rank_tier="top30", p_up=0.562) == "★★★ 强信号出手（偏多）"
    assert "方向边际不足" in (_conviction_detail_zh({"p_up": 0.519, "meta_rank_tier": "top30", "selective_action": "abstain"}) or "")

    # C1 + B3: Turning point window later than target_date sorts chronologically, and barrier_verified=False notes weak discrimination
    def _mk_h(h: int, target_date: str, p_up: float, action: str, barrier_ver: bool) -> dict:
        return {
            "horizon": h,
            "label": f"未来 {h} 天",
            "target_date": target_date,
            "anchor_degree": "daily_intermediate" if h == 5 else ("daily_minor" if h == 1 else "weekly_primary"),
            "anchor_degree_zh": "短期",
            "model_arm": "nq_macro_wave",
            "model_arm_zh": "融合版",
            "signal_zh": "偏看涨",
            "signal_tier": "moderate",
            "p_up": p_up,
            "p_down": 1.0 - p_up,
            "frequency_p_up": 0.55,
            "meta_confidence": 0.60,
            "meta_q50": 0.50,
            "meta_q70": 0.55,
            "meta_rank_tier": "top30",
            "confidence_tier": "high" if abs(p_up - 0.5) >= 0.08 else "medium",
            "selective_action": action,
            "p_downside_breach": 0.15,
            "barrier_stop_return": -0.04,
            "barrier_stop_price": 26700.0,
            "barrier_verified": barrier_ver,
            "selective_verified": h <= 5,
            "q10_price": 26750.0,
            "q50_price": 28300.0,
            "q90_price": 29800.0,
            "q10_return": -0.05,
            "q50_return": 0.005,
            "q90_return": 0.058,
            "invalidation_raw_price": 25800.0,
            "invalidation_reason": "测试红线",
            "target_zone_raw": [29000.0, 29900.0],
            "projected_path": {
                "primary": [{"offset": 0, "date": "2026-12-23", "price": 28198.5}],
                "alternate": [{"offset": 0, "date": "2026-12-23", "price": 28198.5}],
            },
            "historical_analogs": {"n_days": 10, "distinct_episodes": 5, "low_sample": True},
            "backtest": None,
            "honesty_note": "测试",
            "fit_date": "2026-12-23",
            "latest_label_date": "2026-12-23",
        }

    def _mk_d(deg: str, wins: list[dict]) -> dict:
        return {
            "degree": deg,
            "degree_zh": deg,
            "timeframe": "1W" if deg == "weekly_primary" else "1D",
            "log_scale": deg == "weekly_primary",
            "live_direction": 1,
            "live_extreme_date": "2026-12-23",
            "live_extreme_raw_price": 28198.5,
            "live_pullback_atr": 0.4,
            "primary": {
                "phase": "in_w5",
                "phase_zh": "第 5 浪",
                "pattern": "impulse",
                "pattern_zh": "五浪",
                "direction": 1,
                "active_leg_direction": 1,
                "invalidation_raw_price": 25800.0,
                "target_zone_raw": [29000.0, 29900.0],
                "channel": {"direction": 1, "channel_position": 0.5, "now_target_raw": 29500.0},
                "extension_alert": {"active": False, "stage": 0, "stage_zh": "安全", "volume_status_zh": "正常"},
                "upcoming_time_windows": wins,
                "pivots": [],
            },
            "alternate": None,
        }

    horizons_out = {
        "1": _mk_h(1, "2026-12-24", 0.431, "act_short", True),
        "5": _mk_h(5, "2026-12-31", 0.519, "abstain", False),
        "21": _mk_h(21, "2027-01-22", 0.556, "act_long", False),
    }
    # For h=5, upcoming Fib window is 2027-01-05 (offset 7 <= 5+2) while target_date is earlier 2026-12-31!
    degrees_out = {
        "daily_minor": _mk_d("daily_minor", []),
        "daily_intermediate": _mk_d(
            "daily_intermediate",
            [{"offset_bars": 7, "offset_trading_days": 7, "date": "2027-01-05", "tag": "Fib(29)", "plain_tag": "29日变盘"}],
        ),
        "daily_major": _mk_d("daily_major", []),
        "weekly_primary": _mk_d("weekly_primary", []),
    }
    playbooks, checklist = _build_strategy_playbooks(28198.5, horizons_out, degrees_out)
    row5 = next(r for r in checklist if r["horizon"] == 5)
    assert row5["date"] == "2026-12-31"
    assert row5["tag"] == "1周收盘结算"
    assert row5["wave_window_note"] == "2027-01-05（29日变盘）"

    payload = {
        "id": "revfix",
        "effective_date": "2026-12-23",
        "anchor_close": 28198.5,
        "price_scale": 1.0,
        "context_warning": None,
        "volume_warning": None,
        "fifth_extension_radar": {"active": False, "stage": 0, "stage_zh": "安全", "volume_status_zh": "正常"},
        "horizons": horizons_out,
        "degrees": degrees_out,
        "strategy_playbooks": playbooks,
        "turning_point_checklist": checklist,
        "backtest_summary": None,
        "backtest_event_stats": None,
        "backtest_report_path": None,
    }
    term = render_terminal_summary(payload)
    md = render_markdown(payload)
    mkt = synthetic_ohlcv(80)
    eng, _ = run_swings(mkt)
    html_out = render_html_chart(payload, mkt, eng.weekly.completed_weeks_frame(include_live=True))

    assert "到期结算 2026-12-31（1周收盘结算）" in term and "波浪变盘窗：2027-01-05（29日变盘）" in term
    assert "近期区分度偏弱" in term and "近期区分度偏弱" in md and "近期区分度偏弱" in html_out
    # Ambiguous "看错线 / 看错止损线" wording removed in favor of structural wave invalidation labels
    assert "看错线" not in html_out and "看错止损线" not in html_out
    assert "波浪结构失效位" in html_out and "浪型失效位" in md
    assert "bind('daily-svg', DATA.daily, 8);" in html_out


def test_phase2_m2_support_breach_and_m3_overnight_activation_contract(tmp_path) -> None:
    """Verify M2 AsymmetricBarrierRiskModel (h=1,5,21), M3 overnight_rth (h=1 only), and 0-ULP single-vs-batch identity."""
    from violet_nas_preview_gen.barrier_risk import AsymmetricBarrierRiskModel, BARRIER_CORE_FEATURES
    from violet_nas_preview_gen.intraday_proxy import INTRADAY_PROXY_FEATURES
    from violet_nas_preview_gen.nq_context import NQ_MACRO_BREADTH_FEATURES, OPTIONAL_MICRO_DEALER_FEATURES
    from violet_nas_preview_gen.regime import JUMP_MODEL_FEATURE_COLUMNS
    from violet_nas_preview_gen.wave.backtest import _predict_batch
    from violet_nas_preview_gen.wave.features import ALL_WAVE_FEATURES
    from violet_nas_preview_gen.wave.nq_arms import _OrthoRszExpert, compute_nq_vol_scale

    market = synthetic_ohlcv(520, seed=911)
    ctx_dir = tmp_path / "ctx"
    _write_synthetic_context(ctx_dir, market["date"], seed=911)
    feats = build_enriched_wave_features(market, context_dir=ctx_dir)
    pc = nq_arms.build_peer_panel_cache(market, horizons=(1, 5, 21), context_dir=ctx_dir)

    for col in (
        *BARRIER_CORE_FEATURES,
        *JUMP_MODEL_FEATURE_COLUMNS,
        *INTRADAY_PROXY_FEATURES,
        *NQ_MACRO_BREADTH_FEATURES,
        *OPTIONAL_MICRO_DEALER_FEATURES,
        "support_stop_ret_h1",
        "support_stop_ret_h5",
        "support_stop_ret_h21",
    ):
        assert col in feats.columns

    for h in (1, 5, 21):
        fitted = fit_wave_arm(
            market,
            feats,
            h,
            "nq_macro_wave",
            training_sessions=80,
            calibration_sessions=30,
            fit_intervals=True,
            _peer_cache=pc,
            context_dir=ctx_dir,
        )
        bm = fitted.classifier.barrier_model
        assert isinstance(bm, AsymmetricBarrierRiskModel)
        assert bm.target_mode == "support_breach"

        ortho_experts = [e for e in fitted.classifier.experts if isinstance(e, _OrthoRszExpert)]
        if h == 1:
            assert len(ortho_experts) == 1  # M3 overnight_rth active strictly at h=1 (Phase-3 absent)
        else:
            assert len(ortho_experts) == 0  # M3 excluded at h=5,21 per strict positive-gain gate

        row_idx = len(market) - 1
        pred_single = predict_wave_arm(fitted, feats.iloc[row_idx], float(market["close"].iloc[row_idx]))
        assert pred_single["barrier_target_mode"] == "support_breach"
        assert 0.0 < pred_single["p_downside_breach"] < 1.0
        assert pred_single["barrier_stop_return"] < 0.0
        assert pred_single["barrier_stop_price"] < float(market["close"].iloc[row_idx])

        # Verify 0.0-ULP single-row vs multi-row batch identity
        b_idx = np.array([row_idx - 3, row_idx - 1, row_idx], dtype=int)
        sc_full = compute_nq_vol_scale(
            feats["atr_frac"].to_numpy(dtype=float),
            feats["gk_vol_20"].to_numpy(dtype=float),
            feats["vol_ratio_5_20"].to_numpy(dtype=float),
            feats["vxn_daily_vol_l1"].to_numpy(dtype=float),
            h,
            use_implied_vol=True,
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
            x_panel_batch=pc.nq_panel[b_idx],
            nq_scale_batch=sc_full[b_idx],
            support_stop_ret_batch=feats[f"support_stop_ret_h{h}"].to_numpy(dtype=float)[b_idx],
        )
        last_b = batch_rows[-1]
        assert last_b["p_up"] == pred_single["p_up"]
        assert last_b["p_downside_breach"] == pred_single["p_downside_breach"]
        assert last_b["barrier_stop_return"] == pred_single["barrier_stop_return"]
        assert last_b["barrier_target_mode"] == pred_single["barrier_target_mode"]

    # Pure offline arm never activates M3 overnight_rth (eliminated per positive-gain gate)
    fitted_pure_h1 = fit_wave_arm(
        market, feats, 1, "nq_pure_wave", training_sessions=80, calibration_sessions=30, context_dir=ctx_dir
    )
    assert not any(isinstance(e, _OrthoRszExpert) for e in fitted_pure_h1.classifier.experts)
    assert isinstance(fitted_pure_h1.classifier.barrier_model, AsymmetricBarrierRiskModel)


def test_phase2_phase3_optional_micro_dealer_offline_di_plug_and_play(tmp_path) -> None:
    """Verify Phase-3 optional microstructure & dealer-GEX slots activate seamlessly offline and enforce Lag-1 PIT."""
    from violet_nas_preview_gen.wave.backtest import _context_fingerprint
    from violet_nas_preview_gen.wave.nq_arms import _OrthoRszExpert

    market = synthetic_ohlcv(520, seed=929)
    cutoff_idx = 470
    ctx_base = tmp_path / "ctx_base"
    ctx_p3 = tmp_path / "ctx_p3"
    ctx_p3_mut = tmp_path / "ctx_p3_mut"
    _write_synthetic_context(ctx_base, market["date"], seed=929)
    _write_synthetic_context(ctx_p3, market["date"], seed=929)
    _write_synthetic_context(ctx_p3_mut, market["date"], seed=929)

    rng = np.random.default_rng(929)
    n = len(market)
    intraday_df = pd.DataFrame(
        {
            "date": market["date"],
            "overnight_ret": rng.normal(0.0, 0.005, n),
            "rth_ret": rng.normal(0.0, 0.008, n),
            "first30m_ret": rng.normal(0.0, 0.004, n),
            "last60m_ret": rng.normal(0.0, 0.004, n),
            "ofi_ratio": np.clip(rng.normal(0.0, 0.3, n), -1.0, 1.0),
            "volume_imbalance": np.clip(rng.normal(0.0, 0.25, n), -1.0, 1.0),
        }
    )
    gex_vals = rng.normal(1.5e9, 2.0e9, n)
    dealer_df = pd.DataFrame(
        {
            "date": market["date"],
            "net_gex": gex_vals,
            "gex_sign": np.sign(gex_vals),
            "zero_dte_skew": rng.normal(0.02, 0.01, n),
            "dealer_vanna": rng.normal(0.0, 1e8, n),
        }
    )
    intraday_df.to_csv(ctx_p3 / "intraday_summary.csv", index=False)
    dealer_df.to_csv(ctx_p3 / "dealer_flow.csv", index=False)

    # Mutate Phase-3 feeds ON cutoff_idx and AFTER (Lag-1 PIT must ignore >= cutoff_idx!)
    intraday_mut = intraday_df.copy()
    dealer_mut = dealer_df.copy()
    intraday_mut.loc[cutoff_idx:, "ofi_ratio"] = -0.99
    intraday_mut.loc[cutoff_idx:, "last60m_ret"] = -0.15
    dealer_mut.loc[cutoff_idx:, "net_gex"] = -9.9e10
    dealer_mut.loc[cutoff_idx:, "gex_sign"] = -1.0
    dealer_mut.loc[cutoff_idx:, "zero_dte_skew"] = 5.0
    intraday_mut.to_csv(ctx_p3_mut / "intraday_summary.csv", index=False)
    dealer_mut.to_csv(ctx_p3_mut / "dealer_flow.csv", index=False)

    assert _context_fingerprint(ctx_p3) != _context_fingerprint(ctx_base)

    feats_base = build_enriched_wave_features(market, context_dir=ctx_base)
    feats_p3 = build_enriched_wave_features(market, context_dir=ctx_p3)
    feats_p3_mut = build_enriched_wave_features(market, context_dir=ctx_p3_mut)

    assert feats_base["micro_ofi_l1"].isna().all()
    assert feats_p3["micro_ofi_l1"].notna().sum() > 400
    assert feats_p3["dealer_net_gex_l1"].notna().sum() > 400

    pc = nq_arms.build_peer_panel_cache(market, horizons=(1, 5), context_dir=ctx_p3)
    fit_h1_base = fit_wave_arm(
        market.iloc[: cutoff_idx + 1],
        feats_base.iloc[: cutoff_idx + 1],
        1,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        _peer_cache=pc,
        context_dir=ctx_base,
    )
    fit_h1_p3 = fit_wave_arm(
        market.iloc[: cutoff_idx + 1],
        feats_p3.iloc[: cutoff_idx + 1],
        1,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        _peer_cache=pc,
        context_dir=ctx_p3,
    )
    fit_h1_p3_mut = fit_wave_arm(
        market.iloc[: cutoff_idx + 1],
        feats_p3_mut.iloc[: cutoff_idx + 1],
        1,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        _peer_cache=pc,
        context_dir=ctx_p3_mut,
    )
    assert sum(isinstance(e, _OrthoRszExpert) for e in fit_h1_base.classifier.experts) == 1
    assert sum(isinstance(e, _OrthoRszExpert) for e in fit_h1_p3.classifier.experts) == 2

    fit_h5_p3 = fit_wave_arm(
        market.iloc[: cutoff_idx + 1],
        feats_p3.iloc[: cutoff_idx + 1],
        5,
        "nq_macro_wave",
        training_sessions=80,
        calibration_sessions=30,
        _peer_cache=pc,
        context_dir=ctx_p3,
    )
    assert sum(isinstance(e, _OrthoRszExpert) for e in fit_h5_p3.classifier.experts) == 1

    pred_clean = predict_wave_arm(fit_h1_p3, feats_p3.iloc[cutoff_idx], float(market["close"].iloc[cutoff_idx]))
    pred_mut = predict_wave_arm(fit_h1_p3_mut, feats_p3_mut.iloc[cutoff_idx], float(market["close"].iloc[cutoff_idx]))
    assert pred_clean["p_up"] == pred_mut["p_up"]
    assert pred_clean["p_downside_breach"] == pred_mut["p_downside_breach"]


def test_phase2_weekly_macro_and_breadth_zero_ulp_future_invariance(tmp_path) -> None:
    """Verify weekly Fed liquidity (PIT release lag) & NDX/NDXE/SOX breadth features are 0.0-ULP future-invariant."""
    market = synthetic_ohlcv(520, seed=941)
    cutoff_idx = 465
    ctx_clean = tmp_path / "ctx_macro_clean"
    ctx_mut = tmp_path / "ctx_macro_mut"
    _write_synthetic_context(ctx_clean, market["date"], seed=941)
    _write_synthetic_context(ctx_mut, market["date"], seed=941)

    rng = np.random.default_rng(941)
    n = len(market)
    dates = market["date"]

    # Weekly Fed series (every 5th trading day) + daily RRP + NDX/NDXE/SOX parquets
    wk_dates = dates.iloc[::5].reset_index(drop=True)
    m_wk = len(wk_dates)
    walcl = pd.DataFrame({"observation_date": wk_dates, "WALCL": 7_000_000.0 + np.cumsum(rng.normal(0.0, 25_000.0, m_wk))})
    tga = pd.DataFrame({"observation_date": wk_dates, "WTREGEN": 600_000.0 + np.cumsum(rng.normal(0.0, 15_000.0, m_wk))})
    rrp = pd.DataFrame({"observation_date": dates, "RRPONTSYD": np.clip(500.0 + np.cumsum(rng.normal(0.0, 15.0, n)), 5.0, 2500.0)})

    series_frames: dict[str, pd.DataFrame] = {}
    for fname, px0 in (("tv_ndx.parquet", 15000.0), ("tv_ndxe.parquet", 7000.0), ("tv_sox.parquet", 4000.0)):
        px = px0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
        series_frames[fname] = pd.DataFrame(
            {
                "date": dates,
                "open": px * 0.998,
                "high": px * 1.007,
                "low": px * 0.993,
                "close": px,
                "volume": np.ones(n),
                "complete": np.ones(n, dtype=bool),
            }
        )

    for d in (ctx_clean, ctx_mut):
        walcl.to_csv(d / "fed_walcl.csv", index=False)
        tga.to_csv(d / "fed_tga.csv", index=False)
        rrp.to_csv(d / "fed_rrp.csv", index=False)
        for fname, frame in series_frames.items():
            frame.to_parquet(d / fname, index=False)

    # Mutate all macro/breadth files ON cutoff_idx and AFTER (weekly Fed + Lag-1 breadth must ignore!)
    cutoff_date = str(dates.iloc[cutoff_idx])
    walcl_mut = walcl.copy()
    walcl_mut.loc[walcl_mut["observation_date"] >= cutoff_date, "WALCL"] *= 5.0
    walcl_mut.to_csv(ctx_mut / "fed_walcl.csv", index=False)
    tga_mut = tga.copy()
    tga_mut.loc[tga_mut["observation_date"] >= cutoff_date, "WTREGEN"] *= 5.0
    tga_mut.to_csv(ctx_mut / "fed_tga.csv", index=False)
    rrp_mut = rrp.copy()
    rrp_mut.loc[cutoff_idx:, "RRPONTSYD"] = 99_999.0
    rrp_mut.to_csv(ctx_mut / "fed_rrp.csv", index=False)
    for fname in ("tv_ndx.parquet", "tv_ndxe.parquet", "tv_sox.parquet"):
        df_s = pd.read_parquet(ctx_mut / fname)
        df_s.loc[cutoff_idx:, ["open", "high", "low", "close"]] *= 8.0
        df_s.to_parquet(ctx_mut / fname, index=False)

    feats_clean = build_enriched_wave_features(market, context_dir=ctx_clean)
    feats_mut = build_enriched_wave_features(market, context_dir=ctx_mut)

    for col in (
        "net_liq_chg20_l1",
        "net_liq_accel20_l1",
        "net_liq_z252_l1",
        "breadth_eq_cap_ret20_l1",
        "semi_lead_ret20_l1",
        "jm_p_bear",
        "support_stop_ret_h5",
    ):
        a = feats_clean[col].iloc[: cutoff_idx + 1].to_numpy(dtype=float)
        b = feats_mut[col].iloc[: cutoff_idx + 1].to_numpy(dtype=float)
        np.testing.assert_array_equal(a, b, err_msg=f"0-ULP mismatch on {col}")


def test_phase2_forecast_barrier_verified_reads_downside_barrier_key(tmp_path, monkeypatch) -> None:
    """Regression test: forecast_wave reads holdout['downside_barrier'] (not stale 'barrier' key) to set barrier_verified."""
    from violet_nas_preview_gen import cli

    market = synthetic_ohlcv(520, seed=977)
    market_path = tmp_path / "continuous.parquet"
    market.to_parquet(market_path, index=False)
    monkeypatch.setattr(cli, "load_market", lambda _proj: market_path)

    ctx_dir = tmp_path / "ctx"
    dates = market["date"]
    _write_synthetic_context(ctx_dir, dates, seed=977)
    pd.DataFrame({"DATE": dates, "BAMLH0A0HYM2": np.full(len(dates), 3.8)}).to_csv(ctx_dir / "hy_oas.csv", index=False)
    pd.DataFrame(
        {
            "date": dates,
            "open": np.full(len(dates), 35000.0),
            "high": np.full(len(dates), 35200.0),
            "low": np.full(len(dates), 34800.0),
            "close": np.full(len(dates), 35100.0),
            "volume": np.full(len(dates), 150_000.0),
            "complete": np.ones(len(dates), dtype=bool),
        }
    ).to_parquet(ctx_dir / "tv_ym.parquet", index=False)
    pd.DataFrame(
        {
            "date": dates,
            "open": np.full(len(dates), 4.2),
            "high": np.full(len(dates), 4.3),
            "low": np.full(len(dates), 4.1),
            "close": np.full(len(dates), 4.25),
            "volume": np.ones(len(dates)),
            "complete": np.ones(len(dates), dtype=bool),
        }
    ).to_parquet(ctx_dir / "tv_us02y.parquet", index=False)

    project = Project(tmp_path / "proj_bv")
    out = forecast_wave(
        project,
        as_of=str(dates.iloc[-1]),
        sync_first=False,
        run_backtest=True,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=25,
        context_dir=ctx_dir,
    )
    bt = out["backtest_summary"]
    assert bt is not None
    for h_str in ("1", "5", "21"):
        for nq_arm in ("nq_pure_wave", "nq_macro_wave"):
            nq_db = bt["horizons"][h_str]["holdout"][nq_arm].get("downside_barrier")
            assert nq_db is not None and nq_db["target_mode"] == "support_breach"

    # Deterministically verify forecast_wave reads holdout[chosen]['downside_barrier'] for both True (h=5) and False (h=21)
    from violet_nas_preview_gen.wave import forecast as wave_forecast_mod

    mocked_bt = {
        "study_id": "mock_bt_db",
        "report_path": str(tmp_path / "mock_report.md"),
        "summary": {
            "study_id": "mock_bt_db",
            "horizons": {
                "1": {
                    "selected_wave_arm": "nq_macro_wave",
                    "development": {"nq_macro_wave": {"accuracy": 0.55, "down_recall": 0.13}},
                    "holdout": {
                        "always_up": {"accuracy": 0.53},
                        "frequency": {"accuracy": 0.53, "brier": 0.249},
                        "nq_macro_wave": {
                            "accuracy": 0.55,
                            "brier": 0.247,
                            "down_recall": 0.11,
                            "downside_barrier": {"roc_auc": 0.80, "brier": 0.12, "baseline_brier": 0.15},
                        },
                    },
                },
                "5": {
                    "selected_wave_arm": "nq_macro_wave",
                    "development": {"nq_macro_wave": {"accuracy": 0.58, "down_recall": 0.08}},
                    "holdout": {
                        "always_up": {"accuracy": 0.55},
                        "frequency": {"accuracy": 0.55, "brier": 0.246},
                        "nq_macro_wave": {
                            "accuracy": 0.59,
                            "brier": 0.240,
                            "down_recall": 0.21,
                            "downside_barrier": {"roc_auc": 0.65, "brier": 0.21, "baseline_brier": 0.23},
                        },
                    },
                },
                "21": {
                    "selected_wave_arm": "nq_macro_wave",
                    "development": {"nq_macro_wave": {"accuracy": 0.62, "down_recall": 0.16}},
                    "holdout": {
                        "always_up": {"accuracy": 0.57},
                        "frequency": {"accuracy": 0.57, "brier": 0.249},
                        "nq_macro_wave": {
                            "accuracy": 0.57,
                            "brier": 0.249,
                            "down_recall": 0.0,
                            "downside_barrier": {"roc_auc": 0.50, "brier": 0.25, "baseline_brier": 0.24},
                        },
                    },
                },
            },
        },
        "event_stats": {},
    }
    monkeypatch.setattr(wave_forecast_mod, "backtest_wave", lambda *_a, **_kw: mocked_bt)
    out_ver = forecast_wave(
        project,
        as_of=str(dates.iloc[-1]),
        sync_first=False,
        run_backtest=True,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=25,
        context_dir=ctx_dir,
    )
    assert out_ver["horizons"]["1"]["barrier_verified"] is True
    assert out_ver["horizons"]["5"]["barrier_verified"] is True
    assert out_ver["horizons"]["21"]["barrier_verified"] is False
    assert out_ver["horizons"]["5"]["barrier_target_mode"] == "support_breach"


def test_review_h3_m6_m8_barrier_verified_none_code_digest_and_tv_lag1_parity(tmp_path, monkeypatch) -> None:
    """Regression tests for Wave-3A findings H3 (unverified when run_backtest=False), M6 (providers digest), and M8 (Lag-1 parity)."""
    from violet_nas_preview_gen import cli
    from violet_nas_preview_gen.wave.render import render_html_chart
    from violet_nas_preview_gen.wave.swings import run_swings

    # M6: wave_code_digest tracks providers/converters.py, ports.py, and calendar.py
    for rel in ("providers/converters.py", "providers/ports.py", "providers/calendar.py"):
        assert rel in backtest._PARENT_MODEL_FILES

    # H3: run_backtest=False sets barrier_verified=None and selective_verified=None (never falsely True)
    market = synthetic_ohlcv(520, seed=983)
    market_path = tmp_path / "continuous.parquet"
    market.to_parquet(market_path, index=False)
    monkeypatch.setattr(cli, "load_market", lambda _proj: market_path)

    ctx_dir = tmp_path / "ctx"
    dates = market["date"]
    _write_synthetic_context(ctx_dir, dates, seed=983)
    pd.DataFrame({"DATE": dates, "BAMLH0A0HYM2": np.full(len(dates), 3.8)}).to_csv(ctx_dir / "hy_oas.csv", index=False)
    for fn, p0 in (("tv_ym.parquet", 35000.0), ("tv_us02y.parquet", 4.2)):
        pd.DataFrame(
            {
                "date": dates,
                "open": np.full(len(dates), p0),
                "high": np.full(len(dates), p0 * 1.01),
                "low": np.full(len(dates), p0 * 0.99),
                "close": np.full(len(dates), p0),
                "volume": np.ones(len(dates)),
                "complete": np.ones(len(dates), dtype=bool),
            }
        ).to_parquet(ctx_dir / fn, index=False)

    proj = Project(tmp_path / "proj_nobt")
    out_nobt = forecast_wave(
        proj,
        as_of=str(dates.iloc[-1]),
        sync_first=False,
        run_backtest=False,
        training_sessions=80,
        calibration_sessions=30,
        holdout_sessions=25,
        context_dir=ctx_dir,
    )
    for h_str in ("1", "5", "21"):
        assert out_nobt["horizons"][h_str]["barrier_verified"] is None
        assert out_nobt["horizons"][h_str]["selective_verified"] is None
        assert out_nobt["horizons"][h_str]["barrier_target_mode"] == "support_breach"

    term = render_terminal_summary(out_nobt)
    md = render_markdown(out_nobt)
    eng, _ = run_swings(market)
    html_out = render_html_chart(out_nobt, market, eng.weekly.completed_weeks_frame(include_live=True))
    assert "未启用回测核验" in term and "未启用回测核验" in md and "未启用回测核验" in html_out
    assert "支撑破位轨" in term and "支撑轨" in md and "支撑轨" in html_out

    # M8: TradingView post-close available_at (22:31Z / next-day 00:15Z) matches local 22:00Z Lag-1 identically
    rng = np.random.default_rng(983)
    n = len(dates)
    ctx_local = tmp_path / "ctx_lag1_local"
    ctx_tv = tmp_path / "ctx_lag1_tv"
    ctx_local.mkdir()
    ctx_tv.mkdir()
    for fname, px0, tv_offset_h in (
        ("tv_ndx.parquet", 16000.0, 22.5),
        ("tv_ndxe.parquet", 7500.0, 24.25),
        ("tv_sox.parquet", 4500.0, 24.25),
    ):
        px = px0 * np.exp(np.cumsum(rng.normal(0.0002, 0.011, n)))
        base_dt = pd.to_datetime(dates, utc=True)
        df_loc = pd.DataFrame(
            {
                "date": dates,
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": np.ones(n),
                "complete": np.ones(n, dtype=bool),
                "available_at": (base_dt + pd.Timedelta(hours=22)).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
            }
        )
        df_tv = df_loc.copy()
        df_tv["available_at"] = (base_dt + pd.Timedelta(hours=tv_offset_h)).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
        df_loc.to_parquet(ctx_local / fname, index=False)
        df_tv.to_parquet(ctx_tv / fname, index=False)

    f_loc = nq_context.build_nq_macro_breadth_features(market, context_dir=ctx_local)
    f_tv = nq_context.build_nq_macro_breadth_features(market, context_dir=ctx_tv)
    for col in ("breadth_eq_cap_ret20_l1", "breadth_eq_cap_accel_l1", "semi_lead_ret20_l1", "semi_lead_z60_l1"):
        np.testing.assert_array_equal(f_loc[col].to_numpy(dtype=float), f_tv[col].to_numpy(dtype=float))


def test_chart_channel_zero_slope_distortion_weekly_live_pivot_and_label_layout() -> None:
    """Verify exact <0.5px channel-to-pivot alignment (linear & log), weekly live 5* rendering, and zero label overlap."""
    import re
    from violet_nas_preview_gen.wave.render import _build_svg_panel, _layout_right_labels, render_html_chart

    # 1) Linear daily 1-3||2 channel with future["21"] present while future_count=8 (regression for 21% slope bug!)
    # True slope = -100 pts/bar; Pivot 0 at idx=10 (31500), Pivot 1 at idx=30 (26600), Pivot 2 at idx=35 (29000), Pivot 3 at idx=45 (25100), now idx=60
    bars_d = []
    for i in range(61):
        px = 28000.0 + 50.0 * np.sin(i / 4.0)
        bars_d.append(
            {"bar_index": 6890 + i, "date": f"2026-10-{i:03d}", "open": px, "high": px + 200, "low": px - 200, "close": px}
        )
    # Exact anchor prices on 1-3||2 with slope = -100/bar:
    # Target rail through Pivot 1 (idx=30, p=26600) & Pivot 3 (idx=45, p=25100) -> at now (idx=60): 23600, at +1: 23500, at +21: 21500
    # Base rail parallel through Pivot 2 (idx=35, p=29000) -> at now (idx=60): 26500, at +1: 26400, at +21: 24400
    daily_wave = {
        "phase_zh": "第 4 浪",
        "invalidation_raw_price": 31500.0,
        "upcoming_time_windows": [{"offset_bars": 7, "tag": "Lucas(29)", "plain_tag": "29日变盘"}],
        "pivots": [
            {"label": "0", "bar_index": 6900, "date": "2026-10-010", "kind": "high", "raw_price": 31500.0},
            {"label": "1", "bar_index": 6920, "date": "2026-10-030", "kind": "low", "raw_price": 26600.0},
            {"label": "2", "bar_index": 6925, "date": "2026-10-035", "kind": "high", "raw_price": 29000.0},
            {"label": "3", "bar_index": 6935, "date": "2026-10-045", "kind": "low", "raw_price": 25100.0},
            {"label": "4*", "bar_index": 6950, "date": "2026-10-060", "kind": "high", "raw_price": 28200.0},
        ],
        "channel": {
            "stage": "1-3||2",
            "direction": -1,
            "log_scale": False,
            "channel_breakdown": 1.1,
            "throw_over": 0.0,
            "start_bar_index": 6900,  # legacy payload starting at Pivot 0 — renderer must clamp up to Pivot 1!
            "now_base_raw": 26500.0,
            "now_target_raw": 23600.0,
            "future": {
                "1": {"base_raw": 26400.0, "target_raw": 23500.0},
                "21": {"base_raw": 24400.0, "target_raw": 21500.0},
            },
        },
    }
    svg_d = _build_svg_panel(
        "daily-svg",
        "日线测试",
        bars_d,
        daily_wave,
        None,
        [{"offset": 0, "q10": 28000, "q50": 28000, "q90": 28000}, {"offset": 5, "q10": 26800, "q50": 28100, "q90": 29500}],
        [{"offset": 0, "price": 28000}, {"offset": 5, "price": 27100}],
        [{"offset": 0, "price": 28000}, {"offset": 5, "price": 29500}],
        future_count=8,
        log_scale=False,
        forecast_horizons=[{"offset": 1, "short_label": "1日", "q10": 27600, "q50": 28050, "q90": 28500}],
        support_stop_price=26500.0,
        target_prefix="1周",
    )
    # Extract the two blue channel lines and the yellow pivot circles
    ch_lines = re.findall(
        r'<line x1="([\d.-]+)" y1="([\d.-]+)" x2="([\d.-]+)" y2="([\d.-]+)" stroke="#38bdf8"',
        svg_d,
    )
    assert len(ch_lines) == 2
    piv_circles = re.findall(r'<circle cx="([\d.-]+)" cy="([\d.-]+)" r="3\.5" fill="#facc15"', svg_d)
    assert len(piv_circles) == 5  # Pivots 0, 1, 2, 3, 4*

    def _y_on_line(line_tuple, x_q: float) -> float:
        x1, y1, x2, y2 = map(float, line_tuple)
        return y1 + ((x_q - x1) / (x2 - x1)) * (y2 - y1)

    p0_x, _p0_y = map(float, piv_circles[0])
    p1_x, p1_y = map(float, piv_circles[1])
    p2_x, p2_y = map(float, piv_circles[2])
    p3_x, p3_y = map(float, piv_circles[3])
    # Channel extends smoothly left past Pivot 0/1 for visual intuition while keeping exact anchor rings & <0.5px pivot alignment!
    assert float(ch_lines[0][0]) < p0_x
    assert abs(_y_on_line(ch_lines[0], p1_x) - p1_y) < 0.5
    assert abs(_y_on_line(ch_lines[0], p3_x) - p3_y) < 0.5
    assert abs(_y_on_line(ch_lines[1], p2_x) - p2_y) < 0.5
    assert 'r="6.2" fill="none" stroke="#38bdf8"' in svg_d
    assert "支撑轨 26,500" in svg_d and "1周主看 27,100" in svg_d and "1周备选 29,500" in svg_d

    # 2) Log-scale weekly 2-4||3 channel + live in-progress week pivot 5* (whose date is start_date, not end_date!)
    bars_w = []
    for i in range(40):
        px = 27000.0 + 300.0 * np.sin(i / 3.0)
        bars_w.append(
            {
                "bar_index": 1400 + i,
                "start_date": f"2026-W{i:02d}-MON",
                "date": f"2026-W{i:02d}-FRI" if i < 39 else "2026-12-23",
                "open": px,
                "high": px + 500,
                "low": px - 500,
                "close": px,
            }
        )
    bars_w[-1]["start_date"] = "2026-12-21"
    # Log channel through Pivot 2 (idx=18, p=27763) & Pivot 4 (idx=34, p=25236), parallel through Pivot 3 (idx=28, p=31945)
    r_step = (25236.0 / 27763.0) ** (1.0 / 16.0)
    b_now_w = 25236.0 * (r_step ** 5)  # idx 39 is +5 from idx 34
    t_now_w = 31945.0 * (r_step ** 11)  # idx 39 is +11 from idx 28
    weekly_wave = {
        "phase_zh": "第 5 浪",
        "invalidation_raw_price": 25236.0,
        "upcoming_time_windows": [],
        "pivots": [
            {"label": "0", "bar_index": 1405, "date": "2026-W05-FRI", "kind": "low", "raw_price": 23664.0},
            {"label": "1", "bar_index": 1412, "date": "2026-W12-FRI", "kind": "high", "raw_price": 31750.0},
            {"label": "2", "bar_index": 1418, "date": "2026-W18-FRI", "kind": "low", "raw_price": 27763.0},
            {"label": "3", "bar_index": 1428, "date": "2026-W28-FRI", "kind": "high", "raw_price": 31945.0},
            {"label": "4", "bar_index": 1434, "date": "2026-W34-FRI", "kind": "low", "raw_price": 25236.0},
            {"label": "5*", "bar_index": 1439, "date": "2026-12-21", "kind": "high", "raw_price": 28342.0},
        ],
        "channel": {
            "stage": "2-4||3",
            "direction": 1,
            "log_scale": True,
            "channel_breakdown": 0.0,
            "throw_over": 0.0,
            "start_bar_index": 1418,
            "now_base_raw": b_now_w,
            "now_target_raw": t_now_w,
            "future": {
                "1": {"base_raw": b_now_w * r_step, "target_raw": t_now_w * r_step},
                "5": {"base_raw": b_now_w * (r_step ** 5), "target_raw": t_now_w * (r_step ** 5)},
            },
        },
    }
    svg_w = _build_svg_panel(
        "weekly-svg",
        "周线测试",
        bars_w,
        weekly_wave,
        None,
        [{"offset": 0, "q10": 28198, "q50": 28198, "q90": 28198}, {"offset": 4.2, "q10": 26094, "q50": 29049, "q90": 30892}],
        [{"offset": 0, "price": 28198}, {"offset": 4.2, "price": 30892}],
        [{"offset": 0, "price": 28198}, {"offset": 4.2, "price": 26094}],
        future_count=6,
        log_scale=True,
        target_prefix="1月",
    )
    ch_w = re.findall(
        r'<line x1="([\d.-]+)" y1="([\d.-]+)" x2="([\d.-]+)" y2="([\d.-]+)" stroke="#38bdf8"',
        svg_w,
    )
    piv_w = re.findall(r'<circle cx="([\d.-]+)" cy="([\d.-]+)" r="3\.5" fill="#facc15"', svg_w)
    assert len(piv_w) == 6  # Live weekly pivot 5* MUST be rendered!
    assert ">5*<" in svg_w
    wp0_x, _wp0_y = map(float, piv_w[0])
    wp2_x, wp2_y = map(float, piv_w[2])
    wp3_x, wp3_y = map(float, piv_w[3])
    wp4_x, wp4_y = map(float, piv_w[4])
    assert float(ch_w[0][0]) < wp0_x  # Extended cleanly left past Pivot 0/2 while preserving exact log rails!
    assert abs(_y_on_line(ch_w[0], wp3_x) - wp3_y) < 0.5  # Target rail hits Pivot 3 on log scale!
    assert abs(_y_on_line(ch_w[1], wp2_x) - wp2_y) < 0.5  # Base rail hits Pivot 2 on log scale!
    assert abs(_y_on_line(ch_w[1], wp4_x) - wp4_y) < 0.5  # Base rail hits Pivot 4 on log scale!

    # 3) Anti-overlap right-margin label layout guarantees >= min_gap separation
    crowded = [
        {"true_y": 150.0, "text": "A", "priority": 5},
        {"true_y": 152.0, "text": "B", "priority": 4},
        {"true_y": 154.0, "text": "C", "priority": 3},
        {"true_y": 156.0, "text": "D", "priority": 2},
    ]
    placed = _layout_right_labels(crowded, min_gap=21.0, y_min=54.0, y_max=380.0)
    ys = [p["draw_y"] for p in placed]
    assert all(ys[i] - ys[i - 1] >= 20.99 for i in range(1, len(ys)))
    assert ys[0] >= 54.0 and ys[-1] <= 380.0
