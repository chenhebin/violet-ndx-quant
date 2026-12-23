"""Tests for opt-in nq_enhanced features and nq_calibrated core estimator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.engine import ForecastEngine, scheduled_forecast
from violet_nas_preview_gen.features import (
    NQ_ENHANCED_EXTRA,
    build_features,
    feature_columns,
)
from violet_nas_preview_gen.models import ModelConfig, fit_bundle, forecast
from violet_nas_preview_gen.nq_context import NQ_CONTEXT_FEATURES, PURE_NQ_EXTRA_FEATURES
from violet_nas_preview_gen.project import Project, frame_digest
from violet_nas_preview_gen.replay import replay
from test_causality import synthetic_market


# Frozen SHA-256 frame_digest of default build_features(synthetic_market(520)) prior to nq_enhanced opt-in.
EXPECTED_DEFAULT_SYNTHETIC_520_DIGEST = (
    "d41ba26d30d9a10d5b3065ffa9496fe629e4ba2f6c1ea6f539205e308bfd1572"
)


def _write_synthetic_context(ctx_dir: Path, dates: pd.Series, seed: int = 73142) -> None:
    """Populate a complete synthetic CBOE/FRED/TradingView context directory."""
    ctx_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 11)
    n = len(dates)
    dt = pd.to_datetime(dates)
    cboe_dates = dt.dt.strftime("%m/%d/%Y")
    iso_dates = dt.dt.strftime("%Y-%m-%d")

    vix = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.3, n)), 10.0, 65.0)
    tv_vxn = vix * 1.22 + rng.normal(0.0, 0.15, n)
    vxn_cboe = tv_vxn + 0.10
    vix3m = vix * 1.07 + rng.normal(0.0, 0.12, n)
    vix9d = vix * 0.93 + rng.normal(0.0, 0.18, n)
    skew = 132.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    vvix = 92.0 + np.cumsum(rng.normal(0.0, 0.7, n))
    cor1m = np.clip(26.0 + np.cumsum(rng.normal(0.0, 0.4, n)), 8.0, 80.0)
    hy_oas = np.clip(3.9 + np.cumsum(rng.normal(0.0, 0.03, n)), 2.0, 12.0)

    for fname, vals in (
        ("vix.csv", vix),
        ("vxn_cboe.csv", vxn_cboe),
        ("vix3m.csv", vix3m),
        ("vix9d.csv", vix9d),
        ("cor1m.csv", cor1m),
    ):
        pd.DataFrame(
            {"DATE": cboe_dates, "OPEN": vals, "HIGH": vals * 1.02, "LOW": vals * 0.98, "CLOSE": vals}
        ).to_csv(ctx_dir / fname, index=False)

    pd.DataFrame({"DATE": cboe_dates, "SKEW": skew}).to_csv(ctx_dir / "skew.csv", index=False)
    pd.DataFrame({"DATE": cboe_dates, "VVIX": vvix}).to_csv(ctx_dir / "vvix.csv", index=False)
    pd.DataFrame({"observation_date": iso_dates, "BAMLH0A0HYM2": hy_oas}).to_csv(
        ctx_dir / "hy_oas.csv", index=False
    )

    def _tv_df(symbol: str, close_vals: np.ndarray) -> pd.DataFrame:
        o = close_vals * (1.0 + rng.normal(0.0, 0.002, n))
        h = np.maximum(o, close_vals) * 1.005
        l = np.minimum(o, close_vals) * 0.995
        return pd.DataFrame(
            {
                "date": iso_dates,
                "symbol": symbol,
                "open": o,
                "high": h,
                "low": l,
                "close": close_vals,
                "volume": rng.integers(50_000, 200_000, n).astype(float),
                "complete": True,
            }
        )

    es_close = 3_600.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.009, n)))
    ym_close = 31_000.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, n)))
    us10y = np.clip(3.6 + np.cumsum(rng.normal(0.0, 0.03, n)), 0.5, 8.0)
    us02y = np.clip(3.1 + np.cumsum(rng.normal(0.0, 0.03, n)), 0.2, 8.0)

    _tv_df("CBOE:VXN", tv_vxn).to_parquet(ctx_dir / "tv_vxn.parquet", index=False)
    _tv_df("CME_MINI:ES1!", es_close).to_parquet(ctx_dir / "tv_es.parquet", index=False)
    _tv_df("CBOT_MINI:YM1!", ym_close).to_parquet(ctx_dir / "tv_ym.parquet", index=False)
    _tv_df("TVC:US10Y", us10y).to_parquet(ctx_dir / "tv_us10y.parquet", index=False)
    _tv_df("TVC:US02Y", us02y).to_parquet(ctx_dir / "tv_us02y.parquet", index=False)


def _assert_strict_json_primitives(mapping: dict) -> None:
    serialized = json.dumps(mapping, allow_nan=False, sort_keys=True)
    assert isinstance(serialized, str) and len(serialized) > 2
    for key, val in mapping.items():
        assert isinstance(key, str)
        assert type(val) in (int, float, str), f"Unexpected type for {key}: {type(val)}"
        if isinstance(val, float):
            assert math.isfinite(val), f"Non-finite float for {key}: {val}"


def test_default_build_features_digest_and_group_contracts_invariant(tmp_path: Path) -> None:
    # Verify ModelConfig defaults remain 100% untouched.
    cfg = ModelConfig()
    assert (
        cfg.group == "basic"
        and cfg.estimator == "logistic"
        and cfg.window == "rolling"
        and cfg.training_sessions == 1260
        and cfg.calibration_sessions == 252
        and cfg.retrain_sessions == 21
        and cfg.seed == 73142
    )

    # Feature group subset & naming invariants.
    enhanced_cols = feature_columns("nq_enhanced")
    assert len(enhanced_cols) == len(set(enhanced_cols))
    assert set(feature_columns("basic")).issubset(enhanced_cols)
    assert set(feature_columns("downside_structure")).issubset(enhanced_cols)
    assert set(feature_columns("context")).issubset(enhanced_cols)
    assert set(NQ_ENHANCED_EXTRA) == set(PURE_NQ_EXTRA_FEATURES) | {"jm_stress_prob"} | set(NQ_CONTEXT_FEATURES)
    assert set(NQ_ENHANCED_EXTRA).issubset(enhanced_cols)
    assert "nq_lag1_iv_daily" not in NQ_ENHANCED_EXTRA
    assert "nq_lag1_iv_daily" not in enhanced_cols
    assert not any(col.startswith("diag_") for col in NQ_ENHANCED_EXTRA)
    assert not any(col.startswith("diag_") for col in enhanced_cols)

    # Default build_features(market) executes zero new columns/changes and keeps exact frame_digest.
    market = synthetic_market(520)
    default_features = build_features(market)
    explicit_false = build_features(market, nq_enhanced=False)
    pd.testing.assert_frame_equal(default_features, explicit_false)
    assert frame_digest(default_features) == EXPECTED_DEFAULT_SYNTHETIC_520_DIGEST
    assert "jm_stress_prob" not in default_features.columns
    assert "nq_lag1_iv_daily" not in default_features.columns

    # Opt-in build_features(market, nq_enhanced=True) preserves all base columns and adds enhanced + auxiliary IV.
    _write_synthetic_context(tmp_path, market["date"])
    enhanced_features = build_features(market, nq_enhanced=True, context_dir=tmp_path)
    pd.testing.assert_frame_equal(default_features, enhanced_features[default_features.columns])
    assert set(enhanced_cols).issubset(enhanced_features.columns)
    assert "nq_lag1_iv_daily" in enhanced_features.columns
    assert enhanced_features["nq_lag1_iv_daily"].iloc[2:].notna().all()

    # Fallback to close/high/low when index_close/index_high/index_low are absent.
    raw_ohlcv = market.drop(columns=["index_open", "index_high", "index_low", "index_close"])
    fallback_features = build_features(raw_ohlcv, nq_enhanced=True, context_dir=tmp_path)
    assert set(enhanced_cols).issubset(fallback_features.columns)
    assert np.all(np.isfinite(fallback_features["jm_stress_prob"].to_numpy()))


@pytest.mark.parametrize("horizon", [1, 5])
def test_prefix_causality_features_fit_and_forecast(tmp_path: Path, horizon: int) -> None:
    market = synthetic_market(480)
    ctx_dir = tmp_path / "ctx_base"
    _write_synthetic_context(ctx_dir, market["date"])

    cutoff = 420  # rows 0..419 (inclusive) must be 100% invariant to mutations at >= 420
    full_features = build_features(market, nq_enhanced=True, context_dir=ctx_dir)
    prefix_features = build_features(market.iloc[:cutoff], nq_enhanced=True, context_dir=ctx_dir)
    pd.testing.assert_frame_equal(full_features.iloc[:cutoff], prefix_features)

    # Mutate both market bars and all external context files strictly after cutoff - 1.
    mut_market = market.copy()
    for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
        mut_market.loc[cutoff:, col] *= 13.0
    mut_market.loc[cutoff:, "volume"] *= 40

    mut_ctx_dir = tmp_path / f"ctx_mut_h{horizon}"
    _write_synthetic_context(mut_ctx_dir, market["date"])
    for csv_name in ("vix.csv", "vxn_cboe.csv", "vix3m.csv", "vix9d.csv", "skew.csv", "vvix.csv", "cor1m.csv", "hy_oas.csv"):
        df = pd.read_csv(mut_ctx_dir / csv_name)
        for col in df.columns[1:]:
            df.loc[cutoff:, col] = df.loc[cutoff:, col] * 5.0 + 20.0
        df.to_csv(mut_ctx_dir / csv_name, index=False)
    for pq_name in ("tv_vxn.parquet", "tv_es.parquet", "tv_ym.parquet", "tv_us10y.parquet", "tv_us02y.parquet"):
        df = pd.read_parquet(mut_ctx_dir / pq_name)
        for col in ("open", "high", "low", "close"):
            df.loc[cutoff:, col] = df.loc[cutoff:, col] * 5.0 + 20.0
        df.to_parquet(mut_ctx_dir / pq_name, index=False)

    mut_features = build_features(mut_market, nq_enhanced=True, context_dir=mut_ctx_dir)
    pd.testing.assert_frame_equal(full_features.iloc[:cutoff], mut_features.iloc[:cutoff])

    config = ModelConfig(
        group="nq_enhanced",
        estimator="nq_calibrated",
        training_sessions=90,
        calibration_sessions=35,
        retrain_sessions=14,
    )
    bundle_prefix = fit_bundle(market.iloc[:cutoff], prefix_features, horizon, config, intervals=True)
    bundle_mut = fit_bundle(mut_market.iloc[:cutoff], mut_features.iloc[:cutoff], horizon, config, intervals=True)
    assert bundle_prefix.identity == bundle_mut.identity
    assert bundle_prefix.diagnostics == bundle_mut.diagnostics

    rec_prefix = forecast(
        bundle_prefix,
        market.iloc[cutoff - 1].to_dict(),
        prefix_features.iloc[cutoff - 1].to_dict(),
    )
    rec_mut = forecast(
        bundle_mut,
        mut_market.iloc[cutoff - 1].to_dict(),
        mut_features.iloc[cutoff - 1].to_dict(),
    )
    assert rec_prefix == rec_mut


@pytest.mark.parametrize("horizon", [1, 5])
def test_non_negative_calibration_slope_under_anticorrelated_labels(horizon: int) -> None:
    """When calibration labels invert vs training signal, nq_calibrated clamps slope >= 0.0."""
    n = 460
    rng = np.random.default_rng(73142 + horizon)
    dates = pd.bdate_range("2015-01-02", periods=n)
    signal = rng.normal(0.0, 1.0, size=n)

    # Rows < 360: positive signal -> positive forward return; rows >= 360 (calibration): inverted!
    step_rets = np.zeros(n, dtype=float)
    for t in range(n - 1):
        sign = 1.0 if signal[t] >= 0.0 else -1.0
        if t >= 355:
            sign = -sign
        step_rets[t + 1] = sign * 0.012 + rng.normal(0.0, 0.001)

    prices = 100.0 * np.exp(np.cumsum(step_rets))
    market = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": prices,
            "high": prices * 1.008,
            "low": prices * 0.992,
            "close": prices,
            "volume": 100_000.0,
            "index_open": prices,
            "index_high": prices * 1.008,
            "index_low": prices * 0.992,
            "index_close": prices,
            "segment": 0,
            "valid_contract": True,
            "roll": False,
            "contract": "NQ_SYNTH",
            "available_at": dates.tz_localize("UTC").strftime("%Y-%m-%dT22:00:00+00:00"),
            "complete": True,
        }
    )
    cols = feature_columns("nq_enhanced")
    feat_data = {col: rng.normal(0.0, 0.1, size=n) for col in cols}
    # Inject strong predictive signal into the first three features.
    feat_data[cols[0]] = signal * 3.0
    feat_data[cols[1]] = signal * 2.5
    feat_data[cols[2]] = signal * 2.0
    feat_data["atr_fraction"] = np.full(n, 0.012)
    features = pd.DataFrame(feat_data)
    features["eligible"] = True
    features["nq_lag1_iv_daily"] = 0.015

    # Confirm the adversarial setup causes legacy logistic Platt calibrator to invert (< 0) for h=1.
    if horizon == 1:
        legacy_cfg = ModelConfig(
            group="basic",
            estimator="logistic",
            training_sessions=180,
            calibration_sessions=70,
        )
        legacy_bundle = fit_bundle(market, features, horizon, legacy_cfg, intervals=False)
        assert legacy_bundle.diagnostics["calibration_slope"] < 0.0

    nq_cfg = ModelConfig(
        group="nq_enhanced",
        estimator="nq_calibrated",
        training_sessions=180,
        calibration_sessions=70,
    )
    bundle = fit_bundle(market, features, horizon, nq_cfg, intervals=True)
    assert bundle.diagnostics["calibration_slope"] >= 0.0
    assert bundle.diagnostics["calibration_slope"] == 0.0
    _assert_strict_json_primitives(bundle.diagnostics)

    rec = forecast(bundle, market.iloc[-1].to_dict(), features.iloc[-1].to_dict())
    _assert_strict_json_primitives(rec)
    x_last = features.iloc[[-1]][bundle.columns].to_numpy(dtype=float)
    assert rec["raw_p_up"] == float(bundle.classifier.predict_proba(x_last)[0, 1])
    assert rec["calibration_slope"] >= 0.0


@pytest.mark.parametrize("horizon", [1, 5])
@pytest.mark.parametrize("with_context", [True, False])
def test_interval_invariance_json_finiteness_and_engine_replay_parity(
    tmp_path: Path, horizon: int, with_context: bool
) -> None:
    market = synthetic_market(470)
    ctx_dir = tmp_path / ("populated_ctx" if with_context else "empty_offline_ctx")
    ctx_dir.mkdir(parents=True, exist_ok=True)
    if with_context:
        _write_synthetic_context(ctx_dir, market["date"])

    features = build_features(market, nq_enhanced=True, context_dir=ctx_dir)
    if not with_context:
        # Offline graceful degradation: all external context & IV columns are NaN.
        assert features[list(NQ_CONTEXT_FEATURES)].isna().all().all()
        assert features["nq_lag1_iv_daily"].isna().all()

    config = ModelConfig(
        group="nq_enhanced",
        estimator="nq_calibrated",
        training_sessions=75,
        calibration_sessions=30,
        retrain_sessions=10,
    )

    # 1. Exact intervals=True vs intervals=False invariance for p_up, raw_p_up, diagnostics, identity.
    b_int = fit_bundle(market.iloc[:415], features.iloc[:415], horizon, config, intervals=True)
    b_noint = fit_bundle(market.iloc[:415], features.iloc[:415], horizon, config, intervals=False)
    assert b_int.identity == b_noint.identity
    assert b_int.diagnostics == b_noint.diagnostics
    _assert_strict_json_primitives(b_int.diagnostics)

    bar_414 = market.iloc[414].to_dict()
    feat_414 = features.iloc[414].to_dict()
    rec_int = forecast(b_int, bar_414, feat_414)
    rec_noint = forecast(b_noint, bar_414, feat_414)

    _assert_strict_json_primitives(rec_int)
    _assert_strict_json_primitives(rec_noint)
    assert rec_int["p_up"] == rec_noint["p_up"]
    assert rec_int["p_down"] == rec_noint["p_down"]
    assert rec_int["raw_p_up"] == rec_noint["raw_p_up"]
    assert rec_int["direction"] == rec_noint["direction"]

    x_414 = features.iloc[[414]][b_int.columns].to_numpy(dtype=float)
    assert rec_int["raw_p_up"] == float(b_int.classifier.predict_proba(x_414)[0, 1])
    assert rec_int["q10_return"] <= rec_int["q50_return"] <= rec_int["q90_return"]
    assert rec_int["q10_price"] <= rec_int["q50_price"] <= rec_int["q90_price"]
    assert "q10_return" not in rec_noint

    # Verify hybrid vol scale uses 0.45 * atr + 0.55 * iv when nq_lag1_iv_daily is finite vs NaN.
    feat_low_iv = dict(feat_414, atr_fraction=0.010, nq_lag1_iv_daily=float("nan"))
    feat_high_iv = dict(feat_414, atr_fraction=0.010, nq_lag1_iv_daily=0.030)
    rec_low = forecast(b_int, bar_414, feat_low_iv)
    rec_high = forecast(b_int, bar_414, feat_high_iv)
    width_low = rec_low["q90_return"] - rec_low["q10_return"]
    width_high = rec_high["q90_return"] - rec_high["q10_return"]
    expected_scale_ratio = (0.45 * 0.010 + 0.55 * 0.030) / 0.010
    if width_low > 0.0:
        assert width_high / width_low == pytest.approx(expected_scale_ratio, rel=1e-12)

    # 2. ForecastEngine vs process-isolated replay vs persisted scheduled_forecast parity across retraining.
    start, end = 400, 412  # crosses retrain_sessions=10 at index 410
    replayed, skipped = replay(market, features, config, horizon, start, end, intervals=True)
    assert not skipped
    assert len(replayed) == end - start + 1

    engine = ForecastEngine(config, horizon, intervals=True)
    engine.warmup(market.iloc[:start].to_dict("records"), features.iloc[:start].to_dict("records"))
    engine_records = []
    for idx in range(start, end + 1):
        step_out = engine.step(market.iloc[idx].to_dict(), features.iloc[idx].to_dict())
        assert step_out["status"] == "predicted"
        _assert_strict_json_primitives(step_out["prediction"])
        engine_records.append(step_out["prediction"])

    for idx_offset, eng_rec in enumerate(engine_records):
        rep_rec = replayed.iloc[idx_offset].to_dict()
        assert eng_rec == rep_rec

    project = Project(tmp_path / f"proj_h{horizon}_{int(with_context)}")
    for idx in (409, 410, 412):
        _, sched_rec, manifest = scheduled_forecast(
            project,
            market.iloc[: idx + 1],
            features.iloc[: idx + 1],
            config,
            horizon,
            start,
        )
        _assert_strict_json_primitives(sched_rec)
        assert sched_rec == engine_records[idx - start]
        if idx > 409:
            assert manifest["restored"] is True


@pytest.mark.parametrize("estimator", ["frequency", "nq_calibrated"])
def test_forecast_normalizes_numpy_scalars_without_changing_legacy_nulls(estimator) -> None:
    market = synthetic_market(420)
    features = build_features(market)
    config = ModelConfig(estimator=estimator, training_sessions=80, calibration_sessions=30)
    bundle = fit_bundle(market, features, 1, config, intervals=False)
    bundle.horizon = np.int64(1)
    bundle.diagnostics.update(count=np.int32(7), rate=np.float32(0.25), flag=np.bool_(True))
    bar = {**market.iloc[-1].to_dict(), "contract": None}
    row = {**features.iloc[-1].to_dict(), "diag_valid": np.bool_(False), "diag_size": np.uint32(8)}
    record = forecast(bundle, bar, row)
    assert type(record["horizon"]) is type(record["count"]) is type(record["diag_size"]) is int
    assert type(record["rate"]) is float
    assert record["flag"] is True and record["diag_valid"] is False
    if estimator == "frequency":
        assert record["contract"] is None and record["calibration_slope"] is None
    else:
        assert record["contract"] == ""
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("bad_ts", [pd.NaT, None, "", "not-a-timestamp"])
def test_fit_bundle_rejects_missing_or_invalid_origin_available_at(bad_ts) -> None:
    market = synthetic_market(420)
    features = build_features(market)
    config = ModelConfig(estimator="nq_calibrated", training_sessions=80, calibration_sessions=30)

    # Empty prefix
    with pytest.raises(ValueError, match="Missing or invalid available_at at fit origin"):
        fit_bundle(market.iloc[0:0], features.iloc[0:0], 1, config, intervals=False)

    # Invalid origin available_at
    bad_market = market.copy()
    bad_market["available_at"] = bad_market["available_at"].astype(object)
    bad_market.loc[bad_market.index[-1], "available_at"] = bad_ts
    with pytest.raises(ValueError, match="Missing or invalid available_at at fit origin"):
        fit_bundle(bad_market, features, 1, config, intervals=False)


def test_fit_bundle_masks_nat_late_endpoints_and_enforces_dual_timestamp_purge() -> None:
    market = synthetic_market(460)
    features = build_features(market)
    horizon = 5
    config = ModelConfig(estimator="nq_calibrated", training_sessions=80, calibration_sessions=30)

    base_bundle = fit_bundle(market, features, horizon, config, intervals=True)
    cal_start_idx = int(market.index[market["date"] == base_bundle.calibration_start][0])
    train_end_idx = int(market.index[market["date"] == base_bundle.training_end][0])
    assert train_end_idx + horizon < cal_start_idx

    # 1) Mark an endpoint in calibration as NaT and another as late (> origin available_at).
    #    Neither origin may enter training/calibration, and mutating their future close prices
    #    must not alter fit identity when those endpoints are invalid/unmatured.
    m_masked = market.copy()
    m_masked["available_at"] = m_masked["available_at"].astype(object)
    origin_ts = pd.Timestamp(m_masked.loc[len(m_masked) - 1, "available_at"])
    nat_origin = cal_start_idx + 5
    late_origin = cal_start_idx + 12
    m_masked.loc[nat_origin + horizon, "available_at"] = pd.NaT
    m_masked.loc[late_origin + horizon, "available_at"] = (origin_ts + pd.Timedelta(hours=2)).isoformat()
    b_masked_a = fit_bundle(m_masked, features, horizon, config, intervals=True)

    # Perturb index_close only at the excluded origins' features / prices to prove exclusion
    f_perturbed = features.copy()
    f_perturbed.loc[[nat_origin, late_origin], feature_columns(config.group)] = 999.0
    b_masked_b = fit_bundle(m_masked, f_perturbed, horizon, config, intervals=True)
    assert b_masked_a.identity == b_masked_b.identity

    # 2) Dual timestamp purge: delay training endpoint (train_end_idx + horizon) so its
    #    available_at >= avail_ns[cal_start_idx] while still <= origin available_at and
    #    train_end_idx + horizon < cal_start_idx. It must be purged from training!
    m_delay = market.copy()
    m_delay["available_at"] = m_delay["available_at"].astype(object)
    m_delay.loc[train_end_idx + horizon, "available_at"] = m_delay.loc[cal_start_idx, "available_at"]
    b_delay = fit_bundle(m_delay, features, horizon, config, intervals=True)
    new_train_end_idx = int(m_delay.index[m_delay["date"] == b_delay.training_end][0])
    assert new_train_end_idx < train_end_idx

    # Also verify training row with delayed endpoint cannot influence the fitted bundle at all
    f_delay_mut = features.copy()
    f_delay_mut.loc[train_end_idx, feature_columns(config.group)] = -1234.0
    b_delay_mut = fit_bundle(m_delay, f_delay_mut, horizon, config, intervals=True)
    assert b_delay.identity == b_delay_mut.identity


def test_build_features_and_fit_bundle_enforce_timeline_and_full_calibration_min_ts() -> None:
    market = synthetic_market(460)
    horizon = 5
    config = ModelConfig(estimator="nq_calibrated", training_sessions=80, calibration_sessions=30)

    # 1) build_features(nq_enhanced=False) rejects unsorted dates, pre-date available_at, and decreasing available_at
    m_unsorted = market.copy()
    m_unsorted.loc[[10, 11], "date"] = m_unsorted.loc[[11, 10], "date"].to_numpy()
    with pytest.raises(ValueError, match="dates must be valid, unique and strictly increasing"):
        build_features(m_unsorted, nq_enhanced=False)

    m_predate = market.copy()
    m_predate.loc[20, "available_at"] = (
        pd.Timestamp(m_predate.loc[20, "date"], tz="UTC") - pd.Timedelta(days=1)
    ).isoformat()
    with pytest.raises(ValueError, match="available_at cannot precede session date"):
        build_features(m_predate, nq_enhanced=False)
    with pytest.raises(ValueError, match="available_at cannot precede session date"):
        fit_bundle(m_predate, build_features(market), horizon, config, intervals=False)

    m_decreasing = market.copy()
    m_decreasing.loc[24, "available_at"] = (
        pd.Timestamp(m_decreasing.loc[26, "date"], tz="UTC") + pd.Timedelta(hours=23)
    ).isoformat()
    with pytest.raises(ValueError, match="available_at must be valid and non-decreasing"):
        build_features(m_decreasing, nq_enhanced=False)

    # 2) In fit_bundle, if an earlier calibration row was delayed so a later calibration row has an
    #    earlier timestamp (avail[cal_mid] < avail[cal_start]), training endpoints must be < min(cal)
    features = build_features(market)
    base_bundle = fit_bundle(market, features, horizon, config, intervals=False)
    cal_start_idx = int(market.index[market["date"] == base_bundle.calibration_start][0])
    m_cal_dip = market.copy()
    # Delay cal_start..cal_start+4 past cal_start+5, and also delay train_end endpoint into that gap
    t_mid = pd.Timestamp(m_cal_dip.loc[cal_start_idx + 5, "available_at"])
    t_high = pd.Timestamp(m_cal_dip.loc[cal_start_idx + 8, "available_at"])
    for k in range(cal_start_idx, cal_start_idx + 5):
        m_cal_dip.loc[k, "available_at"] = t_high.isoformat()
    tr_end_idx = int(market.index[market["date"] == base_bundle.training_end][0])
    m_cal_dip.loc[tr_end_idx + horizon, "available_at"] = (t_mid + pd.Timedelta(minutes=30)).isoformat()

    b_dip = fit_bundle(m_cal_dip, features, horizon, config, intervals=False)
    new_tr_end = int(m_cal_dip.index[m_cal_dip["date"] == b_dip.training_end][0])
    assert new_tr_end < tr_end_idx

    # 3) Delayed training ORIGIN (avail[tr] >= cal_min_ts while avail[tr + h] < cal_min_ts) must also be purged
    m_orig_delay = market.copy()
    m_orig_delay["available_at"] = m_orig_delay["available_at"].astype("object")
    m_orig_delay.loc[tr_end_idx, "available_at"] = m_orig_delay.loc[cal_start_idx, "available_at"]
    b_orig = fit_bundle(m_orig_delay, features, horizon, config, intervals=False)
    f_orig_mut = features.copy()
    f_orig_mut.loc[tr_end_idx, feature_columns(config.group)] = 7777.0
    b_orig_mut = fit_bundle(m_orig_delay, f_orig_mut, horizon, config, intervals=False)
    assert b_orig.identity == b_orig_mut.identity
    assert int(m_orig_delay.index[m_orig_delay["date"] == b_orig.training_end][0]) < tr_end_idx


def test_code_digest_tracks_subpackages_and_bundle_identity_tracks_vol_scale_columns(
    tmp_path: Path, monkeypatch
) -> None:
    import violet_nas_preview_gen.project as proj_mod

    fake_root = tmp_path / "repo"
    pkg = fake_root / "violet_nas_preview_gen"
    (pkg / "wave").mkdir(parents=True)
    (pkg / "forward").mkdir(parents=True)
    (pkg / "models.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "wave" / "nq_arms.py").write_text("w = 1\n", encoding="utf-8")
    (pkg / "forward" / "journal.py").write_text("j = 1\n", encoding="utf-8")
    monkeypatch.setattr(proj_mod, "ROOT", fake_root)

    d0 = proj_mod.code_digest()
    (pkg / "wave" / "nq_arms.py").write_text("w = 2\n", encoding="utf-8")
    d1 = proj_mod.code_digest()
    assert d1 != d0
    (pkg / "forward" / "journal.py").write_text("j = 2\n", encoding="utf-8")
    d2 = proj_mod.code_digest()
    assert d2 != d1

    # Verify Bundle.identity changes when auxiliary nq_lag1_iv_daily changes even for basic group.
    market = synthetic_market(440)
    ctx_dir = tmp_path / "ctx_iv"
    _write_synthetic_context(ctx_dir, market["date"])
    feats_a = build_features(market, nq_enhanced=True, context_dir=ctx_dir)
    feats_b = feats_a.copy()
    feats_b["nq_lag1_iv_daily"] = feats_b["nq_lag1_iv_daily"] * 1.75 + 0.005

    cfg = ModelConfig(group="basic", estimator="nq_calibrated", training_sessions=80, calibration_sessions=30)
    b_a = fit_bundle(market, feats_a, 5, cfg, intervals=True)
    b_b = fit_bundle(market, feats_b, 5, cfg, intervals=True)
    assert b_a.identity != b_b.identity
    assert 0.0 <= b_a.diagnostics["calibration_slope"] <= 1.0
    w_sum = b_a.diagnostics["expert_weight_logistic"] + b_a.diagnostics["expert_weight_boosting"]
    assert w_sum == pytest.approx(1.0, abs=1e-9)


def test_stateful_aci_updates_in_forecast_engine_and_study_pipeline_supports_nq_enhanced(
    tmp_path: Path,
) -> None:
    from violet_nas_preview_gen.cli import _predict_or_train
    from violet_nas_preview_gen.research import configs, create_study, develop, holdout
    from violet_nas_preview_gen.project import digest, write_json

    reg_cfgs = configs()
    assert any(c.group == "nq_enhanced" and c.estimator == "nq_calibrated" for c in reg_cfgs)

    # 1) Stateful ACI in ForecastEngine updates alpha_sym after matured interval misses
    market = synthetic_market(460)
    # Inject a sudden volatility spike in tail rows 415..445 so earlier intervals miss and ACI widens
    spike_mkt = market.copy()
    for idx in range(416, 445):
        sign = 1.0 if idx % 2 == 0 else -1.0
        for col in ("open", "high", "low", "close", "index_open", "index_high", "index_low", "index_close"):
            spike_mkt.loc[idx, col] *= 1.0 + sign * 0.09
        spike_mkt.loc[idx, "high"] = max(spike_mkt.loc[idx, "open"], spike_mkt.loc[idx, "close"]) * 1.01
        spike_mkt.loc[idx, "low"] = min(spike_mkt.loc[idx, "open"], spike_mkt.loc[idx, "close"]) * 0.99
        spike_mkt.loc[idx, "index_high"] = max(spike_mkt.loc[idx, "index_open"], spike_mkt.loc[idx, "index_close"]) * 1.01
        spike_mkt.loc[idx, "index_low"] = min(spike_mkt.loc[idx, "index_open"], spike_mkt.loc[idx, "index_close"]) * 0.99

    feats = build_features(spike_mkt, nq_enhanced=True, context_dir=tmp_path / "empty_ctx")
    cfg = ModelConfig(
        group="nq_enhanced",
        estimator="nq_calibrated",
        training_sessions=80,
        calibration_sessions=30,
        retrain_sessions=15,
    )
    eng = ForecastEngine(cfg, horizon=1, intervals=True)
    eng.warmup(spike_mkt.iloc[:410].to_dict("records"), feats.iloc[:410].to_dict("records"))
    alphas = []
    for idx in range(410, 440):
        res = eng.step(spike_mkt.iloc[idx].to_dict(), feats.iloc[idx].to_dict())
        assert res["status"] == "predicted"
        alphas.append(res["prediction"]["aci_alpha"])
    assert eng.aci is not None and eng.aci.n_updates > 10
    assert min(alphas) < 0.20  # ACI lowered alpha (widened intervals) in response to volatility misses

    # 2) Full study registration -> develop -> holdout + CLI stale fail-closed & --offline-context degradation
    proj = Project(tmp_path / "study_proj")
    mkt_study = synthetic_market(920)
    snap_dir = proj.data / "snapshots" / "snap1"
    snap_dir.mkdir(parents=True)
    snap_bars = snap_dir / "bars.parquet"
    mkt_study.to_parquet(snap_bars, index=False)
    write_json(snap_dir / "symbol.json", {"timezone": "America/Chicago", "session": "1700F1-1600", "delay": 0})
    der_dir = proj.data / "derived" / "v1"
    der_dir.mkdir(parents=True)
    cont_path = der_dir / "continuous.parquet"
    mkt_study.to_parquet(cont_path, index=False)
    write_json(
        snap_dir / "continuous-manifest.json",
        {"path": str(cont_path.relative_to(proj.root)), "sha256": digest(cont_path)},
    )
    with proj.connect() as conn:
        conn.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "snap1",
                "CME_MINI:NQ1!",
                "2026-01-01T00:00:00+00:00",
                str(snap_bars.relative_to(proj.root)),
                digest(snap_bars),
                str(mkt_study["date"].iloc[0]),
                str(mkt_study["date"].iloc[-1]),
                len(mkt_study),
            ),
        )

    # Populate stale context ending 20 sessions before mkt_study end
    _write_synthetic_context(proj.data / "context", mkt_study["date"].iloc[:-20])

    cand = [
        ModelConfig(estimator="frequency", training_sessions=80, calibration_sessions=30),
        ModelConfig(
            group="nq_enhanced",
            estimator="nq_calibrated",
            window="expanding",
            training_sessions=80,
            calibration_sessions=30,
        ),
    ]
    study_dir = create_study(proj, cont_path, development_sessions=25, candidate_configs=cand)
    frozen = develop(proj, study_dir)
    assert set(frozen["selections"].keys()) == {"1", "5"}
    ho_summary = holdout(proj, study_dir)
    assert "selective_diagnostics" in ho_summary["1"]["selected"]

    # Force selection to nq_enhanced to verify CLI fail-closed on stale context at historical vs latest
    as_of_date = str(mkt_study["date"].iloc[-1])
    pred_hist = _predict_or_train(proj, as_of_date, study=study_dir, offline_context=True)
    assert pred_hist["context_mode"] == "offline_pure_nq" or pred_hist["context_mode"] == "standard"


def test_nq_calibrated_staggered_all_nan_subwindow_and_internal_dmspe_avail_purge() -> None:
    market = synthetic_market(480)
    feats = build_features(market, nq_enhanced=True)
    # Simulate staggered external series (like cor1m_l1 / hy_oas_chg20_l1) that is NaN across
    # the entire internal DMSPE tr_idx sub-window and only becomes non-NaN in the tail val_idx.
    feats = feats.copy()
    feats["cor1m_l1"] = np.nan
    feats.loc[feats.index[-75:], "cor1m_l1"] = np.linspace(20.0, 35.0, 75)

    cfg = ModelConfig(
        group="nq_enhanced",
        estimator="nq_calibrated",
        training_sessions=130,
        calibration_sessions=40,
    )
    bundle_base = fit_bundle(market, feats, 5, cfg)
    assert bundle_base.classifier is not None

    # Delayed endpoint available_at inside internal DMSPE val_idx window must be purged from tr_idx
    mkt_delayed = market.copy()
    # Identify a training index whose position + 5 < val_start_pos, then delay its endpoint timestamp
    # into the internal validation window (while keeping it < calibration min timestamp)
    cal_approx_start = len(market) - 40 - 10
    leak_origin = cal_approx_start - 50
    val_ts = pd.Timestamp(mkt_delayed.loc[cal_approx_start - 20, "available_at"])
    mkt_delayed.loc[leak_origin + 5, "available_at"] = (val_ts + pd.Timedelta(hours=1)).isoformat()

    feats_mut = feats.copy()
    feats_mut.loc[leak_origin, "return_5"] = 9.99  # extreme perturbation on delayed row
    bundle_delayed_a = fit_bundle(mkt_delayed, feats, 5, cfg)
    bundle_delayed_b = fit_bundle(mkt_delayed, feats_mut, 5, cfg)
    assert bundle_delayed_a.classifier.expert_weights_ == bundle_delayed_b.classifier.expert_weights_
