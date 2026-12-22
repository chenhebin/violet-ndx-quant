"""Regression tests for causal downside research and unchanged scoring semantics."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.engine import scheduled_forecast
from violet_nas_preview_gen.evaluation import direction_diagnostics
from violet_nas_preview_gen.features import (
    Pivot,
    build_features,
    feature_columns,
    weakening_structure,
)
from violet_nas_preview_gen.models import ModelConfig, fit_bundle, forecast
from violet_nas_preview_gen.optimization import (
    experiment_configs,
    paired_uncertainty,
    passes_gates,
)
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.replay import replay
from test_causality import synthetic_market


def test_partial_wave_confirmation_and_mirrored_breakouts():
    points = [
        Pivot(1, 3, 110, "high"),
        Pivot(4, 6, 100, "low"),
        Pivot(7, 9, 106, "high"),
    ]
    pending = weakening_structure(points[:2], 8, 105, 2)
    assert pending["partial_bear"] == pending["structure_ready"] == 0
    result = weakening_structure(points, 10, 99, 2)
    assert result["partial_bear"] == result["bear_breakdown"] == 1
    assert result["lower_high_atr"] == 2
    assert result["confirmation_age"] == 1
    assert result["confirmation_lag"] == 2
    mirrored = [
        Pivot(
            p.index,
            p.confirmed_at,
            220 - p.price,
            "low" if p.kind == "high" else "high",
        )
        for p in points
    ]
    bull = weakening_structure(mirrored, 10, 121, 2)
    assert bull["partial_bull"] == bull["bull_breakout"] == 1
    assert bull["partial_bear"] == 0


def test_failed_breakout_uses_previous_high_and_negative_run_resets():
    market = synthetic_market(32)
    market["index_close"] = 100.0
    market["index_high"] = 101.0
    market["index_low"] = 98.0
    market.loc[25:, "index_close"] = [100.5, 100, 99, 98.5, 100, 99, 99]
    market.loc[25, "index_high"] = 103.0
    features = build_features(market)
    assert features.failed_breakout20.iloc[25] == 1
    assert features.negative_run.iloc[25:].tolist() == [0, 1, 2, 3, 0, 1, 0]
    assert features.close_location.iloc[25] == 0.5
    assert set(feature_columns("basic")).issubset(feature_columns("downside_structure"))
    assert not any(c.startswith("diag_") for c in feature_columns("downside_structure"))


def test_full_sample_direction_and_probability_metrics_are_separate():
    truth = [True, True, False, False]
    probability = [0.7, 0.55, 0.5, 0.3]
    fixed = direction_diagnostics(truth, probability)
    assert fixed["n"] == 4
    assert fixed["correct_down"] == 1 and fixed["missed_down"] == 1
    assert fixed["accuracy"] == 0.75 and fixed["down_recall"] == 0.5
    assert fixed["down_precision"] == 1 and fixed["predicted_down"] == 1
    policy = direction_diagnostics(truth, probability, 0.6)
    assert policy["n"] == fixed["n"] and policy["brier"] == fixed["brier"]
    assert policy["down_recall"] == 1 and policy["false_down"] == 1
    assert policy["down_precision"] == pytest.approx(2 / 3)
    baseline = direction_diagnostics(truth, [0.6] * 4)
    assert baseline["down_precision"] is None and baseline["down_recall"] == 0


def test_paired_intervals_preserve_dates_labels_and_denominator():
    frame = pd.DataFrame(
        {
            "date": list("abcdef"),
            "realized_return": [0.1, -0.1, 0.2, -0.2, 0, np.nan],
            "p_up": [0.6, 0.4, 0.7, 0.3, 0.5, 0.5],
        }
    )
    result = paired_uncertainty(frame, frame, repeats=100, block=2)
    assert result["brier_improvement_ci95"] == [0, 0]
    assert result["accuracy_gain_vs_frequency_ci95"] == [0, 0]
    assert result["balanced_accuracy_ci95"] == [1, 1]
    with pytest.raises(ValueError, match="origins differ"):
        paired_uncertainty(frame, frame.iloc[1:])
    changed = frame.copy()
    changed.loc[0, "realized_return"] = -0.1
    with pytest.raises(ValueError, match="labels differ"):
        paired_uncertainty(frame, changed)


def test_more_bearish_predictions_alone_cannot_pass_promotion_gate():
    d = direction_diagnostics([True] * 60 + [False] * 40, [0.4] * 100)
    metrics = {
        "direction_diagnostics": d,
        "coverage": 1.0,
        "uncertainty": {
            "balanced_gain_ci95": [-0.02, 0.02],
            "brier_improvement_ci95": [-0.01, 0.01],
        },
    }
    assert d["down_recall"] == 1
    assert not passes_gates(metrics)
    strong = direction_diagnostics([True, False] * 50, [0.7, 0.3] * 50)
    metrics["direction_diagnostics"] = strong
    metrics["uncertainty"] = {
        "balanced_gain_ci95": [0.3, 0.5],
        "brier_improvement_ci95": [0.1, 0.2],
    }
    assert passes_gates(metrics)
    metrics["coverage"] = 0.8
    assert not passes_gates(metrics)


def test_registered_candidates_are_bounded_and_support_paired_ablation():
    configs = experiment_configs()
    assert len({c.key for c in configs}) == len(configs)
    assert sum(c.estimator in {"logistic", "boosting"} for c in configs) <= 12
    assert all(
        c.retrain_sessions == 21 and c.training_sessions == 1260 for c in configs
    )
    for c in configs:
        c.validate()
        if c.group in {"downside", "downside_structure"}:
            assert replace(c, group="basic") in configs
        if c.calibration_sessions == 126:
            assert replace(c, calibration_sessions=252) in configs


@pytest.mark.parametrize("horizon", [1, 5])
def test_new_features_replay_matches_daily_restart_across_retraining(tmp_path, horizon):
    market = synthetic_market(470)
    features = build_features(market)
    config = ModelConfig(
        group="downside_structure",
        estimator="boosting",
        training_sessions=75,
        calibration_sessions=30,
    )
    expected, skipped = replay(market, features, config, horizon, 400, 422, True)
    assert not skipped
    project = Project(tmp_path)
    for end in (420, 421, 422):
        _, record, _ = scheduled_forecast(
            project,
            market.iloc[: end + 1],
            features.iloc[: end + 1],
            config,
            horizon,
            400,
        )
        assert (
            record
            == expected.loc[expected.date == market.date.iloc[end]].iloc[0].to_dict()
        )
    # Quantile fitting and diagnostic logging must not change direction probabilities.
    no_intervals = fit_bundle(
        market.iloc[:422], features.iloc[:422], horizon, config, False
    )
    record = forecast(
        no_intervals, market.iloc[422].to_dict(), features.iloc[422].to_dict()
    )
    assert record["p_up"] == expected.iloc[-1].p_up
    raw = no_intervals.classifier.predict_proba(
        features.iloc[[422]][no_intervals.columns].to_numpy()
    )[0, 1]
    assert record["raw_p_up"] == raw
