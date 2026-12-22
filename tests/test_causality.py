from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from violet_nas_preview_gen.features import SwingTracker, build_features, matured_labels
from violet_nas_preview_gen.market import continuous_from_contracts, merge_bars
from violet_nas_preview_gen.models import ModelConfig, fit_bundle, forecast
from violet_nas_preview_gen.replay import replay


def synthetic_market(size=520):
    rng = np.random.default_rng(57)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, size)))
    dates = pd.bdate_range("2010-01-01", periods=size)
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": prices, "high": prices * 1.01,
        "low": prices * 0.99, "close": prices, "volume": rng.integers(100, 300, size),
        "index_close": prices, "index_open": prices, "index_high": prices * 1.01, "index_low": prices * 0.99,
        "segment": 0, "valid_contract": True, "roll": False, "contract": "TEST",
        "available_at": dates.tz_localize("UTC").strftime("%Y-%m-%dT23:00:00+00:00"), "complete": True})


def test_feature_prefix_and_future_perturbation():
    market = synthetic_market()
    cutoff = 417
    full = build_features(market)
    prefix = build_features(market.iloc[:cutoff])
    pd.testing.assert_frame_equal(full.iloc[:cutoff], prefix)
    modified = market.copy()
    modified.loc[cutoff:, ["index_open", "index_high", "index_low", "index_close"]] *= 17
    modified.loc[cutoff:, "volume"] *= 50
    pd.testing.assert_frame_equal(full.iloc[:cutoff], build_features(modified).iloc[:cutoff])


def test_pivots_have_confirmation_delay():
    tracker = SwingTracker(2)
    prices = [100, 103, 106, 105, 104, 101]
    for index, price in enumerate(prices):
        tracker.update(index, price, 1)
        assert all(pivot.confirmed_at <= index for pivot in tracker.pivots)
        if index == 3:
            assert not any(pivot.kind == "high" for pivot in tracker.pivots)
    high = next(pivot for pivot in tracker.pivots if pivot.kind == "high")
    assert high.index == 2
    assert high.confirmed_at == 4


def test_maturity_and_training_boundaries():
    market = synthetic_market()
    features = build_features(market)
    config = ModelConfig(training_sessions=100, calibration_sessions=50)
    assert matured_labels(market, 5).tail(5).isna().all()
    bundle = fit_bundle(market, features, 5, config, intervals=False)
    end = market.index[market.date == bundle.training_end][0]
    calibration = market.index[market.date == bundle.calibration_start][0]
    assert end + 5 < calibration
    assert bundle.latest_label_date <= bundle.fit_date
    with pytest.raises(ValueError, match="future-trained"):
        forecast(bundle, market.iloc[400].to_dict(), features.iloc[400].to_dict())


def test_worker_future_data_invariance():
    market = synthetic_market(450)
    config = ModelConfig(training_sessions=75, calibration_sessions=30)
    features = build_features(market)
    first, _ = replay(market, features, config, 5, 370, 376, intervals=False)
    changed = market.copy()
    changed.loc[377:, ["index_open", "index_high", "index_low", "index_close"]] *= 8
    second, _ = replay(changed, build_features(changed), config, 5, 370, 376, intervals=False)
    pd.testing.assert_frame_equal(first, second)


def test_roll_gap_uses_same_contract_prices():
    dates = ["2020-03-09", "2020-03-10", "2020-03-11"]
    def contract(name, prices):
        return pd.DataFrame({"date": dates, "symbol": name, "open": prices, "high": prices,
                             "low": prices, "close": prices})
    old = contract("OLD", [100.0, 102.0, 103.0])
    new = contract("NEW", [110.0, 112.0, 114.0])
    continuous = pd.concat([old.iloc[:1], new.iloc[1:]], ignore_index=True)
    result = continuous_from_contracts(continuous, [old, new])
    assert result['return'].iloc[1] == pytest.approx(112 / 110 - 1)
    assert result.index_close.iloc[2] == pytest.approx(100 * 114 / 110)
    assert result['roll'].sum() == 1


def test_merge_idempotence_and_revision():
    original = synthetic_market(10)
    merged, revised = merge_bars(original, original.tail(3))
    pd.testing.assert_frame_equal(merged, original)
    assert revised == []
    changed = original.tail(3).copy()
    changed.loc[changed.index[-1], "close"] += 1
    merged, revised = merge_bars(original, changed)
    assert revised == [original.date.iloc[-1]]
    assert len(merged) == len(original)


def test_segment_boundary_invalidates_forward_label():
    market = synthetic_market(20)
    market.loc[10:, "segment"] = 1
    labels = matured_labels(market, 5)
    assert labels.iloc[5:10].isna().all()
