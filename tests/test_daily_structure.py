"""Regression checks needed for the information boundary of the new representation."""

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from experiments.daily_structure.features import (
    FEATURE_SETS,
    daily_features,
    swing_state,
)
from experiments.daily_structure.model import fit_at, forecast_block
from violet_nas_preview_gen.features import SwingTracker
from violet_nas_preview_gen.project import Project

MARKET = "data/derived/251c06714e37e88fd9e107d404cfecbaf36ee04fb77884f7938a1194af583ad6/continuous.parquet"


def test_confirmed_and_live_wave_evidence_is_symmetric():
    prices = [100, 106, 103, 112, 108, 116, 112]
    a, b = SwingTracker(1), SwingTracker(1)
    for i, price in enumerate(prices):
        a.update(i, price, 2)
        b.update(i, 200 - price, 2)
    x = swing_state(a, i, prices[-1], 2, 0.04)
    y = swing_state(b, i, 200 - prices[-1], 2, -0.04)
    assert x["up_candidate_conflict"] == y["down_candidate_conflict"] == 1
    assert x["up_impulse_terminal_distance"] == y["down_impulse_terminal_distance"] == 2
    assert x["leg_progress"] == -y["leg_progress"]


@pytest.mark.parametrize("candidate", ["wave-logistic", "wave-tree"])
def test_future_mutation_and_single_origin_equal_replay(candidate):
    market = pd.read_parquet(Project().root / MARKET).iloc[:1830].copy()
    start, end, target = 1774, 1829, 1798
    changed = market.copy()
    columns = ["index_close", "index_open", "index_high", "index_low", "volume"]
    changed.loc[target + 1 :, columns] *= 4
    features = daily_features(market)
    changed_features = daily_features(changed)
    pd.testing.assert_frame_equal(
        features.iloc[: target + 1], changed_features.iloc[: target + 1]
    )
    assert set(FEATURE_SETS["context"]) < set(FEATURE_SETS["wave"])
    with threadpool_limits(limits=1):
        replay = forecast_block(market, features, 5, candidate, start, start, end)
        daily = forecast_block(
            changed.iloc[: target + 1],
            changed_features.iloc[: target + 1],
            5,
            candidate,
            start,
            target,
            target,
        )
    match = replay.loc[replay.date == daily.date.iloc[0]].iloc[0]
    assert match.p_up == pytest.approx(daily.p_up.iloc[0], abs=1e-14)
    assert match.model_id == daily.model_id.iloc[0]
    assert np.isclose(daily.p_up.iloc[0] + daily.p_down.iloc[0], 1)
    assert daily.training_end.iloc[0] == market.date.iloc[start + 21 - 5]


def test_tree_can_fit_when_rare_pattern_has_no_training_observations():
    market = pd.read_parquet(Project().root / MARKET).iloc[:1775]
    features = daily_features(market)
    missing = "2_up_impulse_terminal_distance"
    features[missing] = np.nan
    features.loc[features.index[-1], missing] = 1.0
    with threadpool_limits(limits=1):
        fitted = fit_at(market, features, 1, "wave-tree")
        assert missing not in fitted.columns
        assert 0 <= fitted.predict(features.iloc[[-1]])[0] <= 1
