"""Check the bounded representation and point-in-time replay equivalence."""

import numpy as np
import pandas as pd

from experiments.bounded_structure import STUDY, channel, conditional_ranks, predict
from experiments.daily_structure.features import daily_features
from experiments.daily_structure.run import ROOT, read


def test_geometry_is_bounded_and_sparse_ranks_use_observed_training_only():
    assert channel(pd.Series([0.0, 0.5, 1.0, 2000.0, -2000.0, np.nan])).tolist() == [
        -1.0, 0.0, 1.0, 2.0, -2.0, 0.0,
    ]
    history = pd.Series([2.0, 5.0, 5.0, np.nan])
    sample = pd.Series([-1000.0, 5.0, 1000.0, np.nan])
    train, forecast = conditional_ranks(history, sample)
    assert np.allclose(train, [-2 / 3, 1 / 3, 1 / 3, 0])
    assert np.allclose(forecast, [-1, 1 / 3, 1, 0])
    _, unsupported = conditional_ranks(pd.Series([np.nan, 4.0, 4.0]), sample)
    assert np.array_equal(unsupported, np.zeros(4))


def test_issued_origin_matches_replay_with_future_inputs_present():
    protocol = read(STUDY / "protocol.json")
    market = pd.read_parquet(ROOT / protocol["market_path"]).iloc[:1700]
    features = daily_features(market)
    anchor, origin = 1550, 1603
    for horizon in (1, 5):
        replay = predict(market, features, horizon, anchor, origin - 2, origin + 8)
        single = predict(
            market.iloc[: origin + 1], features.iloc[: origin + 1], horizon, anchor, origin, origin
        )
        expected = replay.loc[replay.date.eq(market.date.iloc[origin])].reset_index(drop=True)
        pd.testing.assert_frame_equal(single, expected, rtol=0, atol=1e-12)
        assert pd.Timestamp(single.latest_training_outcome_at.iloc[0]) <= pd.Timestamp(
            single.available_at.iloc[0]
        )
