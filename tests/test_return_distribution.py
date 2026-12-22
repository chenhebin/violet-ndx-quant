import numpy as np
import pandas as pd
import pytest

from experiments.return_distribution import ARMS, forecast, summarize
from experiments.daily_structure.run import PROJECT, read

REFERENCE = PROJECT.artifacts / "studies/9047167be2a04abab817e3d2a7fcbf7e/protocol.json"


def test_empirical_atom_conditional_direction_and_inverse_cdf():
    result = summarize([-2, -1, 0, 1], .01, .20)
    assert result["p_up"] == pytest.approx(1/3)
    assert result["p_flat"] == pytest.approx(.4)
    assert result["q50_return"] == 0
    assert result["q10_return"] == pytest.approx(np.expm1(-.02))
    assert result["q90_return"] == pytest.approx(np.expm1(.01))


@pytest.mark.parametrize("horizon", [1, 5])
def test_refit_cadence_single_origin_matches_replay_after_future_mutation(horizon):
    market = pd.read_parquet(PROJECT.root / read(REFERENCE)["market_path"]).iloc[:1802].copy()
    anchor, target = 1774, 1796
    replay = forecast(market, horizon, anchor, anchor, 1801)
    market.loc[target+1:, ["index_open", "index_close", "index_low", "index_high", "volume"]] *= 5
    daily = forecast(market, horizon, anchor, target, target)
    actual = replay[replay.date.eq(market.date.iat[target])].reset_index(drop=True)
    assert set(daily.arm) == set(ARMS)
    pd.testing.assert_frame_equal(daily, actual, atol=1e-13, rtol=1e-13)
    assert (daily.latest_training_outcome_at <= daily.available_at).all()
    assert np.allclose(daily.p_up + daily.p_down, 1)
    assert (daily.q10_return <= daily.q50_return).all() and (daily.q50_return <= daily.q90_return).all()

