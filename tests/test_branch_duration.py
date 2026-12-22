import numpy as np
import pandas as pd
import pytest

from experiments.branch_duration import branch_age, forecast
from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE


def test_duration_uses_past_complete_branch_and_resets():
    states = pd.DataFrame(dict(trend="rising", price=["aligned"]*7+["breach"],
                               wave=["unresolved"]*2+["support_breakout"]*6,
                               eligible=[True]*4+[False]+[True]*3))
    ages = branch_age(states, pd.Series([0]*6+[1]*2))
    np.testing.assert_allclose(ages, [1,2,1,2,np.nan,1,1,1], equal_nan=True)


@pytest.mark.parametrize("horizon", [1, 5])
def test_single_issue_equals_replay_with_later_prices_perturbed(horizon):
    m = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1810].copy()
    vintages = pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                                 usable_from="2020-01-03T05:00:00Z",relative_change=.02)])
    anchor, asof = 1774, 1800
    replay = forecast(m, vintages, horizon, anchor, anchor, asof+4)
    m.loc[asof+1:, ["index_close","index_high","index_low"]] *= 2
    single = forecast(m, vintages, horizon, anchor, asof, asof)
    pd.testing.assert_frame_equal(single, replay.iloc[[asof-anchor]].reset_index(drop=True))
    assert (replay.latest_label_at <= replay.available_at).all()
    np.testing.assert_allclose(replay.p_up + replay.p_down, 1)
    assert (replay.q10_return <= replay.q50_return).all()
    assert (replay.q50_return <= replay.q90_return).all()
