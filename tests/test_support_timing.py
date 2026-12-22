import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.support_timing import observable, first_break
from experiments.support_distance import forecast


def test_fixed_support_equal_close_and_incomplete_paths():
    n = 17
    market = pd.DataFrame(dict(date=pd.bdate_range("2020-01-01",periods=n).strftime("%Y-%m-%d"),
                                index_low=[99.]*5+[97.]*6+[96.]*6, index_close=[101.]*n,
                                valid_contract=True,segment=[0]*11+[1]*6))
    market.loc[6,"index_close"] = 99.
    market.loc[7,"index_close"] = 98.
    old = observable(market)
    assert old.support_level.iat[5] == 99
    assert old.support_level.iat[7] == 97
    assert first_break(market,old,5).iat[5] == 2
    assert first_break(market,old,1).iat[5] == -1
    assert pd.isna(first_break(market,old,5).iat[6])
    assert old.support_level.iloc[11:16].isna().all()
    market.loc[6:,"index_close"] = 50.
    pd.testing.assert_frame_equal(observable(market.iloc[:6]),old.iloc[:6])


@pytest.mark.parametrize("h",[1,5])
def test_prediction_prefix_replay_and_event_consistency(h):
    m = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1810].copy()
    vintage = pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                                usable_from="2020-01-03T05:00:00Z",relative_change=.02)])
    anchor,asof=1774,1800
    bulk = forecast(m,vintage,h,anchor,anchor,asof+4)
    m.loc[asof+1:,["index_low","index_close"]] *= 2
    point = forecast(m,vintage,h,anchor,asof,asof)
    pd.testing.assert_frame_equal(point,bulk.iloc[[asof-anchor]].reset_index(drop=True))
    assert (bulk.latest_label_at<=bulk.available_at).all()
    assert (bulk.q10_return<=bulk.q50_return).all() and (bulk.q50_return<=bulk.q90_return).all()
    b = bulk.p_break_nonflat
    p = b*bulk.p_down_if_new_break.fillna(0)+(1-b)*bulk.p_down_if_holds.fillna(0)
    np.testing.assert_allclose(p,bulk.p_down,rtol=0,atol=2e-14)
