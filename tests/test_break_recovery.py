import numpy as np
import pandas as pd
import pytest

from experiments.break_recovery import episodes, forecast
from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE


def test_original_line_stays_fixed_even_on_new_break_and_recovery_can_fail():
    dates = pd.bdate_range("2020-01-02",periods=20).strftime("%Y-%m-%d")
    closes = [102]*5+[98,94,99,101,97,95,90,89,120,120,120,120,120,120,120]
    m = pd.DataFrame(dict(date=dates,index_close=closes,index_low=np.array(closes)-2,
                          valid_contract=True,segment=[0]*12+[1]*8))
    m.loc[8,"index_close"]=100
    timeline = episodes(m)
    assert timeline.break_date.iloc[5:11].tolist()==[dates[5]]*6
    assert timeline.frozen_support.iloc[5:11].tolist()==[100]*6
    assert timeline.below.iloc[6:11].tolist()==[1,1,0,1,1]
    assert timeline.break_date.iat[11]==dates[11] and timeline.age.iat[11]==0
    assert timeline.age.iloc[12:].isna().all()
    m.loc[8,"valid_contract"]=False
    assert pd.isna(episodes(m).age.iat[8])


@pytest.mark.parametrize("h",[1,5])
def test_active_recovery_forecast_prefix_and_unknown_future(h):
    m = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1875].copy()
    vintage = pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                                usable_from="2020-01-03T05:00:00Z",relative_change=.02)])
    anchor=1774
    bulk=forecast(m,vintage,h,anchor,anchor,len(m)-1)
    row=bulk.index[bulk.applied][0]
    at=anchor+row
    m.loc[at+1:,["index_close","index_low"]]*=2
    one=forecast(m,vintage,h,anchor,at,at)
    pd.testing.assert_frame_equal(one,bulk.iloc[[row]].reset_index(drop=True))
    assert (bulk.latest_label_at<=bulk.available_at).all()
    np.testing.assert_allclose(bulk.p_up[~bulk.applied],bulk.age_p_up[~bulk.applied],atol=2e-14,rtol=0)
