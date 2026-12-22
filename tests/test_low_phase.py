import numpy as np
import pandas as pd
import pytest

from experiments import low_phase
from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE


def test_developing_low_is_only_confirmed_on_reversal_and_resets_at_roll_gap():
    closes = [100.]*14 + [106.,99.,94.,95.,101.] + [50.]*18
    m = pd.DataFrame(dict(date=[str(i) for i in range(len(closes))],
        index_high=np.array(closes)+1, index_low=np.array(closes)-1,index_close=closes,
        segment=[0]*19+[1]*18))
    s = low_phase.low_trace(m)
    assert s.loc[16,"low_phase"] == "at_running_low"
    assert s.loc[17,"low_phase"] == "unconfirmed_bounce"
    assert s.loc[17,"candidate_date"] == "16" and s.loc[17,"low_date"] != "16"
    assert s.loc[18,["low_phase","low_date","confirmed_date"]].tolist() == ["after_low_confirmation","16","18"]
    assert s.loc[18,"low_confirmation_lag"] == 2 and s.loc[18,"confirmation_age"] == 0
    assert s.loc[19,"low_phase"] == "unresolved" and pd.isna(s.loc[19,"low_date"])
    pd.testing.assert_frame_equal(s.iloc[:18],low_phase.low_trace(m.iloc[:18]))


@pytest.mark.parametrize("h",[1,5])
def test_single_origin_matches_multi_origin_across_refit_and_uses_mature_returns(h):
    m = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1920].copy()
    v = pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                           usable_from="2020-01-03T05:00:00Z",relative_change=.02)])
    first = 1774
    batch = low_phase.forecast(m,v,h,first,first,len(m)-1)
    used = batch[batch.phase_support.gt(0)]
    assert len(used) > 0
    row = used.iloc[-1]
    idx = pd.Index(m.date).get_loc(row.date)
    m.loc[idx+1:,["index_close","index_high","index_low","volume"]] *= 3
    daily = low_phase.forecast(m,v,h,first,idx,idx)
    pd.testing.assert_frame_equal(daily,batch[batch.date.eq(row.date)].reset_index(drop=True))
    assert pd.Timestamp(row.latest_label_at) <= pd.Timestamp(row.available_at)
    assert row.q10_return <= row.q50_return <= row.q90_return
