import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.failed_high import failure_mask, forecast


def test_trigger_uses_original_branch_and_strict_previous_segment_high():
    m = pd.DataFrame({"segment":[0]*26+[1]*22,"index_high":100.,"index_close":98.})
    s = pd.DataFrame({"trend":"rising","price":"aligned"},index=m.index)
    m.loc[[19,20,21,22,23,24,26,46],"index_high"] = [101,102,103,104,105,106,110,111]
    m.loc[21,"index_close"] = 102
    s.loc[22,"trend"] = "falling"
    s.loc[23,"price"] = "pullback"
    s.loc[24,"price"] = "breach"
    assert np.flatnonzero(failure_mask(m,s)).tolist() == [20,46]


@pytest.mark.parametrize("h", [1, 5])
def test_single_trigger_matches_batch_after_future_change(h):
    market = pd.read_parquet(ROOT / read(REFERENCE/"protocol.json")["market_path"]).iloc[:1860].copy()
    vintages = pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                                  usable_from="2020-01-03T05:00:00Z",relative_change=0.02)])
    anchor = 1774
    all_rows = forecast(market,vintages,h,anchor,anchor,1859)
    base = all_rows[all_rows.arm.eq("original")].reset_index(drop=True)
    warn = all_rows[all_rows.arm.eq("warning")].reset_index(drop=True)
    cols = ["p_up","p_large_down","core_p_up","q10_return","q50_return","q90_return"]
    assert np.array_equal(base.loc[~warn.used,cols],warn.loc[~warn.used,cols])
    row = warn[warn.used].iloc[-1]
    target = pd.Index(market.date).get_loc(row.date)
    market.loc[target+1:,["index_high","index_low","index_close","volume"]] *= 3
    daily = forecast(market,vintages,h,anchor,target,target)
    pd.testing.assert_frame_equal(daily, all_rows[all_rows.date.eq(row.date)].reset_index(drop=True))
    assert row.latest_label_at <= row.available_at
    assert 0 <= row.p_large_down <= row.p_down



def test_warning_support_counts_respect_unresolved_and_unseen_children():
    from scripts.diagnose_branch_support import leaf_counts
    keys = np.array([["rising","aligned","unresolved","ordinary","unresolved"],
                     ["rising","aligned","unresolved","ordinary","unresolved"],
                     ["rising","aligned","counter_structure","counter_pressure","unresolved"]])
    returns = np.array([.01, -.01, -.03])
    flags = np.array([True, False, True])
    path = ("rising","aligned","unresolved","ordinary","unresolved")
    assert leaf_counts(keys,path,returns,flags,False) == {"support":2,"up":1,"down":1}
    assert leaf_counts(keys,path,returns,flags,True) == {"support":1,"up":1,"down":0}
    unseen = ("rising","aligned","new_wave","ordinary","unresolved")
    assert leaf_counts(keys,unseen,returns,flags,True) == {"support":2,"up":1,"down":1}
