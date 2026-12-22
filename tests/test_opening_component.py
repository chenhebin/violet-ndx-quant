import numpy as np
import pandas as pd
import pytest

from experiments.opening_component import inputs
from scripts.audit_finra_reach import reach


def test_same_contract_opening_remainder_respects_roll_segment_and_forecast_time():
    dates = pd.bdate_range("2020-01-01", periods=17).strftime("%Y-%m-%d")
    old_close = 100.
    rows = []
    for i,date in enumerate(dates):
        prior_same_contract = old_close + (50 if i==3 else 0)
        opening = prior_same_contract*1.01
        close = opening*1.02
        rows.append(dict(date=date, open=opening, close=close, valid_contract=i!=8, segment=int(i>=8),
                         **{"return":close/prior_same_contract-1}))
        old_close = close
    market = pd.DataFrame(rows)
    parts = inputs(market)
    assert parts.opening.iat[4] == pytest.approx(5*np.log1p(.01))
    assert parts.total.iat[4] == pytest.approx(5*(np.log1p(.01)+np.log1p(.02)))
    assert parts.opening.iloc[8:13].isna().all()
    assert parts.opening.iat[13] == pytest.approx(5*np.log1p(.01))
    market.loc[14:,"open"] *= 3
    pd.testing.assert_frame_equal(parts.iloc[:14],inputs(market.iloc[:14]))


def test_coverage_bound_includes_only_parent_hits_outside_modifiable_dates():
    frame = pd.DataFrame(dict(realized_return=[-1,-1,-1,1,0,np.nan],
                              parent_p_up=[.4,.7,.7,.4,.3,.3], p_up=[.4,.4,.7,.4,.3,.3]))
    mask = pd.Series([False,True,False,False,True,True])
    stats = reach(frame,mask,.9)
    assert (stats["outside_hits"],stats["down_inside"],stats["actual_hits_inside"]) == (1,1,1)
    assert stats["possible_recall"] == pytest.approx(2/3)
    assert stats["needed_inside"] == 2
