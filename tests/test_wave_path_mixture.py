import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.wave_path_mixture import forecast, path_probabilities
from experiments.wave_reliability_study import inputs


def test_first_sign_mixture_reproduces_marginal_and_keeps_flat_endpoints():
    joint = np.array([[12,2,9],[1,1,2],[9,1,16]], dtype=float)
    joint /= joint.sum()
    first = joint.sum(axis=1)
    p = first[2]/(first[0]+first[2])
    assert path_probabilities(joint,p) == pytest.approx(joint[:,2].sum()/joint[:,[0,2]].sum())
    weights = [0.,first[1],1-first[1]]
    expected = weights @ (joint/first[:,None])
    assert path_probabilities(joint,1.) == pytest.approx(expected[2]/(expected[2]+expected[0]))
    assert path_probabilities(joint,.4) < path_probabilities(joint,.6)
    joint[0] = 0
    joint /= joint.sum()
    with pytest.raises(ValueError,match="Missing historical transition"):
        path_probabilities(joint,.5)


def test_asof_forecast_does_not_observe_first_realized_day():
    spec = read(REFERENCE/"protocol.json")
    m = pd.read_parquet(ROOT/spec["market_path"],filters=[("date","<",spec["holdout_start"])])
    first = inputs(1)
    start = pd.Index(m.date).get_loc(spec["development_start"])
    at = start+23
    batch = forecast(m, first, start,start,at+2)
    m.loc[at+1:,"index_close"] *= 1.9
    first.loc[first.date>m.date.iat[at],"wave"] = 0.
    point = forecast(m,first,start,at,at)
    pd.testing.assert_frame_equal(point,batch.iloc[[23]].reset_index(drop=True))
    assert point.last_joint_label_at.iat[0][:10] <= point.fit_date.iat[0]


def test_diagnostic_keeps_actual_first_flat_and_uses_more_favorable_endpoint_for_bound():
    from scripts.audit_first_day_leverage import summary
    scored = pd.DataFrame(dict(realized_return=[-1,-1,1,0],p_up=[.6,.4,.6,.6]))
    research = summary(scored,pd.Series([1.,0.,-1.,1.]),pd.Series([.4,.3,.4,.4]),pd.Series([.7,.9,.7,.8]))
    assert research["actual_down"] == research["max_hits"] == 2
    assert research["informed_correct_down"] == research["informed_false_down"] == 1
    assert research["down_after_first_up"] == research["down_after_first_flat"] == 1
