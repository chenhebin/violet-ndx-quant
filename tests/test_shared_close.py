import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.shared_close import fit_effect, forecast, pressure, tilt


def test_previous_range_and_segment_cutoffs():
    m = pd.DataFrame(dict(index_high=[110.,108.,109.,106.,108.],index_low=[100.,100.,109.,99.,100.],
                          index_close=[105.,102.,109.,100.,103.],segment=[0,0,0,0,1],valid_contract=True))
    np.testing.assert_allclose(pressure(m),[np.nan,.6,-1.,np.nan,np.nan],equal_nan=True)
    m.loc[0,"valid_contract"]=False
    assert pd.isna(pressure(m).iat[1])


def test_shared_slope_learns_either_sign_and_preserves_flat_mass():
    x=np.tile([-1.,1.],60)
    g=np.repeat(["falling","rising"],60)
    b,means=fit_effect(g,x,-x)
    assert b>0 and all(v==0 for v in means.values())
    assert fit_effect(g,x,x)[0]<0
    z=np.array([-3.,-1.,0.,1.,4.])
    w=np.array([.1,.2,.1,.2,.4])
    after=tilt(z,w,1.)
    assert after[:2].sum()>w[:2].sum() and after[2]==w[2]
    assert after[0]/after[1]==pytest.approx(.5)
    assert after.sum()==pytest.approx(1.)
    np.testing.assert_array_equal(tilt(z,w,0.),w)


@pytest.mark.parametrize("h",[1,5])
def test_single_request_reproduces_range_after_refit_and_future_perturbation(h):
    m = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1810].copy()
    v = pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                           usable_from="2020-01-03T05:00:00Z",relative_change=.02)])
    first,last=1774,1800
    bulk=forecast(m,v,h,first,first,last)
    m.loc[last+1:,["index_close","index_high","index_low","volume"]]*=3
    day=forecast(m,v,h,first,last,last)
    pd.testing.assert_frame_equal(day,bulk.tail(1).reset_index(drop=True))
    assert (bulk.latest_label_at<=bulk.available_at).all()
    assert (bulk.q10_return<=bulk.q50_return).all() and (bulk.q50_return<=bulk.q90_return).all()
