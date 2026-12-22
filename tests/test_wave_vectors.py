import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT,read
from experiments.distribution_study import REFERENCE
from experiments.wave_vectors import forecast,geometry,neighbors,shape_vector


def test_shape_invariant_to_price_units_and_proportional_time():
    prices=np.array([100.,115.,105.,130.,118.,145.,134.])
    positions=np.array([1,4,9,13,22,27,31])
    v=shape_vector(prices,positions)
    np.testing.assert_allclose(v,shape_vector(prices*4,3*positions+50),atol=1e-13)
    assert np.dot(v,v)==pytest.approx(1)
    assert np.dot(v,shape_vector(1/prices,positions))<.01
    assert np.dot(v,shape_vector(prices,[1,2,3,4,5,6,31]))<.95


def test_confirmation_and_episode_deduplication():
    market=pd.DataFrame(dict(date=[str(i) for i in range(10)],index_close=[5,9,7,11,8,13,9,12,5,10],
                             valid_contract=True,segment=0))
    diag=pd.DataFrame(dict(diag_s1_confirmed_date=[""]+[str(i) for i in range(1,7)]+["6"]*3,
                           diag_s1_pivot_date=[""]+[str(i) for i in range(6)]+["5"]*3))
    forms,events,vec=geometry(market,diag)
    assert np.isnan(vec[:6]).all() and np.isfinite(vec[6:]).all()
    assert events[6:].tolist()==[6]*4
    market.loc[9,"segment"]=1
    assert geometry(market,diag)[1][9]==-1
    ep=np.array([0,0,1,2,3,3,4,5,6,7,8])
    sims=np.arange(11,dtype=float)[::-1].reshape(-1,1)
    selected,recent=neighbors(np.ones(1),sims,ep,np.arange(11))
    assert selected.tolist()==[0,2,3]
    assert recent.tolist()==[10,9,8]


@pytest.mark.parametrize("h",[1,5])
def test_point_forecast_replays_same_vectors_and_uses_mature_analogs(h):
    market=pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1820].copy()
    vintage=pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                               usable_from="2020-01-03T05:00:00Z",relative_change=.02)])
    anchor,at=1774,1800
    bulk=forecast(market,vintage,h,anchor,anchor,at+3)
    market.loc[at+1:,["index_close","index_high","index_low"]]*=2
    single=forecast(market,vintage,h,anchor,at,at)
    pd.testing.assert_frame_equal(single,bulk[bulk.date.eq(market.date.iat[at])].reset_index(drop=True))
    analog=single[single.arm.eq("shape")].iloc[0]
    dates=pd.Index(market.date)
    assert analog.neighbors>0
    assert dates.get_loc(max(analog.analog_dates.split(",")))+h<=dates.get_loc(analog.fit_date)
    assert analog.confirmed_date<=analog.date
    assert 0<=analog.p_up<=1 and analog.q10_return<=analog.q50_return<=analog.q90_return
