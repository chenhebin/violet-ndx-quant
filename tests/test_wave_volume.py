import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.wave_volume import forecast, locations


def test_confirmation_and_weighted_distance_units_roll_and_volume():
    days = list("abcdef")
    market = pd.DataFrame(dict(date=days,index_close=[15,10,12,14,13,15],volume=[1,1,1,4,0,2],
                               contract=["H"]*5+["M"],valid_contract=True,segment=0))
    diag = pd.DataFrame(dict(diag_s1_pivot_date=["","","","b","b","b"],
                             diag_s1_confirmed_date=["","","","d","d","d"],
                             atr_fraction=2/market.index_close))
    result = locations(market,diag)
    assert np.isnan(result[:3]).all()
    assert result[3,0] == pytest.approx(1)
    assert result[3,1] == pytest.approx(.5)
    assert np.isfinite(result[4]).all()
    assert np.isfinite(result[5,0]) and np.isnan(result[5,1])
    market.loc[1:4,"volume"] = 7
    equal = locations(market,diag)
    np.testing.assert_allclose(equal[3:5,0],equal[3:5,1])
    market.loc[2,"volume"] = np.nan
    assert np.isnan(locations(market,diag)[3:,1]).all()
    diag.loc[3,"diag_s1_confirmed_date"] = "e"
    with pytest.raises(ValueError,match="unavailable"):
        locations(market,diag)


@pytest.mark.parametrize("h",[1,5])
def test_daily_uses_same_anchors_forecast_and_maturity_as_replay(h):
    spec = read(REFERENCE/"protocol.json")
    m = pd.read_parquet(ROOT/spec["market_path"],filters=[("date","<",spec["holdout_start"])])
    start = pd.Index(m.date).get_loc(spec["development_start"])
    at = start+24
    full = forecast(m,h,start,start,at+2)
    m.loc[at+1:,["index_close","volume"]] *= 1.7
    one = forecast(m,h,start,at,at)
    pd.testing.assert_frame_equal(one,full.iloc[[24]].reset_index(drop=True))
    assert (full.confirmed_date<=full.date).all()
    assert (pd.to_datetime(full.last_label_at,utc=True).dt.date<=pd.to_datetime(full.fit_date).dt.date).all()
    fallback = full[~full.volume_supported]
    assert (fallback.weighted==fallback.equal).all() and (fallback.p_up==fallback.equal).all()


def test_diagnostic_preserves_ties_flats_and_recall_floor():
    from scripts.audit_wave_volume_ranking import achievable
    observed = achievable([.1,.1,.2,.4,.7,.9], [-1,1,-1,0,1,np.nan])
    assert observed["minimum_hits"] == 1
    assert observed["maximum_net_correct_vs_always_up"] == 1
    assert observed["n"] == 4
    tied = achievable([.2,.2,.2,.2], [-1,1,1,1])
    assert tied["maximum_net_correct_vs_always_up"] == -2
    assert not tied["jointly_possible"]
