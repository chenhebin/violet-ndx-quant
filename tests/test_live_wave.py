import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import PREVIOUS, ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.live_wave import coordinates, forecast


def test_running_extreme_freezes_scale_and_resets_at_confirmed_turn():
    close = np.array([100.]*15+[103.,106.,105.,102.,103.])
    market = pd.DataFrame(dict(index_close=close,index_high=close+1,index_low=close-1,
                               segment=0, valid_contract=True))
    x, _ = coordinates(market)
    assert x[16].tolist() == [1,1,0]
    assert -1 < x[17,2] < 0
    assert x[18,1:].tolist() == [-1,0.]
    assert x[19,2] > 0
    np.testing.assert_equal(coordinates(market.iloc[:18])[0], x[:18])


@pytest.mark.parametrize("h",[1,5])
def test_single_date_matches_replay_and_inputs_cannot_look_forward(h):
    spec = read(REFERENCE/"protocol.json")
    market = pd.read_parquet(ROOT/spec["market_path"], filters=[("date","<",spec["holdout_start"])])
    ref = pd.read_parquet(PREVIOUS/f"development/h{h}/frequency-predictions.parquet",
                          columns=["date","available_at","fit_date","p_up"])
    start = pd.Index(market.date).get_loc(spec["development_start"])
    at = start+25
    bulk = forecast(market,ref,h,start,start,at+2)
    market.loc[at+1:,"index_close"] *= 1.6
    single = forecast(market,ref,h,start,at,at)
    pd.testing.assert_frame_equal(single,bulk.iloc[[25]].reset_index(drop=True))
    assert (bulk.latest_label_at <= bulk.available_at).all()
