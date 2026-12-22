import numpy as np
import pandas as pd

from experiments.path_evidence_gate import LAYERS, WINDOW, select_layer, replay


def test_only_contiguous_supported_improvements_enter_from_core():
    dates = pd.Index([f"d{i:05d}" for i in range(WINDOW)])
    y = pd.Series(np.tile([-1.,1.],WINDOW//2),index=dates)
    probs = pd.DataFrame(dict(price=.5,wave=.5+.2*y,volume=.5+.1*y,options=.5+.4*y),index=dates)
    assert select_layer(probs,y)[0] == "wave"
    assert select_layer(probs,y.iloc[:-1])[0] == "price"
    assert select_layer(probs,y.where(y.index!=dates[-1],0))[0] == "price"


def test_later_prices_do_not_change_a_historical_selection_or_selected_distribution():
    size = WINDOW+35
    dates = pd.date_range("2010-01-01",periods=size).strftime("%Y-%m-%d")
    market = pd.DataFrame(dict(date=dates,index_close=np.arange(size)+10.,segment=0))
    rows = [dict(date=d,stage=s,fit_date=dates[(i//21)*21],p_up=.5+j*.1,
                 q10_return=-.2+j*.01,q50_return=j*.01,q90_return=.3+j*.01)
            for i,d in enumerate(dates) for j,s in enumerate(LAYERS)]
    forecasts = pd.DataFrame(rows)
    cutoff = dates[-7]
    full,decisions = replay(forecasts,market,5,dates[-1])
    altered = market.copy()
    altered.loc[altered.date.gt(cutoff),"index_close"] *= 10
    truncated,partial = replay(forecasts,altered,5,cutoff)
    pd.testing.assert_frame_equal(truncated,full[full.date.le(cutoff)].reset_index(drop=True))
    assert truncated.stage.iloc[-1] == "options"
    assert truncated.q50_return.iloc[-1] == .03
    assert partial.last_origin.iloc[-1] == dates[dates.get_loc(partial.fit_date.iloc[-1])-5]
