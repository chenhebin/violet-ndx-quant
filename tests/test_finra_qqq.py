import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.finra_qqq import extract, HEADER
from experiments.short_sale_model import align, forecast


def test_consolidated_row_counts_exempt_subset_only_once():
    raw = HEADER+b"\r\n20240102|QQQ|50|5|125|B,Q,N\r\n20240102|QQQM|25|0|50|N\r\n2\r\n"
    parsed = extract(raw, "2024-01-02")
    assert parsed["short_fraction"] == .4
    assert parsed["exempt"] == 5
    with pytest.raises(ValueError):
        extract(raw.replace(b"|QQQM|",b"|QQQ|"), "2024-01-02")
    with pytest.raises(ValueError):
        extract(raw.replace(b"2\r\n",b"5\r\n"), "2024-01-02")
    with pytest.raises(ValueError):
        extract(raw, "2024-01-03")
    with pytest.raises(ValueError):
        extract(raw.replace(b"|50|5|125|",b"|50|55|125|"), "2024-01-02")


def test_lagged_ratio_and_recent_historical_revisions():
    dates = pd.bdate_range("2024-01-02",periods=24).strftime("%Y-%m-%d")
    market = pd.DataFrame(dict(date=dates, available_at=dates+"T22:10:00Z"))
    daily = pd.DataFrame(dict(date=dates, short_fraction=[.4]*20+[.5,.9,.2,.1],
                              last_modified=dates+"T22:30:00Z"))
    assert align(market,daily).signal.iat[21] == pytest.approx(1)
    # Last modification of an observation in the 20-session mean came after the forecast.
    daily.loc[0,"last_modified"] = dates[21]+"T23:01:00Z"
    rows = align(market,daily)
    assert pd.isna(rows.signal.iat[21])
    assert np.isfinite(rows.signal.iat[22])
    daily.loc[1,"last_modified"] = None
    assert pd.isna(align(market,daily).signal.iat[22])
    # Same-day inputs never leak backward and an absent prior session is never carried forward.
    clean = daily.drop(index=[22])
    assert pd.isna(align(market,clean).signal.iat[23])


@pytest.mark.parametrize("horizon",[1,5])
def test_finra_daily_replay_and_future_perturbation(horizon):
    m = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1810].copy()
    dates = m.date.copy()
    daily = pd.DataFrame(dict(date=dates,short_fraction=.5+.1*np.sin(np.arange(len(m))),
                              last_modified=dates+"T21:00:00Z"))
    vintage = pd.DataFrame([dict(vintage="2020-01-02",observation="2020-01-02",previous="2019-12-20",
                                usable_from="2020-01-03T05:00:00Z",relative_change=.02)])
    anchor, asof = 1774, 1800
    bulk = forecast(m,vintage,daily,horizon,anchor,anchor,asof+4)
    assert bulk.applied.any()
    daily.loc[asof:,"short_fraction"] = .99
    m.loc[asof+1:,["index_close","index_high","index_low"]] *= 2
    one = forecast(m,vintage,daily,horizon,anchor,asof,asof)
    pd.testing.assert_frame_equal(one,bulk.iloc[[asof-anchor]].reset_index(drop=True))
    applied = bulk[bulk.applied]
    assert (pd.to_datetime(applied.available_at,utc=True)>=applied.source_usable_from).all()
    assert (bulk.latest_label_at<=bulk.available_at).all()
    assert (bulk.q10_return<=bulk.q50_return).all() and (bulk.q50_return<=bulk.q90_return).all()
