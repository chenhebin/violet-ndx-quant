import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from experiments.wave_reliability import forecasts, reliability


def test_log_loss_minimum_can_suppress_preserve_or_partly_trust():
    offset = np.zeros(10)
    signal = np.ones(10)
    assert reliability(offset, signal, np.zeros(10)) == 0
    assert reliability(offset, signal, np.ones(10)) == 1
    assert reliability(offset, np.zeros(10), np.ones(10)) == 0
    w = reliability(offset, signal, np.arange(10)<6)
    assert expit(w) == pytest.approx(.6)


@pytest.mark.parametrize("h", [1, 5])
def test_point_and_block_agree_before_and_after_resolution(h):
    n = 371
    dates = pd.bdate_range("2008-01-01", periods=n).strftime("%Y-%m-%d").to_numpy()
    i = np.arange(n)
    market = pd.DataFrame(dict(date=dates, available_at=dates, segment=0,
                               index_close=100 + np.sin(i*.7) + i*.01))
    ledger = pd.DataFrame(dict(date=dates, available_at=dates, fit_date=dates[(i//21)*21],
                               frequency=.54, parent_p_up=.5+.1*np.cos(i*.7),
                               wave=.53+.12*np.sin(i*.2)))
    bulk = forecasts(ledger, market, h, 0, n-1)
    assert np.allclose(bulk.loc[bulk.n_calibration<252, "p_up"], .54)
    assert (bulk.min_p_up <= bulk.p_up+1e-14).all()
    at = 315+8
    fit = at//21*21
    assert bulk.last_maturity.iat[at] == dates[fit]
    assert bulk.n_calibration.iat[at] == 252
    market.loc[fit+1:, "index_close"] *= 1.7
    ledger.loc[at+1:, "wave"] = .01
    single = forecasts(ledger, market, h, at, at)
    pd.testing.assert_frame_equal(single, bulk.iloc[[at]].reset_index(drop=True))
    ledger.loc[at, "available_at"] = "wrong"
    with pytest.raises(ValueError, match="Unaligned"):
        forecasts(ledger, market, h, at, at)


def test_capacity_counts_internal_intersections_conflicts_and_constant_rows():
    from scripts.audit_wave_calibration_capacity import max_hits
    # Inside the weight square both inequalities can hold, but no corner works.
    f = np.array([-.7, .3, .1, -.1])
    large = np.array([1., -1., 0., 0.])
    small = np.zeros(4)
    assert max_hits(expit(f), expit(f+large), expit(f+large+small)) == 3
    # x <= .3 and x >= .7 cannot both hold.
    assert max_hits(expit(np.array([-.3,.7])), expit(np.array([.7,-.3])),
                    expit(np.array([.7,-.3]))) == 1
