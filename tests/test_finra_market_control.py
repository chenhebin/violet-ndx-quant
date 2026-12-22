import numpy as np
import pandas as pd
import pytest

from experiments.finra_market_control import association, partial_slopes, spy_record
from experiments.finra_qqq import HEADER


def test_exact_spy_security_and_subset_counts():
    raw = HEADER + b"\n20240102|SPY|60|12|100|Q\n20240102|SPYG|4|0|10|Q\n2\n"
    assert spy_record(raw,"2024-01-02")["short_fraction"] == .6
    for damaged in (raw.replace(b"|SPYG|",b"|SPY|"),raw.replace(b"|60|12|",b"|60|61|"),
                    raw.replace(b"|SPY|",b"|SPYG|"),raw.replace(b"\n2\n",b"\n3\n")):
        with pytest.raises(ValueError):
            spy_record(damaged,"2024-01-02")


def test_state_control_and_joint_effect_match_direct_regression():
    rng = np.random.default_rng(421)
    n = 180
    group = np.repeat(["a","b","c"], n//3)
    g = pd.get_dummies(group).to_numpy(float)
    x = rng.normal(size=n) + g[:,0]
    z = .6*x + rng.normal(size=n)
    y = (x-z+2*g[:,0] > 0).astype(float)
    dates = pd.bdate_range("2022-01-01",periods=n).strftime("%Y-%m-%d")
    q = pd.DataFrame(dict(date=dates, available_at=dates, source_date=dates, trend=group,
                          price="aligned", wave="pending", signal=x, realized_return=1-2*y))
    s = q.assign(signal=z)
    result = association(q,s)
    beta = np.linalg.lstsq(np.column_stack((g,x,z)),y,rcond=None)[0][-2:]
    np.testing.assert_allclose(result["estimates"][:3], [*beta,beta[0]-beta[1]])
    assert result["valid_draws"] == 1000
    s.loc[20,"signal"] = np.nan
    with pytest.raises(AssertionError):
        association(q,s)
    assert partial_slopes(np.array([[2,2,2,0,4,4,4,0,0]])) is None
