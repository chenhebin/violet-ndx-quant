import numpy as np
import pandas as pd
import pytest

from experiments.overnight_sessions import align, association


def test_alignment_uses_two_known_signs_without_filling_missing_dates():
    dates = ["2020-03-06","2020-03-09","2020-03-10"]
    ledger = pd.DataFrame(dict(date=dates, available_at=[d+"T22:10:00Z" for d in dates],
                               trend="rising",price="aligned",wave="unresolved"))
    sessions = pd.DataFrame(dict(date=dates[::2],asia_dir=[1, -1],london_dir=[1, 1]))
    out = align(ledger, sessions)
    np.testing.assert_allclose(out.pressure, [-1,np.nan,0], equal_nan=True)
    assert [t.hour for t in out.measurement_end.dropna()] == [10,9]
    ledger.loc[2,"available_at"] = dates[2]+"T08:59:00Z"
    with pytest.raises(ValueError):
        align(ledger,sessions)


def test_within_branch_slope_keeps_original_calendar_and_excludes_flats():
    k = np.arange(100)
    f = pd.DataFrame(dict(pressure=np.where(k%2, 1., -1.), realized_return=np.where(k%2, -1., 1.),
                          trend="rising", price="aligned", wave=np.where(k%4<2, "up", "unresolved")))
    f.loc[0,"pressure"] = np.nan
    f.loc[1,"realized_return"] = 0
    result = association(f)
    assert (result["origins"],result["matched"],result["nonflat"]) == (100,99,98)
    assert result["slope"] == pytest.approx(.5)
