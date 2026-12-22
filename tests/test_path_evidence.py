from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.advance_efficiency import weakening
from experiments.intraday.audit import normalize_minutes
from experiments.intraday_path import observe, prior_barriers
from scripts.audit_path_reach import reach


def session():
    start = pd.Timestamp("2026-11-05T14:00:00Z")
    dates = pd.date_range(start, periods=4, freq="min")
    bar = SimpleNamespace(timestamp=int(start.timestamp()), session_end=dates[-1]+pd.Timedelta(minutes=1),
                          available_at=dates[-1]+pd.Timedelta(minutes=2), contract="Z", valid_contract=True,
                          date="2026-11-05")
    minutes = normalize_minutes(pd.DataFrame(dict(timestamp=dates, published_at=dates+pd.Timedelta(minutes=1),
        open=[99,100,99,101], high=[100,101,99,102], low=[99,99,99,100],
        close=[99,99,99,101], volume=1, contract="Z")), "UTC")
    return bar, minutes


def test_trace_measures_closes_and_requires_consecutive_evidence_for_reclaim():
    bar, minutes = session()
    original = observe(bar,100,minutes)
    assert original["eligible"]
    assert original["closes_below_after_breach"] == 2
    assert original["first_observed_breach"] == minutes.start.iat[1].isoformat()
    assert original["last_reclaim_close_at"] == bar.session_end.isoformat()
    assert original["terminal_side"] == "above"
    gap = observe(bar,100,minutes.drop(index=2))
    assert not gap["eligible"] and gap["last_reclaim_close_at"] is None
    assert observe(bar,100,minutes.iloc[:-1])["terminal_side"] is None
    assert observe(bar,102,minutes)["first_observed_breach"] is None


def test_anonymous_late_wrong_and_after_session_bars():
    bar, minutes = session()
    assert not observe(bar,100,minutes.assign(contract=None))["eligible"]
    assert observe(bar,100,minutes.assign(contract="U"))["observed_minutes"] == 0
    late = minutes.copy()
    late.loc[0,"published_at"] = bar.available_at+pd.Timedelta(minutes=1)
    assert not observe(bar,100,late)["eligible"]
    extra = minutes.iloc[[0]].assign(start=bar.session_end, high=110)
    assert observe(bar,100,pd.concat([minutes,extra])) == observe(bar,100,minutes)


def test_barrier_uses_past_segment_and_current_quote_basis_only():
    n = 44
    m = pd.DataFrame(dict(date=np.arange(n),segment=np.repeat([0,1],22),valid_contract=True,
                          index_high=np.arange(n)+100.,index_close=100.,close=200.))
    prior = prior_barriers(m)
    assert prior.iat[20] == 238 and prior.iloc[22:42].isna().all()
    assert prior.iat[42] == pytest.approx(282)
    assert prior_barriers(m.iloc[:21]).iat[-1] == prior.iat[20]


def test_efficiency_uses_disjoint_windows_and_resets_at_segment_boundary():
    steps = [0,.02,.02,.02,.02,.02,.02,-.01,.02,-.01,.02]
    level = np.exp(np.cumsum(steps))
    m = pd.DataFrame(dict(index_close=np.tile(level,2), segment=np.repeat([0,1],11),
                          date=np.arange(22),valid_contract=True))
    result = weakening(m)
    assert result.slowing.iat[10] and result.slowing.iloc[11:21].isna().all()
    assert result.previous.iat[10] == pytest.approx(1)
    assert result.efficiency.iat[10] == pytest.approx(.5)
    pd.testing.assert_frame_equal(result.iloc[:11],weakening(m.iloc[:11]))
    assert weakening(m.assign(index_close=1.)).slowing.isna().all()


def test_oracle_reach_keeps_actual_nonflat_denominator_and_existing_hits():
    frame = pd.DataFrame(dict(date=range(6),realized_return=[-1,-1,-1,1,0,np.nan],
                              trigger=[True,True,False,True,True,True],p_up=[.2,.5,.8,.2,.2,.2],
                              trend="rising",price="aligned"))
    result = reach(frame)
    assert (result["nonflat"],result["actual_down"],result["hits"],result["missed_inside"],
            result["missed_elsewhere"],result["max_hits_if_trigger_perfect"]) == (4,3,1,1,1,2)
