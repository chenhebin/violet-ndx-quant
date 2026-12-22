import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.nested_wave import child_phases, fit_shifts, forecast
from experiments.nested_wave_study import rank_within


def test_leg_count_uses_confirmation_and_resets_at_new_parent():
    dates = list("abcdefghij")
    market = pd.DataFrame(dict(date=dates, valid_contract=True, segment=0,
                               index_close=[4, 8, 5, 9, 6, 10, 8, 11, 7, 12]))
    diag = pd.DataFrame(dict(diag_s0_confirmed_date=[""]+dates[1:],
                             diag_s0_pivot_date=[""]+dates[:-1],
                             diag_s1_confirmed_date=["", "", "c", "c", "c", "c", "c", "h", "h", "h"],
                             diag_s1_pivot_date=["", "", "a", "a", "a", "a", "a", "f", "f", "f"]))
    forms = np.array(["unresolved"]*2 + ["down_other"]*5 + ["up_other"]*3)
    phases, counts, signs = child_phases(market, diag, forms)
    assert counts.tolist() == [0, 0, 1, 2, 3, 4, 5, 1, 2, 3]
    assert phases.tolist() == [-1, -1, 1, 0, 3, 2, 3, 1, 0, 3]
    assert signs.tolist() == [0, 0, 1, 1, 1, 1, 1, -1, -1, -1]
    market.loc[9, "valid_contract"] = False
    assert child_phases(market, diag, forms)[0][-1] == -1


def test_continuation_symmetry_centering_and_unsupported_phase():
    groups = np.array(list("aaaabbbbccc"))
    phases = np.array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2, -1])
    signs = np.array([1]*4 + [-1]*7)
    returns = np.array([-1, -1, 1, 1, 1, 1, -1, -1, 0, 1, 1])
    shifts = fit_shifts(groups, phases, signs, returns)
    assert shifts["a", 1] == pytest.approx(shifts["b", 1])
    assert shifts["a", 1] > 0
    assert shifts["a", 1] == pytest.approx(-shifts["a", 0])
    assert ("c", 2) not in shifts and ("a", 3) not in shifts


def test_ranking_with_ties_and_strict_episode_boundaries():
    rows = pd.DataFrame(dict(fit_date=np.repeat(list("abcd"), 4), trend="up", price="a", form="up_other",
                             episode=[0, 0, 1, 1]*4, realized_return=[-1, 1, -1, 1]*4,
                             p_down=[.8, .8, .4, .2]*4))
    result = rank_within(rows, True)
    assert result["pairs"] == 8 and result["auc"] == .75
    assert rank_within(rows, False)["pairs"] == 16


@pytest.mark.parametrize("h", [1, 5])
def test_daily_entry_reproduces_replay_and_ignores_future(h):
    m = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1810].copy()
    vintage = pd.DataFrame([dict(vintage="2020-01-02", observation="2020-01-02", previous="2019-12-20",
                                 usable_from="2020-01-03T05:00:00Z", relative_change=.02)])
    anchor, at = 1774, 1800
    replay = forecast(m, vintage, h, anchor, anchor, at+2)
    m.loc[at+1:, ["index_high", "index_low", "index_close"]] *= 1.8
    daily = forecast(m, vintage, h, anchor, at, at)
    pd.testing.assert_frame_equal(daily, replay[replay.date == m.date.iat[at]].reset_index(drop=True))
    assert (replay.latest_label_at <= replay.available_at).all()
    assert (replay.q10_return <= replay.q50_return).all() and (replay.q50_return <= replay.q90_return).all()
