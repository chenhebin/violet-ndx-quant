import numpy as np
import pandas as pd
import pytest

from experiments import trend_path
from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.option_vintages import align, parse


def example_vintages():
    return pd.DataFrame([{"vintage":"2020-06-01","observation":"2020-06-01","previous":"2020-05-22",
                          "usable_from":"2020-06-02T04:00:00+00:00","relative_change":.1}])


def test_named_vintage_and_conservative_cutoff():
    dates = pd.date_range("2020-05-26",periods=7)
    data = pd.DataFrame({"observation_date":dates, "VXNCLS_20200601":list(range(15,22)),
                         "VIXCLS_20200601":[12]*7})
    assert parse(data.to_csv(index=False).encode(), ["2020-06-01"])[0]["relative_change"] > 0
    with pytest.raises(ValueError):
        parse(data.rename(columns={"VIXCLS_20200601":"VIXCLS_20261117"}).to_csv(index=False).encode(), ["2020-06-01"])
    market = pd.DataFrame({"date":["2020-06-01","2020-06-02"], "available_at":[
        "2020-06-01T22:10:00Z","2020-06-02T03:59:00Z"]})
    assert align(market, example_vintages()).relative_change.isna().all()
    market.loc[1,"available_at"] = "2020-06-02T04:00:00Z"
    assert align(market, example_vintages()).relative_change.iat[1] == .1


def test_unresolved_and_sparse_branches_keep_parent_evidence():
    skip = trend_path.SKIP
    keys = np.array([["rising","pullback",skip,skip,skip],
                     ["rising","pullback","counter_structure",skip,skip],
                     ["falling","aligned",skip,skip,skip]])
    book = trend_path.branch_distributions(keys, np.array([.02,-.02,0.0]), np.ones(3))
    parent = book[("rising","pullback")][0]
    assert book[("rising","pullback",skip)][0] == parent
    child = book[("rising","pullback","counter_structure")]
    assert 0 < child[0] < parent and child[2] == 1
    assert book[()][0] == pytest.approx(.5)
    assert np.isclose(child[3].sum(),1)


@pytest.mark.parametrize("h", [1,5])
def test_replay_and_daily_use_identical_decision_path(h):
    market = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1810].copy()
    v = example_vintages()
    anchor, target = 1774, 1798
    replay = trend_path.forecast(market, v, h, anchor, anchor, 1805)
    market.loc[target+1:, ["index_open","index_close","index_low","index_high","volume"]] *= 4
    at = trend_path.forecast(market, v, h, anchor, target, target)
    pd.testing.assert_frame_equal(at, replay.loc[replay.date.eq(market.date.iat[target])].reset_index(drop=True))
    assert at.stage.tolist() == list(trend_path.STAGES)
    assert at.iloc[-1].p_up == at.iloc[-2].p_up
    assert np.allclose(at.p_up + at.p_down,1)
    assert at.latest_label_at.eq(market.available_at.iat[anchor+21]).all()
    assert ((at.q10_return<=at.q50_return) & (at.q50_return<=at.q90_return)).all()



def test_price_precedence_and_conditional_auxiliaries(monkeypatch):
    dates = pd.date_range("2020-05-24", periods=10).strftime("%Y-%m-%d")
    market = pd.DataFrame({"date": dates, "available_at": [d+"T22:10:00Z" for d in dates],
                           "segment": 0, "index_low": 99., "index_high": 101., "index_close": 100.})
    market.loc[8, "index_close"] = 98.
    market.loc[8, "index_low"] = 98.
    f = pd.DataFrame(index=market.index)
    defaults = {"return_20":.03, "return_5":.01, "return_1":-.01, "s1_partial_bear":0,
                "s1_partial_bull":0, "s1_impulse_up":0, "s1_impulse_down":0, "s1_leg_direction":-1,
                "s1_bull_breakout":0, "s1_bear_breakdown":0, "s1_structure_ready":1,
                "close_location":.1, "volume_relative":1.5, "atr_fraction":.02, "eligible":True}
    for k,v in defaults.items():
        f[k] = v
    f.loc[8, "return_5"] = -.02
    f.loc[9, "s1_partial_bear"] = 1
    monkeypatch.setattr(trend_path, "build_features", lambda _: f)
    states = trend_path.states(market, example_vintages())
    assert states.price.iat[8] == "breach" and states.volume.iat[8] == "counter_pressure"
    assert states.volume.iat[7] == states.options.iat[7] == trend_path.SKIP
    assert states.wave.iat[9] == "counter_structure" and states.options.iat[9] == "relative_risk_rising"
    f.loc[9, "s1_bull_breakout"] = 1
    conflict = trend_path.states(market, example_vintages())
    assert conflict.wave.iat[9] == conflict.options.iat[9] == trend_path.SKIP


def test_later_option_versions_cannot_change_an_earlier_decision():
    market = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1810].copy()
    anchor = 1774
    day = pd.to_datetime(market.date)
    vintages = pd.DataFrame({"vintage":market.date, "observation":market.date, "previous":day.shift(5).dt.strftime("%Y-%m-%d"),
                             "usable_from":(day+pd.Timedelta(days=1)).dt.tz_localize("America/New_York").dt.tz_convert("UTC"),
                             "relative_change":np.where(np.arange(len(day))%2, .02, -.02)})
    replay = trend_path.forecast(market, vintages, 5, anchor, anchor, 1808)
    used = replay[(replay.stage == "options") & replay.applied]
    assert len(used) > 0
    point = used.iloc[len(used)//2]
    target = pd.Index(market.date).get_loc(point.date)
    vintages.loc[vintages.vintage.ge(point.date),"relative_change"] = 9
    daily = trend_path.forecast(market, vintages, 5, anchor, target, target)
    expected = replay[replay.date.eq(point.date)].reset_index(drop=True)
    pd.testing.assert_frame_equal(daily, expected)
    assert point.option_vintage < point.date
