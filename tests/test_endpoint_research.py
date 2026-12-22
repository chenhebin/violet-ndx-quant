import numpy as np
import pandas as pd
import pytest

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.endpoint_acceptance import acceptance
from experiments.endpoint_model import forecast, outcomes, summarize, wave_adjustments
from experiments.endpoint_study import date_audit


def test_remainder_label_waits_for_fifth_settlement_and_uses_first_as_base():
    m = pd.DataFrame({"index_close": [100.,105.,103.,110.,109.,103.], "segment": 0})
    labels = outcomes(m, np.ones(len(m)))
    assert labels[0,0] == pytest.approx(np.log(1.05))
    assert labels[0,2] == pytest.approx(np.log(103/105))
    assert labels[0,0]+labels[0,2] == pytest.approx(labels[0,1])
    assert np.isnan(outcomes(m.iloc[:-1], np.ones(5))[0,2])
    m.loc[1:,"segment"] = 1
    assert np.isnan(outcomes(m, np.ones(len(m)))[0,2])


def test_conditional_probability_and_paired_paths():
    first = np.array([-.04, .02, .01, .03])
    rest = np.array([.01, -.04, -.01, .02])
    result = summarize(first+rest, 1)
    assert result["p_up"] == pytest.approx(1/3)
    assert result["p_flat"] == .25
    assert result["q90_return"] == pytest.approx(np.expm1(.05))


def test_wave_groups_require_distinct_episodes_and_use_equal_weights():
    key = (1, -1, "up_other", 1, 2)
    episode = np.r_[np.zeros(90), np.arange(1,10)]
    errors = np.r_[np.ones(90), np.full(9, 3.)]
    history = np.arange(len(episode))
    assert wave_adjustments([key]*len(episode),episode,errors,history[:-1])[key] == (0.,9)
    value, count = wave_adjustments([key]*len(episode),episode,errors,history)[key]
    assert count == 10
    assert value == pytest.approx(28/73)


def test_calendar_audit_keeps_missing_and_different_labels():
    d = ["2024-01-02","2024-01-04","2024-01-05","2024-01-08"]
    m = pd.DataFrame(dict(date=d,index_close=[10.,12.,8.,11.],segment=[0,0,1,1],valid_contract=True))
    a = date_audit(m,["2024-01-02","2024-01-03",*d[1:]],d[0],d[1],1)
    assert a.date.tolist() == d[:2]
    assert a.observed_target.tolist() == d[1:3]
    assert a.calendar_status.tolist() == ["missing_target_bar","unverified_contract_chain"]
    assert a.calendar_return.isna().all()


def test_full_gate_requires_advantage_over_each_baseline():
    payload = {"status":"passed", "horizons": {}}
    for h in (1,5):
        payload["horizons"][str(h)] = {"metrics":{"challenger":{
            "direction_diagnostics":{"down_recall":.3,"balanced_accuracy":.55,"down_precision":.6,"actual_down":100,"n":252},
            "uncertainty":{"balanced_gain_ci95":[.01,.08],"brier_improvement_ci95":[.001,.006],
                           "accuracy_gain_vs_frequency_ci95":[.002,.06]},
            "coverage":1.,"paired_accuracy_vs_always_up_ci95":[.003,.07]}}}
    assert acceptance(payload)["status"] == "passed"
    trial = payload["horizons"]["5"]["metrics"]["challenger"]
    trial["paired_accuracy_vs_always_up_ci95"][0] = 0
    assert acceptance(payload)["status"] == "failed_gates"
    trial["paired_accuracy_vs_always_up_ci95"][0] = .003
    trial["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0] = -.01
    assert acceptance(payload)["status"] == "failed_gates"
    assert acceptance({"status":"waiting_for_fixed_checkpoint"})["status"] == "waiting_for_fixed_checkpoint"


def test_live_query_equals_replay_and_does_not_observe_future_prices():
    spec = read(REFERENCE/"protocol.json")
    m = pd.read_parquet(ROOT/spec["market_path"],filters=[("date","<",spec["holdout_start"])])
    anchor = pd.Index(m.date).get_loc(spec["development_start"])
    today = anchor+24
    bulk = forecast(m,anchor,anchor,today+3)
    m.loc[today+1:,"index_close"] *= 1.8
    live = forecast(m,anchor,today,today)
    pd.testing.assert_frame_equal(live,bulk[bulk.date.eq(m.date.iat[today])].reset_index(drop=True))
    assert pd.to_datetime(live.latest_label_at,utc=True).le(pd.to_datetime(live.available_at,utc=True)).all()
    assert live.fallback.eq("").all()
    flat_day = m.index_close.iat[today]
    m.loc[today,["index_high","index_low"]] = flat_day
    missing = forecast(m,anchor,today,today)
    direct = missing[missing.arm.eq("direct")]
    assert direct.fallback.ne("").all()
    assert direct.p_up.between(0,1).all()
