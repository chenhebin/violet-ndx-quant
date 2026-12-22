import pandas as pd
import pytest

from experiments.daily_structure.run import PROJECT, ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.wave_outlook import STUDY, historical_context, human_report, outlook


def test_report_will_not_use_unreleased_development_evidence():
    before = "2026-11-18T07:02:06+00:00"
    rows = outlook(PROJECT, pd.DataFrame(), before, (1,5))
    assert all(row["status"] == "unavailable_at_cutoff" for row in rows.values())
    assert all("candidate_p_up" not in row for row in rows.values())


def test_comparable_origins_exclude_flat_future_and_other_context():
    history = pd.DataFrame(dict(date=list("abcdef"), matured_date=list("cehghi"),
                                trend="up",price="aligned",form="up_other",episode=[1,1,2,3,4,5],
                                child_phase=[1,1,1,1,0,1],realized_return=[1.,-1.,1.,0.,1.,1.]))
    row = pd.Series(dict(trend="up", price="aligned",form="up_other",child_phase=1,date="g"))
    assert historical_context(history,row) == dict(origins=2,up=1,down=1,distinct_parent_episodes=1)


@pytest.fixture(scope="module")
def replay():
    spec = read(REFERENCE/"protocol.json")
    market = pd.read_parquet(ROOT/spec["market_path"], filters=[("date","<=",spec["development_end"])])
    return outlook(PROJECT, market, "2026-11-18T07:05:00Z", (1,5))


@pytest.mark.parametrize("h", [1,5])
def test_report_matches_sealed_replay_for_each_horizon(h, replay):
    end = pd.read_parquet(PROJECT.artifacts/f"studies/{STUDY}/development/h{h}/scored.parquet").iloc[-1]
    shown = replay[h]
    for key, original in (("candidate_p_up","p_up"),("parent_p_up","parent_p_up"),
                          ("has_training_support","supported"),("confirmed_child_legs","completed_children"),
                          ("fit_date","fit_date"),("last_label_available_at","latest_label_at")):
        assert shown[key] == end[original]
    assert shown["child_change_up_pp"] == pytest.approx(100*(end.p_up-end.parent_p_up))
    assert shown["development_evidence"]["qualified"] is False
    counts = shown["training_support"]
    assert counts["mature_window"] == 1260
    assert (counts["same_phase"] > 0 and counts["distinct_phases"] > 1) == bool(end.supported)


def test_readable_report_distinguishes_equal_baseline_and_research(replay):
    row = dict(horizon=5,p_up=.5,p_down=.5,historical_frequency_reference=.5,research_wave=replay[5])
    text = human_report(dict(information_as_of="2026-11-18T07:05Z",origin="2024-10-30",forecasts=[row]))
    assert "双方概率相同" in text and "尚待独立前向验证" in text
    assert "58.25%" in text and "61.04%" in text
