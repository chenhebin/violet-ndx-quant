from datetime import date

import pandas as pd
import pytest

from scripts.audit_endpoint_dates import compare
from violet_nas_preview_gen.pit.targets import endpoint_dates, explain_direction


CALENDAR = {"timezone":"America/Chicago","session":"1700F1-1600","session_holidays":"20261126",
            "session-correction":"1700F2-1215:20261127","delay":600}


def test_target_names_for_holiday_short_session_and_weekend():
    both = endpoint_dates(CALENDAR,"2026-11-20","2026-11-20T22:10Z","both")
    assert both[1]["target_session"]=="2026-11-23"
    assert both[5]["target_session"]=="2026-11-30"
    friday = endpoint_dates(CALENDAR,"2026-11-25","2026-11-25T22:10Z","2026-11-27")
    assert friday[1]["target_session_end"]=="2026-11-27T18:15:00+00:00"
    with pytest.raises(ValueError,match="可选目标"):
        endpoint_dates(CALENDAR,"2026-11-20","2026-11-20T22:10Z","2026-11-26")
    with pytest.raises(ValueError,match="已结束"):
        endpoint_dates(CALENDAR,"2026-11-25","2026-11-27T18:17Z","2026-11-27")
    with pytest.raises(ValueError,match="缺少已完成"):
        endpoint_dates(CALENDAR,"2026-11-20","2026-11-23T22:12Z","both")


def test_frequency_tie_and_smoothed_counts_are_distinct_from_scoring():
    def row(p):
        return dict(p_up=p, recent_up_frequency=p, calibration_samples=252,fit_date="2026-11-10",
                    direction="up")
    tie = explain_direction(row(.5),"frequency")
    assert tie["mature_up"]==tie["mature_down"]==126
    assert tie["scored_direction"]=="up" and tie["probability_balance"]=="equal"
    assert not tie["direction_uses_today_features"]
    assert explain_direction(row(134/254),"frequency")["mature_up"]==133
    with pytest.raises(ValueError,match="不一致"):
        explain_direction(row(.51),"frequency")
    assert "mature_up" not in explain_direction(row(.51),"logistic")


def test_missing_bar_can_move_an_endpoint_without_changing_the_scoring_calendar():
    schedule = pd.bdate_range(date(2024,1,2),periods=9).strftime("%Y-%m-%d")
    dates = schedule.delete(3)
    result = compare(dates,schedule,dates[0],dates[2],5)
    assert result.observed_target.tolist()==dates[5:8].tolist()
    assert result.calendar_target.tolist()==schedule[5:8].tolist()


def test_daily_discrimination_controls_for_fit_and_counts_ties():
    from scripts.audit_daily_discrimination import same_fit

    # Between-fit drift does not provide within-fit ordering; one pair ties, one is correct.
    rows = pd.DataFrame(dict(date=list("abcd"),fit_date=["a","a","c","c"],
                       realized_return=[1,-1,1,-1],recent_up_frequency=[.4,.4,.7,.7],
                       raw_p_up=[.2,.2,.7,.6],p_up=[.1,.2,.8,.6]))
    result = same_fit(rows)
    assert result["pairs"]==2
    assert result["ordering"]["raw_p_up"]["value"]==.75
    assert result["ordering"]["p_up"]["value"]==.5
    assert result["ordering"]["recent_up_frequency"]["value"]==.5


def test_recall_ceiling_treats_only_disputed_dates_as_free():
    from scripts.audit_endpoint_dates import recall_ceiling

    scored = pd.DataFrame(dict(date=list("abcd"),realized_return=[-1,-1,1,-1],p_up=[.8,.4,.2,.9]))
    pairs = pd.DataFrame(dict(origin=list("abcd"),calendar_target=list("efgh"),observed_target=list("efxy")))
    bound = recall_ceiling(scored,pairs)
    assert bound["flexible_calls"]==1 and bound["maximum_recall"]==pytest.approx(2/3)
