"""Protect lagged external feature alignment and the daily prediction boundary."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.volatility.model import align_vix, forecast_pair, read_vix
from violet_nas_preview_gen.project import Project


def test_exact_prior_nq_session_and_cboe_observation_count(tmp_path):
    file = tmp_path / "vix.csv"
    dates = pd.bdate_range("2003-09-19", periods=12)
    pd.DataFrame({"DATE": dates.strftime("%m/%d/%Y"), "CLOSE": range(10, 22)}).to_csv(
        file, index=False
    )
    source = read_vix(file)
    assert source.index[0] == "2003-09-22"
    nq = pd.Series(["2003-09-30", "2003-10-01", "2003-10-04", "2003-10-06"])
    returns = pd.Series([0.0, -0.02, 0.05, -0.01])
    aligned = align_vix(nq, returns, source)
    assert aligned.vix_source_date.iloc[1] == "2003-09-30"
    level = np.log(source.loc["2003-09-30"])
    assert aligned.log_vix.iloc[1] == level
    assert aligned.log_vix_change_5.iloc[1] == pytest.approx(
        level - np.log(source.loc["2003-09-23"])
    )
    assert aligned.log_vix_x_nq_return_5.iloc[1] == pytest.approx(level * -0.02)
    assert aligned.iloc[-1].isna().all()


@pytest.mark.parametrize("horizon", [1, 5])
def test_single_origin_matches_replay_even_with_future_changes_and_missing_vix(horizon):
    project = Project()
    study = project.artifacts / "studies/9047167be2a04abab817e3d2a7fcbf7e"
    protocol = json.loads((study / "protocol.json").read_text())
    market = pd.read_parquet(project.root / protocol["market_path"]).iloc[:1766].copy()
    source = project.root / "data/external/cboe/availability-audit.json"
    close = read_vix(
        project.root / json.loads(source.read_text())["files"]["VIX"]["file"]
    )
    anchor, origin = 1740, 1762
    replay = forecast_pair(market, close, horizon, anchor, anchor, 1765)
    expected = replay.iloc[origin - anchor]
    assert expected.vix_used
    assert expected.vix_source_date == market.date.iloc[origin - 1]

    changed = close.copy()
    changed.loc[market.date.iloc[origin] :] *= 3
    daily = forecast_pair(
        market.iloc[: origin + 1], changed, horizon, anchor, origin, origin
    ).iloc[0]
    assert daily.model_id_vix == expected.model_id_vix
    assert daily.p_up_vix == pytest.approx(expected.p_up_vix, abs=1e-14)
    assert pd.Timestamp(daily.latest_training_outcome_at) <= pd.Timestamp(
        daily.available_at
    )

    missing = changed.drop(market.date.iloc[origin - 1])
    fallback = forecast_pair(market, missing, horizon, anchor, origin, origin).iloc[0]
    assert not fallback.vix_used
    assert fallback.p_up_vix == fallback.p_up_nq_only
    assert fallback.date == expected.date
