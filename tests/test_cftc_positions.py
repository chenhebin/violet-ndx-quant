"""Check revision embargo, stale-report handling and daily/replay equality."""

import pandas as pd
import pytest

from experiments.cftc_ablation import REFERENCE, ROOT, forecast, read
from experiments.cftc_positions import CHANGE, NET, align_positions, load_snapshot


def test_older_revision_does_not_displace_a_newer_report():
    reports = pd.DataFrame({
        "report": pd.to_datetime(["2024-07-02", "2024-07-09", "2024-07-16", "2024-07-23"]),
        "usable_from": pd.to_datetime(
            ["2024-07-24T04:00:00Z", "2024-07-13T04:00:00Z", "2024-07-20T04:00:00Z", "2024-07-27T04:00:00Z"],
            utc=True,
        ),
        NET: [-0.1, 0.1, 0.2, 0.0],
    })
    days = pd.Series(["2024-07-18", "2024-07-22", "2024-07-24", "2024-07-27", "2024-08-08"])
    cutoffs = days + "T22:00:00Z"
    aligned = align_positions(cutoffs, days, pd.Series(0.1, index=days.index), reports)
    assert pd.isna(aligned.loc[0, NET])
    assert aligned.loc[1, CHANGE] == pytest.approx(0.1)
    assert aligned.loc[2, "report"] == pd.Timestamp("2024-07-16")
    assert aligned.loc[3, CHANGE] == pytest.approx(-0.2)
    assert pd.isna(aligned.loc[4, NET])


def test_real_single_origin_matches_replay_when_future_positions_change():
    source = read(REFERENCE / "protocol.json")
    market = pd.read_parquet(ROOT / source["market_path"])
    index = pd.Index(market.date)
    anchor = index.get_loc(source["development_start"])
    origin = index.get_loc("2024-07-23")
    reports = load_snapshot(ROOT / "data/external/cftc-tff/057b92912ab11b503d38752f")
    cutoff = pd.Timestamp(market.available_at.iloc[origin])
    changed = reports.copy()
    changed.loc[changed.usable_from > cutoff, NET] = 0.99
    for h in (1, 5):
        replay = forecast(market, reports, h, anchor, origin - 2, origin + 5)
        expected = replay.loc[replay.date.eq(market.date.iloc[origin])].reset_index(drop=True)
        actual = forecast(market.iloc[: origin + 1], changed, h, anchor, origin, origin)
        assert expected.used.iloc[0]
        pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-12)
