"""Guard exact ALFRED version identity, time zones, and replay parity."""

from io import StringIO

import pandas as pd
import pytest

from experiments.rates.model import align_rates, forecast_pair
from experiments.rates.run import DAILY, ROOT, VINTAGE_MANIFEST, checked_rates, read
from experiments.rates.vintages import read_vintage


def test_archive_header_must_match_explicit_vintage_and_exclude_later_observations():
    correct = "observation_date,DGS2_20261106\n2026-11-05,4.46\n"
    assert read_vintage(StringIO(correct), "2026-11-06") == (
        pd.Timestamp("2026-11-05"),
        4.46,
    )
    revised = correct.replace("20261106", "20261117")
    with pytest.raises(ValueError, match="vintage column"):
        read_vintage(StringIO(revised), "2026-11-06")
    with pytest.raises(ValueError, match="Invalid ALFRED observations"):
        read_vintage(StringIO(correct + "2026-11-09,4.56\n"), "2026-11-06")


def test_monthly_cutoff_and_missing_vintage_never_interpolate():
    vintage = pd.DataFrame(
        {
            "vintage": ["2024-05-31", "2024-06-30", "2024-08-31"],
            "available_at": [
                "2024-06-01T04:00:00Z",
                "2024-07-01T04:00:00Z",
                "2024-09-01T04:00:00Z",
            ],
            "latest_observation": ["2024-05-30", "2024-06-28", "2024-08-30"],
            "rate_percent": [4.8, 4.7, 4.1],
        }
    )
    cutoffs = pd.Series(
        [
            "2024-07-01T03:59:59Z",
            "2024-07-01T04:00:00Z",
            "2024-08-21T16:00:00Z",
            "2024-09-03T20:00:00Z",
        ]
    )
    aligned = align_rates(cutoffs, pd.Series([0.03] * 4), vintage)
    assert aligned.ust2y_percent.iloc[:2].tolist() == [4.8, 4.7]
    assert aligned.ust2y_change_from_previous_month_pp.iloc[1] == pytest.approx(-0.1)
    assert pd.isna(aligned.ust2y_percent.iloc[2])
    assert pd.isna(aligned.ust2y_change_from_previous_month_pp.iloc[3])


def test_real_snapshot_single_origin_reproduces_replay_after_future_rate_mutation():
    src = ROOT / read(DAILY / "protocol.json")["market_path"]
    market = pd.read_parquet(src).iloc[:1790]
    rates = checked_rates(VINTAGE_MANIFEST)
    base = forecast_pair(market, rates, 5, 1740, 1740, 1789)
    expected = base.loc[base.date == market.date.iloc[1778]].iloc[0]
    assert expected.rates_used
    changed = rates.copy()
    revised = pd.to_datetime(changed.available_at, utc=True) > pd.Timestamp(
        expected.available_at
    )
    changed.loc[revised, "rate_percent"] *= 2
    actual = forecast_pair(market.iloc[:1779], changed, 5, 1740, 1778, 1778).iloc[0]
    assert actual.rate_vintage == expected.rate_vintage
    assert actual.model_id_rates == expected.model_id_rates
    assert actual.p_up_rates == pytest.approx(expected.p_up_rates, abs=1e-14)
