"""Verify cash-close timing, missing source behavior and point-in-time parity."""

import numpy as np
import pandas as pd
import pytest

from experiments.breadth import REFERENCE, ROOT, forecast_pair, read
from experiments.breadth_data import COLUMNS, FOLDER, align_breadth, load_indices


def test_breadth_requires_previous_nq_session_after_new_york_midnight():
    days = pd.bdate_range("2024-07-08", periods=10).strftime("%Y-%m-%d")
    market = pd.DataFrame({"date": days, "available_at": days + "T21:10:00Z"})
    indices = pd.DataFrame(
        {"NDX": 100.0, "NDXE": 100 * np.exp(0.01 * np.arange(len(days)))},
        index=days,
    )
    market.loc[7, "available_at"] = f"{days[7]}T03:59:59Z"
    result = align_breadth(market, pd.Series(0.02, index=market.index), indices)
    assert result.loc[6, "index_date"] == days[5]
    assert result.loc[6, list(COLUMNS)].tolist() == pytest.approx([0.01, 0.05, 0.001])
    assert pd.isna(result.loc[7, "index_date"])

    incomplete = indices.copy()
    incomplete.loc[days[3], "NDXE"] = np.nan
    gaps = align_breadth(market, pd.Series(0.02, index=market.index), incomplete)
    assert pd.isna(gaps.loc[6, "index_date"])
    assert pd.isna(gaps.loc[4, COLUMNS[0]])


def test_real_origin_uses_same_prediction_and_falls_back_when_cash_close_is_missing():
    protocol = read(REFERENCE / "protocol.json")
    market = pd.read_parquet(ROOT / protocol["market_path"]).iloc[:1830]
    indices = load_indices(ROOT / "data" / FOLDER / "manifest.json")
    anchor, origin = 1750, 1804
    for horizon in (1, 5):
        block = forecast_pair(market, indices, horizon, anchor, origin - 2, origin + 9)
        expected = block.loc[block.date.eq(market.date.iloc[origin])].reset_index(drop=True)
        assert expected.breadth_used.iloc[0]
        changed = indices.copy()
        changed.loc[changed.index >= market.date.iloc[origin], "NDXE"] *= 2
        prefix = market.iloc[: origin + 1]
        exact = forecast_pair(prefix, changed, horizon, anchor, origin, origin)
        pd.testing.assert_frame_equal(exact, expected, atol=1e-12, rtol=0)
        changed.loc[market.date.iloc[origin - 1], "NDXE"] = np.nan
        fallback = forecast_pair(prefix, changed, horizon, anchor, origin, origin)
        assert not fallback.breadth_used.iloc[0]
        assert fallback.breadth.iloc[0] == fallback.nq_only.iloc[0]
