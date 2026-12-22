import numpy as np
import pandas as pd
import pytest

from experiments.calendar_spread_audit import align, next_symbol, run as audit
from experiments.calendar_spread_study import REFERENCE, ROOT, forecast, read, spread_changes


def test_roll_missing_quote_zero_volume_and_late_quote():
    n = 20
    dates = pd.date_range("2023-01-01", periods=n).astype(str)
    near = pd.Series(["NQZ2023"]*9 + ["NQH2024"]*11)
    assert next_symbol(near[0]) == "NQH2024"
    cutoff = pd.to_datetime(dates, utc=True)
    market = pd.DataFrame(dict(date=dates, contract=near, close=100, available_at=cutoff,
                               valid_contract=True, roll=near.ne(near.shift())))
    first = pd.DataFrame(dict(date=dates, symbol=near, close=100, available_at=cutoff, volume=40, complete=True))
    second = first.assign(symbol=near.map(next_symbol), close=np.arange(n)+101.)
    second.loc[6,"volume"] = 0
    second.loc[15,"available_at"] += pd.Timedelta(minutes=1)
    second = second.drop(19)
    pairs = align(market, pd.concat([first,second],ignore_index=True))
    assert not pairs.both_traded.iloc[[6,15,19]].any()
    available = spread_changes(pairs).notna()
    assert np.flatnonzero(available).tolist() == [5,14]


@pytest.mark.parametrize("h", [1,5])
def test_daily_spread_probability_matches_replay_and_exact_prior_fallback(h):
    market = pd.read_parquet(ROOT/read(REFERENCE/"protocol.json")["market_path"]).iloc[:1805]
    pair = pd.read_parquet(audit()/"pairs.parquet").iloc[:1805].copy()
    pair.loc[1798,"both_traded"] = False
    replay = forecast(market, pair, h, 1774, 1774, 1804)
    for point in (1797,1798):
        daily = forecast(market.iloc[:point+1], pair.iloc[:point+1], h, 1774, point, point)
        pd.testing.assert_frame_equal(daily,replay[replay.date.eq(market.date.iat[point])].reset_index(drop=True))
    assert not daily.used.iat[0] and daily.p_up.iat[0] == daily.prior.iat[0]

