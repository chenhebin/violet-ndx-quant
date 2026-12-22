import numpy as np
import pandas as pd
import pytest

from experiments.intraday.trade_flow import minute_flow, reconcile, session_rows, volume_proxy
from scripts.audit_branch_capacity import capacity


def ticks():
    return pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-02T12:00:02Z", "2024-01-02T12:00:02Z"]),
        "price": [100., 100.5], "volume": np.array([3, 4], dtype="uint32"),
        "bid_sz": np.array([2, 0], dtype="uint32"), "ask_sz": [0, 4],
        "trade_count": [2, 1], "symbol": "NQH4", "exchange": "CME",
    })


def test_same_timestamp_and_unclassified_volume_are_preserved():
    result = minute_flow(ticks(), "NQH4").iloc[0]
    assert (result.open, result.close, result.volume, result.unknown) == (100, 100.5, 7, 1)
    assert result.bid_sz - result.ask_sz == -2


def test_invalid_volume_and_wrong_expiry_are_rejected():
    trades = ticks()
    trades.loc[0, "bid_sz"] = 4
    with pytest.raises(ValueError):
        minute_flow(trades, "NQH4")
    with pytest.raises(ValueError):
        minute_flow(ticks(), "NQM4")


def test_trade_window_and_archive_deadline():
    minutes = minute_flow(ticks(), "NQH4")
    start = minutes.index[0]
    end = start + pd.Timedelta(minutes=1)
    market = pd.DataFrame([dict(date="2024-01-02", timestamp=int(start.timestamp())-60,
                                session_end=end.isoformat(), available_at=end.isoformat(),
                                valid_contract=True, contract="NQH4", volume=20)])
    result = session_rows(minutes, market, start, end, end+pd.Timedelta(hours=1),"NQH4")
    assert result[0]["minutes"] == 1
    assert set(result[0]["rejected"]) == {"partial_session_window","daily_volume_not_reconciled",
                                          "archive_published_after_cutoff","exchange_aggressor_unverified"}


def test_proxy_uses_only_reconciled_complete_half_hours():
    index = pd.date_range("2024-01-02T00:00Z", periods=60, freq="min")
    reference = pd.DataFrame(dict(open=10, close=9, high=10, low=9, volume=2), index=index)
    measured = reference.assign(bid_sz=0, ask_sz=2)
    measured.loc[index[37],"high"] = 11
    output = volume_proxy(reference, measured)
    assert list(output.index) == [index[0]]
    assert output.iloc[0].observed_fraction == -1
    assert output.iloc[0].proxy_fraction == 1
    assert reconcile(measured, reference, ["high"])["all_fields_match"] == 59


def test_capacity_upper_bounds_with_and_without_separation():
    frame = pd.DataFrame(dict(state=["a"]*5+["b"]*3, realized_return=[1]*4+[0,-1,-1,np.nan]))
    _, perfect = capacity(frame, ["state"])
    assert perfect["nonflat"] == 6
    assert perfect["best_accuracy_at_both_targets"] == pytest.approx(1)
    frame["state"] = "single"
    _, none = capacity(frame, ["state"])
    assert none["best_balanced_accuracy"] == .5
    assert none["best_accuracy_at_both_targets"] is None
    assert none["best_accuracy_at_target_recall"] == pytest.approx((.2*2+.8*4)/6)
