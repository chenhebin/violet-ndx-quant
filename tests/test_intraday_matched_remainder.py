import numpy as np
import pandas as pd

from experiments.intraday.matched_remainder import (
    FEATURES, audit_trades, compare_replay, normalize_trades, replay, session_requests, window_for,
)


def bar(start, end):
    return pd.DataFrame(dict(date=["2026-11-09"],valid_contract=[True],contract=["CME_MINI:NQZ2026"],
                             timestamp=[int((start-pd.Timedelta(hours=8)).timestamp())],
                             session_end=[end+pd.Timedelta(hours=1)],
                             available_at=[end+pd.Timedelta(hours=1,minutes=10)],
                             low=[27000.],high=[28000.]))


def sample(start):
    stamps = pd.date_range(start,periods=60,freq="min")+pd.Timedelta(milliseconds=100)
    return pd.DataFrame(dict(ts_event=stamps,ts_recv=stamps+pd.Timedelta(milliseconds=2),
                             price=27500+np.arange(60)*.25,size=1,symbol="NQZ6",
                             instrument_id=41,publisher_id=1,flags=0,rtype=0))


def test_dated_contract_and_utc_capture_gate():
    start,end = window_for("2026-11-09")
    assert start.hour == 20
    assert window_for("2026-08-24")[0].hour == 19
    market = bar(start,end)
    requests = session_requests(market)
    raw = sample(start)
    good = audit_trades(requests,market,normalize_trades(raw)).iloc[0]
    assert good.admitted and good.minutes == 60 and good.hour_return > 0
    raw.loc[59,"ts_recv"] = requests.cutoff.iat[0]+pd.Timedelta(seconds=1)
    assert audit_trades(requests,market,normalize_trades(raw)).status.iat[0] == "unverified_or_late_receipt"
    raw = sample(start)
    raw.loc[59,"flags"] = 8
    assert not audit_trades(requests,market,normalize_trades(raw)).admitted.iat[0]
    raw = sample(start)
    raw.loc[59,"symbol"] = "NQH7"
    assert audit_trades(requests,market,normalize_trades(raw)).status.iat[0] == "incomplete_hour"
    raw["ts_recv"] = raw.ts_recv.dt.tz_localize(None)
    assert not audit_trades(requests,market,normalize_trades(raw)).admitted.iat[0]


def test_offset_fit_waits_for_fifth_session_and_preserves_every_origin():
    n = 24
    times = pd.bdate_range("2026-08-03",periods=n+5,tz="UTC")
    x = np.arange(n)
    ledger = pd.DataFrame(dict(date=times[:n].strftime("%Y-%m-%d"),p_up=.55,
                               available_at=times[:n],label_available_at=times[5:],
                               realized_return=np.where(x%2,1.,-1.)))
    features = ledger[["date"]].assign(hour_return=x%2,last_half_change=x*.1,path_efficiency=np.sin(x))
    scored = replay(ledger,features)
    assert len(scored) == n
    assert not scored.applied.iloc[:8].any()
    assert scored.applied.iloc[8:].all()
    ledger.loc[8:,"realized_return"] *= -1
    features.loc[9:,"hour_return"] *= 2
    revised = replay(ledger,features)
    np.testing.assert_array_equal(scored.p_up.iloc[:9],revised.p_up.iloc[:9])
    assert compare_replay(replay(ledger,features.iloc[:0]))["after_full"] is None
    assert (replay(ledger,features.iloc[:0]).p_up == ledger.p_up).all()
    assert set(FEATURES).issubset(features.columns)
