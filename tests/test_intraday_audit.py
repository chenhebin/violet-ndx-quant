"""Guard publication cutoffs, time zone conversion, and exact contract matching."""

import pandas as pd
import pytest

from experiments.intraday.audit import normalize_minutes, session_audit


def dated_sessions():
    starts = pd.to_datetime(["2026-03-08T22:00:00Z", "2026-03-09T22:00:00Z"])
    return pd.DataFrame(
        {
            "date": ["2026-03-09", "2026-03-10"],
            "timestamp": [int(t.timestamp()) for t in starts],
            "session_end": ["2026-03-09T21:00:00Z", "2026-03-10T21:00:00Z"],
            "available_at": ["2026-03-09T21:10:00Z", "2026-03-10T21:10:00Z"],
            "contract": ["CME_MINI:NQH2026", "CME_MINI:NQM2026"],
            "valid_contract": True,
        }
    )


def chart(contract):
    periods = pd.date_range("2026-03-08 17:00", periods=46, freq="30min")
    # A minute from each half-hour. Publication of the completed minute follows its start.
    release = periods.tz_localize("America/Chicago") + pd.Timedelta(minutes=1)
    return pd.DataFrame(
        {
            "timestamp": periods,
            "published_at": release,
            "contract": contract,
            "open": 100.0,
            "high": 101.0,
            "low": 99.5,
            "close": 100.75,
            "volume": 1,
        }
    )


def test_session_only_counts_expected_contract_and_excludes_next_open():
    market = dated_sessions()
    a = chart(market.contract.iloc[0])
    a = pd.concat([a, a.assign(contract=market.contract.iloc[1])], ignore_index=True)
    next_open = chart(market.contract.iloc[0]).iloc[[0]].copy()
    next_open.timestamp += pd.Timedelta(days=1)
    next_open.published_at += pd.Timedelta(days=1)
    minute = normalize_minutes(
        pd.concat([a, next_open], ignore_index=True), "America/Chicago"
    )
    table = session_audit(market, minute)
    assert table.status.tolist() == ["eligible", "different_contract"]
    assert table.same_contract_minutes.tolist() == [46, 0]
    assert table.minutes.tolist() == [92, 1]
    assert table.minute_volume.iloc[0] == 46


def test_late_publication_missing_bucket_and_early_end_time():
    market = dated_sessions()
    a = chart(market.contract.iloc[0])
    a.loc[a.index[-1], "published_at"] = pd.Timestamp("2026-03-09T16:11:00-05:00")
    late = session_audit(market, normalize_minutes(a, "America/Chicago"))
    assert late.status.iloc[0] == "publication_unverified_or_late"
    missing = session_audit(
        market, normalize_minutes(a.drop(index=4), "America/Chicago")
    )
    assert missing.status.iloc[0] == "incomplete_half_hours"
    a.loc[0, "published_at"] -= pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="minute boundary"):
        normalize_minutes(a, "America/Chicago")
