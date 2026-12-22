"""Reconcile archived NQ minutes with the original daily analysis origins."""

import numpy as np
import pandas as pd

PRICES = ("open", "high", "low", "close")


def normalize_minutes(frame, zone, contract=None):
    """Normalize documented bar-start timestamps without guessing trade dates."""
    rows = frame.copy()
    start = pd.to_datetime(rows.pop("timestamp"), format="ISO8601", errors="raise")
    if start.dt.tz is None:
        start = start.dt.tz_localize(zone, ambiguous="raise", nonexistent="raise")
    rows["start"] = start.dt.tz_convert("UTC")
    if "contract" not in rows:
        rows["contract"] = contract
    if "published_at" in rows:
        times = pd.to_datetime(rows.published_at, format="ISO8601", errors="raise")
        if times.dt.tz is None:
            raise ValueError("Publication timestamps must be time-zone aware")
        rows["published_at"] = times.dt.tz_convert("UTC")
    else:
        rows["published_at"] = pd.Series(
            pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]"
        )
    rows = rows.sort_values("start").reset_index(drop=True)
    values = rows.loc[:, [*PRICES, "volume"]].to_numpy(float)
    if (
        rows.start.isna().any()
        or rows.duplicated(["start", "contract"]).any()
        or not rows.start.eq(rows.start.dt.floor("min")).all()
        or not np.isfinite(values).all()
        or (values[:, :4] <= 0).any()
        or not np.equal(values[:, 4], values[:, 4].astype(int)).all()
        or (values[:, 4] < 0).any()
        or (rows.high < rows[["open", "close", "low"]].max(axis=1)).any()
        or (rows.low > rows[["open", "close"]].min(axis=1)).any()
    ):
        raise ValueError("Invalid minute timestamps, duplicates, OHLC or volume")
    end = rows.start + pd.Timedelta(minutes=1)
    if (rows.published_at.dropna() < end.loc[rows.published_at.notna()]).any():
        raise ValueError("A completed minute cannot precede the minute boundary")
    return rows


def aggregate_half_hours(rows):
    return (
        rows.set_index("start")
        .resample("30min")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            minutes=("open", "size"),
        )
        .dropna(subset=["open"])
    )


def session_audit(market, minutes):
    """Keep one record per frozen origin, including missing and rejected data."""
    indexed = minutes.set_index("start").sort_index()
    end = pd.to_datetime(market.session_end, utc=True, format="ISO8601")
    opened = pd.to_datetime(market.timestamp, utc=True, unit="s")
    available = pd.to_datetime(market.available_at, utc=True, format="ISO8601")
    if (
        not (opened.lt(end) & end.le(available)).all()
        or not opened.is_monotonic_increasing
        or not market.date.is_unique
        or (opened.iloc[1:].to_numpy() < end.iloc[:-1].to_numpy()).any()
    ):
        raise ValueError("Invalid market session boundaries")
    output = []
    for bar, left, right, cutoff in zip(
        market.itertuples(index=False), opened, end, available
    ):
        row = {
            "date": bar.date,
            "expected_contract": bar.contract,
            "status": "no_minutes",
            "minutes": 0,
            "same_contract_minutes": 0,
            "half_hours": 0,
            "expected_half_hours": len(
                pd.date_range(
                    left.floor("30min"), right, freq="30min", inclusive="left"
                )
            ),
            "minutes_without_timely_publication": 0,
        }
        a, b = indexed.index.searchsorted([left, right])
        if a == b:
            output.append(row)
            continue
        present = indexed.iloc[a:b]
        same = (
            present.loc[present.contract.eq(bar.contract)]
            if bar.valid_contract
            else present.iloc[:0]
        )
        contracts = sorted(present.contract.dropna().unique().tolist())
        if same.empty and (
            len(contracts) > 1 or (contracts and present.contract.isna().any())
        ):
            output.append(
                {
                    **row,
                    "minutes": len(present),
                    "observed_contracts": contracts,
                    "status": "different_contract",
                }
            )
            continue
        use = same if not same.empty else present
        blocks = aggregate_half_hours(use.reset_index())
        row.update(
            minutes=len(present),
            same_contract_minutes=len(same),
            half_hours=len(blocks),
            observed_contracts=contracts,
            session_open_price=float(use.open.iloc[0]),
            traded_high=float(use.high.max()),
            traded_low=float(use.low.min()),
            last_trade_price=float(use.close.iloc[-1]),
            minute_volume=int(use.volume.sum()),
            first_minute=use.index[0].isoformat(),
            last_minute=use.index[-1].isoformat(),
            minutes_without_timely_publication=int(
                (use.published_at.isna() | use.published_at.gt(cutoff)).sum()
            ),
        )
        if not bar.valid_contract:
            row["status"] = "unverified_daily_contract"
        elif same.empty:
            row["status"] = (
                "different_contract"
                if row["observed_contracts"]
                else "missing_contract_id"
            )
        elif len(blocks) != row["expected_half_hours"]:
            row["status"] = "incomplete_half_hours"
        elif row["minutes_without_timely_publication"]:
            row["status"] = "publication_unverified_or_late"
        else:
            row["status"] = "eligible"
        output.append(row)
    return pd.DataFrame(output)
