"""Probe the chronology of a prior-high breach on a frozen daily price basis."""

import numpy as np
import pandas as pd


def prior_barriers(market):
    """Convert only previous same-segment daily highs to today's raw contract basis."""
    if not market.date.is_unique or not market.date.is_monotonic_increasing:
        raise ValueError("Daily observations must be strictly ordered")
    prior = market.index_high.where(market.valid_contract).groupby(market.segment).transform(
        lambda highs: highs.shift().rolling(20).max()
    )
    scale = market.index_close / market.close
    return (prior / scale).where(market.valid_contract & scale.gt(0))


def observe(bar, barrier, minutes):
    """Describe one session at the daily cutoff, separating sample traces from usable inputs.

    Input minutes have passed normalize_minutes. Missing grid points remain unknown.
    A venue closure inside a nominal session conservatively prevents full-grid admission.
    """
    opened = pd.Timestamp(bar.timestamp, unit="s", tz="UTC")
    end = pd.Timestamp(bar.session_end)
    cutoff = pd.Timestamp(bar.available_at)
    if not opened < end <= cutoff or end != end.floor("min") or opened != opened.floor("min"):
        raise ValueError("Invalid completed daily session")
    rows = minutes.loc[minutes.start.ge(opened) & minutes.start.lt(end)]
    same = rows.loc[rows.contract.eq(bar.contract)]
    # An anonymous continuous file is descriptive only. Never mix named instruments.
    use = same if len(same) else rows.loc[rows.contract.isna()]
    use = use.sort_values("start")
    if not use.start.is_unique:
        raise ValueError("Ambiguous minute versions")
    expected = int((end-opened)/pd.Timedelta(minutes=1))
    complete = len(use) == expected
    timely = len(use) > 0 and (use.published_at.notna() & use.published_at.le(cutoff)).all()
    known_level = np.isfinite(barrier) and barrier > 0
    confirmed = bool(bar.valid_contract and len(same))
    eligible = bool(confirmed and complete and timely and known_level)
    result = dict(date=bar.date, prior_high=float(barrier) if known_level else None,
                  expected_minutes=expected, observed_minutes=len(use), contract_verified=confirmed,
                  timely_publication=bool(timely), complete_grid=complete, eligible=eligible,
                  first_observed_breach=None, closes_below_after_breach=None,
                  last_reclaim_close_at=None, terminal_side=None)
    if not known_level or use.empty:
        return result
    # Half a tick is economically meaningful. Remove floating-point conversion noise only.
    high = use.high.to_numpy() - barrier
    close = use.close.to_numpy() - barrier
    tolerance = 16 * np.spacing(float(barrier))
    crossed = np.flatnonzero(high > tolerance)
    if not len(crossed):
        return result
    start = crossed[0]
    result["first_observed_breach"] = use.start.iloc[start].isoformat()
    below = close[start:] < -tolerance
    result["closes_below_after_breach"] = int(below.sum())
    ends = use.start.reset_index(drop=True) + pd.Timedelta(minutes=1)
    # A reclaim requires a previous consecutive minute close at/below the high.
    for i in range(start + 1, len(use)):
        if ends.iloc[i-1] == use.start.iloc[i] and close[i-1] <= tolerance < close[i]:
            result["last_reclaim_close_at"] = ends.iloc[i].isoformat()
    if ends.iloc[-1] == end:
        result["terminal_side"] = "above" if close[-1] > tolerance else "below" if below[-1] else "at"
    return result
