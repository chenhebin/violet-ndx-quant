"""Vendor-agnostic CME Globex session calendar and provider-metadata calendar adapter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

from .ports import MarketDataProvider, SessionCalendarPort


def _easter_sunday(year: int) -> date:
    """Meeus/Jones/Butcher Gregorian Easter Sunday algorithm (valid for all Gregorian years)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed_fixed_holiday(
    year: int,
    month: int,
    day: int,
    *,
    saturday_friday: bool = True,
) -> date | None:
    target = date(year, month, day)
    if target.weekday() == 5:  # Saturday
        return target - timedelta(days=1) if saturday_friday else None
    if target.weekday() == 6:  # Sunday
        return target + timedelta(days=1)
    return target


@lru_cache(maxsize=256)
def cme_equity_full_close_holidays(year: int) -> frozenset[date]:
    """Return full-day US equity / CME equity-index holiday closures for ``year``.

    Note: On US cash-equity full holidays where CME Globex runs a brief morning
    halt/early close, daily equity-index bars are still indexed ONLY on regular
    NYSE/Nasdaq/CME full sessions; Good Friday and major federal holidays have
    no separate daily bar.
    """
    holidays: set[date] = set()
    # New Year's Day (CME/NYSE do not close Dec 31 when Jan 1 falls on Saturday)
    ny = _observed_fixed_holiday(year, 1, 1, saturday_friday=False)
    if ny is not None:
        holidays.add(ny)
    # Martin Luther King Jr. Day (observed by NYSE/CME since 1998: 3rd Monday in January)
    if year >= 1998:
        holidays.add(_nth_weekday(year, 1, 0, 3))
    # Presidents' Day (3rd Monday in February)
    holidays.add(_nth_weekday(year, 2, 0, 3))
    # Good Friday (2 days before Easter Sunday)
    holidays.add(_easter_sunday(year) - timedelta(days=2))
    # Memorial Day (last Monday in May)
    holidays.add(_last_weekday(year, 5, 0))
    # Juneteenth National Independence Day (observed since 2022)
    if year >= 2022:
        jt = _observed_fixed_holiday(year, 6, 19, saturday_friday=True)
        if jt is not None:
            holidays.add(jt)
    # Independence Day
    ind = _observed_fixed_holiday(year, 7, 4, saturday_friday=True)
    if ind is not None:
        holidays.add(ind)
    # Labor Day (1st Monday in September)
    holidays.add(_nth_weekday(year, 9, 0, 1))
    # Thanksgiving Day (4th Thursday in November)
    holidays.add(_nth_weekday(year, 11, 3, 4))
    # Christmas Day
    xmas = _observed_fixed_holiday(year, 12, 25, saturday_friday=True)
    if xmas is not None:
        holidays.add(xmas)
    return frozenset(holidays)


@dataclass(frozen=True)
class RuleBasedCmeCalendar:
    """Pure rule-based CME Globex equity-index daily session calendar (17:00 CT -> 16:00 CT)."""

    timezone_name: str = "America/Chicago"
    open_hour: int = 17
    open_minute: int = 0
    close_hour: int = 16
    close_minute: int = 0
    extra_holidays: frozenset[date] = frozenset()

    def is_trading_day(self, day: date) -> bool:
        if day.weekday() >= 5:
            return False
        if day in self.extra_holidays:
            return False
        return day not in cme_equity_full_close_holidays(day.year)

    def session_open_close_utc(self, day: date) -> tuple[int, datetime]:
        zone = ZoneInfo(self.timezone_name)
        open_dt = datetime.combine(day - timedelta(days=1), time(self.open_hour, self.open_minute), zone)
        close_dt = datetime.combine(day, time(self.close_hour, self.close_minute), zone)
        return int(open_dt.timestamp()), close_dt.astimezone(timezone.utc)

    def sessions(self, start: date, end: date) -> dict[int, tuple[date, datetime]]:
        result: dict[int, tuple[date, datetime]] = {}
        day = start
        while day <= end:
            if self.is_trading_day(day):
                stamp, close_utc = self.session_open_close_utc(day)
                result[stamp] = (day, close_utc)
            day += timedelta(days=1)
        return result


@dataclass(frozen=True)
class ProviderMetadataCalendar:
    """Adapter preferring provider session metadata when available, else ``RuleBasedCmeCalendar``."""

    metadata: dict[str, Any] | None = None
    fallback: SessionCalendarPort = RuleBasedCmeCalendar()

    def sessions(self, start: date, end: date) -> dict[int, tuple[date, datetime]]:
        meta = self.metadata
        if isinstance(meta, dict) and meta.get("timezone") and meta.get("session"):
            from ..tradingview import session_calendar

            return session_calendar(meta, start, end)
        return self.fallback.sessions(start, end)


def resolve_session_calendar(
    metadata: dict[str, Any] | None = None,
    provider: MarketDataProvider | None = None,
) -> SessionCalendarPort:
    """Resolve the best available ``SessionCalendarPort`` without hardcoding TradingView."""
    if provider is not None:
        return provider.calendar(metadata)
    return ProviderMetadataCalendar(metadata=metadata)
