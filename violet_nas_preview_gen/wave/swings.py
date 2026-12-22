"""Strictly causal multi-degree High-Low ATR swing trackers and incremental weekly bars."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date as dt_date, timedelta
import math
from typing import Any

import numpy as np
import pandas as pd

# (degree_name, timeframe, atr_multiplier, log_scale)
DEGREES: tuple[tuple[str, str, float, bool], ...] = (
    ("daily_minor", "daily", 1.5, False),
    ("daily_intermediate", "daily", 2.5, False),
    ("daily_major", "daily", 4.0, False),
    ("weekly_primary", "weekly", 2.0, True),
)

DAILY_DEGREES: tuple[tuple[str, float], ...] = (
    ("daily_minor", 1.5),
    ("daily_intermediate", 2.5),
    ("daily_major", 4.0),
)
WEEKLY_MULTIPLIER: float = 2.0
ATR_PERIOD: int = 14


def sanitize_volume(value: Any) -> float:
    """Treat missing, non-finite, or non-positive EOD volumes as unavailable (NaN)."""
    if value is None:
        return math.nan
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return math.nan
    return numeric if math.isfinite(numeric) and numeric > 0.0 else math.nan


def _week_key(iso_date: str) -> int:
    """Monday-anchored ordinal week key matching W-SUN calendar weeks."""
    day = dt_date.fromisoformat(iso_date)
    return (day - timedelta(days=day.weekday())).toordinal()


def _volume_stats(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    peak = max(values)
    mean = sum(values) / len(values)
    return peak, mean


@dataclass(frozen=True)
class WavePivot:
    index: int
    daily_index: int
    confirmed_at: int
    confirmed_daily_index: int
    date: str
    confirmed_date: str
    price: float
    index_price: float
    raw_price: float
    kind: str  # "high" | "low"
    volume_peak: float
    volume_mean: float


@dataclass(frozen=True)
class LiveLeg:
    direction: int  # 1, -1, or 0
    extreme_index: int
    extreme_daily_index: int
    extreme_date: str
    extreme_price: float
    extreme_index_price: float
    extreme_raw_price: float
    frozen_atr: float
    current_price: float
    current_index_price: float
    current_raw_price: float
    pullback_atr: float
    leg_volume_mean: float


@dataclass
class _CandidateExtreme:
    index: int
    daily_index: int
    date: str
    price: float
    index_price: float
    raw_price: float
    atr: float


class HLSwingTracker:
    """Causal High-Low ATR ZigZag tracker with deterministic outside-bar handling."""

    def __init__(self, multiplier: float, log_scale: bool = False, maxlen: int = 64) -> None:
        self.multiplier = float(multiplier)
        self.log_scale = bool(log_scale)
        self.pivots: deque[WavePivot] = deque(maxlen=maxlen)
        self.direction: int = 0
        self._low: _CandidateExtreme | None = None
        self._high: _CandidateExtreme | None = None
        self._ext: _CandidateExtreme | None = None
        self._leg_vols: list[float] = []
        self._after_ext_vols: list[float] = []
        self._last_current: tuple[float, float, float] = (math.nan, math.nan, math.nan)
        self.bar_count: int = 0

    def reset(self) -> None:
        self.pivots.clear()
        self.direction = 0
        self._low = None
        self._high = None
        self._ext = None
        self._leg_vols.clear()
        self._after_ext_vols.clear()
        self._last_current = (math.nan, math.nan, math.nan)
        self.bar_count = 0

    def _coord(self, index_price: float) -> float:
        return math.log(index_price) if self.log_scale else index_price

    def _confirm(
        self,
        ext: _CandidateExtreme,
        kind: str,
        confirmed_at: int,
        confirmed_daily_index: int,
        confirmed_date: str,
        vols: list[float],
    ) -> WavePivot:
        v_peak, v_mean = _volume_stats(vols)
        pivot = WavePivot(
            index=ext.index,
            daily_index=ext.daily_index,
            confirmed_at=confirmed_at,
            confirmed_daily_index=confirmed_daily_index,
            date=ext.date,
            confirmed_date=confirmed_date,
            price=ext.price,
            index_price=ext.index_price,
            raw_price=ext.raw_price,
            kind=kind,
            volume_peak=v_peak,
            volume_mean=v_mean,
        )
        self.pivots.append(pivot)
        return pivot

    def update(
        self,
        bar_index: int,
        daily_index: int,
        date: str,
        open_: float,
        high: float,
        low: float,
        close: float,
        raw_high: float,
        raw_low: float,
        raw_close: float,
        atr: float,
        volume: float,
    ) -> WavePivot | None:
        self.bar_count = bar_index + 1
        c_open = self._coord(open_) if open_ > 0 else math.nan
        c_high = self._coord(high) if high > 0 else math.nan
        c_low = self._coord(low) if low > 0 else math.nan
        c_close = self._coord(close) if close > 0 else math.nan
        self._last_current = (c_close, close, raw_close)

        if not (math.isfinite(atr) and atr > 0.0 and math.isfinite(c_high) and math.isfinite(c_low)):
            return None

        vol = sanitize_volume(volume)
        vol_item = [vol] if math.isfinite(vol) else []

        if self._low is None or self._high is None:
            self._low = _CandidateExtreme(bar_index, daily_index, date, c_low, low, raw_low, atr)
            self._high = _CandidateExtreme(bar_index, daily_index, date, c_high, high, raw_high, atr)
            self._leg_vols = list(vol_item)
            return None

        if self.direction == 0:
            if vol_item:
                self._leg_vols.append(vol)
            if c_low < self._low.price:
                self._low = _CandidateExtreme(bar_index, daily_index, date, c_low, low, raw_low, atr)
            if c_high > self._high.price:
                self._high = _CandidateExtreme(bar_index, daily_index, date, c_high, high, raw_high, atr)
            up_dist = c_high - self._low.price
            dn_dist = self._high.price - c_low
            up_hit = up_dist >= self.multiplier * self._low.atr
            dn_hit = dn_dist >= self.multiplier * self._high.atr
            if up_hit and (not dn_hit or c_close >= c_open):
                pivot = self._confirm(self._low, "low", bar_index, daily_index, date, self._leg_vols)
                self.direction = 1
                self._ext = _CandidateExtreme(bar_index, daily_index, date, c_high, high, raw_high, atr)
                self._leg_vols = list(vol_item)
                self._after_ext_vols = []
                return pivot
            if dn_hit:
                pivot = self._confirm(self._high, "high", bar_index, daily_index, date, self._leg_vols)
                self.direction = -1
                self._ext = _CandidateExtreme(bar_index, daily_index, date, c_low, low, raw_low, atr)
                self._leg_vols = list(vol_item)
                self._after_ext_vols = []
                return pivot
            return None

        assert self._ext is not None
        if self.direction == 1:
            if c_high > self._ext.price:
                if (c_high - c_low) >= self.multiplier * atr and c_close < c_open:
                    if vol_item:
                        self._leg_vols.extend(self._after_ext_vols)
                        self._leg_vols.append(vol)
                    else:
                        self._leg_vols.extend(self._after_ext_vols)
                    new_high = _CandidateExtreme(bar_index, daily_index, date, c_high, high, raw_high, atr)
                    pivot = self._confirm(new_high, "high", bar_index, daily_index, date, self._leg_vols)
                    self.direction = -1
                    self._ext = _CandidateExtreme(bar_index, daily_index, date, c_low, low, raw_low, atr)
                    self._leg_vols = list(vol_item)
                    self._after_ext_vols = []
                    return pivot
                self._leg_vols.extend(self._after_ext_vols)
                if vol_item:
                    self._leg_vols.append(vol)
                self._after_ext_vols = []
                self._ext = _CandidateExtreme(bar_index, daily_index, date, c_high, high, raw_high, atr)
                return None
            if vol_item:
                self._after_ext_vols.append(vol)
            if (self._ext.price - c_low) >= self.multiplier * self._ext.atr:
                pivot = self._confirm(self._ext, "high", bar_index, daily_index, date, self._leg_vols)
                self.direction = -1
                self._ext = _CandidateExtreme(bar_index, daily_index, date, c_low, low, raw_low, atr)
                self._leg_vols = list(self._after_ext_vols)
                self._after_ext_vols = []
                return pivot
            return None

        # direction == -1
        if c_low < self._ext.price:
            if (c_high - c_low) >= self.multiplier * atr and c_close > c_open:
                self._leg_vols.extend(self._after_ext_vols)
                if vol_item:
                    self._leg_vols.append(vol)
                new_low = _CandidateExtreme(bar_index, daily_index, date, c_low, low, raw_low, atr)
                pivot = self._confirm(new_low, "low", bar_index, daily_index, date, self._leg_vols)
                self.direction = 1
                self._ext = _CandidateExtreme(bar_index, daily_index, date, c_high, high, raw_high, atr)
                self._leg_vols = list(vol_item)
                self._after_ext_vols = []
                return pivot
            self._leg_vols.extend(self._after_ext_vols)
            if vol_item:
                self._leg_vols.append(vol)
            self._after_ext_vols = []
            self._ext = _CandidateExtreme(bar_index, daily_index, date, c_low, low, raw_low, atr)
            return None
        if vol_item:
            self._after_ext_vols.append(vol)
        if (c_high - self._ext.price) >= self.multiplier * self._ext.atr:
            pivot = self._confirm(self._ext, "low", bar_index, daily_index, date, self._leg_vols)
            self.direction = 1
            self._ext = _CandidateExtreme(bar_index, daily_index, date, c_high, high, raw_high, atr)
            self._leg_vols = list(self._after_ext_vols)
            self._after_ext_vols = []
            return pivot
        return None

    def live_leg(self) -> LiveLeg:
        c_price, idx_price, raw_price = self._last_current
        if self.direction == 0 or self._ext is None:
            return LiveLeg(
                direction=0,
                extreme_index=-1,
                extreme_daily_index=-1,
                extreme_date="",
                extreme_price=math.nan,
                extreme_index_price=math.nan,
                extreme_raw_price=math.nan,
                frozen_atr=math.nan,
                current_price=c_price,
                current_index_price=idx_price,
                current_raw_price=raw_price,
                pullback_atr=0.0,
                leg_volume_mean=math.nan,
            )
        all_vols = self._leg_vols + self._after_ext_vols
        _, vol_mean = _volume_stats(all_vols)
        pb = (
            max(0.0, self.direction * (self._ext.price - c_price) / self._ext.atr)
            if math.isfinite(c_price) and self._ext.atr > 0.0
            else 0.0
        )
        return LiveLeg(
            direction=self.direction,
            extreme_index=self._ext.index,
            extreme_daily_index=self._ext.daily_index,
            extreme_date=self._ext.date,
            extreme_price=self._ext.price,
            extreme_index_price=self._ext.index_price,
            extreme_raw_price=self._ext.raw_price,
            frozen_atr=self._ext.atr,
            current_price=c_price,
            current_index_price=idx_price,
            current_raw_price=raw_price,
            pullback_atr=pb,
            leg_volume_mean=vol_mean,
        )


@dataclass
class _WeekAccum:
    week_key: int
    start_date: str
    end_date: str
    daily_index: int
    open_raw: float
    high_raw: float
    low_raw: float
    close_raw: float
    index_open: float
    index_high: float
    index_low: float
    index_close: float
    high_daily_index: int
    low_daily_index: int
    high_date: str
    low_date: str
    volume_sum: float
    valid_vol_days: int
    bars: int


class IncrementalWeeklyTracker:
    """O(N) strictly causal weekly log-scale OHLCV aggregator and HLSwingTracker."""

    def __init__(self, multiplier: float = WEEKLY_MULTIPLIER, maxlen: int = 64) -> None:
        self.tracker = HLSwingTracker(multiplier=multiplier, log_scale=True, maxlen=maxlen)
        self._tr_window: deque[float] = deque(maxlen=ATR_PERIOD)
        self._prev_log_close: float | None = None
        self._current: _WeekAccum | None = None
        self._completed: list[dict[str, Any]] = []
        self.current_atr: float = math.nan

    def reset(self) -> None:
        self.tracker.reset()
        self._tr_window.clear()
        self._prev_log_close = None
        self._current = None
        self._completed.clear()
        self.current_atr = math.nan

    def _finalize_current(self, confirmed_daily_index: int, confirmed_date: str) -> WavePivot | None:
        wk = self._current
        assert wk is not None
        week_idx = len(self._completed)
        log_h = math.log(wk.index_high)
        log_l = math.log(wk.index_low)
        log_c = math.log(wk.index_close)
        if self._prev_log_close is None:
            tr = log_h - log_l
        else:
            tr = max(log_h - log_l, abs(log_h - self._prev_log_close), abs(log_l - self._prev_log_close))
        self._tr_window.append(tr)
        self._prev_log_close = log_c
        atr = sum(self._tr_window) / len(self._tr_window) if len(self._tr_window) >= ATR_PERIOD else math.nan
        self.current_atr = atr

        wk_vol = wk.volume_sum if wk.valid_vol_days > 0 else math.nan
        self._completed.append(
            {
                "week_index": week_idx,
                "start_date": wk.start_date,
                "end_date": wk.end_date,
                "daily_index": wk.daily_index,
                "open": wk.open_raw,
                "high": wk.high_raw,
                "low": wk.low_raw,
                "close": wk.close_raw,
                "index_open": wk.index_open,
                "index_high": wk.index_high,
                "index_low": wk.index_low,
                "index_close": wk.index_close,
                "volume": wk_vol,
                "bars": wk.bars,
                "is_live": False,
            }
        )
        # Confirmed daily index is strictly the day the new week opened (zero intra-week lookahead).
        pivot = self.tracker.update(
            bar_index=week_idx,
            daily_index=wk.daily_index,
            date=wk.end_date,
            open_=wk.index_open,
            high=wk.index_high,
            low=wk.index_low,
            close=wk.index_close,
            raw_high=wk.high_raw,
            raw_low=wk.low_raw,
            raw_close=wk.close_raw,
            atr=atr,
            volume=wk_vol,
        )
        if pivot is not None:
            # Stamp confirmed_daily_index/confirmed_date with the exact daily session that finalized the week.
            patched = WavePivot(
                index=pivot.index,
                daily_index=pivot.daily_index,
                confirmed_at=pivot.confirmed_at,
                confirmed_daily_index=confirmed_daily_index,
                date=pivot.date,
                confirmed_date=confirmed_date,
                price=pivot.price,
                index_price=pivot.index_price,
                raw_price=pivot.raw_price,
                kind=pivot.kind,
                volume_peak=pivot.volume_peak,
                volume_mean=pivot.volume_mean,
            )
            self.tracker.pivots[-1] = patched
            return patched
        return None

    def step_daily(
        self,
        daily_index: int,
        date: str,
        open_raw: float,
        high_raw: float,
        low_raw: float,
        close_raw: float,
        index_open: float,
        index_high: float,
        index_low: float,
        index_close: float,
        volume: float,
    ) -> WavePivot | None:
        key = _week_key(date)
        vol = sanitize_volume(volume)
        confirmed: WavePivot | None = None
        if self._current is not None and key > self._current.week_key:
            confirmed = self._finalize_current(daily_index, date)
            self._current = None

        if self._current is None:
            self._current = _WeekAccum(
                week_key=key,
                start_date=date,
                end_date=date,
                daily_index=daily_index,
                open_raw=open_raw,
                high_raw=high_raw,
                low_raw=low_raw,
                close_raw=close_raw,
                index_open=index_open,
                index_high=index_high,
                index_low=index_low,
                index_close=index_close,
                high_daily_index=daily_index,
                low_daily_index=daily_index,
                high_date=date,
                low_date=date,
                volume_sum=vol if math.isfinite(vol) else 0.0,
                valid_vol_days=1 if math.isfinite(vol) else 0,
                bars=1,
            )
        else:
            wk = self._current
            wk.end_date = date
            wk.daily_index = daily_index
            wk.close_raw = close_raw
            wk.index_close = index_close
            wk.bars += 1
            if index_high > wk.index_high:
                wk.index_high = index_high
                wk.high_raw = high_raw
                wk.high_daily_index = daily_index
                wk.high_date = date
            if index_low < wk.index_low:
                wk.index_low = index_low
                wk.low_raw = low_raw
                wk.low_daily_index = daily_index
                wk.low_date = date
            if math.isfinite(vol):
                wk.volume_sum += vol
                wk.valid_vol_days += 1
        return confirmed

    @property
    def current_week_index(self) -> int:
        return len(self._completed)

    def live_leg(self) -> LiveLeg:
        """Combine finalized weekly tracker with the in-progress week's live OHLC."""
        base = self.tracker.live_leg()
        wk = self._current
        if wk is None:
            return base
        cur_log_c = math.log(wk.index_close)
        cur_log_h = math.log(wk.index_high)
        cur_log_l = math.log(wk.index_low)
        if base.direction == 0:
            return LiveLeg(
                direction=0,
                extreme_index=self.current_week_index,
                extreme_daily_index=wk.daily_index,
                extreme_date=wk.end_date,
                extreme_price=cur_log_c,
                extreme_index_price=wk.index_close,
                extreme_raw_price=wk.close_raw,
                frozen_atr=self.current_atr,
                current_price=cur_log_c,
                current_index_price=wk.index_close,
                current_raw_price=wk.close_raw,
                pullback_atr=0.0,
                leg_volume_mean=wk.volume_sum if wk.valid_vol_days > 0 else math.nan,
            )

        ext_idx = base.extreme_index
        ext_didx = base.extreme_daily_index
        ext_date = base.extreme_date
        ext_price = base.extreme_price
        ext_idx_price = base.extreme_index_price
        ext_raw = base.extreme_raw_price
        if base.direction == 1 and cur_log_h > ext_price:
            ext_idx = self.current_week_index
            ext_didx = wk.high_daily_index
            ext_date = wk.high_date
            ext_price = cur_log_h
            ext_idx_price = wk.index_high
            ext_raw = wk.high_raw
        elif base.direction == -1 and cur_log_l < ext_price:
            ext_idx = self.current_week_index
            ext_didx = wk.low_daily_index
            ext_date = wk.low_date
            ext_price = cur_log_l
            ext_idx_price = wk.index_low
            ext_raw = wk.low_raw

        atr = base.frozen_atr if math.isfinite(base.frozen_atr) and base.frozen_atr > 0.0 else self.current_atr
        pb = max(0.0, base.direction * (ext_price - cur_log_c) / atr) if math.isfinite(atr) and atr > 0.0 else 0.0
        return LiveLeg(
            direction=base.direction,
            extreme_index=ext_idx,
            extreme_daily_index=ext_didx,
            extreme_date=ext_date,
            extreme_price=ext_price,
            extreme_index_price=ext_idx_price,
            extreme_raw_price=ext_raw,
            frozen_atr=atr,
            current_price=cur_log_c,
            current_index_price=wk.index_close,
            current_raw_price=wk.close_raw,
            pullback_atr=pb,
            leg_volume_mean=base.leg_volume_mean,
        )

    def completed_weeks_frame(self, include_live: bool = True) -> pd.DataFrame:
        rows = list(self._completed)
        if include_live and self._current is not None:
            wk = self._current
            rows.append(
                {
                    "week_index": len(rows),
                    "start_date": wk.start_date,
                    "end_date": wk.end_date,
                    "daily_index": wk.daily_index,
                    "open": wk.open_raw,
                    "high": wk.high_raw,
                    "low": wk.low_raw,
                    "close": wk.close_raw,
                    "index_open": wk.index_open,
                    "index_high": wk.index_high,
                    "index_low": wk.index_low,
                    "index_close": wk.index_close,
                    "volume": wk.volume_sum if wk.valid_vol_days > 0 else math.nan,
                    "bars": wk.bars,
                    "is_live": True,
                }
            )
        if not rows:
            return pd.DataFrame(
                columns=[
                    "week_index", "start_date", "end_date", "daily_index",
                    "open", "high", "low", "close",
                    "index_open", "index_high", "index_low", "index_close",
                    "volume", "bars", "is_live",
                ]
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class DegreeSnapshot:
    degree: str
    timeframe: str
    log_scale: bool
    pivots: tuple[WavePivot, ...]
    live: LiveLeg
    bar_index: int
    daily_index: int
    current_atr: float
    current_high_coord: float
    current_low_coord: float
    current_close_coord: float
    current_index_close: float
    current_raw_close: float


class MultiDegreeEngine:
    """Single-pass O(N) causal swing coordinator across 3 daily degrees + 1 weekly log degree."""

    def __init__(self) -> None:
        self.daily_trackers: dict[str, HLSwingTracker] = {
            name: HLSwingTracker(multiplier=mult, log_scale=False) for name, mult in DAILY_DEGREES
        }
        self.weekly = IncrementalWeeklyTracker(multiplier=WEEKLY_MULTIPLIER)
        self._daily_tr: deque[float] = deque(maxlen=ATR_PERIOD)
        self._prev_index_close: float | None = None
        self._last_segment: Any = None
        self.current_daily_atr: float = math.nan
        self.local_index: int = -1

    def reset(self) -> None:
        for tracker in self.daily_trackers.values():
            tracker.reset()
        self.weekly.reset()
        self._daily_tr.clear()
        self._prev_index_close = None
        self.current_daily_atr = math.nan
        self.local_index = -1

    def step(
        self,
        daily_index: int,
        date: str,
        segment: Any,
        valid_contract: bool,
        open_raw: float,
        high_raw: float,
        low_raw: float,
        close_raw: float,
        index_open: float,
        index_high: float,
        index_low: float,
        index_close: float,
        volume: float,
    ) -> dict[str, DegreeSnapshot]:
        if self._last_segment is None or segment != self._last_segment:
            self.reset()
            self._last_segment = segment
        self.local_index += 1

        if not valid_contract or not (
            math.isfinite(index_high) and math.isfinite(index_low) and math.isfinite(index_close) and index_close > 0.0
        ):
            self.reset()
            self._last_segment = segment
            return self._snapshots(daily_index, index_high, index_low, index_close, close_raw)

        if self._prev_index_close is None:
            tr = index_high - index_low
        else:
            tr = max(
                index_high - index_low,
                abs(index_high - self._prev_index_close),
                abs(index_low - self._prev_index_close),
            )
        self._daily_tr.append(tr)
        self._prev_index_close = index_close
        atr = sum(self._daily_tr) / len(self._daily_tr) if len(self._daily_tr) >= ATR_PERIOD else math.nan
        self.current_daily_atr = atr

        for tracker in self.daily_trackers.values():
            tracker.update(
                bar_index=daily_index,
                daily_index=daily_index,
                date=date,
                open_=index_open,
                high=index_high,
                low=index_low,
                close=index_close,
                raw_high=high_raw,
                raw_low=low_raw,
                raw_close=close_raw,
                atr=atr,
                volume=volume,
            )

        self.weekly.step_daily(
            daily_index=daily_index,
            date=date,
            open_raw=open_raw,
            high_raw=high_raw,
            low_raw=low_raw,
            close_raw=close_raw,
            index_open=index_open,
            index_high=index_high,
            index_low=index_low,
            index_close=index_close,
            volume=volume,
        )

        return self._snapshots(daily_index, index_high, index_low, index_close, close_raw)

    def _snapshots(
        self,
        daily_index: int,
        index_high: float,
        index_low: float,
        index_close: float,
        close_raw: float,
    ) -> dict[str, DegreeSnapshot]:
        result: dict[str, DegreeSnapshot] = {}
        for name, _ in DAILY_DEGREES:
            tracker = self.daily_trackers[name]
            result[name] = DegreeSnapshot(
                degree=name,
                timeframe="daily",
                log_scale=False,
                pivots=tuple(tracker.pivots),
                live=tracker.live_leg(),
                bar_index=daily_index,
                daily_index=daily_index,
                current_atr=self.current_daily_atr,
                current_high_coord=index_high,
                current_low_coord=index_low,
                current_close_coord=index_close,
                current_index_close=index_close,
                current_raw_close=close_raw,
            )
        wk = self.weekly._current
        wk_hi = math.log(wk.index_high) if wk is not None and wk.index_high > 0 else math.nan
        wk_lo = math.log(wk.index_low) if wk is not None and wk.index_low > 0 else math.nan
        wk_cl = math.log(wk.index_close) if wk is not None and wk.index_close > 0 else math.nan
        result["weekly_primary"] = DegreeSnapshot(
            degree="weekly_primary",
            timeframe="weekly",
            log_scale=True,
            pivots=tuple(self.weekly.tracker.pivots),
            live=self.weekly.live_leg(),
            bar_index=self.weekly.current_week_index,
            daily_index=daily_index,
            current_atr=self.weekly.current_atr,
            current_high_coord=wk_hi,
            current_low_coord=wk_lo,
            current_close_coord=wk_cl,
            current_index_close=index_close,
            current_raw_close=close_raw,
        )
        return result


def run_swings(market: pd.DataFrame) -> tuple[MultiDegreeEngine, dict[str, DegreeSnapshot]]:
    """Run all four causal degrees across the supplied market prefix and return final state."""
    engine = MultiDegreeEngine()
    if market.empty:
        empty = engine._snapshots(-1, math.nan, math.nan, math.nan, math.nan)
        return engine, empty
    df = market.reset_index(drop=True)
    dates = df["date"].to_numpy()
    segments = df["segment"].to_numpy()
    valid = df["valid_contract"].to_numpy(dtype=bool)
    o_raw = df["open"].to_numpy(dtype=float)
    h_raw = df["high"].to_numpy(dtype=float)
    l_raw = df["low"].to_numpy(dtype=float)
    c_raw = df["close"].to_numpy(dtype=float)
    io = df["index_open"].to_numpy(dtype=float)
    ih = df["index_high"].to_numpy(dtype=float)
    il = df["index_low"].to_numpy(dtype=float)
    ic = df["index_close"].to_numpy(dtype=float)
    vol = df["volume"].to_numpy(dtype=float)
    last_snap: dict[str, DegreeSnapshot] = {}
    for i in range(len(df)):
        last_snap = engine.step(
            daily_index=i,
            date=str(dates[i]),
            segment=segments[i],
            valid_contract=bool(valid[i]),
            open_raw=float(o_raw[i]),
            high_raw=float(h_raw[i]),
            low_raw=float(l_raw[i]),
            close_raw=float(c_raw[i]),
            index_open=float(io[i]),
            index_high=float(ih[i]),
            index_low=float(il[i]),
            index_close=float(ic[i]),
            volume=float(vol[i]),
        )
    return engine, last_snap
