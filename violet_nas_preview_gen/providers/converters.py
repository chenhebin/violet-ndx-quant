"""Universal data format converters normalizing arbitrary vendor schemas into canonical tables.

External data vendors export widely varying column names, date formats, missing-value
sentinels (such as FRED's ``"."``), and timestamp granularity. ``BarFrameConverter``
and ``SeriesFrameConverter`` isolate all format translation behind clean value-in /
canonical-DataFrame-out modules so downstream storage and models never change when
switching data providers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import io
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .calendar import RuleBasedCmeCalendar
from .ports import DEALER_FLOW_COLUMNS, INTRADAY_SUMMARY_COLUMNS, SessionCalendarPort


def _load_tabular_input(source: pd.DataFrame | Path | str | bytes) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if isinstance(source, bytes):
        # Auto-detect JSON vs CSV bytes
        stripped = source.lstrip()
        if stripped.startswith((b"{", b"[")):
            try:
                return pd.read_json(io.BytesIO(source))
            except ValueError:
                return pd.read_json(io.BytesIO(source), lines=True)
        return pd.read_csv(io.BytesIO(source))
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".json", ".jsonl"}:
        try:
            return pd.read_json(path, lines=(suffix == ".jsonl"))
        except ValueError:
            return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def _match_column(
    columns: list[str],
    candidates: tuple[str, ...],
    *,
    explicit: str | None = None,
) -> str | None:
    if explicit is not None:
        if explicit in columns:
            return explicit
        upper_map = {str(c).strip().upper(): c for c in columns}
        if explicit.strip().upper() in upper_map:
            return upper_map[explicit.strip().upper()]
        raise ValueError(f"Configured column {explicit!r} not found in {columns}")
    norm_map = {str(c).strip().upper().replace(" ", "_").replace("-", "_"): c for c in columns}
    for cand in candidates:
        key = cand.strip().upper().replace(" ", "_").replace("-", "_")
        if key in norm_map:
            return norm_map[key]
    return None


def _normalize_iso_dates(series: pd.Series) -> pd.Series:
    """Convert string dates or epoch seconds/milliseconds into ISO ``YYYY-MM-DD`` strings."""
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce")
        unit = "ms" if float(vals.dropna().abs().median() or 0.0) > 1e11 else "s"
        dt = pd.to_datetime(vals, unit=unit, utc=True, errors="coerce")
        return dt.dt.strftime("%Y-%m-%d")
    try:
        parsed = pd.to_datetime(series, errors="coerce", utc=False)
    except ValueError:
        parsed = pd.to_datetime(series, format="mixed", errors="coerce", utc=True)
    if parsed.isna().all():
        parsed = pd.to_datetime(series, format="mixed", errors="coerce", utc=True)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC")
    return parsed.dt.strftime("%Y-%m-%d")


def _is_us_federal_holiday(day: date) -> bool:
    """Return True if ``day`` is a US federal bank holiday that shifts Thursday H.4.1 to Friday."""
    from .calendar import cme_equity_full_close_holidays

    if day in cme_equity_full_close_holidays(day.year):
        return True
    # Additional fixed-date federal holidays where banks/Fed close (e.g. Juneteenth, Veterans Day,
    # plus observed weekday shifts for Jan 1 / Jun 19 / Jul 4 / Nov 11 / Dec 25).
    for month, mday in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25)):
        d_raw = date(day.year, month, mday)
        if day == d_raw:
            return True
        if d_raw.weekday() == 5 and day == d_raw - timedelta(days=1):
            return True
        if d_raw.weekday() == 6 and day == d_raw + timedelta(days=1):
            return True
    # Thanksgiving (4th Thursday of November)
    nov1 = date(day.year, 11, 1)
    first_thu = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)
    thanksgiving = first_thu + timedelta(weeks=3)
    if day == thanksgiving:
        return True
    return False


_TRUE_BOOL_STRINGS: frozenset[str] = frozenset({"true", "1", "1.0", "yes", "y", "t"})
_FALSE_BOOL_STRINGS: frozenset[str] = frozenset({"false", "0", "0.0", "no", "n", "f", ""})


def _parse_strict_boolean_series(series: pd.Series, col_name: str) -> pd.Series:
    """Strictly parse a vendor boolean column without truthy-string coercion pitfalls.

    Unlike ``Series.astype(bool)`` (which coerces ``"false"`` and ``"0"`` to ``True``),
    this parser accepts only booleans, missing values (``False``), numeric ``0``/``1``,
    and explicit true/false strings, raising ``ValueError`` on unrecognized tokens or
    non-binary numbers.
    """
    if series.empty:
        return pd.Series([], index=series.index, dtype=bool)
    if series.dtype == bool:
        return series.copy()
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)

    parsed: list[bool] = []
    for val in series.tolist():
        if isinstance(val, (bool, np.bool_)):
            parsed.append(bool(val))
            continue
        if val is None or val is pd.NA or val is pd.NaT:
            parsed.append(False)
            continue
        if isinstance(val, (int, float, np.integer, np.floating)):
            fval = float(val)
            if np.isnan(fval):
                parsed.append(False)
            elif not np.isfinite(fval):
                raise ValueError(f"Invalid boolean value in column {col_name!r}: {val!r}")
            elif fval == 0.0:
                parsed.append(False)
            elif fval == 1.0:
                parsed.append(True)
            else:
                raise ValueError(f"Invalid boolean value in column {col_name!r}: {val!r}")
            continue
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in _TRUE_BOOL_STRINGS:
                parsed.append(True)
            elif norm in _FALSE_BOOL_STRINGS:
                parsed.append(False)
            else:
                raise ValueError(f"Invalid boolean value in column {col_name!r}: {val!r}")
            continue
        raise ValueError(f"Invalid boolean value in column {col_name!r}: {val!r}")

    return pd.Series(parsed, index=series.index, dtype=bool)


@dataclass(frozen=True)
class BarColumnMapping:
    """Declarative column and unit mapping for third-party OHLCV bar feeds."""

    date: str | None = None
    open: str | None = None
    high: str | None = None
    low: str | None = None
    close: str | None = None
    volume: str | None = None
    available_at: str | None = None
    session_end: str | None = None
    timestamp: str | None = None
    complete: str | None = None
    symbol: str | None = None
    price_multiplier: float = 1.0
    default_delay_seconds: int = 0
    row_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None


class BarFrameConverter:
    """Convert arbitrary vendor OHLCV data into the canonical ``bars.parquet`` schema.

    Canonical output columns:
    ``date, symbol, timestamp, session_end, available_at, retrieved_at, open, high, low, close, volume, complete``
    (plus any optional pre-computed ``contract, roll, segment, valid_contract, return, index_*`` columns).
    """

    _DATE_CANDIDATES = ("DATE", "TRADING_DATE", "SESSION_DATE", "DATETIME", "TIME", "TIMESTAMP", "TS_EVENT")
    _OPEN_CANDIDATES = ("OPEN", "O", "FIRST", "OPEN_PRICE")
    _HIGH_CANDIDATES = ("HIGH", "H", "MAX", "HIGH_PRICE")
    _LOW_CANDIDATES = ("LOW", "L", "MIN", "LOW_PRICE")
    _CLOSE_CANDIDATES = ("CLOSE", "SETTLE", "SETTLEMENT", "LAST", "ADJ_CLOSE", "C", "CLOSE_PRICE", "PRICE", "VALUE")
    _VOL_CANDIDATES = ("VOLUME", "VOL", "V", "TOTAL_VOLUME", "QTY")
    _AVAIL_CANDIDATES = ("AVAILABLE_AT", "PUBLISHED_AT", "AS_OF_TS")
    _SESSION_END_CANDIDATES = ("SESSION_END", "CLOSE_TIME")
    _TS_CANDIDATES = ("TIMESTAMP", "OPEN_TIMESTAMP", "EPOCH")
    _COMPLETE_CANDIDATES = ("COMPLETE", "IS_COMPLETE", "FINAL")
    _SYMBOL_CANDIDATES = ("SYMBOL", "TICKER", "INSTRUMENT")

    def __init__(
        self,
        mapping: BarColumnMapping | None = None,
        *,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self.mapping = mapping or BarColumnMapping()
        self.calendar = calendar or RuleBasedCmeCalendar()

    def convert(
        self,
        source: pd.DataFrame | Path | str | bytes,
        *,
        symbol: str = "NQ",
        start: str | None = None,
        end: str | None = None,
        calendar: SessionCalendarPort | None = None,
        retrieved_at: str | None = None,
    ) -> pd.DataFrame:
        raw = _load_tabular_input(source)
        if self.mapping.row_transform is not None:
            raw = self.mapping.row_transform(raw)
        if raw.empty:
            raise ValueError(f"Empty OHLCV input for {symbol}")

        cols = list(raw.columns)
        m = self.mapping
        date_col = _match_column(cols, self._DATE_CANDIDATES, explicit=m.date)
        if date_col is None:
            date_col = cols[0]
        avail_col = _match_column(cols, self._AVAIL_CANDIDATES, explicit=m.available_at)
        sess_end_col = _match_column(cols, self._SESSION_END_CANDIDATES, explicit=m.session_end)
        ts_col = _match_column(cols, self._TS_CANDIDATES, explicit=m.timestamp)
        if ts_col == date_col and not pd.api.types.is_numeric_dtype(raw[date_col]):
            ts_col = None
        comp_col = _match_column(cols, self._COMPLETE_CANDIDATES, explicit=m.complete)
        sym_col = _match_column(cols, self._SYMBOL_CANDIDATES, explicit=m.symbol)

        close_col = _match_column(cols, self._CLOSE_CANDIDATES, explicit=m.close)
        if close_col is None:
            meta_cols = {c for c in (date_col, avail_col, sess_end_col, ts_col, comp_col, sym_col) if c is not None}
            non_meta = [c for c in cols if c not in meta_cols]
            if len(non_meta) == 1:
                close_col = non_meta[0]
            else:
                raise ValueError(f"Cannot identify close/price column for {symbol} in {cols}")
        open_col = _match_column(cols, self._OPEN_CANDIDATES, explicit=m.open) or close_col
        high_col = _match_column(cols, self._HIGH_CANDIDATES, explicit=m.high) or close_col
        low_col = _match_column(cols, self._LOW_CANDIDATES, explicit=m.low) or close_col
        vol_col = _match_column(cols, self._VOL_CANDIDATES, explicit=m.volume)

        iso_dates = _normalize_iso_dates(raw[date_col])
        mult = float(m.price_multiplier)
        c_vals = pd.to_numeric(raw[close_col], errors="coerce").astype("float64") * mult
        o_vals = pd.to_numeric(raw[open_col], errors="coerce").astype("float64") * mult
        h_vals = pd.to_numeric(raw[high_col], errors="coerce").astype("float64") * mult
        l_vals = pd.to_numeric(raw[low_col], errors="coerce").astype("float64") * mult
        # Clamp single-price series (like yields or spot indices lacking OHLC) so OHLC bounds remain valid
        hi_fixed = np.maximum.reduce([o_vals.to_numpy(), h_vals.to_numpy(), l_vals.to_numpy(), c_vals.to_numpy()])
        lo_fixed = np.minimum.reduce([o_vals.to_numpy(), h_vals.to_numpy(), l_vals.to_numpy(), c_vals.to_numpy()])

        if vol_col is not None:
            v_vals = pd.to_numeric(raw[vol_col], errors="coerce").astype("float64")
        else:
            v_vals = pd.Series(0.0, index=raw.index, dtype="float64")

        work = pd.DataFrame(
            {
                "date": iso_dates,
                "symbol": raw[sym_col].astype(str) if sym_col is not None else str(symbol),
                "open": o_vals,
                "high": hi_fixed,
                "low": lo_fixed,
                "close": c_vals,
                "volume": v_vals,
            },
            index=raw.index,
        )
        valid_mask = work["date"].notna() & np.isfinite(work[["open", "high", "low", "close"]].to_numpy(dtype=float)).all(axis=1)
        work = work.loc[valid_mask].copy()
        if start is not None:
            work = work.loc[work["date"] >= str(start)].copy()
        if end is not None:
            work = work.loc[work["date"] <= str(end)].copy()
        if work.empty:
            raise ValueError(f"No valid {symbol} bars in requested window [{start}, {end}]")

        cal = calendar or self.calendar
        first_d = date.fromisoformat(str(work["date"].min())) - timedelta(days=5)
        last_d = date.fromisoformat(str(work["date"].max())) + timedelta(days=5)
        cal_sessions = cal.sessions(first_d, last_d)
        day_to_sched: dict[str, tuple[int, datetime]] = {
            d.isoformat(): (stamp, close_utc) for stamp, (d, close_utc) in cal_sessions.items()
        }

        delay = timedelta(seconds=max(0, int(m.default_delay_seconds)))
        now_utc = datetime.now(timezone.utc)
        retrieved_iso = retrieved_at or now_utc.isoformat()

        stamps: list[int] = []
        sess_ends: list[str] = []
        avails: list[str] = []
        for idx, day_str in zip(work.index, work["date"]):
            if day_str in day_to_sched:
                st, cl_utc = day_to_sched[day_str]
            else:
                d_obj = date.fromisoformat(str(day_str))
                cl_utc = datetime(d_obj.year, d_obj.month, d_obj.day, 22, 0, tzinfo=timezone.utc)
                st = int((cl_utc - timedelta(hours=23)).timestamp())
            if ts_col is not None and pd.notna(raw.loc[idx, ts_col]):
                st_val = int(float(raw.loc[idx, ts_col]))
                if st_val > 10**11:
                    st_val //= 1000
                st = st_val
            if sess_end_col is not None and pd.notna(raw.loc[idx, sess_end_col]):
                se_str = pd.Timestamp(raw.loc[idx, sess_end_col]).tz_convert("UTC").isoformat() if pd.Timestamp(raw.loc[idx, sess_end_col]).tzinfo else f"{raw.loc[idx, sess_end_col]}"
            else:
                se_str = cl_utc.isoformat()
            if avail_col is not None and pd.notna(raw.loc[idx, avail_col]):
                av_ts = pd.Timestamp(raw.loc[idx, avail_col])
                if av_ts.tzinfo is None:
                    av_ts = av_ts.tz_localize("UTC")
                else:
                    av_ts = av_ts.tz_convert("UTC")
                av_str = av_ts.isoformat()
            else:
                av_str = (cl_utc + delay).isoformat()
            stamps.append(st)
            sess_ends.append(se_str)
            avails.append(av_str)

        work["timestamp"] = stamps
        work["session_end"] = sess_ends
        work["available_at"] = avails
        work["retrieved_at"] = retrieved_iso
        if comp_col is not None:
            work["complete"] = _parse_strict_boolean_series(raw.loc[work.index, comp_col], comp_col)
        else:
            avail_parsed = pd.to_datetime(work["available_at"], utc=True, errors="coerce")
            work["complete"] = avail_parsed.le(pd.Timestamp(retrieved_iso))

        optional_passthrough = (
            "contract",
            "roll",
            "segment",
            "valid_contract",
            "return",
            "index_close",
            "index_open",
            "index_high",
            "index_low",
        )
        for opt_col in optional_passthrough:
            if opt_col in raw.columns:
                if opt_col in {"roll", "valid_contract"}:
                    work[opt_col] = _parse_strict_boolean_series(raw.loc[work.index, opt_col], opt_col)
                else:
                    work[opt_col] = raw.loc[work.index, opt_col]

        canonical_order = [
            "date",
            "symbol",
            "timestamp",
            "session_end",
            "available_at",
            "retrieved_at",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "complete",
            *[c for c in optional_passthrough if c in work.columns],
        ]
        out = (
            work[canonical_order]
            .sort_values("date", kind="mergesort")
            .drop_duplicates("date", keep="last")
            .reset_index(drop=True)
        )
        return out


@dataclass(frozen=True)
class SeriesColumnMapping:
    """Declarative column mapping for third-party macro/volatility/credit daily series."""

    date: str | None = None
    value: str | None = None
    available_at: str | None = None
    value_multiplier: float = 1.0
    row_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None


class SeriesFrameConverter:
    """Convert arbitrary vendor macro/yield/option CSV/Parquet/JSON/DataFrame into canonical CSV/DataFrame."""

    _DATE_CANDIDATES = ("DATE", "OBSERVATION_DATE", "TRADING_DATE", "DATETIME", "TIME")
    _AVAIL_CANDIDATES = ("AVAILABLE_AT", "PUBLISHED_AT", "RELEASE_TS")

    def __init__(self, mapping: SeriesColumnMapping | None = None) -> None:
        self.mapping = mapping or SeriesColumnMapping()

    def convert(
        self,
        source: pd.DataFrame | Path | str | bytes,
        *,
        value_columns: tuple[str, ...] = ("CLOSE", "VALUE"),
        start: str | None = None,
        end: str | None = None,
        output_value_name: str = "CLOSE",
    ) -> pd.DataFrame:
        raw = _load_tabular_input(source)
        if self.mapping.row_transform is not None:
            raw = self.mapping.row_transform(raw)
        if raw.empty or len(raw.columns) < 2:
            raise ValueError("Macro series input must have at least date and value columns")

        cols = list(raw.columns)
        m = self.mapping
        date_col = _match_column(cols, self._DATE_CANDIDATES, explicit=m.date) or cols[0]
        avail_col = _match_column(cols, self._AVAIL_CANDIDATES, explicit=m.available_at)
        val_col = _match_column(cols, value_columns, explicit=m.value)
        if val_col is None:
            non_meta = [c for c in cols if c not in {date_col, avail_col}]
            if not non_meta:
                raise ValueError(f"Cannot identify value column in {cols}")
            val_col = non_meta[-1]

        iso_dates = _normalize_iso_dates(raw[date_col])
        vals = pd.to_numeric(raw[val_col], errors="coerce").astype("float64") * float(m.value_multiplier)
        out = pd.DataFrame({"DATE": iso_dates, output_value_name: vals}, index=raw.index)
        if avail_col is not None:
            av_raw = pd.to_datetime(raw[avail_col], utc=True, errors="coerce")
            out["AVAILABLE_AT"] = av_raw.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            out = out.loc[out["AVAILABLE_AT"].notna()]

        out = out.dropna(subset=["DATE", output_value_name])
        if start is not None:
            out = out.loc[out["DATE"] >= str(start)]
        if end is not None:
            out = out.loc[out["DATE"] <= str(end)]
        if out.empty:
            raise ValueError("Macro series contains no valid numeric observations")

        dedup_cols = ["DATE", "AVAILABLE_AT"] if "AVAILABLE_AT" in out.columns else ["DATE"]
        return out.sort_values(dedup_cols, kind="mergesort").drop_duplicates(dedup_cols, keep="last").reset_index(drop=True)

    def to_csv_bytes(
        self,
        source: pd.DataFrame | Path | str | bytes,
        *,
        value_columns: tuple[str, ...] = ("CLOSE", "VALUE"),
        start: str | None = None,
        end: str | None = None,
        output_value_name: str = "CLOSE",
    ) -> bytes:
        df = self.convert(
            source,
            value_columns=value_columns,
            start=start,
            end=end,
            output_value_name=output_value_name,
        )
        return df.to_csv(index=False).encode("utf-8")


class WeeklyMacroReleaseConverter(SeriesFrameConverter):
    """Enforce strict post-release ``AVAILABLE_AT`` timestamps on weekly macro series.

    Federal Reserve H.4.1 balance-sheet series (e.g. ``WALCL``, ``WTREGEN``) carry
    Wednesday observation dates but are published late Thursday afternoon (16:30 ET,
    after equity market close). Adding ``release_lag_calendar_days=2`` maps each
    Wednesday observation to Friday ``00:00:00Z`` (post-Thursday-close / Friday
    publication), ensuring weekly releases are never visible before publication.
    """

    def __init__(
        self,
        mapping: SeriesColumnMapping | None = None,
        *,
        release_lag_calendar_days: int = 2,
        release_utc_hour: int = 0,
    ) -> None:
        if int(release_lag_calendar_days) < 0:
            raise ValueError("release_lag_calendar_days must be non-negative")
        if not (0 <= int(release_utc_hour) <= 23):
            raise ValueError("release_utc_hour must be in [0, 23]")
        super().__init__(mapping=mapping)
        self.release_lag_calendar_days = int(release_lag_calendar_days)
        self.release_utc_hour = int(release_utc_hour)

    def convert(
        self,
        source: pd.DataFrame | Path | str | bytes,
        *,
        value_columns: tuple[str, ...] = ("CLOSE", "VALUE"),
        start: str | None = None,
        end: str | None = None,
        output_value_name: str = "CLOSE",
    ) -> pd.DataFrame:
        out = super().convert(
            source,
            value_columns=value_columns,
            start=start,
            end=end,
            output_value_name=output_value_name,
        )
        obs_dt = pd.to_datetime(out["DATE"], format="%Y-%m-%d", utc=True)
        # If the nominal release day (obs_date + 1d, e.g. Thursday for Wednesday H.4.1)
        # is a US federal holiday (Thanksgiving, July 4, Juneteenth, Christmas, etc.),
        # the Fed delays publication by 1 day to Friday 16:30 ET -> advance min_avail by +1d.
        extra_holiday_days = [
            1
            if (self.release_lag_calendar_days >= 1 and _is_us_federal_holiday(d.date() + timedelta(days=1)))
            else 0
            for d in obs_dt
        ]
        min_avail = (
            obs_dt
            + pd.to_timedelta(
                [self.release_lag_calendar_days + ext for ext in extra_holiday_days], unit="D"
            )
            + pd.Timedelta(hours=self.release_utc_hour)
        )
        if "AVAILABLE_AT" in out.columns:
            existing = pd.to_datetime(out["AVAILABLE_AT"], format="mixed", utc=True, errors="coerce")
            eff_avail = existing.where(existing >= min_avail, min_avail)
        else:
            eff_avail = min_avail
        out["AVAILABLE_AT"] = eff_avail.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return (
            out.sort_values(["DATE", "AVAILABLE_AT"], kind="mergesort")
            .drop_duplicates(["DATE", "AVAILABLE_AT"], keep="last")
            .reset_index(drop=True)
        )


def _session_close_avail_strings(
    iso_dates: pd.Series,
    calendar: SessionCalendarPort,
    *,
    default_delay_seconds: int = 0,
) -> list[str]:
    valid_dates = [str(d) for d in iso_dates.dropna().unique()]
    if not valid_dates:
        return []
    first_d = date.fromisoformat(min(valid_dates)) - timedelta(days=5)
    last_d = date.fromisoformat(max(valid_dates)) + timedelta(days=5)
    cal_sessions = calendar.sessions(first_d, last_d)
    day_to_close: dict[str, datetime] = {
        d.isoformat(): close_utc for _stamp, (d, close_utc) in cal_sessions.items()
    }
    delay = timedelta(seconds=max(0, int(default_delay_seconds)))
    avails: list[str] = []
    for day_str in iso_dates.astype(str):
        cl_utc = day_to_close.get(day_str)
        if cl_utc is None:
            d_obj = date.fromisoformat(day_str)
            cl_utc = datetime(d_obj.year, d_obj.month, d_obj.day, 22, 0, tzinfo=timezone.utc)
        avails.append((cl_utc + delay).isoformat())
    return avails


@dataclass(frozen=True)
class IntradaySummaryColumnMapping:
    """Declarative column mapping for pre-aggregated or minute-bar intraday feeds."""

    date: str | None = None
    timestamp: str | None = None
    overnight_ret: str | None = None
    rth_ret: str | None = None
    first30m_ret: str | None = None
    last60m_ret: str | None = None
    ofi_ratio: str | None = None
    volume_imbalance: str | None = None
    available_at: str | None = None
    open: str | None = None
    high: str | None = None
    low: str | None = None
    close: str | None = None
    volume: str | None = None
    buy_volume: str | None = None
    sell_volume: str | None = None
    default_delay_seconds: int = 0
    market_timezone: str = "America/New_York"
    row_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None


class IntradaySummaryConverter:
    """Convert vendor minute/trade OHLCV OR pre-aggregated intraday tables into canonical daily summaries.

    Canonical output columns:
    ``date, overnight_ret, rth_ret, first30m_ret, last60m_ret, ofi_ratio, volume_imbalance, available_at``
    """

    _DATE_CANDIDATES = ("DATE", "TRADING_DATE", "SESSION_DATE", "OBSERVATION_DATE")
    _TS_CANDIDATES = ("TIMESTAMP", "DATETIME", "TS_EVENT", "TIME", "BAR_TIME")
    _OVERNIGHT_CANDIDATES = ("OVERNIGHT_RET", "OVERNIGHT_RETURN", "OV_RET", "GAP_RET")
    _RTH_CANDIDATES = ("RTH_RET", "RTH_RETURN", "INTRADAY_RET", "DAY_RET")
    _FIRST30_CANDIDATES = ("FIRST30M_RET", "FIRST_30M_RET", "OPEN30M_RET", "OPEN_30M_RET")
    _LAST60_CANDIDATES = ("LAST60M_RET", "LAST_60M_RET", "CLOSE60M_RET", "CLOSE_60M_RET", "MOC_60M_RET")
    _OFI_CANDIDATES = ("OFI_RATIO", "OFI", "ORDER_FLOW_IMBALANCE", "MICRO_OFI")
    _VOL_IMB_CANDIDATES = ("VOLUME_IMBALANCE", "VOL_IMBALANCE", "VOL_IMB", "TRADE_IMBALANCE")
    _AVAIL_CANDIDATES = ("AVAILABLE_AT", "PUBLISHED_AT", "AS_OF_TS", "RELEASE_TS")
    _OPEN_CANDIDATES = ("OPEN", "O", "OPEN_PRICE")
    _HIGH_CANDIDATES = ("HIGH", "H", "HIGH_PRICE")
    _LOW_CANDIDATES = ("LOW", "L", "LOW_PRICE")
    _CLOSE_CANDIDATES = ("CLOSE", "C", "LAST", "PRICE", "CLOSE_PRICE")
    _VOL_CANDIDATES = ("VOLUME", "VOL", "V", "SIZE", "QTY")
    _BUY_VOL_CANDIDATES = ("BUY_VOLUME", "BUY_VOL", "ASK_VOLUME", "UP_VOLUME")
    _SELL_VOL_CANDIDATES = ("SELL_VOLUME", "SELL_VOL", "BID_VOLUME", "DOWN_VOLUME")

    def __init__(
        self,
        mapping: IntradaySummaryColumnMapping | None = None,
        *,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self.mapping = mapping or IntradaySummaryColumnMapping()
        self.calendar = calendar or RuleBasedCmeCalendar()

    def _convert_minute_bars(
        self,
        raw: pd.DataFrame,
        ts_col: str,
        *,
        start: str | None,
        end: str | None,
        calendar: SessionCalendarPort,
    ) -> pd.DataFrame:
        cols = list(raw.columns)
        m = self.mapping
        close_col = _match_column(cols, self._CLOSE_CANDIDATES, explicit=m.close)
        if close_col is None:
            raise ValueError(f"Cannot identify close/price column for minute OHLCV input in {cols}")
        open_col = _match_column(cols, self._OPEN_CANDIDATES, explicit=m.open) or close_col
        high_col = _match_column(cols, self._HIGH_CANDIDATES, explicit=m.high) or close_col
        low_col = _match_column(cols, self._LOW_CANDIDATES, explicit=m.low) or close_col
        vol_col = _match_column(cols, self._VOL_CANDIDATES, explicit=m.volume)
        buy_col = _match_column(cols, self._BUY_VOL_CANDIDATES, explicit=m.buy_volume)
        sell_col = _match_column(cols, self._SELL_VOL_CANDIDATES, explicit=m.sell_volume)

        ts_series = raw[ts_col]
        if pd.api.types.is_numeric_dtype(ts_series):
            vals = pd.to_numeric(ts_series, errors="coerce")
            unit = "ms" if float(vals.dropna().abs().median() or 0.0) > 1e11 else "s"
            ts_utc = pd.to_datetime(vals, unit=unit, utc=True, errors="coerce")
        else:
            ts_utc = pd.to_datetime(ts_series, utc=True, errors="coerce")

        tz = ZoneInfo(m.market_timezone)
        bars = pd.DataFrame(
            {
                "_ts_utc": ts_utc,
                "open": pd.to_numeric(raw[open_col], errors="coerce").astype("float64"),
                "high": pd.to_numeric(raw[high_col], errors="coerce").astype("float64"),
                "low": pd.to_numeric(raw[low_col], errors="coerce").astype("float64"),
                "close": pd.to_numeric(raw[close_col], errors="coerce").astype("float64"),
                "volume": pd.to_numeric(raw[vol_col], errors="coerce").astype("float64") if vol_col else 1.0,
            },
            index=raw.index,
        )
        if buy_col is not None and sell_col is not None:
            bars["buy_volume"] = pd.to_numeric(raw[buy_col], errors="coerce").astype("float64")
            bars["sell_volume"] = pd.to_numeric(raw[sell_col], errors="coerce").astype("float64")

        bars = bars.dropna(subset=["_ts_utc", "open", "high", "low", "close"]).sort_values("_ts_utc", kind="mergesort")
        if bars.empty:
            raise ValueError("No valid minute/trade bars to aggregate into intraday summary")

        local_ts = bars["_ts_utc"].dt.tz_convert(tz)
        bars["_date"] = local_ts.dt.strftime("%Y-%m-%d")
        bars["_minute"] = local_ts.dt.hour * 60 + local_ts.dt.minute

        delay = timedelta(seconds=max(0, int(m.default_delay_seconds)))
        rows: list[dict[str, Any]] = []
        prev_rth_close: float | None = None

        has_any_rth = bool(((bars["_minute"] >= 570) & (bars["_minute"] < 960)).any())
        for day_str, grp in bars.groupby("_date", sort=True):
            d_obj = date.fromisoformat(str(day_str))
            if d_obj.weekday() >= 5:
                # Skip weekend Globex/after-hours timestamps (e.g. Sunday 18:00-23:59 ET)
                # so they never emit bogus Sunday rows or corrupt Monday's overnight_ret.
                continue
            # Standard US equity RTH window: bar-start [09:30, 16:00) ET (minutes 570..959)
            rth = grp.loc[(grp["_minute"] >= 570) & (grp["_minute"] < 960)]
            if rth.empty:
                if has_any_rth:
                    continue
                session_bars = grp
            else:
                session_bars = rth
            rth_open = float(session_bars["open"].iloc[0])
            rth_close = float(session_bars["close"].iloc[-1])

            overnight_ret = (
                (rth_open / prev_rth_close - 1.0)
                if (prev_rth_close is not None and prev_rth_close > 0.0 and rth_open > 0.0)
                else np.nan
            )
            rth_ret = (rth_close / rth_open - 1.0) if (rth_open > 0.0 and rth_close > 0.0) else np.nan

            f30 = session_bars.loc[(session_bars["_minute"] >= 570) & (session_bars["_minute"] < 600)]
            if not f30.empty and rth_open > 0.0:
                first30m_ret = float(f30["close"].iloc[-1]) / rth_open - 1.0
            else:
                first30m_ret = np.nan

            l60 = session_bars.loc[(session_bars["_minute"] >= 900) & (session_bars["_minute"] < 960)]
            if not l60.empty and float(l60["open"].iloc[0]) > 0.0:
                last60m_ret = rth_close / float(l60["open"].iloc[0]) - 1.0
            else:
                last60m_ret = np.nan

            vols = session_bars["volume"].fillna(0.0).clip(lower=0.0)
            total_vol = float(vols.sum())
            if "buy_volume" in session_bars.columns and "sell_volume" in session_bars.columns:
                b_sum = float(session_bars["buy_volume"].fillna(0.0).sum())
                s_sum = float(session_bars["sell_volume"].fillna(0.0).sum())
                denom = b_sum + s_sum
                ofi_ratio = (b_sum - s_sum) / denom if denom > 0.0 else np.nan
                vol_imb = ofi_ratio
            elif total_vol > 0.0:
                hl = (session_bars["high"] - session_bars["low"]).to_numpy(dtype=float)
                co = (session_bars["close"] - session_bars["open"]).to_numpy(dtype=float)
                bar_pos = np.where(
                    hl > 0.0,
                    (2.0 * session_bars["close"].to_numpy(dtype=float) - session_bars["high"].to_numpy(dtype=float) - session_bars["low"].to_numpy(dtype=float)) / np.where(hl > 0.0, hl, 1.0),
                    np.sign(co),
                )
                ofi_ratio = float(np.clip(np.sum(bar_pos * vols.to_numpy(dtype=float)) / total_vol, -1.0, 1.0))
                up_vol = float(vols.loc[session_bars["close"] > session_bars["open"]].sum())
                dn_vol = float(vols.loc[session_bars["close"] < session_bars["open"]].sum())
                vol_imb = (up_vol - dn_vol) / total_vol
            else:
                ofi_ratio = np.nan
                vol_imb = np.nan

            last_bar_utc = session_bars["_ts_utc"].iloc[-1].to_pydatetime()
            cal_sessions = calendar.sessions(d_obj - timedelta(days=2), d_obj + timedelta(days=2))
            cal_close = next((cl for _st, (cd, cl) in cal_sessions.items() if cd == d_obj), None)
            eff_close = max(last_bar_utc, cal_close) if cal_close is not None else last_bar_utc
            rows.append(
                {
                    "date": str(day_str),
                    "overnight_ret": overnight_ret,
                    "rth_ret": rth_ret,
                    "first30m_ret": first30m_ret,
                    "last60m_ret": last60m_ret,
                    "ofi_ratio": ofi_ratio,
                    "volume_imbalance": vol_imb,
                    "available_at": (eff_close + delay).isoformat(),
                }
            )
            prev_rth_close = rth_close

        out = pd.DataFrame(rows, columns=list(INTRADAY_SUMMARY_COLUMNS))
        if start is not None:
            out = out.loc[out["date"] >= str(start)].copy()
        if end is not None:
            out = out.loc[out["date"] <= str(end)].copy()
        if out.empty:
            raise ValueError(f"No valid intraday summary rows in requested window [{start}, {end}]")
        return out.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last").reset_index(drop=True)

    def convert(
        self,
        source: pd.DataFrame | Path | str | bytes,
        *,
        start: str | None = None,
        end: str | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> pd.DataFrame:
        raw = _load_tabular_input(source)
        if self.mapping.row_transform is not None:
            raw = self.mapping.row_transform(raw)
        if raw.empty:
            raise ValueError("Empty intraday microstructure input")

        cal = calendar or self.calendar
        cols = list(raw.columns)
        m = self.mapping
        summary_cols = {
            "overnight_ret": _match_column(cols, self._OVERNIGHT_CANDIDATES, explicit=m.overnight_ret),
            "rth_ret": _match_column(cols, self._RTH_CANDIDATES, explicit=m.rth_ret),
            "first30m_ret": _match_column(cols, self._FIRST30_CANDIDATES, explicit=m.first30m_ret),
            "last60m_ret": _match_column(cols, self._LAST60_CANDIDATES, explicit=m.last60m_ret),
            "ofi_ratio": _match_column(cols, self._OFI_CANDIDATES, explicit=m.ofi_ratio),
            "volume_imbalance": _match_column(cols, self._VOL_IMB_CANDIDATES, explicit=m.volume_imbalance),
        }
        has_preagg = any(col is not None for col in summary_cols.values())
        ts_col = _match_column(cols, self._TS_CANDIDATES, explicit=m.timestamp)
        close_col = _match_column(cols, self._CLOSE_CANDIDATES, explicit=m.close)

        if not has_preagg and ts_col is not None and close_col is not None:
            return self._convert_minute_bars(raw, ts_col, start=start, end=end, calendar=cal)
        if not has_preagg:
            raise ValueError(
                f"Input lacks both pre-aggregated intraday summary columns and minute OHLCV timestamp/close columns: {cols}"
            )

        date_col = _match_column(cols, self._DATE_CANDIDATES, explicit=m.date) or ts_col or cols[0]
        avail_col = _match_column(cols, self._AVAIL_CANDIDATES, explicit=m.available_at)
        iso_dates = _normalize_iso_dates(raw[date_col])

        data: dict[str, Any] = {"date": iso_dates}
        for target_col, src_col in summary_cols.items():
            if src_col is not None:
                data[target_col] = pd.to_numeric(raw[src_col], errors="coerce").astype("float64")
            else:
                data[target_col] = np.nan

        work = pd.DataFrame(data, index=raw.index)
        if avail_col is not None:
            av_parsed = pd.to_datetime(raw[avail_col], format="mixed", utc=True, errors="coerce")
            work["available_at"] = av_parsed.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
            # Never backdate rows with unparseable explicit available_at timestamps to session close.
            work = work.loc[work["available_at"].notna()].copy()
        work = work.dropna(subset=["date"]).copy()
        if start is not None:
            work = work.loc[work["date"] >= str(start)].copy()
        if end is not None:
            work = work.loc[work["date"] <= str(end)].copy()
        if work.empty:
            raise ValueError(f"No valid intraday summary rows in requested window [{start}, {end}]")

        if "available_at" not in work.columns:
            work["available_at"] = _session_close_avail_strings(
                work["date"], cal, default_delay_seconds=m.default_delay_seconds
            )

        return (
            work[list(INTRADAY_SUMMARY_COLUMNS)]
            .sort_values(["date", "available_at"], kind="mergesort")
            .drop_duplicates(["date", "available_at"], keep="last")
            .reset_index(drop=True)
        )


@dataclass(frozen=True)
class DealerFlowColumnMapping:
    """Declarative column mapping for third-party options dealer positioning / GEX feeds."""

    date: str | None = None
    net_gex: str | None = None
    gex_sign: str | None = None
    zero_dte_skew: str | None = None
    dealer_vanna: str | None = None
    available_at: str | None = None
    gex_multiplier: float = 1.0
    default_delay_seconds: int = 0
    row_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None


class DealerFlowConverter:
    """Convert vendor GEX / 0DTE skew CSV/Parquet/JSON/DataFrame into canonical dealer-flow tables.

    Canonical output columns:
    ``date, net_gex, gex_sign, zero_dte_skew, dealer_vanna, available_at``
    """

    _DATE_CANDIDATES = ("DATE", "TRADING_DATE", "SESSION_DATE", "OBSERVATION_DATE", "DATETIME", "TIME", "TIMESTAMP")
    _GEX_CANDIDATES = ("NET_GEX", "GEX", "GAMMA_EXPOSURE", "NET_GAMMA", "TOTAL_GEX", "DEALER_GEX")
    _GEX_SIGN_CANDIDATES = ("GEX_SIGN", "GAMMA_SIGN", "GEX_REGIME")
    _ZERO_DTE_SKEW_CANDIDATES = ("ZERO_DTE_SKEW", "0DTE_SKEW", "SKEW_0DTE", "DTE0_SKEW", "INTRADAY_SKEW")
    _VANNA_CANDIDATES = ("DEALER_VANNA", "NET_VANNA", "VANNA", "VANNA_EXPOSURE")
    _AVAIL_CANDIDATES = ("AVAILABLE_AT", "PUBLISHED_AT", "AS_OF_TS", "RELEASE_TS")

    def __init__(
        self,
        mapping: DealerFlowColumnMapping | None = None,
        *,
        calendar: SessionCalendarPort | None = None,
    ) -> None:
        self.mapping = mapping or DealerFlowColumnMapping()
        self.calendar = calendar or RuleBasedCmeCalendar()

    def convert(
        self,
        source: pd.DataFrame | Path | str | bytes,
        *,
        start: str | None = None,
        end: str | None = None,
        calendar: SessionCalendarPort | None = None,
    ) -> pd.DataFrame:
        raw = _load_tabular_input(source)
        if self.mapping.row_transform is not None:
            raw = self.mapping.row_transform(raw)
        if raw.empty:
            raise ValueError("Empty options dealer flow input")

        cal = calendar or self.calendar
        cols = list(raw.columns)
        m = self.mapping
        date_col = _match_column(cols, self._DATE_CANDIDATES, explicit=m.date) or cols[0]
        gex_col = _match_column(cols, self._GEX_CANDIDATES, explicit=m.net_gex)
        sign_col = _match_column(cols, self._GEX_SIGN_CANDIDATES, explicit=m.gex_sign)
        skew_col = _match_column(cols, self._ZERO_DTE_SKEW_CANDIDATES, explicit=m.zero_dte_skew)
        vanna_col = _match_column(cols, self._VANNA_CANDIDATES, explicit=m.dealer_vanna)
        avail_col = _match_column(cols, self._AVAIL_CANDIDATES, explicit=m.available_at)

        if all(c is None for c in (gex_col, sign_col, skew_col, vanna_col)):
            raise ValueError(f"Cannot identify any dealer flow / GEX columns in {cols}")

        iso_dates = _normalize_iso_dates(raw[date_col])
        net_gex = (
            pd.to_numeric(raw[gex_col], errors="coerce").astype("float64") * float(m.gex_multiplier)
            if gex_col is not None
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        if sign_col is not None:
            gex_sign = pd.to_numeric(raw[sign_col], errors="coerce").astype("float64")
        else:
            gex_sign = pd.Series(
                np.where(np.isfinite(net_gex.to_numpy(dtype=float)), np.sign(net_gex.to_numpy(dtype=float)), np.nan),
                index=raw.index,
                dtype="float64",
            )
        zero_dte_skew = (
            pd.to_numeric(raw[skew_col], errors="coerce").astype("float64")
            if skew_col is not None
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )
        dealer_vanna = (
            pd.to_numeric(raw[vanna_col], errors="coerce").astype("float64")
            if vanna_col is not None
            else pd.Series(np.nan, index=raw.index, dtype="float64")
        )

        work = pd.DataFrame(
            {
                "date": iso_dates,
                "net_gex": net_gex,
                "gex_sign": gex_sign,
                "zero_dte_skew": zero_dte_skew,
                "dealer_vanna": dealer_vanna,
            },
            index=raw.index,
        )
        if avail_col is not None:
            av_parsed = pd.to_datetime(raw[avail_col], format="mixed", utc=True, errors="coerce")
            work["available_at"] = av_parsed.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
            # Never backdate rows with unparseable explicit available_at timestamps to session close.
            work = work.loc[work["available_at"].notna()].copy()

        work = work.dropna(subset=["date"]).copy()
        if start is not None:
            work = work.loc[work["date"] >= str(start)].copy()
        if end is not None:
            work = work.loc[work["date"] <= str(end)].copy()
        if work.empty:
            raise ValueError(f"No valid dealer flow rows in requested window [{start}, {end}]")

        if "available_at" not in work.columns:
            work["available_at"] = _session_close_avail_strings(
                work["date"], cal, default_delay_seconds=m.default_delay_seconds
            )

        return (
            work[list(DEALER_FLOW_COLUMNS)]
            .sort_values(["date", "available_at"], kind="mergesort")
            .drop_duplicates(["date", "available_at"], keep="last")
            .reset_index(drop=True)
        )
