"""Strictly causal, roll-safe Overnight vs Regular-Session (RTH) behavioral decomposition.

Grounded in Lou, Polk & Skouras (2019, *Journal of Financial Economics*), daily
close-to-close log returns decompose additively into an overnight component
``ln(open_t / close_{t-1})`` and a regular-session (RTH) component
``ln(close_t / open_t)``. Persistent tug-of-war between the two sessions,
four-quadrant gap-fade dynamics, RTH candle body efficiency, overnight variance
share, and cross-index overnight leadership spreads (NQ vs ES / RTY) provide
scale-free behavioral proxies using only daily OHLC bars.

Causality & Roll-Safety Invariants
----------------------------------
1. **Strict segment isolation**: When a ``segment`` column is present, all lags
   and rolling windows operate strictly within contiguous constant-segment runs.
   On any segment break bar, ``overnight_ret_1`` is strictly ``NaN`` and rolling
   windows never bridge across unvalidated contract discontinuities.
2. **Strict causality**: Output row ``t`` depends exclusively on observations at
   ``<= t`` in ``market_df`` and on peer observations whose ``available_at`` is
   ``<= market_df.available_at[t]`` (when both timestamps exist).
3. **Graceful degradation**: Missing ``peer_frames`` or absent individual peers
   yield ``NaN`` columns without raising; ``±inf`` values are replaced with ``NaN``.
"""

from __future__ import annotations

import datetime as _dt
import math
import re as _re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

__all__ = [
    "INTRADAY_PROXY_BASE_FEATURES",
    "INTRADAY_PROXY_PEER_FEATURES",
    "INTRADAY_PROXY_FEATURES",
    "build_intraday_proxy_features",
]

INTRADAY_PROXY_BASE_FEATURES: tuple[str, ...] = (
    "overnight_ret_1",
    "rth_ret_1",
    "ov_rth_tug_5",
    "ov_rth_tug_20",
    "gap_fade_quadrant",
    "gap_fade_5",
    "rth_body_efficiency",
    "overnight_var_share_20",
)

INTRADAY_PROXY_PEER_FEATURES: tuple[str, ...] = (
    "nq_es_ov_spread_5",
    "nq_rty_ov_spread_5",
)

INTRADAY_PROXY_FEATURES: tuple[str, ...] = (
    INTRADAY_PROXY_BASE_FEATURES + INTRADAY_PROXY_PEER_FEATURES
)

_NAT_NS: int = int(np.iinfo(np.int64).min)
_RANGE_EPS: float = 1e-12
_VAR_EPS: float = 1e-12
_VOL_EPS: float = 1e-12
_SQRT_20: float = float(np.sqrt(20.0))
_GAP_QUADRANT_VOL_MULT: float = 0.25
_TUG_CLIP: float = 6.0

_PEER_SPREAD_SPECS: tuple[tuple[str, str, float], ...] = (
    ("ES", "nq_es_ov_spread_5", 0.15),
    ("RTY", "nq_rty_ov_spread_5", 0.20),
)

_STRICT_SESSION_DATE_RE = _re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]00:00:00(?:\.0+)?(?:Z|z|[+-]00:?00)?)?$"
)
_US_EASTERN_TZ = ZoneInfo("America/New_York")
_TRUE_COMPLETE_STRINGS: frozenset[str] = frozenset({"true", "1", "1.0", "yes", "y", "t"})


def _coerce_complete_mask(series: pd.Series) -> np.ndarray:
    """Safely convert a ``complete`` column to a boolean mask without truthy-string bugs."""
    if series.empty:
        return np.empty(0, dtype=bool)
    if series.dtype == bool:
        return series.to_numpy(dtype=bool, copy=True)
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).to_numpy(dtype=bool)
    out = np.zeros(len(series), dtype=bool)
    for i, val in enumerate(series.tolist()):
        if isinstance(val, (bool, np.bool_)):
            out[i] = bool(val)
        elif val is None or val is pd.NA or val is pd.NaT:
            out[i] = False
        elif isinstance(val, (int, float, np.integer, np.floating)):
            fval = float(val)
            out[i] = np.isfinite(fval) and fval == 1.0
        elif isinstance(val, str):
            out[i] = val.strip().lower() in _TRUE_COMPLETE_STRINGS
    return out


def _is_us_equity_half_day(d_obj: _dt.date) -> bool:
    """Return True for scheduled 13:00 ET US cash-equity early-close sessions."""
    if d_obj.weekday() >= 5:
        return False
    # Day before Independence Day (weekday July 3; when July 4 is Sat, July 3 is full holiday with no bar)
    if d_obj.month == 7 and d_obj.day == 3:
        return True
    # Friday immediately after Thanksgiving (4th Thursday of November)
    if d_obj.month == 11 and d_obj.weekday() == 4:
        nov1_wd = _dt.date(d_obj.year, 11, 1).weekday()
        fourth_thu = 1 + ((3 - nov1_wd) % 7) + 21
        if d_obj.day == fourth_thu + 1:
            return True
    # Christmas Eve (weekday Dec 24)
    if d_obj.month == 12 and d_obj.day == 24:
        return True
    return False


def _regular_cash_close_and_eod_ns(iso_dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return UTC int64-ns timestamps for US cash regular close (16:00 ET, or 13:00 ET on half-days) and 19:30 ET vendor dissemination ceiling."""
    n = len(iso_dates)
    close_ns = np.full(n, _NAT_NS, dtype=np.int64)
    dissem_ceil_ns = np.full(n, _NAT_NS, dtype=np.int64)
    cache: dict[str, tuple[int, int]] = {}
    for i, d_str in enumerate(iso_dates):
        key = str(d_str)
        cached = cache.get(key)
        if cached is None:
            d_obj = _dt.date.fromisoformat(key)
            close_hour = 13 if _is_us_equity_half_day(d_obj) else 16
            c_utc = _dt.datetime(
                d_obj.year, d_obj.month, d_obj.day, close_hour, 0, tzinfo=_US_EASTERN_TZ
            ).astimezone(_dt.timezone.utc)
            e_utc = _dt.datetime(
                d_obj.year, d_obj.month, d_obj.day, 19, 30, 0, tzinfo=_US_EASTERN_TZ
            ).astimezone(_dt.timezone.utc)
            cached = (
                int(pd.Timestamp(c_utc).as_unit("ns").value),
                int(pd.Timestamp(e_utc).as_unit("ns").value),
            )
            cache[key] = cached
        close_ns[i], dissem_ceil_ns[i] = cached
    return close_ns, dissem_ceil_ns


def _mask_raw_numeric_temporal_inputs(values: Any) -> pd.Series:
    """Coerce raw int/float/bool temporal inputs to NaT so epoch numbers never masquerade as dates."""
    if isinstance(values, pd.Series):
        s = values.reset_index(drop=True)
    elif isinstance(values, np.ndarray) and values.ndim > 0:
        s = pd.Series(values)
    else:
        s = pd.Series(list(values))
    if s.empty:
        return s
    if pd.api.types.is_bool_dtype(s.dtype) or pd.api.types.is_numeric_dtype(s.dtype):
        return pd.Series([pd.NaT] * len(s), dtype="object")
    if s.dtype == object:
        bad = np.fromiter(
            (
                isinstance(v, (int, float, np.number, bool, np.bool_))
                and not isinstance(v, pd.Timestamp)
                for v in s
            ),
            dtype=bool,
            count=len(s),
        )
        if bad.any():
            s = s.mask(bad, pd.NaT)
    return s


def _datetime_index_to_ns(dates: pd.DatetimeIndex) -> np.ndarray:
    try:
        return dates.as_unit("ns").asi8
    except pd.errors.OutOfBoundsDatetime:
        valid = (dates >= pd.Timestamp.min.tz_localize("UTC")) & (
            dates <= pd.Timestamp.max.tz_localize("UTC")
        )
        return dates.where(valid).as_unit("ns").asi8


def _parse_avail_ns(values: Any) -> np.ndarray:
    """Parse UTC availability timestamps into int64 nanoseconds (NAT_NS for missing/invalid)."""
    cleaned = _mask_raw_numeric_temporal_inputs(values)
    if cleaned.empty:
        return np.empty(0, dtype=np.int64)
    dates = pd.DatetimeIndex(pd.to_datetime(cleaned, utc=True, format="mixed", errors="coerce"))
    return _datetime_index_to_ns(dates)


def _is_valid_strict_session_date_elem(v: object) -> bool:
    if v is None or v is pd.NaT:
        return False
    if isinstance(v, float) and math.isnan(v):
        return False
    if isinstance(v, str):
        return _STRICT_SESSION_DATE_RE.fullmatch(v.strip()) is not None
    if isinstance(v, _dt.datetime):
        if v.tzinfo is not None and v.utcoffset() != _dt.timedelta(0):
            return False
        return (
            v.hour,
            v.minute,
            v.second,
            v.microsecond,
            getattr(v, "nanosecond", 0),
        ) == (0, 0, 0, 0, 0)
    if isinstance(v, (_dt.date, np.datetime64)):
        return True
    return True


def _parse_session_dates_ns(values: Any, *, strict_calendar_day: bool = True) -> np.ndarray:
    """Parse session calendar dates to UTC midnight int64 nanoseconds."""
    cleaned = _mask_raw_numeric_temporal_inputs(values)
    if cleaned.empty:
        return np.empty(0, dtype=np.int64)
    if strict_calendar_day:
        obj = cleaned.astype("object")
        bad_elem = np.fromiter(
            (not _is_valid_strict_session_date_elem(v) for v in obj),
            dtype=bool,
            count=len(obj),
        )
        if bad_elem.any():
            obj = obj.mask(bad_elem, pd.NaT)
        cleaned = obj
    parsed = pd.DatetimeIndex(pd.to_datetime(cleaned, utc=True, format="mixed", errors="coerce"))
    norm = parsed.normalize()
    if strict_calendar_day:
        non_midnight = parsed.notna() & (parsed != norm)
        if non_midnight.any():
            norm = norm.where(~non_midnight)
    return _datetime_index_to_ns(norm)


def _validate_market_timeline(
    market_df: pd.DataFrame,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate chronological session dates and causal availability when present."""
    has_date = "date" in market_df.columns
    has_avail = "available_at" in market_df.columns
    if market_df.empty:
        return (
            np.empty(0, dtype=np.int64) if has_date else None,
            np.empty(0, dtype=np.int64) if has_avail else None,
        )

    dates_ns: np.ndarray | None = None
    if has_date:
        dates_ns = _parse_session_dates_ns(market_df["date"], strict_calendar_day=True)
        if np.any(dates_ns == _NAT_NS) or (len(dates_ns) > 1 and np.any(np.diff(dates_ns) <= 0)):
            raise ValueError("market_df dates must be valid, unique and strictly increasing")

    avail_ns: np.ndarray | None = None
    if has_avail:
        avail_ns = _parse_avail_ns(market_df["available_at"])
        valid = avail_ns != _NAT_NS
        if np.any(valid):
            if dates_ns is not None and np.any(avail_ns[valid] < dates_ns[valid]):
                raise ValueError("available_at cannot precede session date")
            if int(np.sum(valid)) > 1 and np.any(np.diff(avail_ns[valid]) < 0):
                raise ValueError("available_at must be valid and non-decreasing")

    return dates_ns, avail_ns


def _extract_ohlc(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Extract float64 OHLC series, preferring roll-adjusted ``index_*`` columns."""
    idx_cols = ("index_open", "index_high", "index_low", "index_close")
    if all(col in df.columns for col in idx_cols):
        o, h, l, c = idx_cols
    else:
        o, h, l, c = ("open", "high", "low", "close")
    missing = [col for col in (o, h, l, c) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required OHLC columns: {missing}")
    return (
        pd.to_numeric(df[o], errors="coerce").astype("float64"),
        pd.to_numeric(df[h], errors="coerce").astype("float64"),
        pd.to_numeric(df[l], errors="coerce").astype("float64"),
        pd.to_numeric(df[c], errors="coerce").astype("float64"),
    )


def _extract_open_close(df: pd.DataFrame) -> tuple[pd.Series, pd.Series] | None:
    """Extract float64 open/close series for a peer frame, preferring ``index_*`` columns."""
    if "index_open" in df.columns and "index_close" in df.columns:
        o_col, c_col = "index_open", "index_close"
    elif "open" in df.columns and "close" in df.columns:
        o_col, c_col = "open", "close"
    else:
        return None
    return (
        pd.to_numeric(df[o_col], errors="coerce").astype("float64"),
        pd.to_numeric(df[c_col], errors="coerce").astype("float64"),
    )


def _segment_run_ids(df: pd.DataFrame) -> np.ndarray:
    """Assign contiguous run IDs that increment on every ``segment`` change or NaN."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if "segment" not in df.columns:
        return np.zeros(n, dtype=np.int64)

    vals = df["segment"].to_numpy()
    run_ids = np.zeros(n, dtype=np.int64)
    cur = 0
    prev = vals[0]
    prev_na = bool(pd.isna(prev))
    for i in range(1, n):
        v = vals[i]
        cur_na = bool(pd.isna(v))
        if cur_na or prev_na or v != prev:
            cur += 1
        run_ids[i] = cur
        prev = v
        prev_na = cur_na
    return run_ids


def _build_aligned_segments(
    valid_mask: np.ndarray,
    src_segments: np.ndarray | None = None,
) -> np.ndarray:
    """Assign monotonically non-decreasing segment IDs across gaps and source segment breaks."""
    n = len(valid_mask)
    out = np.zeros(n, dtype=np.int64)
    if n == 0:
        return out
    seg = 0
    prev_valid = False
    prev_src: Any = None
    prev_src_na = True
    for i in range(n):
        if not bool(valid_mask[i]):
            if prev_valid:
                seg += 1
            out[i] = seg
            prev_valid = False
            prev_src = None
            prev_src_na = True
            continue
        cur_src: Any = None
        cur_src_na = True
        if src_segments is not None:
            cur_src = src_segments[i]
            cur_src_na = bool(pd.isna(cur_src))
        if i > 0:
            if not prev_valid:
                seg += 1
            elif src_segments is not None and (cur_src_na or prev_src_na or cur_src != prev_src):
                seg += 1
        out[i] = seg
        prev_valid = True
        prev_src = cur_src
        prev_src_na = cur_src_na
    return out


def _compute_base_section(
    o: pd.Series,
    h: pd.Series,
    l: pd.Series,
    c: pd.Series,
) -> pd.DataFrame:
    """Compute all base overnight/RTH decomposition features within one contiguous segment."""
    pos_o = o.where(o > 0.0)
    pos_c = c.where(c > 0.0)
    prev_c = pos_c.shift(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        overnight_ret_1 = np.log(pos_o / prev_c)
        rth_ret_1 = np.log(pos_c / pos_o)
        cc_ret_1 = np.log(pos_c / prev_c)

    vol_20 = cc_ret_1.rolling(20, min_periods=20).std()
    vol_20_safe = vol_20.where(vol_20 > _VOL_EPS)

    tug_diff = overnight_ret_1 - rth_ret_1
    tug_sum_5 = tug_diff.rolling(5, min_periods=5).sum()
    tug_sum_20 = tug_diff.rolling(20, min_periods=20).sum()

    ov_rth_tug_5 = (tug_sum_5 / vol_20_safe).clip(-_TUG_CLIP, _TUG_CLIP)
    ov_rth_tug_20 = (tug_sum_20 / (_SQRT_20 * vol_20_safe)).clip(-_TUG_CLIP, _TUG_CLIP)

    # 4-quadrant gap-fade behavioral score
    ov_arr = overnight_ret_1.to_numpy(dtype=np.float64)
    rth_arr = rth_ret_1.to_numpy(dtype=np.float64)
    vol_arr = vol_20_safe.to_numpy(dtype=np.float64)
    valid_q = np.isfinite(ov_arr) & np.isfinite(rth_arr) & np.isfinite(vol_arr)

    quadrant = np.full(len(o), np.nan, dtype=np.float64)
    if np.any(valid_q):
        thresh = _GAP_QUADRANT_VOL_MULT * vol_arr
        q_vals = np.zeros(len(o), dtype=np.float64)
        gap_down = valid_q & (ov_arr <= -thresh)
        gap_up = valid_q & (ov_arr >= thresh)
        rth_up = valid_q & (rth_arr >= thresh)
        rth_down = valid_q & (rth_arr <= -thresh)

        q_vals[gap_down & rth_up] = 1.0
        q_vals[gap_up & rth_down] = -1.0
        q_vals[gap_up & rth_up] = 0.5
        q_vals[gap_down & rth_down] = -0.5
        quadrant[valid_q] = q_vals[valid_q]

    gap_fade_quadrant = pd.Series(quadrant, index=o.index, dtype="float64")
    gap_fade_5 = gap_fade_quadrant.rolling(5, min_periods=5).mean()

    bar_range = np.maximum(h - l, _RANGE_EPS)
    rth_body_efficiency = ((c - o) / bar_range).clip(-1.0, 1.0)

    valid_pair = overnight_ret_1.notna() & rth_ret_1.notna()
    ov_sq = overnight_ret_1.where(valid_pair).pow(2)
    rth_sq = rth_ret_1.where(valid_pair).pow(2)
    ov_sq_sum_20 = ov_sq.rolling(20, min_periods=20).sum()
    rth_sq_sum_20 = rth_sq.rolling(20, min_periods=20).sum()
    overnight_var_share_20 = (
        ov_sq_sum_20 / (ov_sq_sum_20 + rth_sq_sum_20 + _VAR_EPS)
    ).clip(0.0, 1.0)

    return pd.DataFrame(
        {
            "overnight_ret_1": overnight_ret_1,
            "rth_ret_1": rth_ret_1,
            "ov_rth_tug_5": ov_rth_tug_5,
            "ov_rth_tug_20": ov_rth_tug_20,
            "gap_fade_quadrant": gap_fade_quadrant,
            "gap_fade_5": gap_fade_5,
            "rth_body_efficiency": rth_body_efficiency,
            "overnight_var_share_20": overnight_var_share_20,
        },
        index=o.index,
        dtype="float64",
    )


def _resolve_peer_frame(
    peer_frames: dict[str, pd.DataFrame] | None,
    key: str,
) -> pd.DataFrame | None:
    """Resolve a peer DataFrame by exact or case-insensitive key."""
    if not peer_frames:
        return None
    if key in peer_frames:
        frame = peer_frames[key]
        return frame if isinstance(frame, pd.DataFrame) and not frame.empty else None
    key_upper = key.upper()
    for candidate_key, frame in peer_frames.items():
        if str(candidate_key).upper() == key_upper:
            return frame if isinstance(frame, pd.DataFrame) and not frame.empty else None
    return None


def _align_peer_overnight_returns(
    market_df: pd.DataFrame,
    peer_df: pd.DataFrame,
    market_dates_iso: np.ndarray | None,
    market_avail_ns: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """PIT-align a peer OHLC frame onto ``market_df`` and compute roll-safe ``overnight_ret_1``."""
    n_mkt = len(market_df)
    nan_arr = np.full(n_mkt, np.nan, dtype=np.float64)
    zero_seg = np.arange(n_mkt, dtype=np.int64)

    raw = peer_df
    if "complete" in raw.columns:
        raw = raw.loc[_coerce_complete_mask(raw["complete"])]
    if raw.empty:
        return nan_arr, zero_seg

    oc = _extract_open_close(raw)
    if oc is None:
        return nan_arr, zero_seg
    raw_o_s, raw_c_s = oc
    has_peer_seg = "segment" in raw.columns
    has_peer_avail = "available_at" in raw.columns

    aligned_o = np.full(n_mkt, np.nan, dtype=np.float64)
    aligned_c = np.full(n_mkt, np.nan, dtype=np.float64)
    aligned_src_seg: np.ndarray | None = np.full(n_mkt, np.nan, dtype=object) if has_peer_seg else None
    ok_mask = np.zeros(n_mkt, dtype=bool)

    if market_dates_iso is not None and "date" in raw.columns:
        peer_dates_ns = _parse_session_dates_ns(raw["date"], strict_calendar_day=False)
        valid_dt = peer_dates_ns != _NAT_NS
        if not np.any(valid_dt):
            return nan_arr, zero_seg

        work = pd.DataFrame(
            {
                "_date_iso": pd.to_datetime(peer_dates_ns[valid_dt], unit="ns").strftime("%Y-%m-%d"),
                "_o": raw_o_s.to_numpy(dtype=np.float64)[valid_dt],
                "_c": raw_c_s.to_numpy(dtype=np.float64)[valid_dt],
            }
        )
        if has_peer_seg:
            work["_seg"] = raw["segment"].to_numpy()[valid_dt]

        if has_peer_avail and market_avail_ns is not None:
            p_avail = _parse_avail_ns(raw["available_at"])[valid_dt]
            work["_avail_ns"] = p_avail
            work = work.loc[work["_avail_ns"] != _NAT_NS]
            if work.empty:
                return nan_arr, zero_seg
            work = work.sort_values(["_date_iso", "_avail_ns"], kind="mergesort").reset_index(drop=True)

            p_dates = work["_date_iso"].to_numpy()
            p_avail_sorted = work["_avail_ns"].to_numpy(dtype=np.int64)
            selected = np.full(n_mkt, -1, dtype=np.int64)

            lo = np.searchsorted(p_dates, market_dates_iso, side="left")
            hi = np.searchsorted(p_dates, market_dates_iso, side="right")
            for t in np.flatnonzero(lo < hi):
                m_ts = int(market_avail_ns[t])
                if m_ts == _NAT_NS:
                    continue
                l_i, h_i = int(lo[t]), int(hi[t])
                pos = int(np.searchsorted(p_avail_sorted[l_i:h_i], m_ts, side="right")) - 1
                if pos >= 0:
                    selected[t] = l_i + pos
        else:
            work = (
                work.sort_values("_date_iso", kind="mergesort")
                .drop_duplicates("_date_iso", keep="last")
                .reset_index(drop=True)
            )
            p_dates = work["_date_iso"].to_numpy()
            pos = np.searchsorted(p_dates, market_dates_iso, side="left")
            matched = (pos < len(p_dates)) & (p_dates[np.minimum(pos, max(len(p_dates) - 1, 0))] == market_dates_iso)
            selected = np.where(matched, pos, -1).astype(np.int64)

        ok_mask = selected >= 0
        if np.any(ok_mask):
            sel_ok = selected[ok_mask]
            aligned_o[ok_mask] = work["_o"].to_numpy(dtype=np.float64)[sel_ok]
            aligned_c[ok_mask] = work["_c"].to_numpy(dtype=np.float64)[sel_ok]
            if aligned_src_seg is not None:
                aligned_src_seg[ok_mask] = work["_seg"].to_numpy()[sel_ok]
    else:
        # Index-aligned fallback when date columns are absent
        peer_reindexed = raw.reindex(market_df.index)
        oc_re = _extract_open_close(peer_reindexed)
        if oc_re is None:
            return nan_arr, zero_seg
        aligned_o = oc_re[0].to_numpy(dtype=np.float64)
        aligned_c = oc_re[1].to_numpy(dtype=np.float64)
        ok_mask = np.ones(n_mkt, dtype=bool)
        if has_peer_avail and market_avail_ns is not None:
            p_avail = _parse_avail_ns(peer_reindexed["available_at"])
            ok_mask = (
                (market_avail_ns != _NAT_NS)
                & (p_avail != _NAT_NS)
                & (p_avail <= market_avail_ns)
            )
            aligned_o = np.where(ok_mask, aligned_o, np.nan)
            aligned_c = np.where(ok_mask, aligned_c, np.nan)
        if aligned_src_seg is not None:
            aligned_src_seg = peer_reindexed["segment"].to_numpy()

    valid_prices = (
        ok_mask
        & np.isfinite(aligned_o)
        & np.isfinite(aligned_c)
        & (aligned_o > 0.0)
        & (aligned_c > 0.0)
    )
    aligned_seg = _build_aligned_segments(valid_prices, aligned_src_seg)

    peer_ov = np.full(n_mkt, np.nan, dtype=np.float64)
    if n_mkt > 1:
        splits = np.flatnonzero(aligned_seg[1:] != aligned_seg[:-1]) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [n_mkt]))
        with np.errstate(divide="ignore", invalid="ignore"):
            for s, e in zip(starts, ends):
                if e - s < 2:
                    continue
                if not valid_prices[s]:
                    continue
                peer_ov[s + 1 : e] = np.log(aligned_o[s + 1 : e] / aligned_c[s : e - 1])

    return peer_ov, aligned_seg


def _compute_segmented_rolling_spread_sum(
    nq_ov: np.ndarray,
    peer_ov: np.ndarray,
    nq_seg: np.ndarray,
    peer_seg: np.ndarray,
    *,
    window: int,
    clip_abs: float,
) -> np.ndarray:
    """Compute a strictly causal rolling sum of ``(nq_ov - peer_ov)`` never crossing either segment break."""
    n = len(nq_ov)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out

    spread_1 = nq_ov - peer_ov
    breaks = np.flatnonzero((nq_seg[1:] != nq_seg[:-1]) | (peer_seg[1:] != peer_seg[:-1])) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))

    for s, e in zip(starts, ends):
        if e - s < window:
            continue
        sub = pd.Series(spread_1[s:e], dtype="float64")
        rolled = sub.rolling(window, min_periods=window).sum().clip(-clip_abs, clip_abs)
        out[s:e] = rolled.to_numpy(dtype=np.float64)

    return out


def _extract_ohlc_optional(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series] | None:
    """Extract float64 OHLC series if present, returning None on missing columns."""
    idx_cols = ("index_open", "index_high", "index_low", "index_close")
    if all(col in df.columns for col in idx_cols):
        o, h, l, c = idx_cols
    elif all(col in df.columns for col in ("open", "high", "low", "close")):
        o, h, l, c = ("open", "high", "low", "close")
    else:
        return None
    return (
        pd.to_numeric(df[o], errors="coerce").astype("float64"),
        pd.to_numeric(df[h], errors="coerce").astype("float64"),
        pd.to_numeric(df[l], errors="coerce").astype("float64"),
        pd.to_numeric(df[c], errors="coerce").astype("float64"),
    )


def _align_spot_ndx_ohlc(
    market_df: pd.DataFrame,
    spot_ndx_df: pd.DataFrame,
    market_dates_iso: np.ndarray | None,
    market_avail_ns: np.ndarray | None,
    market_seg_ids: np.ndarray,
    *,
    spot_session_verified_regular: bool = False,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, np.ndarray, np.ndarray] | None:
    """Strictly PIT-align cash-equity NDX OHLC onto ``market_df`` with gap & segment isolation."""
    n_mkt = len(market_df)
    if n_mkt == 0 or spot_ndx_df.empty:
        return None

    raw = spot_ndx_df
    if "complete" in raw.columns:
        raw = raw.loc[_coerce_complete_mask(raw["complete"])]
    if raw.empty:
        return None

    ohlc = _extract_ohlc_optional(raw)
    if ohlc is None:
        return None
    raw_o_s, raw_h_s, raw_l_s, raw_c_s = ohlc
    has_spot_seg = "segment" in raw.columns
    has_spot_avail = "available_at" in raw.columns

    aligned_o = np.full(n_mkt, np.nan, dtype=np.float64)
    aligned_h = np.full(n_mkt, np.nan, dtype=np.float64)
    aligned_l = np.full(n_mkt, np.nan, dtype=np.float64)
    aligned_c = np.full(n_mkt, np.nan, dtype=np.float64)
    aligned_src_seg: np.ndarray | None = np.full(n_mkt, np.nan, dtype=object) if has_spot_seg else None
    s_dates_for_gap: np.ndarray | None = None
    s_avail_for_gap: np.ndarray | None = None
    use_avail_gate = False
    ok_mask = np.zeros(n_mkt, dtype=bool)

    if market_dates_iso is not None and "date" in raw.columns:
        spot_dates_ns = _parse_session_dates_ns(raw["date"], strict_calendar_day=False)
        valid_dt = spot_dates_ns != _NAT_NS
        if not np.any(valid_dt):
            return None

        work = pd.DataFrame(
            {
                "_date_iso": pd.to_datetime(spot_dates_ns[valid_dt], unit="ns").strftime("%Y-%m-%d"),
                "_o": raw_o_s.to_numpy(dtype=np.float64)[valid_dt],
                "_h": raw_h_s.to_numpy(dtype=np.float64)[valid_dt],
                "_l": raw_l_s.to_numpy(dtype=np.float64)[valid_dt],
                "_c": raw_c_s.to_numpy(dtype=np.float64)[valid_dt],
            }
        )
        if has_spot_seg:
            work["_seg"] = raw["segment"].to_numpy()[valid_dt]

        use_avail_gate = market_avail_ns is not None and (has_spot_avail or spot_session_verified_regular)
        if use_avail_gate:
            assert market_avail_ns is not None
            if has_spot_avail:
                raw_avail = _parse_avail_ns(raw["available_at"])[valid_dt]
                work["_raw_avail"] = raw_avail
                work = work.loc[work["_raw_avail"] != _NAT_NS].copy()
                if work.empty:
                    return None
                work = work.sort_values(["_date_iso", "_raw_avail"], kind="mergesort").reset_index(drop=True)
                sorted_raw = work["_raw_avail"].to_numpy(dtype=np.int64)
                if spot_session_verified_regular:
                    cash_close_ns, dissem_ceil_ns = _regular_cash_close_and_eod_ns(
                        work["_date_iso"].to_numpy()
                    )
                    # Normalize ONLY the earliest vintage per session date when its vendor timestamp
                    # falls within the regular dissemination window (<= 19:30 ET) to true cash close
                    # (16:00 ET, or 13:00 ET on US equity half-days). Subsequent same-day restatements
                    # and late (> 19:30 ET) publications keep their raw available_at untouched.
                    is_first_vintage = ~work["_date_iso"].duplicated(keep="first").to_numpy(dtype=bool)
                    eff_avail = np.where(
                        is_first_vintage & (sorted_raw <= dissem_ceil_ns),
                        cash_close_ns,
                        sorted_raw,
                    )
                else:
                    eff_avail = sorted_raw
                work["_avail_ns"] = eff_avail
            else:
                cash_close_ns, _ = _regular_cash_close_and_eod_ns(work["_date_iso"].to_numpy())
                work["_avail_ns"] = cash_close_ns
                work = work.loc[work["_avail_ns"] != _NAT_NS]
                if work.empty:
                    return None

            work = work.sort_values(["_date_iso", "_avail_ns"], kind="mergesort").reset_index(drop=True)

            s_dates = work["_date_iso"].to_numpy()
            s_avail_sorted = work["_avail_ns"].to_numpy(dtype=np.int64)
            s_dates_for_gap = s_dates
            s_avail_for_gap = s_avail_sorted
            selected = np.full(n_mkt, -1, dtype=np.int64)

            lo = np.searchsorted(s_dates, market_dates_iso, side="left")
            hi = np.searchsorted(s_dates, market_dates_iso, side="right")
            for t in np.flatnonzero(lo < hi):
                m_ts = int(market_avail_ns[t])
                if m_ts == _NAT_NS:
                    continue
                l_i, h_i = int(lo[t]), int(hi[t])
                pos = int(np.searchsorted(s_avail_sorted[l_i:h_i], m_ts, side="right")) - 1
                if pos >= 0:
                    selected[t] = l_i + pos
        else:
            work = (
                work.sort_values("_date_iso", kind="mergesort")
                .drop_duplicates("_date_iso", keep="last")
                .reset_index(drop=True)
            )
            s_dates = work["_date_iso"].to_numpy()
            s_dates_for_gap = s_dates
            pos = np.searchsorted(s_dates, market_dates_iso, side="left")
            matched = (pos < len(s_dates)) & (
                s_dates[np.minimum(pos, max(len(s_dates) - 1, 0))] == market_dates_iso
            )
            selected = np.where(matched, pos, -1).astype(np.int64)

        ok_mask = selected >= 0
        if np.any(ok_mask):
            sel_ok = selected[ok_mask]
            aligned_o[ok_mask] = work["_o"].to_numpy(dtype=np.float64)[sel_ok]
            aligned_h[ok_mask] = work["_h"].to_numpy(dtype=np.float64)[sel_ok]
            aligned_l[ok_mask] = work["_l"].to_numpy(dtype=np.float64)[sel_ok]
            aligned_c[ok_mask] = work["_c"].to_numpy(dtype=np.float64)[sel_ok]
            if aligned_src_seg is not None:
                aligned_src_seg[ok_mask] = work["_seg"].to_numpy()[sel_ok]
    else:
        spot_reindexed = raw.reindex(market_df.index)
        ohlc_re = _extract_ohlc_optional(spot_reindexed)
        if ohlc_re is None:
            return None
        aligned_o = ohlc_re[0].to_numpy(dtype=np.float64)
        aligned_h = ohlc_re[1].to_numpy(dtype=np.float64)
        aligned_l = ohlc_re[2].to_numpy(dtype=np.float64)
        aligned_c = ohlc_re[3].to_numpy(dtype=np.float64)
        ok_mask = np.ones(n_mkt, dtype=bool)
        if has_spot_avail and market_avail_ns is not None:
            s_avail = _parse_avail_ns(spot_reindexed["available_at"])
            ok_mask = (market_avail_ns != _NAT_NS) & (s_avail != _NAT_NS) & (s_avail <= market_avail_ns)
            aligned_o = np.where(ok_mask, aligned_o, np.nan)
            aligned_h = np.where(ok_mask, aligned_h, np.nan)
            aligned_l = np.where(ok_mask, aligned_l, np.nan)
            aligned_c = np.where(ok_mask, aligned_c, np.nan)
        if aligned_src_seg is not None:
            aligned_src_seg = spot_reindexed["segment"].to_numpy()

    spot_valid = (
        ok_mask
        & np.isfinite(aligned_o)
        & np.isfinite(aligned_h)
        & np.isfinite(aligned_l)
        & np.isfinite(aligned_c)
        & (aligned_o > 0.0)
        & (aligned_h > 0.0)
        & (aligned_l > 0.0)
        & (aligned_c > 0.0)
        & (aligned_h >= aligned_l)
    )
    if not np.any(spot_valid):
        return None

    # Build strict segment IDs breaking on: invalid spot row, source segment break,
    # market segment break, or any skipped spot session between t-1 and t.
    base_spot_seg = _build_aligned_segments(spot_valid, aligned_src_seg)
    spot_seg = np.zeros(n_mkt, dtype=np.int64)
    cur_seg = 0
    for i in range(1, n_mkt):
        broke = (base_spot_seg[i] != base_spot_seg[i - 1]) or (market_seg_ids[i] != market_seg_ids[i - 1])
        if (
            not broke
            and s_dates_for_gap is not None
            and market_dates_iso is not None
            and spot_valid[i]
            and spot_valid[i - 1]
        ):
            d_prev = str(market_dates_iso[i - 1])
            d_curr = str(market_dates_iso[i])
            if d_curr <= d_prev:
                broke = True
            else:
                mid_lo = int(np.searchsorted(s_dates_for_gap, d_prev, side="right"))
                mid_hi = int(np.searchsorted(s_dates_for_gap, d_curr, side="left"))
                if mid_lo < mid_hi:
                    if use_avail_gate and s_avail_for_gap is not None and market_avail_ns is not None:
                        m_ts_i = int(market_avail_ns[i])
                        if bool(np.any(s_avail_for_gap[mid_lo:mid_hi] <= m_ts_i)):
                            broke = True
                    else:
                        broke = True
        if broke:
            cur_seg += 1
        spot_seg[i] = cur_seg

    return (
        pd.Series(aligned_o, index=market_df.index, dtype="float64"),
        pd.Series(aligned_h, index=market_df.index, dtype="float64"),
        pd.Series(aligned_l, index=market_df.index, dtype="float64"),
        pd.Series(aligned_c, index=market_df.index, dtype="float64"),
        spot_valid,
        spot_seg,
    )


def build_intraday_proxy_features(
    market_df: pd.DataFrame,
    peer_frames: dict[str, pd.DataFrame] | None = None,
    *,
    spot_ndx_df: pd.DataFrame | None = None,
    spot_session_verified_regular: bool = False,
) -> pd.DataFrame:
    """Build strictly causal, roll-safe Overnight vs RTH behavioral decomposition features.

    Parameters
    ----------
    market_df:
        Primary NQ daily OHLC DataFrame. Prefers roll-adjusted ``index_open``,
        ``index_high``, ``index_low``, ``index_close`` and falls back to
        ``open``, ``high``, ``low``, ``close``. Respects ``segment`` boundaries
        whenever present so neither overnight returns nor rolling windows cross
        contract discontinuities.
    peer_frames:
        Optional mapping of peer index frames (e.g. ``{"ES": es_df, "RTY": rty_df}``).
        When both ``market_df`` and a peer frame carry ``available_at``, strictly
        enforces ``peer.available_at <= market_df.available_at`` on exact session
        dates and respects each peer frame's ``segment`` column.
    spot_ndx_df:
        Optional US cash-equity ``NASDAQ:NDX`` daily OHLC DataFrame. When supplied,
        computes the 8 base overnight/RTH features from true regular-session cash
        OHLC on dates where both ``t`` and consecutive prior session ``t-1`` are
        PIT-known, seamlessly falling back to segment-safe ``market_df`` futures
        OHLC on unavailable/gated/splice dates without ever mixing instruments
        across a ratio.
    spot_session_verified_regular:
        Defaults to ``False``, strictly enforcing raw ``spot.available_at <= market.available_at``.
        Set ``True`` only when the caller verifies that ``spot_ndx_df`` contains regular
        09:30–16:00 ET cash-session bars whose vendor metadata stamped an extended
        dissemination window (e.g., 17:16/19:00 ET + delay); same-ET-session timestamps
        are then evaluated at the 16:00 ET regular cash close while later-date revisions
        and intraday pre-close lookahead remain strictly blocked.

    Returns
    -------
    pd.DataFrame
        Float64 DataFrame indexed identically to ``market_df`` with columns
        ``INTRADAY_PROXY_FEATURES`` and all ``±inf`` replaced by ``NaN``.
    """
    if market_df.empty:
        return pd.DataFrame(
            index=market_df.index,
            columns=list(INTRADAY_PROXY_FEATURES),
            dtype="float64",
        )

    dates_ns, market_avail_ns = _validate_market_timeline(market_df)
    market_dates_iso = (
        pd.to_datetime(dates_ns, unit="ns").strftime("%Y-%m-%d").to_numpy()
        if dates_ns is not None
        else None
    )

    o, h, l, c = _extract_ohlc(market_df)
    seg_ids = _segment_run_ids(market_df)
    n = len(market_df)

    # Compute futures base features strictly inside each contiguous segment run.
    splits = np.flatnonzero(seg_ids[1:] != seg_ids[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [n]))

    base_parts: list[pd.DataFrame] = []
    for s, e in zip(starts, ends):
        base_parts.append(
            _compute_base_section(
                o.iloc[s:e],
                h.iloc[s:e],
                l.iloc[s:e],
                c.iloc[s:e],
            )
        )
    out = pd.concat(base_parts, axis=0)
    out.index = market_df.index

    # Preserve futures NQ overnight returns for apples-to-apples CME Globex peer spreads (ES / RTY).
    fut_nq_ov = out["overnight_ret_1"].to_numpy(dtype=np.float64).copy()

    # Optional true US cash-equity NDX overnight vs RTH decomposition spliced cleanly over futures fallback.
    if spot_ndx_df is not None and not spot_ndx_df.empty:
        aligned_spot = _align_spot_ndx_ohlc(
            market_df,
            spot_ndx_df,
            market_dates_iso,
            market_avail_ns,
            seg_ids,
            spot_session_verified_regular=spot_session_verified_regular,
        )
        if aligned_spot is not None:
            so, sh, sl, sc, spot_valid, spot_seg = aligned_spot
            s_splits = np.flatnonzero(spot_seg[1:] != spot_seg[:-1]) + 1
            s_starts = np.concatenate(([0], s_splits))
            s_ends = np.concatenate((s_splits, [n]))

            spot_parts: list[pd.DataFrame] = []
            for s, e in zip(s_starts, s_ends):
                spot_parts.append(
                    _compute_base_section(
                        so.iloc[s:e],
                        sh.iloc[s:e],
                        sl.iloc[s:e],
                        sc.iloc[s:e],
                    )
                )
            spot_base = pd.concat(spot_parts, axis=0)
            spot_base.index = market_df.index

            # Only substitute spot NDX features on rows with both valid spot OHLC at t
            # and a consecutive valid prior-session spot close at t-1 (never mixing
            # instruments across a splice boundary).
            has_valid_spot_pair = np.zeros(n, dtype=bool)
            if n > 1:
                has_valid_spot_pair[1:] = (
                    spot_valid[1:]
                    & spot_valid[:-1]
                    & (spot_seg[1:] == spot_seg[:-1])
                )
            for col in INTRADAY_PROXY_BASE_FEATURES:
                spot_col = spot_base[col].to_numpy(dtype=np.float64)
                fut_col = out[col].to_numpy(dtype=np.float64)
                use_spot = has_valid_spot_pair & np.isfinite(spot_col)
                out[col] = np.where(use_spot, spot_col, fut_col)

    for peer_key, col_name, clip_abs in _PEER_SPREAD_SPECS:
        peer_df = _resolve_peer_frame(peer_frames, peer_key)
        if peer_df is None:
            out[col_name] = np.nan
            continue
        peer_ov, peer_seg = _align_peer_overnight_returns(
            market_df,
            peer_df,
            market_dates_iso,
            market_avail_ns,
        )
        out[col_name] = _compute_segmented_rolling_spread_sum(
            fut_nq_ov,
            peer_ov,
            seg_ids,
            peer_seg,
            window=5,
            clip_abs=clip_abs,
        )

    out = out[list(INTRADAY_PROXY_FEATURES)].astype("float64")
    return out.replace([np.inf, -np.inf], np.nan)
