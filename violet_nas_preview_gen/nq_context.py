"""Strictly Point-in-Time (PIT) Nasdaq-100 cross-market context & peer-index features.

PIT Chronology & Causality Invariants
-------------------------------------
1. **CBOE volatility / skew / correlation indices** (`vix`, `vxn`, `vix3m`, `vix9d`,
   `skew`, `vvix`, `cor1m`), **US Treasury yields** (`us10y`, `us02y`), and **FRED
   credit spreads** (`hy_oas`) are aligned onto NQ trading dates using strictly causal
   backward matching (`source_date <= market_date`, bounded staleness `ffill(limit=5)`)
   and then **shifted by +1 trading day (Lag-1)** inside `build_nq_context_features`
   and `get_lagged_implied_daily_vol`. Thus row `t` ONLY ever observes values from
   `<= t - 1`, eliminating close-timestamp and publication-lag leakage.
2. **VXN splice**: TradingView `CBOE:VXN` (2001+) is spliced with official CBOE
   `vxn_cboe.csv` (2009+, preferred whenever available) *before* applying Lag-1.
3. **Peer CME/CBOT equity index futures (`ES`, `YM`, `RTY`)**: E-mini S&P 500
   (`CME_MINI:ES1!`), E-mini Dow (`CBOT_MINI:YM1!`), and E-mini Russell 2000
   (`CME_MINI:RTY1!`) share NQ1!'s exact CME Globex 16:00 CT daily settlement
   timestamp. Same-day aligned peer OHLCV bars (`build_peer_panel_frames`) and
   contemporaneous NQ-vs-ES / NQ-vs-YM / NQ-vs-RTY relative leadership spreads
   therefore have a common nominal close. When provided, actual availability
   controls eligibility.
4. **Offline graceful degradation**: Missing context directories or missing individual
   series never raise; missing external columns gracefully degrade to `NaN` so pure-NQ
   pipelines continue seamlessly.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import date, timedelta
import json
import os
from pathlib import Path
import shutil
from typing import Any
from urllib.request import Request, urlopen
import uuid

import numpy as np
import pandas as pd

from .calibration import NAT_NS, parse_avail_ns, parse_session_dates_ns, validate_market_timeline
from .project import ROOT, digest, now, write_json
from .providers import (
    CONTEXT_SPECS_BY_STORAGE_FILE,
    DEALER_FLOW_FILENAMES,
    DOMAIN_CONTEXT_SPECS,
    INTRADAY_SUMMARY_FILENAMES,
    BarFrameConverter,
    ContextDataProvider,
    DealerFlowConverter,
    InstrumentSpec,
    IntradayMicrostructureProvider,
    IntradaySummaryConverter,
    MarketDataProvider,
    OptionsDealerFlowProvider,
    ProviderBundle,
    TradingViewMarketAdapter,
    WeeklyMacroReleaseConverter,
    resolve_context_provider,
    resolve_market_provider,
)

DEFAULT_CONTEXT_DIR: Path = ROOT / "data" / "context"
_LEGACY_CACHE_DIR: Path = ROOT / ".cache" / "nq_research_context"

REQUIRED_CONTEXT_FILES: tuple[str, ...] = (
    "vix.csv",
    "vix3m.csv",
    "tv_vxn.parquet",
    "tv_es.parquet",
    "tv_ym.parquet",
    "tv_us10y.parquet",
    "tv_us02y.parquet",
    "hy_oas.csv",
)

_MAX_CARRY_SESSIONS = 5
_MAX_CALENDAR_STALENESS = pd.Timedelta(days=10)
_WEEKLY_MACRO_CARRY_SESSIONS = 10
_WEEKLY_MACRO_CALENDAR_STALENESS = pd.Timedelta(days=16)
# Verified FRED units: WALCL & WTREGEN are reported in Millions of USD; RRPONTSYD is in Billions of USD.
_FRED_WALCL_TO_BILLIONS = 1e-3
_FRED_TGA_TO_BILLIONS = 1e-3
_FRED_RRP_TO_BILLIONS = 1.0
_PEER_UNVALIDATED_GAP_THRESHOLD = 0.12
_SQRT_252 = float(np.sqrt(252.0))
_GK_COEFF = float(2.0 * np.log(2.0) - 1.0)
_PK_DENOM = float(4.0 * np.log(2.0))

CBOE_URLS: dict[str, str] = {
    "vix.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "vxn_cboe.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VXN_History.csv",
    "vix3m.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "vix9d.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "skew.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
    "vvix.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
    "cor1m.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/COR1M_History.csv",
}

FRED_URLS: dict[str, str] = {
    "hy_oas.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2&cosd=1996-12-31",
    "baa10y.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y",
    "fed_walcl.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WALCL",
    "fed_tga.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WTREGEN",
    "fed_rrp.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=RRPONTSYD",
}

_AUX_CSV_SERIES_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("baa10y", "baa10y.csv", ("BAA10Y", "CLOSE")),
    ("fed_walcl", "fed_walcl.csv", ("WALCL", "CLOSE", "VALUE")),
    ("fed_tga", "fed_tga.csv", ("WTREGEN", "CLOSE", "VALUE")),
    ("fed_rrp", "fed_rrp.csv", ("RRPONTSYD", "CLOSE", "VALUE")),
)

TV_SYMBOLS: dict[str, str] = {
    "tv_vxn.parquet": "CBOE:VXN",
    "tv_es.parquet": "CME_MINI:ES1!",
    "tv_ym.parquet": "CBOT_MINI:YM1!",
    "tv_rty.parquet": "CME_MINI:RTY1!",
    "tv_us10y.parquet": "TVC:US10Y",
    "tv_us02y.parquet": "TVC:US02Y",
    "tv_ndxe.parquet": "NASDAQ:NDXE",
    "tv_ndx.parquet": "NASDAQ:NDX",
    "tv_sox.parquet": "NASDAQ:SOX",
}

_PEER_CONTINUOUS_SPECS: dict[str, tuple[str, str, str]] = {
    "tv_es.parquet": ("ES", "CME_MINI:ES1!", "CME_MINI:ES"),
    "tv_ym.parquet": ("YM", "CBOT_MINI:YM1!", "CBOT_MINI:YM"),
    "tv_rty.parquet": ("RTY", "CME_MINI:RTY1!", "CME_MINI:RTY"),
}

_PEER_SEGMENTED_SERIES: frozenset[str] = frozenset({"tv_es", "tv_ym", "tv_rty"})

_CSV_SERIES_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("vix", "vix.csv", ("CLOSE", "VIX")),
    ("vxn_cboe", "vxn_cboe.csv", ("CLOSE", "VXN")),
    ("vix3m", "vix3m.csv", ("CLOSE", "VIX3M")),
    ("vix9d", "vix9d.csv", ("CLOSE", "VIX9D")),
    ("skew", "skew.csv", ("SKEW", "CLOSE")),
    ("vvix", "vvix.csv", ("VVIX", "CLOSE")),
    ("cor1m", "cor1m.csv", ("CLOSE", "COR1M")),
    ("hy_oas", "hy_oas.csv", ("BAMLH0A0HYM2", "CLOSE")),
)

_TV_SERIES_SPECS: tuple[tuple[str, str], ...] = (
    ("tv_vxn", "tv_vxn.parquet"),
    ("tv_es", "tv_es.parquet"),
    ("tv_ym", "tv_ym.parquet"),
    ("tv_rty", "tv_rty.parquet"),
    ("tv_us10y", "tv_us10y.parquet"),
    ("tv_us02y", "tv_us02y.parquet"),
)

CONTEXT_SERIES_COLUMNS: tuple[str, ...] = (
    "vix",
    "vxn_cboe",
    "vix3m",
    "vix9d",
    "skew",
    "vvix",
    "cor1m",
    "tv_vxn",
    "tv_es",
    "tv_ym",
    "tv_rty",
    "tv_us10y",
    "tv_us02y",
    "hy_oas",
    "vxn",
)

NQ_CONTEXT_FEATURES: tuple[str, ...] = (
    # Implied vol & Variance Risk Premium (Lag-1)
    "vxn_level_l1",
    "vix_level_l1",
    "vxn_vix_ratio_l1",
    "vxn_vix_z60_l1",
    "vrp_vxn_l1",
    "vrp_vxn_ratio_l1",
    "vrp_vix_l1",
    "vrp_vix_ratio_l1",
    # Volatility term structure & vol-of-vol (Lag-1)
    "vix_term_l1",
    "vix_short_term_l1",
    "vxn_chg5_l1",
    "vvix_vix_ratio_l1",
    "skew_z60_l1",
    # Implied correlation — tech breadth / concentration (Lag-1)
    "cor1m_l1",
    "cor1m_z60_l1",
    # Macro / tech duration sensitivity — US rates & credit (Lag-1)
    "us10y_z60_l1",
    "us10y_chg20_l1",
    "us02y_chg20_l1",
    "yc_10_2_l1",
    "yc_10_2_chg20_l1",
    "hy_oas_chg20_l1",
    # Cross-index tech leadership — CME/CBOT same 16:00 CT settlement
    "nq_es_ret5",
    "nq_es_ret20",
    "nq_ym_ret20",
    "es_vol20",
    "nq_es_vol_ratio",
    # Wave 1A: High-SNR Lag-1 & roll-safe breadth features
    "vrp_vxn_var_l1",
    "skew_x_inversion_l1",
    "short_term_inversion_l1",
    "hy_oas_z60_l1",
    "nq_rty_ret20",
)

NQ_MACRO_BREADTH_FEATURES: tuple[str, ...] = (
    # Fed Net Liquidity (WALCL - TGA - RRP in Billions USD, weekly H.4.1 release lag + Lag-1)
    "net_liq_chg20_l1",
    "net_liq_accel20_l1",
    "net_liq_z252_l1",
    # Nasdaq-100 equal-weight vs cap-weight breadth (NDXE / NDX, Lag-1)
    "breadth_eq_cap_ret20_l1",
    "breadth_eq_cap_accel_l1",
    # Semiconductor leadership (SOX / NDX, Lag-1)
    "semi_lead_ret20_l1",
    "semi_lead_z60_l1",
)

OPTIONAL_MICRO_DEALER_FEATURES: tuple[str, ...] = (
    "micro_ofi_l1",
    "micro_last60m_l1",
    "dealer_net_gex_l1",
    "dealer_gex_sign_l1",
    "dealer_zero_dte_skew_l1",
)

PURE_NQ_EXTRA_FEATURES: tuple[str, ...] = (
    "gk_vol_20",
    "pk_vol_20",
    "vol_ratio_5_20",
    "vol_ratio_20_60",
    "zret_252",
    "upper_wick",
    "lower_wick",
    "range_pos_20",
    "ret_skew_20",
    "downside_vol_20",
    "ret_1",
    "ret_5",
    "ret_20",
    "ret_60",
    "vol_20",
)

PANEL_FEATURES: tuple[str, ...] = PURE_NQ_EXTRA_FEATURES + (
    "atr_frac_14",
    "sma5_dist",
    "sma20_dist",
    "sma60_dist",
    "close_loc",
    "drawdown_20",
    "down_freq_20",
)


def _candidate_dirs(context_dir: Path | str | None) -> list[Path]:
    """Return ordered search directories.

    Always prefers the immutable snapshot pointer subdirectory ``latest/`` over
    a flat directory layout, and never falls back implicitly to ``.cache``.
    """
    base = Path(context_dir) if context_dir is not None else DEFAULT_CONTEXT_DIR
    return [base / "latest", base]


def _resolve_file(filename: str, context_dir: Path | str | None = None) -> Path | None:
    """Resolve a context series file, honoring both legacy filenames and vendor-neutral domain aliases."""
    spec = CONTEXT_SPECS_BY_STORAGE_FILE.get(filename)
    names = spec.candidate_filenames if spec is not None else (filename,)
    for directory in _candidate_dirs(context_dir):
        for cand_name in names:
            candidate = directory / cand_name
            if candidate.is_file():
                return candidate
    return None


def _parse_dates_ns(values: pd.Series) -> pd.Series:
    ns = parse_session_dates_ns(values, strict_calendar_day=False)
    return pd.Series(pd.to_datetime(ns, unit="ns", errors="coerce"), index=getattr(values, "index", None)).astype("datetime64[ns]")


def _validate_market_dates(
    market_df: pd.DataFrame,
    *,
    require_monotonic_avail: bool = True,
) -> pd.Series:
    """Positional lags require one row per session in chronological order and causal availability."""
    dates_ns, _ = validate_market_timeline(
        market_df,
        require_monotonic_avail=require_monotonic_avail,
        allow_nat_avail=True,
    )
    return pd.Series(pd.to_datetime(dates_ns, unit="ns"), index=market_df.index).astype("datetime64[ns]")


def _read_csv_series(path: Path, preferred_value_cols: tuple[str, ...]) -> pd.DataFrame | None:
    """Read a causal (``_dt``, ``_val``[, ``_avail_ns``]) DataFrame from a CSV or Parquet series file."""
    try:
        raw = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    except Exception:
        return None
    if raw.empty or len(raw.columns) < 2:
        return None

    col_map = {str(c).strip().upper(): c for c in raw.columns}
    date_col = None
    for candidate in ("DATE", "OBSERVATION_DATE"):
        if candidate in col_map:
            date_col = col_map[candidate]
            break
    if date_col is None:
        date_col = raw.columns[0]

    avail_col = col_map.get("AVAILABLE_AT")

    val_col = None
    for candidate in preferred_value_cols:
        if candidate.upper() in col_map:
            val_col = col_map[candidate.upper()]
            break
    if val_col is None:
        non_meta = [c for c in raw.columns if c != date_col and c != avail_col]
        if not non_meta:
            return None
        val_col = non_meta[-1]

    frame = pd.DataFrame({
        "_dt": _parse_dates_ns(raw[date_col]),
        "_val": pd.to_numeric(raw[val_col], errors="coerce").astype("float64"),
    })
    if avail_col is not None:
        frame["_avail_ns"] = parse_avail_ns(raw[avail_col])
    frame = frame.dropna(subset=["_dt", "_val"])
    if "_avail_ns" in frame.columns:
        frame = frame.loc[frame["_avail_ns"] != NAT_NS]
        if frame.empty:
            return None
        frame = (
            frame.sort_values(["_dt", "_avail_ns"], kind="mergesort")
            .drop_duplicates(["_dt", "_avail_ns"], keep="last")
            .reset_index(drop=True)
        )
    else:
        if frame.empty:
            return None
        frame = frame.sort_values("_dt", kind="mergesort").drop_duplicates("_dt", keep="last").reset_index(drop=True)
    return frame


_DEFAULT_BAR_CONVERTER = BarFrameConverter()
_DEFAULT_WEEKLY_MACRO_CONVERTER = WeeklyMacroReleaseConverter(release_lag_calendar_days=2)
_DEFAULT_INTRADAY_CONVERTER = IntradaySummaryConverter()
_DEFAULT_DEALER_FLOW_CONVERTER = DealerFlowConverter()


def _read_weekly_macro_series(
    path: Path,
    preferred_value_cols: tuple[str, ...],
    *,
    release_lag_calendar_days: int = 2,
) -> pd.DataFrame | None:
    """Read a weekly macro series enforcing strict post-release ``available_at`` timestamps."""
    converter = (
        _DEFAULT_WEEKLY_MACRO_CONVERTER
        if int(release_lag_calendar_days) == 2
        else WeeklyMacroReleaseConverter(release_lag_calendar_days=release_lag_calendar_days)
    )
    try:
        conv = converter.convert(path, value_columns=preferred_value_cols, output_value_name="VALUE")
    except Exception:
        return None
    if conv.empty:
        return None
    frame = pd.DataFrame(
        {
            "_dt": _parse_dates_ns(conv["DATE"]),
            "_val": pd.to_numeric(conv["VALUE"], errors="coerce").astype("float64"),
            "_avail_ns": parse_avail_ns(conv["AVAILABLE_AT"]),
        }
    )
    frame = frame.dropna(subset=["_dt", "_val"])
    frame = frame.loc[frame["_avail_ns"] != NAT_NS]
    if frame.empty:
        return None
    return (
        frame.sort_values(["_dt", "_avail_ns"], kind="mergesort")
        .drop_duplicates(["_dt", "_avail_ns"], keep="last")
        .reset_index(drop=True)
    )


def _read_tv_parquet(path: Path) -> pd.DataFrame | None:
    """Read a daily OHLCV/close Parquet or CSV table, normalizing vendor CSVs via ``BarFrameConverter``."""
    try:
        if path.suffix.lower() == ".parquet":
            raw = pd.read_parquet(path)
        else:
            raw = _DEFAULT_BAR_CONVERTER.convert(path, symbol=path.stem.upper())
    except Exception:
        return None
    if raw.empty:
        return None
    if "date" not in raw.columns or ("index_close" not in raw.columns and "close" not in raw.columns):
        try:
            raw = _DEFAULT_BAR_CONVERTER.convert(raw, symbol=path.stem.upper())
        except Exception:
            return None
    if "complete" in raw.columns:
        raw = raw.loc[raw["complete"].fillna(False).astype(bool)]
    if raw.empty:
        return None
    return raw


def _read_tv_close_series(path: Path) -> pd.DataFrame | None:
    raw = _read_tv_parquet(path)
    if raw is None:
        return None
    val_col = "index_close" if "index_close" in raw.columns else "close"
    data: dict[str, Any] = {
        "_dt": _parse_dates_ns(raw["date"]),
        "_val": pd.to_numeric(raw[val_col], errors="coerce").astype("float64"),
    }
    if "segment" in raw.columns:
        data["_segment"] = pd.to_numeric(raw["segment"], errors="coerce").astype("float64")
    if "available_at" in raw.columns:
        data["_avail_ns"] = parse_avail_ns(raw["available_at"])
    frame = pd.DataFrame(data)
    frame = frame.dropna(subset=["_dt", "_val"])
    if "_avail_ns" in frame.columns:
        frame = frame.loc[frame["_avail_ns"] != NAT_NS]
        if frame.empty:
            return None
        frame = (
            frame.sort_values(["_dt", "_avail_ns"], kind="mergesort")
            .drop_duplicates(["_dt", "_avail_ns"], keep="last")
            .reset_index(drop=True)
        )
    else:
        if frame.empty:
            return None
        frame = (
            frame.sort_values("_dt", kind="mergesort")
            .drop_duplicates("_dt", keep="last")
            .reset_index(drop=True)
        )
    return frame


def _build_aligned_segments(
    valid_mask: np.ndarray,
    src_segments: np.ndarray | None = None,
) -> np.ndarray:
    """Assign monotonically non-decreasing segment IDs across gaps and source segment breaks.

    Every missing/invalid observation or change in ``src_segments`` starts a new
    segment so downstream returns and rolling statistics never bridge discontinuities.
    """
    n = len(valid_mask)
    out = np.zeros(n, dtype=np.int64)
    if n == 0:
        return out
    seg = 0
    prev_valid = False
    prev_src_seg: float | None = None
    for i in range(n):
        if not bool(valid_mask[i]):
            if prev_valid:
                seg += 1
            out[i] = seg
            prev_valid = False
            prev_src_seg = None
            continue
        cur_src: float | None = None
        if src_segments is not None:
            val = float(src_segments[i])
            if np.isfinite(val):
                cur_src = val
        if i > 0:
            if not prev_valid:
                seg += 1
            elif src_segments is not None and (cur_src is None or prev_src_seg is None or cur_src != prev_src_seg):
                seg += 1
        out[i] = seg
        prev_valid = True
        prev_src_seg = cur_src
    return out


def _causal_align_series(
    market_dt_sorted: pd.DataFrame,
    series_df: pd.DataFrame | None,
    market_avail_ns: np.ndarray | None = None,
    *,
    return_segments: bool = False,
    max_carry_sessions: int = _MAX_CARRY_SESSIONS,
    max_calendar_staleness: pd.Timedelta = _MAX_CALENDAR_STALENESS,
) -> np.ndarray | tuple[np.ndarray, np.ndarray | None]:
    """Find the newest source date known at each cutoff, subject to both age limits."""
    dates = market_dt_sorted["_dt"].to_numpy()
    n = len(dates)
    result = np.full(n, np.nan)
    if series_df is None or series_df.empty:
        return (result, None) if return_segments else result

    src_dates = series_df["_dt"].to_numpy()
    values = series_df["_val"].to_numpy(dtype=float)
    has_src_seg = "_segment" in series_df.columns
    src_segs = series_df["_segment"].to_numpy(dtype=float) if has_src_seg else None
    matched_idx = np.full(n, -1, dtype=np.int64)

    # Count market sessions strictly after the original observation, even if
    # publication was delayed or an intervening cutoff was missing.
    src_session = dates.searchsorted(src_dates, side="right") - 1
    match = src_dates.searchsorted(dates, side="right") - 1
    gated = market_avail_ns is not None and "_avail_ns" in series_df
    rows = np.arange(n)
    if gated:
        src_avail = series_df["_avail_ns"].to_numpy()
        rows = rows[market_avail_ns != NAT_NS]
    while rows.size:
        rows = rows[match[rows] >= 0]
        idx = match[rows]
        fresh = (
            (rows - src_session[idx] <= max_carry_sessions)
            & (dates[rows] - src_dates[idx] <= max_calendar_staleness.to_timedelta64())
        )
        rows, idx = rows[fresh], idx[fresh]
        if not gated:
            result[rows] = values[idx]
            matched_idx[rows] = idx
            break
        known = (src_avail[idx] != NAT_NS) & (src_avail[idx] <= market_avail_ns[rows])
        result[rows[known]] = values[idx[known]]
        matched_idx[rows[known]] = idx[known]
        # Only unavailable matches need to try the preceding observation.
        rows = rows[~known]
        match[rows] -= 1

    if not return_segments:
        return result
    if not has_src_seg or src_segs is None:
        return result, None

    matched_src_seg = np.full(n, np.nan, dtype=np.float64)
    ok = matched_idx >= 0
    if np.any(ok):
        matched_src_seg[ok] = src_segs[matched_idx[ok]]
    aligned_seg = _build_aligned_segments(ok & np.isfinite(result), matched_src_seg)
    return result, aligned_seg


def load_aligned_nq_context(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Align external daily close series causally onto ``market_df['date']``.

    Returns a DataFrame indexed identically to ``market_df`` with columns
    ``['date', *CONTEXT_SERIES_COLUMNS]`` where ``vxn`` is stitched from
    ``vxn_cboe`` (preferred when available) and ``tv_vxn``.
    Missing directories or files degrade cleanly to ``NaN`` columns.
    """
    out_index = market_df.index
    if market_df.empty:
        cols = ["date", *CONTEXT_SERIES_COLUMNS]
        empty = pd.DataFrame(index=out_index, columns=cols)
        empty["date"] = pd.Series(dtype="object", index=out_index)
        for col in CONTEXT_SERIES_COLUMNS:
            empty[col] = pd.Series(dtype="float64", index=out_index)
        return empty

    out = _align_nq_context(market_df, _validate_market_dates(market_df), context_dir)
    if "available_at" in market_df.columns:
        unknown_cutoff = parse_avail_ns(market_df["available_at"]) == NAT_NS
        if np.any(unknown_cutoff):
            out.iloc[np.flatnonzero(unknown_cutoff), 1:] = np.nan
    return out


def _align_nq_context(
    market_df: pd.DataFrame,
    dates: pd.Series,
    context_dir: Path | str | None,
    *,
    return_segments: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, np.ndarray | None]]:
    work = pd.DataFrame({"_dt": dates.to_numpy()})
    market_avail = parse_avail_ns(market_df["available_at"]) if "available_at" in market_df else None
    # Legacy aligned_ctx.parquet has lost the original source dates and cutoffs.
    aligned: dict[str, np.ndarray] = {}
    segments: dict[str, np.ndarray | None] = {}
    for col, fname, preferred_cols in _CSV_SERIES_SPECS:
        path = _resolve_file(fname, context_dir=context_dir)
        series_df = _read_csv_series(path, preferred_cols) if path is not None else None
        aligned[col] = _causal_align_series(work, series_df, market_avail)

    for col, fname in _TV_SERIES_SPECS:
        path = _resolve_file(fname, context_dir=context_dir)
        series_df = _read_tv_close_series(path) if path is not None else None
        if return_segments and col in _PEER_SEGMENTED_SERIES:
            vals, segs = _causal_align_series(work, series_df, market_avail, return_segments=True)
            aligned[col] = vals
            segments[col] = segs
        else:
            aligned[col] = _causal_align_series(work, series_df, market_avail)

    out = pd.DataFrame({"date": market_df["date"].astype(str), **aligned}, index=market_df.index)
    # VXN splice: prefer official CBOE VXN (2009+) when available, fall back to TradingView VXN (2001+).
    out["vxn"] = out["vxn_cboe"].combine_first(out["tv_vxn"])
    ordered = out[["date", *CONTEXT_SERIES_COLUMNS]]
    if return_segments:
        return ordered, segments
    return ordered


def _extract_ohlc(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Extract float64 OHLC series, preferring roll-adjusted ``index_*`` columns."""
    idx_cols = ("index_open", "index_high", "index_low", "index_close")
    if all(col in df.columns for col in idx_cols):
        o, h, l, c = idx_cols
    else:
        o, h, l, c = ("open", "high", "low", "close")
    return (
        pd.to_numeric(df[o], errors="coerce").astype("float64"),
        pd.to_numeric(df[h], errors="coerce").astype("float64"),
        pd.to_numeric(df[l], errors="coerce").astype("float64"),
        pd.to_numeric(df[c], errors="coerce").astype("float64"),
    )


def _rolling_zscore(series: pd.Series, window: int = 60) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std().replace(0.0, np.nan)
    return (series - mean) / std


def _compute_panel_section(section: pd.DataFrame) -> pd.DataFrame:
    """Compute all strictly causal, scale-free OHLCV panel features on one segment."""
    o, h, l, c = _extract_ohlc(section)
    pos_o = o.where(o > 0.0)
    pos_h = h.where(h > 0.0)
    pos_l = l.where(l > 0.0)
    pos_c = c.where(c > 0.0)

    ret_1 = pos_c.pct_change(1, fill_method=None)
    ret_5 = pos_c.pct_change(5, fill_method=None)
    ret_20 = pos_c.pct_change(20, fill_method=None)
    ret_60 = pos_c.pct_change(60, fill_method=None)
    ret_252 = pos_c.pct_change(252, fill_method=None)

    vol_5 = ret_1.rolling(5, min_periods=5).std()
    vol_20 = ret_1.rolling(20, min_periods=20).std()
    vol_60 = ret_1.rolling(60, min_periods=60).std()
    vol_252 = ret_1.rolling(252, min_periods=252).std()

    log_hl = np.log(pos_h / pos_l)
    log_co = np.log(pos_c / pos_o)

    gk_var = 0.5 * (log_hl ** 2) - _GK_COEFF * (log_co ** 2)
    gk_vol_20 = np.sqrt(gk_var.rolling(20, min_periods=20).mean().clip(lower=0.0))

    pk_var = (log_hl ** 2) / _PK_DENOM
    pk_vol_20 = np.sqrt(pk_var.rolling(20, min_periods=20).mean().clip(lower=0.0))

    vol_ratio_5_20 = vol_5 / vol_20.replace(0.0, np.nan)
    vol_ratio_20_60 = vol_20 / vol_60.replace(0.0, np.nan)
    zret_252 = ret_252 / (vol_252 * _SQRT_252).replace(0.0, np.nan)

    bar_range = (h - l).replace(0.0, np.nan)
    upper_wick = (h - np.maximum(o, c)).clip(lower=0.0) / bar_range
    lower_wick = (np.minimum(o, c) - l).clip(lower=0.0) / bar_range

    roll_high_20 = h.rolling(20, min_periods=20).max()
    roll_low_20 = l.rolling(20, min_periods=20).min()
    range_pos_20 = (c - roll_low_20) / (roll_high_20 - roll_low_20).replace(0.0, np.nan)

    ret_skew_20 = ret_1.rolling(20, min_periods=20).skew()
    downside_vol_20 = np.sqrt(ret_1.clip(upper=0.0).pow(2).rolling(20, min_periods=20).mean())

    prev_c = c.shift(1)
    true_range = pd.concat(
        [h - l, (h - prev_c).abs(), (l - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    atr_14 = true_range.rolling(14, min_periods=14).mean()
    atr_frac_14 = atr_14 / pos_c

    sma5 = pos_c.rolling(5, min_periods=5).mean()
    sma20 = pos_c.rolling(20, min_periods=20).mean()
    sma60 = pos_c.rolling(60, min_periods=60).mean()
    sma5_dist = pos_c / sma5 - 1.0
    sma20_dist = pos_c / sma20 - 1.0
    sma60_dist = pos_c / sma60 - 1.0

    close_loc = (c - l) / bar_range
    drawdown_20 = pos_c / roll_high_20.replace(0.0, np.nan) - 1.0
    down_freq_20 = (ret_1 < 0.0).astype("float64").where(ret_1.notna()).rolling(20, min_periods=20).mean()

    return pd.DataFrame(
        {
            "gk_vol_20": gk_vol_20,
            "pk_vol_20": pk_vol_20,
            "vol_ratio_5_20": vol_ratio_5_20,
            "vol_ratio_20_60": vol_ratio_20_60,
            "zret_252": zret_252,
            "upper_wick": upper_wick,
            "lower_wick": lower_wick,
            "range_pos_20": range_pos_20,
            "ret_skew_20": ret_skew_20,
            "downside_vol_20": downside_vol_20,
            "ret_1": ret_1,
            "ret_5": ret_5,
            "ret_20": ret_20,
            "ret_60": ret_60,
            "vol_20": vol_20,
            "atr_frac_14": atr_frac_14,
            "sma5_dist": sma5_dist,
            "sma20_dist": sma20_dist,
            "sma60_dist": sma60_dist,
            "close_loc": close_loc,
            "drawdown_20": drawdown_20,
            "down_freq_20": down_freq_20,
        },
        index=section.index,
        dtype="float64",
    )


def build_panel_feature_matrix(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """Build identical scale-free, strictly causal OHLCV features for any index (NQ/ES/YM).

    Respects ``segment`` boundaries when present (e.g. NQ roll-adjusted continuous
    frames) so returns and rolling windows never bridge unmatched contract breaks.
    """
    if ohlcv_df.empty:
        return pd.DataFrame(index=ohlcv_df.index, columns=list(PANEL_FEATURES), dtype="float64")
    if "date" in ohlcv_df.columns:
        _validate_market_dates(ohlcv_df, require_monotonic_avail=False)

    if "segment" in ohlcv_df.columns:
        parts = [
            _compute_panel_section(section)
            for _, section in ohlcv_df.groupby("segment", sort=False)
        ]
        out = pd.concat(parts, axis=0).reindex(ohlcv_df.index)
    else:
        out = _compute_panel_section(ohlcv_df)

    return out[list(PANEL_FEATURES)].replace([np.inf, -np.inf], np.nan)


def build_pure_nq_extra_features(market_df: pd.DataFrame) -> pd.DataFrame:
    """Build pure-NQ OHLCV alpha features sharing exact causal panel definitions."""
    if not market_df.empty and "date" in market_df.columns:
        _validate_market_dates(market_df, require_monotonic_avail=True)
    panel = build_panel_feature_matrix(market_df)
    return panel[list(PURE_NQ_EXTRA_FEATURES)].copy()


def _nq_segmented_returns_and_vol(market_df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute segment-safe NQ 5d return, 20d return, and 20d daily realized vol."""
    if market_df.empty:
        empty = pd.Series(dtype="float64", index=market_df.index)
        return empty, empty.copy(), empty.copy()

    close_col = "index_close" if "index_close" in market_df.columns else "close"
    if "segment" in market_df.columns:
        ret5 = pd.Series(np.nan, index=market_df.index, dtype="float64")
        ret20 = pd.Series(np.nan, index=market_df.index, dtype="float64")
        vol20 = pd.Series(np.nan, index=market_df.index, dtype="float64")
        for _, section in market_df.groupby("segment", sort=False):
            c = pd.to_numeric(section[close_col], errors="coerce").astype("float64")
            c = c.where(c > 0.0)
            r1 = c.pct_change(1, fill_method=None)
            ret5.loc[section.index] = c.pct_change(5, fill_method=None)
            ret20.loc[section.index] = c.pct_change(20, fill_method=None)
            vol20.loc[section.index] = r1.rolling(20, min_periods=20).std()
        return ret5, ret20, vol20

    c = pd.to_numeric(market_df[close_col], errors="coerce").astype("float64")
    c = c.where(c > 0.0)
    r1 = c.pct_change(1, fill_method=None)
    return (
        c.pct_change(5, fill_method=None),
        c.pct_change(20, fill_method=None),
        r1.rolling(20, min_periods=20).std(),
    )


def _peer_segmented_stats(
    close: pd.Series,
    segment: np.ndarray | None,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute peer 1d/5d/20d returns and 20d realized vol without crossing segment breaks."""
    n = len(close)
    pos_c = close.where(close > 0.0)
    if n == 0:
        empty = pd.Series(dtype="float64", index=close.index)
        return empty, empty.copy(), empty.copy(), empty.copy()
    if segment is None:
        r1 = pos_c.pct_change(1, fill_method=None)
        return (
            r1,
            pos_c.pct_change(5, fill_method=None),
            pos_c.pct_change(20, fill_method=None),
            r1.rolling(20, min_periods=20).std(),
        )

    vals = pos_c.to_numpy(dtype=np.float64, copy=False)
    r1_out = np.full(n, np.nan, dtype=np.float64)
    r5_out = np.full(n, np.nan, dtype=np.float64)
    r20_out = np.full(n, np.nan, dtype=np.float64)
    vol20_out = np.full(n, np.nan, dtype=np.float64)

    seg_arr = np.asarray(segment)
    splits = np.flatnonzero(seg_arr[1:] != seg_arr[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [n]))
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        sub = pd.Series(vals[s:e], dtype="float64")
        sub_r1 = sub.pct_change(1, fill_method=None)
        r1_out[s:e] = sub_r1.to_numpy(dtype=np.float64)
        r5_out[s:e] = sub.pct_change(5, fill_method=None).to_numpy(dtype=np.float64)
        r20_out[s:e] = sub.pct_change(20, fill_method=None).to_numpy(dtype=np.float64)
        vol20_out[s:e] = sub_r1.rolling(20, min_periods=20).std().to_numpy(dtype=np.float64)

    return (
        pd.Series(r1_out, index=close.index, dtype="float64"),
        pd.Series(r5_out, index=close.index, dtype="float64"),
        pd.Series(r20_out, index=close.index, dtype="float64"),
        pd.Series(vol20_out, index=close.index, dtype="float64"),
    )


def build_nq_context_features(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Build strictly PIT-aligned Nasdaq-100 cross-market context features.

    All CBOE volatility/skew/correlation, US Treasury yield, and FRED credit
    spread features (`*_l1`) are shifted by +1 trading day (Lag-1) before any
    derived ratio, VRP, difference, or rolling z-score is computed.

    CME/CBOT peer futures (`ES`, `YM`, `RTY`) share NQ1!'s exact 16:00 CT settlement
    timestamp. Late peer closes fall back to the latest known fresh observation.
    When peer parquets include contract ``segment`` labels, returns and rolling
    volatilities are computed strictly inside each segment.
    """
    if market_df.empty:
        return pd.DataFrame(index=market_df.index, columns=list(NQ_CONTEXT_FEATURES), dtype="float64")

    ctx, peer_segments = _align_nq_context(
        market_df,
        _validate_market_dates(market_df),
        context_dir,
        return_segments=True,
    )
    nq_ret5, nq_ret20, nq_vol20 = _nq_segmented_returns_and_vol(market_df)

    # Strict Lag-1 shift for all CBOE / Treasury / FRED series BEFORE derived calculations
    vxn_l1 = ctx["vxn"].shift(1)
    vix_l1 = ctx["vix"].shift(1)
    vix3m_l1 = ctx["vix3m"].shift(1)
    vix9d_l1 = ctx["vix9d"].shift(1)
    skew_l1 = ctx["skew"].shift(1)
    vvix_l1 = ctx["vvix"].shift(1)
    cor1m_l1 = ctx["cor1m"].shift(1)
    us10y_l1 = ctx["tv_us10y"].shift(1)
    us02y_l1 = ctx["tv_us02y"].shift(1)
    hy_oas_l1 = ctx["hy_oas"].shift(1)
    baa10y_path = _resolve_file("baa10y.csv", context_dir=context_dir)
    if baa10y_path is not None:
        mkt_dt = _validate_market_dates(market_df)
        mkt_av = parse_avail_ns(market_df["available_at"]) if "available_at" in market_df else None
        baa10y_aligned = pd.Series(
            _causal_align_series(
                pd.DataFrame({"_dt": mkt_dt.to_numpy()}),
                _read_csv_series(baa10y_path, ("BAA10Y", "CLOSE")),
                mkt_av,
            ),
            index=market_df.index,
            dtype="float64",
        )
        baa10y_l1 = baa10y_aligned.shift(1)
    else:
        baa10y_l1 = pd.Series(np.nan, index=market_df.index, dtype="float64")

    hy_oas_chg20_l1 = hy_oas_l1.diff(20).combine_first(baa10y_l1.diff(20) * 2.15)
    hy_oas_z60_l1 = _rolling_zscore(hy_oas_l1, 60).combine_first(_rolling_zscore(baa10y_l1, 60))

    # Lag-1 annualized NQ realized vol (%) to align VRP strictly at t-1
    rv20_ann_l1 = (nq_vol20 * _SQRT_252 * 100.0).shift(1)
    rv20_ann_l1_safe = rv20_ann_l1.replace(0.0, np.nan)
    vix_l1_safe = vix_l1.replace(0.0, np.nan)

    vxn_vix_ratio_l1 = vxn_l1 / vix_l1_safe
    yc_10_2_l1 = us10y_l1 - us02y_l1
    vix_term_l1 = vix3m_l1 / vix_l1_safe - 1.0
    vix_short_term_l1 = vix9d_l1 / vix_l1_safe - 1.0
    skew_z60_l1 = _rolling_zscore(skew_l1, 60)

    # Peer CME/CBOT futures (same 16:00 CT settlement timestamp as NQ1!)
    _es_ret1, es_ret5, es_ret20, es_vol20 = _peer_segmented_stats(ctx["tv_es"], peer_segments.get("tv_es"))
    _ym_ret1, _ym_ret5, ym_ret20, _ym_vol20 = _peer_segmented_stats(ctx["tv_ym"], peer_segments.get("tv_ym"))
    _rty_ret1, _rty_ret5, rty_ret20, _rty_vol20 = _peer_segmented_stats(ctx["tv_rty"], peer_segments.get("tv_rty"))

    features = pd.DataFrame(
        {
            # Implied vol & Variance Risk Premium
            "vxn_level_l1": vxn_l1,
            "vix_level_l1": vix_l1,
            "vxn_vix_ratio_l1": vxn_vix_ratio_l1,
            "vxn_vix_z60_l1": _rolling_zscore(vxn_vix_ratio_l1, 60),
            "vrp_vxn_l1": vxn_l1 - rv20_ann_l1,
            "vrp_vxn_ratio_l1": vxn_l1 / rv20_ann_l1_safe,
            "vrp_vix_l1": vix_l1 - rv20_ann_l1,
            "vrp_vix_ratio_l1": vix_l1 / rv20_ann_l1_safe,
            # Term structure & vol-of-vol
            "vix_term_l1": vix_term_l1,
            "vix_short_term_l1": vix_short_term_l1,
            "vxn_chg5_l1": vxn_l1.diff(5),
            "vvix_vix_ratio_l1": vvix_l1 / vix_l1_safe,
            "skew_z60_l1": skew_z60_l1,
            # Implied correlation
            "cor1m_l1": cor1m_l1,
            "cor1m_z60_l1": _rolling_zscore(cor1m_l1, 60),
            # Macro / US rates & credit
            "us10y_z60_l1": _rolling_zscore(us10y_l1, 60),
            "us10y_chg20_l1": us10y_l1.diff(20),
            "us02y_chg20_l1": us02y_l1.diff(20),
            "yc_10_2_l1": yc_10_2_l1,
            "yc_10_2_chg20_l1": yc_10_2_l1.diff(20),
            "hy_oas_chg20_l1": hy_oas_chg20_l1,
            # Cross-index tech leadership
            "nq_es_ret5": nq_ret5 - es_ret5,
            "nq_es_ret20": nq_ret20 - es_ret20,
            "nq_ym_ret20": nq_ret20 - ym_ret20,
            "es_vol20": es_vol20,
            "nq_es_vol_ratio": nq_vol20 / es_vol20.replace(0.0, np.nan),
            # Wave 1A: High-SNR Lag-1 & roll-safe breadth features
            "vrp_vxn_var_l1": (vxn_l1 / 100.0) ** 2 - (rv20_ann_l1 / 100.0) ** 2,
            "skew_x_inversion_l1": skew_z60_l1.clip(lower=0.0) * (-vix_term_l1).clip(lower=0.0),
            "short_term_inversion_l1": vix_short_term_l1 - vix_term_l1,
            "hy_oas_z60_l1": hy_oas_z60_l1,
            "nq_rty_ret20": nq_ret20 - rty_ret20,
        },
        index=market_df.index,
        dtype="float64",
    )
    out = features[list(NQ_CONTEXT_FEATURES)].replace([np.inf, -np.inf], np.nan)
    if "available_at" in market_df.columns:
        unknown_cutoff = parse_avail_ns(market_df["available_at"]) == NAT_NS
        if np.any(unknown_cutoff):
            out.iloc[np.flatnonzero(unknown_cutoff), :] = np.nan
    return out


def build_nq_macro_breadth_features(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Build strictly PIT macro liquidity and equity breadth/semiconductor features.

    Features returned (all strictly Lag-1):
    - ``net_liq_chg20_l1``: 20-session log change in Fed Net Liquidity
      ``(WALCL / 1000 - WTREGEN / 1000 - RRPONTSYD)`` in Billions USD.
      Weekly H.4.1 inputs (``WALCL``, ``WTREGEN``) enforce a +2 calendar-day
      post-release lag (Wednesday observation -> Friday publication) via
      ``WeeklyMacroReleaseConverter`` *before* applying Lag-1.
    - ``net_liq_accel20_l1``: ``net_liq_chg20_l1 - net_liq_chg20_l1.shift(20)``.
    - ``net_liq_z252_l1``: causal 252-session rolling z-score of ``net_liq_chg20_l1``.
    - ``breadth_eq_cap_ret20_l1``: 20-session log return of ``NDXE / NDX`` (Lag-1).
    - ``breadth_eq_cap_accel_l1``: 5-session minus 0.25 * 20-session log return of ``NDXE / NDX`` (Lag-1).
    - ``semi_lead_ret20_l1``: 20-session log return of ``SOX / NDX`` (Lag-1).
    - ``semi_lead_z60_l1``: causal 60-session rolling z-score of ``semi_lead_ret20_l1``.

    Missing directories or individual optional files degrade cleanly to ``NaN``.
    """
    if market_df.empty:
        return pd.DataFrame(index=market_df.index, columns=list(NQ_MACRO_BREADTH_FEATURES), dtype="float64")

    dates = _validate_market_dates(market_df)
    work = pd.DataFrame({"_dt": dates.to_numpy()})
    explicit_avail = parse_avail_ns(market_df["available_at"]) if "available_at" in market_df else None
    weekly_avail = (
        explicit_avail
        if explicit_avail is not None
        else parse_avail_ns(dates.dt.strftime("%Y-%m-%d") + "T22:00:00+00:00")
    )

    walcl_path = _resolve_file("fed_walcl.csv", context_dir=context_dir)
    tga_path = _resolve_file("fed_tga.csv", context_dir=context_dir)
    rrp_path = _resolve_file("fed_rrp.csv", context_dir=context_dir)

    walcl_df = _read_weekly_macro_series(walcl_path, ("WALCL", "CLOSE", "VALUE")) if walcl_path is not None else None
    tga_df = _read_weekly_macro_series(tga_path, ("WTREGEN", "CLOSE", "VALUE")) if tga_path is not None else None
    rrp_df = _read_csv_series(rrp_path, ("RRPONTSYD", "CLOSE", "VALUE")) if rrp_path is not None else None

    walcl_arr = _causal_align_series(
        work,
        walcl_df,
        weekly_avail,
        max_carry_sessions=_WEEKLY_MACRO_CARRY_SESSIONS,
        max_calendar_staleness=_WEEKLY_MACRO_CALENDAR_STALENESS,
    )
    tga_arr = _causal_align_series(
        work,
        tga_df,
        weekly_avail,
        max_carry_sessions=_WEEKLY_MACRO_CARRY_SESSIONS,
        max_calendar_staleness=_WEEKLY_MACRO_CALENDAR_STALENESS,
    )
    rrp_arr = _causal_align_series(work, rrp_df, explicit_avail)

    walcl_bn = pd.Series(walcl_arr, index=market_df.index, dtype="float64") * _FRED_WALCL_TO_BILLIONS
    tga_bn = pd.Series(tga_arr, index=market_df.index, dtype="float64") * _FRED_TGA_TO_BILLIONS
    rrp_bn = pd.Series(rrp_arr, index=market_df.index, dtype="float64") * _FRED_RRP_TO_BILLIONS

    # Before the Fed launched the daily ON RRP facility (2013-09-23), RRPONTSYD had only sporadic
    # test entries; treat inactive pre-facility days as 0.0 when fed_rrp.csv is loaded (strictly causal).
    if rrp_df is not None and not rrp_df.empty:
        pre_facility = (dates < pd.Timestamp("2013-09-23")).to_numpy()
        rrp_bn = rrp_bn.where(~(pre_facility & rrp_bn.isna() & walcl_bn.notna() & tga_bn.notna()), 0.0)

    # Strict Lag-1 shift BEFORE derived returns, accelerations, and rolling z-scores
    net_liq_l1 = (walcl_bn - tga_bn - rrp_bn).shift(1)
    pos_liq_l1 = net_liq_l1.where(net_liq_l1 > 0.0)
    net_liq_chg20_l1 = np.log(pos_liq_l1 / pos_liq_l1.shift(20))
    net_liq_accel20_l1 = net_liq_chg20_l1 - net_liq_chg20_l1.shift(20)
    net_liq_z252_l1 = _rolling_zscore(net_liq_chg20_l1, 252)

    ndxe_path = _resolve_file("tv_ndxe.parquet", context_dir=context_dir)
    ndx_path = _resolve_file("tv_ndx.parquet", context_dir=context_dir)
    sox_path = _resolve_file("tv_sox.parquet", context_dir=context_dir)

    # Align breadth/semi series strictly on prior market date (t-1) gated by market_avail[t]
    # for exact Lag-1 PIT parity across TradingView (post-22:00Z timestamps) and local providers.
    def _align_prev_day_l1(series_df: pd.DataFrame | None) -> pd.Series:
        out_arr = np.full(len(market_df), np.nan, dtype=np.float64)
        if series_df is None or series_df.empty or len(market_df) < 2:
            return pd.Series(out_arr, index=market_df.index, dtype="float64")
        work_prev = pd.DataFrame({"_dt": dates.iloc[:-1].to_numpy()})
        avail_cur = explicit_avail[1:] if explicit_avail is not None else None
        out_arr[1:] = _causal_align_series(work_prev, series_df, avail_cur)
        return pd.Series(out_arr, index=market_df.index, dtype="float64")

    ndxe_l1 = _align_prev_day_l1(_read_tv_close_series(ndxe_path) if ndxe_path is not None else None)
    ndx_l1 = _align_prev_day_l1(_read_tv_close_series(ndx_path) if ndx_path is not None else None)
    sox_l1 = _align_prev_day_l1(_read_tv_close_series(sox_path) if sox_path is not None else None)

    pos_ndx_l1 = ndx_l1.where(ndx_l1 > 0.0)
    eq_cap_ratio_l1 = ndxe_l1.where(ndxe_l1 > 0.0) / pos_ndx_l1
    breadth_eq_cap_ret20_l1 = np.log(eq_cap_ratio_l1 / eq_cap_ratio_l1.shift(20))
    breadth_eq_cap_ret5_l1 = np.log(eq_cap_ratio_l1 / eq_cap_ratio_l1.shift(5))
    breadth_eq_cap_accel_l1 = breadth_eq_cap_ret5_l1 - 0.25 * breadth_eq_cap_ret20_l1

    semi_ratio_l1 = sox_l1.where(sox_l1 > 0.0) / pos_ndx_l1
    semi_lead_ret20_l1 = np.log(semi_ratio_l1 / semi_ratio_l1.shift(20))
    semi_lead_z60_l1 = _rolling_zscore(semi_lead_ret20_l1, 60)

    out = pd.DataFrame(
        {
            "net_liq_chg20_l1": net_liq_chg20_l1,
            "net_liq_accel20_l1": net_liq_accel20_l1,
            "net_liq_z252_l1": net_liq_z252_l1,
            "breadth_eq_cap_ret20_l1": breadth_eq_cap_ret20_l1,
            "breadth_eq_cap_accel_l1": breadth_eq_cap_accel_l1,
            "semi_lead_ret20_l1": semi_lead_ret20_l1,
            "semi_lead_z60_l1": semi_lead_z60_l1,
        },
        index=market_df.index,
        dtype="float64",
    )[list(NQ_MACRO_BREADTH_FEATURES)].replace([np.inf, -np.inf], np.nan)

    if explicit_avail is not None:
        unknown_cutoff = explicit_avail == NAT_NS
        if np.any(unknown_cutoff):
            out.iloc[np.flatnonzero(unknown_cutoff), :] = np.nan
    return out


def _resolve_optional_filenames(
    filenames: tuple[str, ...],
    context_dir: Path | str | None = None,
) -> Path | None:
    for directory in _candidate_dirs(context_dir):
        for name in filenames:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _align_table_column_l1(
    work: pd.DataFrame,
    table: pd.DataFrame | None,
    col_name: str,
    market_avail: np.ndarray | None,
    index: pd.Index,
) -> pd.Series:
    if table is None or table.empty or col_name not in table.columns:
        return pd.Series(np.nan, index=index, dtype="float64")
    data: dict[str, Any] = {
        "_dt": _parse_dates_ns(table["date"]),
        "_val": pd.to_numeric(table[col_name], errors="coerce").astype("float64"),
    }
    if "available_at" in table.columns:
        data["_avail_ns"] = parse_avail_ns(table["available_at"])
    series_df = pd.DataFrame(data).dropna(subset=["_dt", "_val"])
    if "_avail_ns" in series_df.columns:
        series_df = series_df.loc[series_df["_avail_ns"] != NAT_NS]
        series_df = (
            series_df.sort_values(["_dt", "_avail_ns"], kind="mergesort")
            .drop_duplicates(["_dt", "_avail_ns"], keep="last")
            .reset_index(drop=True)
        )
    else:
        series_df = (
            series_df.sort_values("_dt", kind="mergesort")
            .drop_duplicates("_dt", keep="last")
            .reset_index(drop=True)
        )
    aligned = _causal_align_series(work, series_df, market_avail)
    return pd.Series(aligned, index=index, dtype="float64").shift(1)


def load_optional_micro_dealer_features(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Load optional Phase-3 intraday microstructure and options dealer-flow features (Lag-1 PIT).

    Returns a DataFrame indexed identically to ``market_df`` with columns:
    ``micro_ofi_l1, micro_last60m_l1, dealer_net_gex_l1, dealer_gex_sign_l1, dealer_zero_dte_skew_l1``.
    Gracefully stays ``NaN`` whenever optional ``intraday_summary.*`` or ``dealer_flow.*``
    files are absent.
    """
    if market_df.empty:
        return pd.DataFrame(index=market_df.index, columns=list(OPTIONAL_MICRO_DEALER_FEATURES), dtype="float64")

    dates = _validate_market_dates(market_df)
    work = pd.DataFrame({"_dt": dates.to_numpy()})
    explicit_avail = parse_avail_ns(market_df["available_at"]) if "available_at" in market_df else None

    intraday_df: pd.DataFrame | None = None
    intraday_path = _resolve_optional_filenames(INTRADAY_SUMMARY_FILENAMES, context_dir=context_dir)
    if intraday_path is not None:
        try:
            intraday_df = _DEFAULT_INTRADAY_CONVERTER.convert(intraday_path)
        except Exception:
            intraday_df = None

    dealer_df: pd.DataFrame | None = None
    dealer_path = _resolve_optional_filenames(DEALER_FLOW_FILENAMES, context_dir=context_dir)
    if dealer_path is not None:
        try:
            dealer_df = _DEFAULT_DEALER_FLOW_CONVERTER.convert(dealer_path)
        except Exception:
            dealer_df = None

    out = pd.DataFrame(
        {
            "micro_ofi_l1": _align_table_column_l1(work, intraday_df, "ofi_ratio", explicit_avail, market_df.index),
            "micro_last60m_l1": _align_table_column_l1(work, intraday_df, "last60m_ret", explicit_avail, market_df.index),
            "dealer_net_gex_l1": _align_table_column_l1(work, dealer_df, "net_gex", explicit_avail, market_df.index),
            "dealer_gex_sign_l1": _align_table_column_l1(work, dealer_df, "gex_sign", explicit_avail, market_df.index),
            "dealer_zero_dte_skew_l1": _align_table_column_l1(work, dealer_df, "zero_dte_skew", explicit_avail, market_df.index),
        },
        index=market_df.index,
        dtype="float64",
    )[list(OPTIONAL_MICRO_DEALER_FEATURES)].replace([np.inf, -np.inf], np.nan)

    if explicit_avail is not None:
        unknown_cutoff = explicit_avail == NAT_NS
        if np.any(unknown_cutoff):
            out.iloc[np.flatnonzero(unknown_cutoff), :] = np.nan
    return out


def get_lagged_implied_daily_vol(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
) -> np.ndarray:
    """Return strictly PIT Lag-1 implied daily volatility ``vxn / (sqrt(252) * 100)``.

    Uses the official-preferred VXN splice (`vxn_cboe` over `tv_vxn`), shifted by
    +1 trading day so date `t` only ever observes `vxn` from `<= t - 1`.
    Returns a float64 NumPy array of length ``len(market_df)`` with ``NaN`` where
    VXN is unavailable or non-positive.
    """
    if market_df.empty:
        return np.empty(0, dtype=np.float64)
    ctx = _align_nq_context(market_df, _validate_market_dates(market_df), context_dir)
    vxn_l1 = ctx["vxn"].shift(1).to_numpy(dtype=np.float64)
    vol = vxn_l1 / (_SQRT_252 * 100.0)
    vol = np.where(np.isfinite(vol) & (vol > 0.0), vol, np.nan)
    if "available_at" in market_df.columns:
        unknown_cutoff = parse_avail_ns(market_df["available_at"]) == NAT_NS
        if np.any(unknown_cutoff):
            vol[unknown_cutoff] = np.nan
    return vol


def build_peer_panel_frames(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load same-day aligned CME/CBOT peer OHLCV frames (`ES`, `YM`, `RTY`) for panel pooling.

    CME E-mini S&P 500 (`CME_MINI:ES1!`), CBOT E-mini Dow (`CBOT_MINI:YM1!`),
    and CME E-mini Russell 2000 (`CME_MINI:RTY1!`) share NQ1!'s exact CME Globex
    16:00 CT settlement timestamp. Each returned DataFrame is aligned strictly by
    exact trading date onto ``market_df['date']`` (never including peer dates
    beyond ``market_df`` and never forward-filling missing OHLCV sessions so
    panel return targets stay uncorrupted).

    When source parquets contain roll-adjusted continuous fields (``index_open``,
    ``index_high``, ``index_low``, ``index_close``, ``segment``, ``valid_contract``),
    they are passed through with the same ``available_at`` gating and segment
    numbers increment across missing-date gaps or source segment breaks.

    Missing peer parquet files are omitted cleanly (returns ``{}`` if none exist).
    """
    if market_df.empty:
        return {}

    market_dates = _validate_market_dates(market_df).dt.strftime("%Y-%m-%d").to_numpy()
    market_avail = parse_avail_ns(market_df["available_at"]) if "available_at" in market_df else None
    out_index = market_df.index
    peers: dict[str, pd.DataFrame] = {}

    index_ohlc_cols = ("index_open", "index_high", "index_low", "index_close")

    for peer_key, filename, default_symbol in (
        ("ES", "tv_es.parquet", "CME_MINI:ES1!"),
        ("YM", "tv_ym.parquet", "CBOT_MINI:YM1!"),
        ("RTY", "tv_rty.parquet", "CME_MINI:RTY1!"),
    ):
        path = _resolve_file(filename, context_dir=context_dir)
        if path is None:
            continue
        raw = _read_tv_parquet(path)
        if raw is None:
            continue
        required = {"date", "open", "high", "low", "close"}
        if not required.issubset(raw.columns):
            continue

        peer_clean = raw.copy()
        peer_clean["_date_iso"] = _parse_dates_ns(peer_clean["date"]).dt.strftime("%Y-%m-%d")
        peer_clean = peer_clean.dropna(subset=["_date_iso"])

        symbol = (
            str(raw["symbol"].dropna().iloc[0])
            if "symbol" in raw.columns and raw["symbol"].notna().any()
            else default_symbol
        )
        has_index_ohlc = all(col in peer_clean.columns for col in index_ohlc_cols)
        has_segment = "segment" in peer_clean.columns
        has_valid_contract = "valid_contract" in peer_clean.columns

        if "available_at" in raw.columns and market_avail is not None:
            peer_clean["_avail_ns"] = parse_avail_ns(peer_clean["available_at"])
            peer_clean = peer_clean.loc[peer_clean["_avail_ns"] != NAT_NS]
            peer_clean = peer_clean.sort_values(["_date_iso", "_avail_ns"], kind="mergesort").reset_index(drop=True)

            p_dates = peer_clean["_date_iso"].to_numpy()
            p_avail = peer_clean["_avail_ns"].to_numpy()
            n_mkt = len(market_dates)
            selected = np.full(n_mkt, -1, dtype=np.int64)
            fallback_avail_idx = np.full(n_mkt, -1, dtype=np.int64)

            if len(p_dates) > 0:
                lo = np.searchsorted(p_dates, market_dates, side="left")
                hi = np.searchsorted(p_dates, market_dates, side="right")
                for t in np.flatnonzero(lo < hi):
                    l_i, h_i = int(lo[t]), int(hi[t])
                    m_ts = int(market_avail[t])
                    if m_ts != NAT_NS:
                        pos = int(np.searchsorted(p_avail[l_i:h_i], m_ts, side="right")) - 1
                        if pos >= 0:
                            selected[t] = l_i + pos
                            continue
                    fallback_avail_idx[t] = h_i - 1

            ok_mask = selected >= 0

            def _take_float(col_name: str) -> np.ndarray:
                out = np.full(n_mkt, np.nan, dtype=np.float64)
                if col_name not in peer_clean.columns or not np.any(ok_mask):
                    return out
                vals = pd.to_numeric(peer_clean[col_name], errors="coerce").to_numpy(dtype=np.float64)
                out[ok_mask] = vals[selected[ok_mask]]
                return out

            avail_idx = np.where(ok_mask, selected, fallback_avail_idx)
            frame_data: dict[str, Any] = {
                "date": market_dates,
                "symbol": symbol,
                "open": _take_float("open"),
                "high": _take_float("high"),
                "low": _take_float("low"),
                "close": _take_float("close"),
                "volume": _take_float("volume"),
                "available_at": peer_clean["available_at"].reindex(avail_idx).to_numpy(),
            }
            if has_index_ohlc:
                for col_name in index_ohlc_cols:
                    frame_data[col_name] = _take_float(col_name)
            if has_valid_contract:
                vc = np.zeros(n_mkt, dtype=bool)
                if np.any(ok_mask):
                    raw_vc = peer_clean["valid_contract"].fillna(False).astype(bool).to_numpy()
                    vc[ok_mask] = raw_vc[selected[ok_mask]]
                frame_data["valid_contract"] = vc
            if has_segment:
                src_seg = _take_float("segment")
                price_ref = frame_data["index_close"] if has_index_ohlc else frame_data["close"]
                frame_data["segment"] = _build_aligned_segments(ok_mask & np.isfinite(price_ref), src_seg)
            frame = pd.DataFrame(frame_data, index=out_index)
        else:
            peer_clean = peer_clean.sort_values("_date_iso", kind="mergesort")
            peer_clean = peer_clean.drop_duplicates("_date_iso", keep="last").set_index("_date_iso")
            aligned = peer_clean.reindex(market_dates)
            volume = (
                pd.to_numeric(aligned["volume"], errors="coerce").astype("float64")
                if "volume" in aligned.columns
                else pd.Series(np.nan, index=aligned.index, dtype="float64")
            )
            frame_data = {
                "date": market_dates,
                "symbol": symbol,
                "open": pd.to_numeric(aligned["open"], errors="coerce").to_numpy(dtype=np.float64),
                "high": pd.to_numeric(aligned["high"], errors="coerce").to_numpy(dtype=np.float64),
                "low": pd.to_numeric(aligned["low"], errors="coerce").to_numpy(dtype=np.float64),
                "close": pd.to_numeric(aligned["close"], errors="coerce").to_numpy(dtype=np.float64),
                "volume": volume.to_numpy(dtype=np.float64),
            }
            if "available_at" in aligned.columns:
                frame_data["available_at"] = aligned["available_at"].to_numpy()
            if has_index_ohlc:
                for col_name in index_ohlc_cols:
                    frame_data[col_name] = pd.to_numeric(aligned[col_name], errors="coerce").to_numpy(dtype=np.float64)
            if has_valid_contract:
                frame_data["valid_contract"] = aligned["valid_contract"].fillna(False).astype(bool).to_numpy()
            if has_segment:
                src_seg = pd.to_numeric(aligned["segment"], errors="coerce").to_numpy(dtype=np.float64)
                price_ref = frame_data["index_close"] if has_index_ohlc else frame_data["close"]
                frame_data["segment"] = _build_aligned_segments(np.isfinite(price_ref), src_seg)
            frame = pd.DataFrame(frame_data, index=out_index)
        peers[peer_key] = frame

    return peers


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp.parquet")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_promote_latest_symlink(base_dir: Path, target_rel: Path) -> None:
    """Atomically promote ``base_dir / 'latest'`` via POSIX symlink ``os.replace``.

    When ``latest`` is already a symlink (or absent), ``os.replace`` swaps the
    pointer in a single kernel ``rename(2)`` with zero empty-window exposure.
    If ``latest`` is a pre-existing physical directory, upgrades it cleanly once.
    """
    latest_path = base_dir / "latest"
    tmp_link = base_dir / f".latest.{uuid.uuid4().hex}.tmp"
    tmp_link.symlink_to(target_rel)
    if latest_path.exists() and not latest_path.is_symlink():
        backup_dir = base_dir / f".latest.{uuid.uuid4().hex}.old"
        os.replace(latest_path, backup_dir)
        try:
            os.replace(tmp_link, latest_path)
        except Exception:
            if backup_dir.exists() and not latest_path.exists():
                os.replace(backup_dir, latest_path)
            if tmp_link.is_symlink() or tmp_link.exists():
                tmp_link.unlink(missing_ok=True)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
    else:
        try:
            os.replace(tmp_link, latest_path)
        finally:
            if tmp_link.is_symlink() or tmp_link.exists():
                tmp_link.unlink(missing_ok=True)


def prune_context_snapshots(
    base_dir: Path,
    keep: int | None = 20,
    *,
    protect_ids: set[str] | None = None,
) -> list[str]:
    """Prune old immutable snapshots under ``base_dir / 'snapshots'``, keeping the newest ``keep``."""
    if keep is None or int(keep) <= 0:
        return []
    keep_n = max(1, int(keep))
    snaps_root = base_dir / "snapshots"
    if not snaps_root.is_dir():
        return []

    protected: set[str] = set(protect_ids or ())
    latest_link = base_dir / "latest"
    if latest_link.exists() or latest_link.is_symlink():
        try:
            protected.add(latest_link.resolve().name)
        except OSError:
            pass
    latest_json = base_dir / "latest.json"
    if latest_json.is_file():
        try:
            ptr_id = json.loads(latest_json.read_text(encoding="utf-8")).get("snapshot_id")
            if isinstance(ptr_id, str) and ptr_id:
                protected.add(ptr_id)
        except Exception:
            pass

    entries: list[tuple[str, int, Path]] = []
    for child in snaps_root.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        synced_at = ""
        manifest_path = child / "manifest.json"
        if manifest_path.is_file():
            try:
                synced_at = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("synced_at") or "")
            except Exception:
                synced_at = ""
        try:
            mtime_ns = int(child.stat().st_mtime_ns)
        except OSError:
            mtime_ns = 0
        entries.append((synced_at, mtime_ns, child))

    entries.sort(key=lambda item: (item[0], item[1], item[2].name), reverse=True)
    kept_dirs = {item[2].name for item in entries[:keep_n]} | protected
    pruned: list[str] = []
    for _synced_at, _mtime_ns, snap_path in entries:
        if snap_path.name in kept_dirs:
            continue
        shutil.rmtree(snap_path, ignore_errors=True)
        pruned.append(snap_path.name)
    return pruned


def _fetch_market_with_incremental_cache(
    market_provider: MarketDataProvider,
    spec: InstrumentSpec,
    start: str,
    end_date: str,
    raw_dir: Path,
    *,
    previous_bars: pd.DataFrame | None = None,
    full_refresh: bool = False,
    settlement_as_close: bool = False,
) -> pd.DataFrame:
    """Incrementally fetch recent daily bars through an injected ``MarketDataProvider`` and merge."""
    symbol = market_provider.resolve_symbol(spec)
    use_incremental = (
        not full_refresh
        and previous_bars is not None
        and not previous_bars.empty
        and "date" in previous_bars.columns
        and len(previous_bars) >= 20
    )
    query_start = start
    initial_bars = 8000
    if use_incremental:
        assert previous_bars is not None
        prev_sorted = previous_bars.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        overlap_start = max(start, str(prev_sorted["date"].iloc[max(0, len(prev_sorted) - 15)]))
        if overlap_start <= end_date:
            query_start = overlap_start
            initial_bars = 120
        else:
            use_incremental = False

    fetched = market_provider.fetch_bars(
        spec,
        query_start,
        end_date,
        raw_dir,
        initial_bars=initial_bars,
        settlement_as_close=settlement_as_close,
    )
    fresh = fetched.bars
    if fresh.empty:
        raise ValueError(f"Empty bars returned for {symbol}")
    if "complete" in fresh.columns:
        fresh_complete = fresh.loc[fresh["complete"].fillna(False).astype(bool)].copy()
    else:
        fresh_complete = fresh.copy()
    if fresh_complete.empty:
        raise ValueError(f"No complete valid bars returned for {symbol}")

    if use_incremental:
        assert previous_bars is not None
        merged = pd.concat([prev_sorted, fresh_complete], ignore_index=True)
    else:
        merged = fresh_complete
    return merged.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def _fetch_tv_with_incremental_cache(
    symbol: str,
    start: str,
    end_date: str,
    raw_dir: Path,
    *,
    previous_bars: pd.DataFrame | None = None,
    full_refresh: bool = False,
    settlement_as_close: bool = False,
) -> pd.DataFrame:
    """Backward-compatible wrapper delegating to ``TradingViewMarketAdapter``."""
    return _fetch_market_with_incremental_cache(
        TradingViewMarketAdapter(),
        InstrumentSpec(symbol),
        start,
        end_date,
        raw_dir,
        previous_bars=previous_bars,
        full_refresh=full_refresh,
        settlement_as_close=settlement_as_close,
    )


def _apply_unvalidated_gap_protection(
    continuous: pd.DataFrame,
    *,
    gap_threshold: float = _PEER_UNVALIDATED_GAP_THRESHOLD,
) -> pd.DataFrame:
    """Repair unvalidated continuous segments so they compound safely with roll-gap breaks.

    In dated-contract validated spans (``valid_contract == True``), preserves exact
    same-contract returns from ``continuous_from_contracts``. In unvalidated spans
    (``valid_contract == False``), compounds raw close-to-close returns instead of
    holding ``index_close`` flat at 100.0, incrementing ``segment`` and rebasing to
    100.0 whenever ``valid_contract`` toggles or ``abs(close / prev_close - 1) > gap_threshold``.
    """
    if continuous.empty:
        return continuous

    out = continuous.copy().reset_index(drop=True)
    n = len(out)
    valid_arr = out["valid_contract"].fillna(False).astype(bool).to_numpy()
    close_arr = pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype=np.float64)
    open_arr = pd.to_numeric(out["open"], errors="coerce").to_numpy(dtype=np.float64)
    high_arr = pd.to_numeric(out["high"], errors="coerce").to_numpy(dtype=np.float64)
    low_arr = pd.to_numeric(out["low"], errors="coerce").to_numpy(dtype=np.float64)
    ret_arr = (
        pd.to_numeric(out["return"], errors="coerce").to_numpy(dtype=np.float64)
        if "return" in out.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    orig_seg = (
        pd.to_numeric(out["segment"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        if "segment" in out.columns
        else np.zeros(n, dtype=np.int64)
    )

    new_seg = np.zeros(n, dtype=np.int64)
    new_ret = np.full(n, np.nan, dtype=np.float64)
    new_idx_close = np.full(n, np.nan, dtype=np.float64)
    new_idx_open = np.full(n, np.nan, dtype=np.float64)
    new_idx_high = np.full(n, np.nan, dtype=np.float64)
    new_idx_low = np.full(n, np.nan, dtype=np.float64)

    seg = 0
    level = 100.0
    for i in range(n):
        c = close_arr[i]
        v = bool(valid_arr[i])
        if i == 0:
            level = 100.0
            r = np.nan
        elif v:
            prev_v = bool(valid_arr[i - 1])
            same_valid_run = prev_v and (orig_seg[i] == orig_seg[i - 1]) and np.isfinite(ret_arr[i])
            if same_valid_run:
                r = float(ret_arr[i])
                level *= 1.0 + r
            else:
                seg += 1
                level = 100.0
                r = np.nan
        else:
            prev_v = bool(valid_arr[i - 1])
            prev_c = close_arr[i - 1]
            if prev_v or not (np.isfinite(c) and np.isfinite(prev_c) and c > 0.0 and prev_c > 0.0):
                seg += 1
                level = 100.0
                r = np.nan
            else:
                raw_r = c / prev_c - 1.0
                if not np.isfinite(raw_r) or abs(raw_r) > gap_threshold:
                    seg += 1
                    level = 100.0
                    r = np.nan
                else:
                    r = float(raw_r)
                    level *= 1.0 + r

        new_seg[i] = seg
        new_ret[i] = r
        new_idx_close[i] = level
        if np.isfinite(c) and c > 0.0:
            scale = level / c
            new_idx_open[i] = open_arr[i] * scale
            new_idx_high[i] = high_arr[i] * scale
            new_idx_low[i] = low_arr[i] * scale

    out["segment"] = new_seg
    out["return"] = new_ret
    out["index_close"] = new_idx_close
    out["index_open"] = new_idx_open
    out["index_high"] = new_idx_high
    out["index_low"] = new_idx_low
    return out


def _sync_peer_continuous(
    peer_key: str,
    main_symbol: str,
    contract_prefix: str,
    start: str,
    end_date: str,
    snap_raw_dir: Path,
    contract_cache_dir: Path,
    *,
    refresh_contracts: bool = False,
    settlement_as_close: bool = False,
    market_provider: MarketDataProvider | None = None,
) -> pd.DataFrame:
    """Build a roll-safe continuous price chain for a peer index future (ES/YM/RTY)."""
    from .market import continuous_from_contracts, expiry_date, validate_bars

    mkt_provider = market_provider or TradingViewMarketAdapter()
    main_spec = InstrumentSpec(peer_key if not main_symbol or ":" not in main_symbol else peer_key)
    resolved_main = main_symbol or mkt_provider.resolve_symbol(main_spec)
    settlement_as_close = bool(settlement_as_close)
    main_raw_dir = snap_raw_dir / peer_key.lower()
    main_cache_base = contract_cache_dir / f"_{peer_key}_main"
    main_cache_ptr = main_cache_base / "latest.json"
    prev_main_bars: pd.DataFrame | None = None
    if main_cache_ptr.is_file() and not refresh_contracts:
        try:
            ptr_meta = json.loads(main_cache_ptr.read_text(encoding="utf-8"))
            cached_main_path = main_cache_base / str(ptr_meta.get("path", ""))
            if (
                ptr_meta.get("settlement_as_close") == settlement_as_close
                and str(ptr_meta.get("first_date", "9999")) <= start
                and cached_main_path.is_file()
                and ptr_meta.get("sha256") == digest(cached_main_path)
            ):
                prev_main_bars = pd.read_parquet(cached_main_path)
        except Exception:
            prev_main_bars = None

    main_bars = _fetch_market_with_incremental_cache(
        mkt_provider,
        InstrumentSpec(peer_key) if peer_key in ("ES", "YM", "RTY") else InstrumentSpec(resolved_main),
        start,
        end_date,
        main_raw_dir,
        previous_bars=prev_main_bars,
        full_refresh=refresh_contracts,
        settlement_as_close=settlement_as_close,
    )
    quality = validate_bars(main_bars)
    if not quality["valid"]:
        raise ValueError(f"Invalid main bars for {resolved_main}: {quality['errors']}")

    try:
        main_cache_base.mkdir(parents=True, exist_ok=True)
        cached_bars_file = main_cache_base / "bars.parquet"
        _atomic_write_parquet(cached_bars_file, main_bars)
        write_json(
            main_cache_ptr,
            {
                "symbol": main_symbol,
                "path": "bars.parquet",
                "sha256": digest(cached_bars_file),
                "settlement_as_close": settlement_as_close,
                "first_date": str(main_bars["date"].iloc[0]),
                "last_date": str(main_bars["date"].iloc[-1]),
                "rows": int(len(main_bars)),
            },
        )
    except Exception:
        pass

    begin = date.fromisoformat(str(main_bars["date"].iloc[0]))
    end_dt = date.fromisoformat(str(main_bars["date"].iloc[-1]))
    tasks: list[tuple[str, InstrumentSpec, str, date, date]] = []
    for year in range(begin.year, end_dt.year + 2):
        for month, code in ((3, "H"), (6, "M"), (9, "U"), (12, "Z")):
            expiry = expiry_date(year, month)
            active_start = expiry - timedelta(days=200)
            if expiry >= begin and active_start <= end_dt:
                contract_id = f"{peer_key}{code}{year}"
                c_spec = InstrumentSpec(peer_key, contract_month=code, contract_year=year)
                symbol = f"{contract_prefix}{code}{year}" if contract_prefix else mkt_provider.resolve_symbol(c_spec)
                first = max(begin - timedelta(days=7), active_start)
                last = min(end_dt, expiry)
                tasks.append((contract_id, c_spec, symbol, first, last))

    def _fetch_or_load_contract(task: tuple[str, InstrumentSpec, str, date, date]) -> tuple[str, pd.DataFrame]:
        contract_id, c_spec, symbol, first, last = task
        base = contract_cache_dir / contract_id
        pointer = base / "latest.json"
        if pointer.exists() and not refresh_contracts:
            try:
                cached = json.loads(pointer.read_text())
                cached_rel = cached.get("path")
                cached_path = Path(cached_rel) if cached_rel else None
                if cached_path is not None and not cached_path.is_absolute():
                    cached_path = base / cached_path
                cached_basis = cached.get("request", {}).get("settlement-as-close")
                if (
                    cached_path is not None
                    and cached_path.is_file()
                    and cached.get("sha256") == digest(cached_path)
                    and str(cached.get("requested_end", "")) >= str(last)
                    and cached_basis == settlement_as_close
                ):
                    return contract_id, pd.read_parquet(cached_path)
            except Exception:
                pass

        run_dir = base / uuid.uuid4().hex
        if contract_prefix and market_provider is None:
            from .market import fetch_retry

            frame, metadata, provenance = fetch_retry(
                symbol,
                str(first),
                str(last),
                run_dir / "raw",
                500,
                settlement_as_close=settlement_as_close,
            )
        else:
            fetched = mkt_provider.fetch_bars(
                c_spec,
                str(first),
                str(last),
                run_dir / "raw",
                initial_bars=500,
                settlement_as_close=settlement_as_close,
            )
            frame, metadata, provenance = fetched.bars, fetched.metadata, fetched.provenance
        if "complete" in frame.columns:
            frame = frame.loc[frame["complete"].fillna(False).astype(bool)].copy()
        frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        c_quality = validate_bars(frame)
        if not c_quality["valid"]:
            raise ValueError(str(c_quality["errors"]))
        parquet_path = run_dir / "bars.parquet"
        _atomic_write_parquet(parquet_path, frame)
        write_json(run_dir / "symbol.json", metadata)
        prov = dict(provenance) if isinstance(provenance, dict) else {}
        req_meta = dict(prov.get("request", {})) if isinstance(prov.get("request"), dict) else {}
        req_meta.setdefault("settlement-as-close", settlement_as_close)
        prov.update(
            {
                "symbol": symbol,
                "path": str(parquet_path.relative_to(base)),
                "sha256": digest(parquet_path),
                "requested_end": str(prov.get("requested_end") or last),
                "request": req_meta,
                "quality": c_quality,
            }
        )
        write_json(run_dir / "manifest.json", prov)
        write_json(pointer, prov)
        return contract_id, frame

    contract_frames_by_id: dict[str, pd.DataFrame] = {}
    if tasks:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(_fetch_or_load_contract, task): task[0] for task in tasks}
            for future in as_completed(futures):
                try:
                    cid, cframe = future.result()
                    contract_frames_by_id[cid] = cframe
                except Exception:
                    continue

    ordered_contracts = [contract_frames_by_id[cid] for cid in sorted(contract_frames_by_id)]
    continuous = continuous_from_contracts(main_bars, ordered_contracts)
    return _apply_unvalidated_gap_protection(continuous)


def _is_valid_context_file(filename: str, path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if filename.endswith(".parquet"):
        return _read_tv_close_series(path) is not None
    all_csv_specs = (*_CSV_SERIES_SPECS, *_AUX_CSV_SERIES_SPECS)
    preferred = next((cols for _c, fname, cols in all_csv_specs if fname == filename), ("CLOSE",))
    return _read_csv_series(path, preferred) is not None


def sync_nq_context(
    project: Any | None = None,
    *,
    context_dir: Path | str | None = None,
    timeout: float = 15.0,
    start: str = "1999-01-01",
    end: str | None = None,
    refresh_peer_contracts: bool = False,
    settlement_as_close: bool = False,
    use_peer_contracts: bool = True,
    retain_snapshots: int | None = 20,
    provider: str | ProviderBundle | ContextDataProvider | None = None,
    market_provider: MarketDataProvider | None = None,
    intraday_provider: IntradayMicrostructureProvider | None = None,
    dealer_flow_provider: OptionsDealerFlowProvider | None = None,
    provider_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Versioned, immutable network refresh of CBOE CSVs, FRED HY OAS, and TradingView parquets.

    When ``context_dir is None``, writes a self-contained snapshot under
    ``<base>/snapshots/<run_id>`` and atomically promotes ``<base>/latest`` +
    ``<base>/latest.json`` only after all ``REQUIRED_CONTEXT_FILES`` are ready.
    Single-source download failures carry forward previously valid files (and
    seed from legacy ``.cache`` on first migration) without corrupting ``latest``.
    """
    from .market import exchange_today
    from .providers.registry import resolve_providers

    end_date = end or exchange_today()
    run_id = uuid.uuid4().hex
    synced_at = now()
    settlement_as_close = bool(settlement_as_close)
    resolved_bundle: ProviderBundle | None = None
    if isinstance(provider, ProviderBundle):
        resolved_bundle = provider
    elif isinstance(provider, str) or (provider is None and provider_dir is not None):
        resolved_bundle = resolve_providers(provider, provider_dir=provider_dir)
    mkt_prov = market_provider or (
        resolved_bundle.market
        if resolved_bundle is not None
        else resolve_market_provider(
            provider if isinstance(provider, (str, ProviderBundle)) else None,
            provider_dir=provider_dir,
        )
    )
    ctx_provider = (
        resolved_bundle.context
        if resolved_bundle is not None
        else resolve_context_provider(
            provider,
            market_provider=mkt_prov,
            provider_dir=provider_dir,
        )
    )
    eff_intraday_provider = intraday_provider or (
        resolved_bundle.intraday if resolved_bundle is not None else None
    )
    eff_dealer_provider = dealer_flow_provider or (
        resolved_bundle.dealer_flow if resolved_bundle is not None else None
    )

    versioned = context_dir is None
    lock_cm = (
        project.lock("context")
        if (versioned and project is not None and hasattr(project, "lock"))
        else nullcontext()
    )
    with lock_cm:
        if versioned:
            base_dir = (project.data if project is not None else ROOT / "data") / "context"
            snap_dir = base_dir / "snapshots" / run_id
            snap_dir.mkdir(parents=True, exist_ok=True)
            raw_root = snap_dir / "raw"
            contract_cache_dir = base_dir / "peer_contracts"
            default_legacy = ROOT / ".cache" / "nq_research_context"
            legacy_dir = (
                Path(project.root) / ".cache" / "nq_research_context"
                if (
                    project is not None
                    and hasattr(project, "root")
                    and _LEGACY_CACHE_DIR == default_legacy
                    and Path(project.root).resolve() != ROOT.resolve()
                )
                else _LEGACY_CACHE_DIR
            )
            fallback_dirs: list[tuple[Path, str]] = [
                (base_dir / "latest", "carried_forward"),
                (base_dir, "carried_forward"),
                (legacy_dir, "legacy_cache"),
            ]
        else:
            base_dir = Path(context_dir)
            snap_dir = base_dir
            snap_dir.mkdir(parents=True, exist_ok=True)
            raw_root = snap_dir / "raw"
            contract_cache_dir = snap_dir / "peer_contracts"
            fallback_dirs = [(snap_dir, "carried_forward")]

        prev_tv_dir: Path | None = None
        if not refresh_peer_contracts:
            cand_prev = (base_dir / "latest") if versioned else snap_dir
            cand_manifest = cand_prev / "manifest.json"
            if cand_manifest.is_file():
                try:
                    prev_meta = json.loads(cand_manifest.read_text(encoding="utf-8"))
                    if (
                        prev_meta.get("settlement_as_close") == settlement_as_close
                        and str(prev_meta.get("start", "9999")) <= start
                    ):
                        prev_tv_dir = cand_prev
                except Exception:
                    prev_tv_dir = None

        results: dict[str, dict[str, Any]] = {}
        carried_forward_sources: list[str] = []
        seeded_from_legacy_cache: list[str] = []

        def _try_carry_forward(filename: str, dest: Path) -> str | None:
            for src_dir, kind in fallback_dirs:
                candidate = src_dir / filename
                if not _is_valid_context_file(filename, candidate):
                    continue
                if candidate.resolve() != dest.resolve():
                    _atomic_write_bytes(dest, candidate.read_bytes())
                if kind == "legacy_cache":
                    seeded_from_legacy_cache.append(filename)
                else:
                    carried_forward_sources.append(filename)
                return kind
            return None

        for spec in DOMAIN_CONTEXT_SPECS:
            filename = spec.storage_filename
            dest = snap_dir / filename
            is_parquet = filename.endswith(".parquet")
            tmp_suffix = ".probe.parquet" if is_parquet else ".probe"
            tmp_probe = snap_dir / f".{filename}.{uuid.uuid4().hex}{tmp_suffix}"
            try:
                prev_bars = (
                    _read_tv_parquet(prev_tv_dir / filename)
                    if (is_parquet and prev_tv_dir is not None and (prev_tv_dir / filename).is_file())
                    else None
                )
                fetched = ctx_provider.fetch_series(
                    spec,
                    start,
                    end_date,
                    raw_root,
                    previous_bars=prev_bars,
                    full_refresh=refresh_peer_contracts,
                    use_peer_contracts=use_peer_contracts,
                    contract_cache_dir=contract_cache_dir,
                    settlement_as_close=settlement_as_close,
                    timeout=timeout,
                )
                if not is_parquet:
                    data = fetched.raw_bytes
                    if not data:
                        raise ValueError(f"Empty CSV payload for {spec.key}")
                    _atomic_write_bytes(tmp_probe, data)
                    if not _is_valid_context_file(filename, tmp_probe):
                        raise ValueError(f"Invalid or unparseable CSV payload for {spec.key}")
                    os.replace(tmp_probe, dest)
                    results[filename] = {
                        "ok": True,
                        "provider": ctx_provider.name,
                        "path": str(dest),
                        "bytes": len(data),
                        "sha256": digest(dest),
                        **fetched.provenance,
                    }
                else:
                    bars = fetched.bars
                    if bars is None or bars.empty:
                        raise ValueError(f"Empty bars returned for {spec.key}")
                    _atomic_write_parquet(tmp_probe, bars)
                    if not _is_valid_context_file(filename, tmp_probe):
                        raise ValueError(f"No complete valid bars returned for {spec.key}")
                    os.replace(tmp_probe, dest)
                    valid_bars = _read_tv_parquet(dest)
                    assert valid_bars is not None
                    results[filename] = {
                        "ok": True,
                        "provider": ctx_provider.name,
                        "symbol": fetched.provenance.get("symbol", spec.peer_instrument or spec.key),
                        "path": str(dest),
                        "rows": int(len(valid_bars)),
                        "first_date": str(valid_bars["date"].iloc[0]),
                        "last_date": str(valid_bars["date"].iloc[-1]),
                        "sha256": digest(dest),
                    }
            except Exception as exc:
                if tmp_probe.exists():
                    tmp_probe.unlink(missing_ok=True)
                fallback_kind = _try_carry_forward(filename, dest)
                entry: dict[str, Any] = {"ok": False, "provider": ctx_provider.name, "error": str(exc)}
                if not is_parquet and filename in {**CBOE_URLS, **FRED_URLS}:
                    entry["url"] = {**CBOE_URLS, **FRED_URLS}[filename]
                elif is_parquet and filename in TV_SYMBOLS:
                    entry["symbol"] = TV_SYMBOLS[filename]
                if fallback_kind is not None:
                    entry["fallback"] = fallback_kind
                    entry["path"] = str(dest)
                    entry["sha256"] = digest(dest)
                results[filename] = entry

        # Optional Phase-3 DI feeds: persist canonical intraday_summary.parquet / dealer_flow.parquet
        optional_phase3_files: list[str] = []
        nq_spec = InstrumentSpec("NQ")
        for opt_filename, opt_prov, fetch_fn in (
            (
                "intraday_summary.parquet",
                eff_intraday_provider,
                (lambda p: p.fetch_intraday_summary(nq_spec, start, end_date, raw_root)),
            ),
            (
                "dealer_flow.parquet",
                eff_dealer_provider,
                (lambda p: p.fetch_dealer_flow(nq_spec, start, end_date, raw_root)),
            ),
        ):
            if opt_prov is None:
                continue
            dest = snap_dir / opt_filename
            tmp_probe = snap_dir / f".{opt_filename}.{uuid.uuid4().hex}.probe.parquet"
            try:
                opt_df = fetch_fn(opt_prov)
                if opt_df is None or opt_df.empty:
                    raise ValueError(f"Empty optional Phase-3 table returned for {opt_filename}")
                _atomic_write_parquet(tmp_probe, opt_df)
                os.replace(tmp_probe, dest)
                optional_phase3_files.append(opt_filename)
                results[opt_filename] = {
                    "ok": True,
                    "provider": opt_prov.name,
                    "path": str(dest),
                    "rows": int(len(opt_df)),
                    "first_date": str(opt_df["date"].iloc[0]),
                    "last_date": str(opt_df["date"].iloc[-1]),
                    "sha256": digest(dest),
                }
            except Exception as exc:
                if tmp_probe.exists():
                    tmp_probe.unlink(missing_ok=True)
                carried_kind: str | None = None
                for src_dir, kind in fallback_dirs:
                    cand = src_dir / opt_filename
                    if cand.is_file() and cand.stat().st_size > 0:
                        if cand.resolve() != dest.resolve():
                            _atomic_write_bytes(dest, cand.read_bytes())
                        carried_kind = kind
                        optional_phase3_files.append(opt_filename)
                        carried_forward_sources.append(opt_filename)
                        break
                entry_opt: dict[str, Any] = {"ok": False, "provider": opt_prov.name, "error": str(exc)}
                if carried_kind is not None:
                    entry_opt["fallback"] = carried_kind
                    entry_opt["path"] = str(dest)
                    entry_opt["sha256"] = digest(dest)
                results[opt_filename] = entry_opt

        all_context_filenames = tuple(spec.storage_filename for spec in DOMAIN_CONTEXT_SPECS)
        files_meta: dict[str, dict[str, Any]] = {}
        for filename in all_context_filenames:
            fpath = snap_dir / filename
            if _is_valid_context_file(filename, fpath):
                files_meta[filename] = {
                    "sha256": digest(fpath),
                    "bytes": int(fpath.stat().st_size),
                }
        for filename in optional_phase3_files:
            fpath = snap_dir / filename
            if fpath.is_file() and fpath.stat().st_size > 0:
                files_meta[filename] = {
                    "sha256": digest(fpath),
                    "bytes": int(fpath.stat().st_size),
                }

        missing_required = [name for name in REQUIRED_CONTEXT_FILES if name not in files_meta]
        if (
            "tv_vxn.parquet" in missing_required
            and "vxn_cboe.csv" in files_meta
        ):
            missing_required = [name for name in missing_required if name != "tv_vxn.parquet"]
        failed = [name for name, info in results.items() if not info.get("ok")]

        manifest: dict[str, Any] = {
            "snapshot_id": run_id,
            "provider": ctx_provider.name,
            "context_dir": str(base_dir),
            "snapshot_dir": str(snap_dir),
            "synced_at": synced_at,
            "start": start,
            "end": end_date,
            "use_peer_contracts": bool(use_peer_contracts),
            "refresh_peer_contracts": bool(refresh_peer_contracts),
            "settlement_as_close": settlement_as_close,
            "ok_count": len(results) - len(failed),
            "failed": failed,
            "carried_forward_sources": carried_forward_sources,
            "seeded_from_legacy_cache": seeded_from_legacy_cache,
            "missing_required": missing_required,
            "files": files_meta,
            "sources": results,
        }
        manifest_path = snap_dir / "manifest.json"
        write_json(manifest_path, manifest)

        if missing_required:
            raise RuntimeError(f"Required NQ context sources unavailable: {missing_required}")

        manifest_sha256 = digest(manifest_path)
        if versioned:
            _atomic_promote_latest_symlink(base_dir, Path("snapshots") / run_id)

            latest_pointer = {
                "snapshot_id": run_id,
                "synced_at": synced_at,
                "snapshot_dir": str(snap_dir),
                "manifest_sha256": manifest_sha256,
                "files": files_meta,
            }
            write_json(base_dir / "latest.json", latest_pointer)

            if project is not None and hasattr(project, "register_experiment"):
                project.register_experiment(run_id, "context_sync", "completed", manifest, snap_dir)

            pruned = prune_context_snapshots(base_dir, keep=retain_snapshots, protect_ids={run_id})
            manifest["pruned_snapshots"] = pruned

        manifest["manifest_sha256"] = manifest_sha256
        return manifest


def check_context_freshness(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
    *,
    max_lag_sessions: int = 5,
    max_calendar_days: int = 10,
) -> dict[str, Any]:
    """Verify freshness of core external context sources relative to ``market_df``."""
    if market_df.empty:
        return {
            "fresh": True,
            "effective_date": None,
            "missing_sources": [],
            "stale_sources": {},
        }

    market_dates_dt = _validate_market_dates(market_df)
    mkt_dates = market_dates_dt.to_numpy()
    effective_dt = pd.Timestamp(mkt_dates[-1])
    effective_date = str(market_df["date"].iloc[-1])

    cutoff_ns: int | None = None
    if "available_at" in market_df.columns:
        mkt_avail = parse_avail_ns(market_df["available_at"])
        if int(mkt_avail[-1]) != NAT_NS:
            cutoff_ns = int(mkt_avail[-1])

    def _last_obs_dt(series_df: pd.DataFrame | None) -> pd.Timestamp | None:
        if series_df is None or series_df.empty:
            return None
        mask = series_df["_dt"] <= effective_dt
        if cutoff_ns is not None and "_avail_ns" in series_df.columns:
            avail_arr = series_df["_avail_ns"].to_numpy()
            mask = mask & (avail_arr != NAT_NS) & (avail_arr <= cutoff_ns)
        valid = series_df.loc[mask]
        if valid.empty:
            return None
        return pd.Timestamp(valid["_dt"].max())

    csv_spec_map = {col: (fname, cols) for col, fname, cols in _CSV_SERIES_SPECS}
    tv_spec_map = {col: fname for col, fname in _TV_SERIES_SPECS}

    def _load_source_last_dt(name: str) -> pd.Timestamp | None:
        if name == "vxn":
            candidates: list[pd.Timestamp] = []
            cboe_fname, cboe_cols = csv_spec_map["vxn_cboe"]
            cboe_path = _resolve_file(cboe_fname, context_dir=context_dir)
            if cboe_path is not None:
                dt_cboe = _last_obs_dt(_read_csv_series(cboe_path, cboe_cols))
                if dt_cboe is not None:
                    candidates.append(dt_cboe)
            tv_path = _resolve_file(tv_spec_map["tv_vxn"], context_dir=context_dir)
            if tv_path is not None:
                dt_tv = _last_obs_dt(_read_tv_close_series(tv_path))
                if dt_tv is not None:
                    candidates.append(dt_tv)
            return max(candidates) if candidates else None
        if name in csv_spec_map:
            fname, cols = csv_spec_map[name]
            path = _resolve_file(fname, context_dir=context_dir)
            return _last_obs_dt(_read_csv_series(path, cols)) if path is not None else None
        if name in tv_spec_map:
            path = _resolve_file(tv_spec_map[name], context_dir=context_dir)
            return _last_obs_dt(_read_tv_close_series(path)) if path is not None else None
        return None

    core_sources = ("vxn", "vix", "vix3m", "tv_es", "tv_ym", "tv_us10y", "tv_us02y", "hy_oas")
    missing_sources: list[str] = []
    stale_sources: dict[str, dict[str, Any]] = {}
    last_idx = len(mkt_dates) - 1

    for name in core_sources:
        last_dt = _load_source_last_dt(name)
        if last_dt is None:
            missing_sources.append(name)
            continue
        obs_idx = int(np.searchsorted(mkt_dates, last_dt.to_datetime64(), side="right")) - 1
        lag_sessions = int(last_idx - obs_idx)
        lag_calendar_days = int((effective_dt - last_dt).days)
        if lag_sessions > max_lag_sessions or lag_calendar_days > max_calendar_days:
            stale_sources[name] = {
                "last_date": last_dt.strftime("%Y-%m-%d"),
                "lag_sessions": lag_sessions,
                "lag_calendar_days": lag_calendar_days,
            }

    return {
        "fresh": bool(not missing_sources and not stale_sources),
        "effective_date": effective_date,
        "missing_sources": missing_sources,
        "stale_sources": stale_sources,
    }


def check_spot_ndx_freshness(
    market_df: pd.DataFrame,
    context_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Non-blocking freshness inspection for spot ``NASDAQ:NDX`` (``tv_ndx.parquet``)."""
    if market_df.empty:
        return {
            "fresh": True,
            "active_on_latest": True,
            "status": "empty",
            "effective_date": None,
            "last_valid_date": None,
            "lag_sessions": None,
            "warning_zh": None,
        }

    _validate_market_dates(market_df)
    effective_date = str(market_df["date"].iloc[-1])
    ndx_path = _resolve_file("tv_ndx.parquet", context_dir=context_dir)
    missing_warn = (
        "纳指现货源（NASDAQ:NDX / tv_ndx.parquet）缺失，未来 1 天模型已自动回退至期货隔夜代理特征；"
        "建议执行同步补齐现货快照。"
    )
    if ndx_path is None:
        return {
            "fresh": False,
            "active_on_latest": False,
            "status": "missing",
            "effective_date": effective_date,
            "last_valid_date": None,
            "lag_sessions": None,
            "warning_zh": missing_warn,
        }

    try:
        spot_df = (
            pd.read_csv(ndx_path)
            if ndx_path.suffix.lower() == ".csv"
            else pd.read_parquet(ndx_path)
        )
    except Exception:
        spot_df = None
    if spot_df is None or spot_df.empty:
        return {
            "fresh": False,
            "active_on_latest": False,
            "status": "missing",
            "effective_date": effective_date,
            "last_valid_date": None,
            "lag_sessions": None,
            "warning_zh": missing_warn,
        }

    from .intraday_proxy import (
        _align_spot_ndx_ohlc,
        _segment_run_ids,
        _validate_market_timeline,
    )

    tail_df = market_df.tail(min(len(market_df), 60)).reset_index(drop=True)
    dates_ns, market_avail_ns = _validate_market_timeline(tail_df)
    market_dates_iso = (
        pd.to_datetime(dates_ns, unit="ns").strftime("%Y-%m-%d").to_numpy()
        if dates_ns is not None
        else None
    )
    seg_ids = _segment_run_ids(tail_df)
    aligned = _align_spot_ndx_ohlc(
        tail_df,
        spot_df,
        market_dates_iso,
        market_avail_ns,
        seg_ids,
        spot_session_verified_regular=True,
    )
    if aligned is None:
        return {
            "fresh": False,
            "active_on_latest": False,
            "status": "missing",
            "effective_date": effective_date,
            "last_valid_date": None,
            "lag_sessions": None,
            "warning_zh": missing_warn,
        }

    _so, _sh, _sl, _sc, spot_valid, spot_seg = aligned
    n_t = len(tail_df)
    latest_pair_ok = bool(spot_valid[-1]) and (
        n_t < 2 or (bool(spot_valid[-2]) and spot_seg[-1] == spot_seg[-2])
    )
    valid_idx = np.flatnonzero(spot_valid)
    last_valid_date = str(tail_df["date"].iloc[int(valid_idx[-1])]) if len(valid_idx) > 0 else None
    lag_sessions = int((n_t - 1) - int(valid_idx[-1])) if len(valid_idx) > 0 else None

    if latest_pair_ok:
        return {
            "fresh": True,
            "active_on_latest": True,
            "status": "fresh",
            "effective_date": effective_date,
            "last_valid_date": effective_date,
            "lag_sessions": 0,
            "warning_zh": None,
        }

    if lag_sessions == 0:
        status = "gap_fallback"
        warn = (
            f"纳指现货源（NASDAQ:NDX）在 {effective_date} 前一交易日存在缺口，"
            "未来 1 天模型当日已自动回退至期货隔夜代理特征。"
        )
    else:
        status = "stale"
        warn = (
            f"纳指现货源（NASDAQ:NDX）最新有效日期为 {last_valid_date}"
            f"（滞后 {lag_sessions} 个交易日），未来 1 天模型当日已自动回退至期货隔夜代理特征。"
        )
    return {
        "fresh": False,
        "active_on_latest": False,
        "status": status,
        "effective_date": effective_date,
        "last_valid_date": last_valid_date,
        "lag_sessions": lag_sessions,
        "warning_zh": warn,
    }


__all__ = [
    "CBOE_URLS",
    "CONTEXT_SERIES_COLUMNS",
    "DEFAULT_CONTEXT_DIR",
    "FRED_URLS",
    "NQ_CONTEXT_FEATURES",
    "NQ_MACRO_BREADTH_FEATURES",
    "OPTIONAL_MICRO_DEALER_FEATURES",
    "PANEL_FEATURES",
    "PURE_NQ_EXTRA_FEATURES",
    "REQUIRED_CONTEXT_FILES",
    "TV_SYMBOLS",
    "build_nq_context_features",
    "build_nq_macro_breadth_features",
    "build_panel_feature_matrix",
    "build_peer_panel_frames",
    "build_pure_nq_extra_features",
    "check_context_freshness",
    "check_spot_ndx_freshness",
    "get_lagged_implied_daily_vol",
    "load_aligned_nq_context",
    "load_optional_micro_dealer_features",
    "prune_context_snapshots",
    "sync_nq_context",
]
