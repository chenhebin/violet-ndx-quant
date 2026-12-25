"""Single-pass strictly causal 36-feature Elliott Wave feature matrix."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pathlib import Path

from ..barrier_risk import (
    BARRIER_CORE_FEATURES,
    build_barrier_risk_features,
    compute_support_breach_labels,
)
from ..calibration import compute_segmented_stress_prob
from ..intraday_proxy import (
    INTRADAY_PROXY_BASE_FEATURES,
    INTRADAY_PROXY_FEATURES,
    INTRADAY_PROXY_PEER_FEATURES,
    build_intraday_proxy_features,
)
from ..nq_context import (
    DEFAULT_CONTEXT_DIR,
    NQ_CONTEXT_FEATURES,
    NQ_MACRO_BREADTH_FEATURES,
    OPTIONAL_MICRO_DEALER_FEATURES,
    PANEL_FEATURES,
    PURE_NQ_EXTRA_FEATURES,
    _resolve_file,
    build_nq_context_features,
    build_nq_macro_breadth_features,
    build_panel_feature_matrix,
    build_peer_panel_frames,
    get_lagged_implied_daily_vol,
    load_optional_micro_dealer_features,
)
from ..project import Project, ROOT
from ..regime import JUMP_MODEL_FEATURE_COLUMNS, build_jump_model_features
from .parser import analyze_snapshot
from .swings import MultiDegreeEngine, sanitize_volume

BASIC_WAVE: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_21",
    "vol_20",
    "atr_frac",
    "close_loc",
    "sma20_dist",
    "vol_rel",
)

FAITHFUL_WAVE: tuple[str, ...] = (
    # Multi-degree directional wave state (10)
    "dm_trend_dir",
    "dm_active_dir",
    "di_trend_dir",
    "di_active_dir",
    "dj_trend_dir",
    "dj_active_dir",
    "wk_trend_dir",
    "wk_active_dir",
    "degree_alignment",
    "weekly_daily_conflict",
    # Signed real-time 5th-wave extension & irregular A-B-C (5)
    "ext5_signed_risk",
    "ext5_major_signed_risk",
    "ext5_stage",
    "ext5_a_retrace_frac",
    "ext5_vol_divergence",
    # Progressive parallel channels (5)
    "ch_pos_di",
    "ch_throw_over_di",
    "ch_breakdown_di",
    "ch_shortfall_di",
    "ch_pos_wk",
    # Wave-anchored time/price & corrective/terminal (8)
    "anchored_ret_hit",
    "anchored_ext_hit",
    "anchored_fib_time_hit",
    "anchored_lucas_time_hit",
    "alternation_gap",
    "corrective_type_code",
    "w5_terminal_signed",
    "live_pullback_atr_di",
)

ALL_WAVE_FEATURES: tuple[str, ...] = BASIC_WAVE + FAITHFUL_WAVE

WAVE_PURE_EXTRA_NEW: tuple[str, ...] = tuple(
    c for c in PURE_NQ_EXTRA_FEATURES if c not in ALL_WAVE_FEATURES
) + ("p_stress",)

SPOT_INTRADAY_PROXY_BASE_FEATURES: tuple[str, ...] = tuple(
    f"spot_{c}" for c in INTRADAY_PROXY_BASE_FEATURES
)

WAVE_PURE_FEATURES: tuple[str, ...] = (
    ALL_WAVE_FEATURES
    + WAVE_PURE_EXTRA_NEW
    + JUMP_MODEL_FEATURE_COLUMNS
    + INTRADAY_PROXY_BASE_FEATURES
    + BARRIER_CORE_FEATURES
)
WAVE_MACRO_FEATURES: tuple[str, ...] = (
    WAVE_PURE_FEATURES
    + NQ_CONTEXT_FEATURES
    + INTRADAY_PROXY_PEER_FEATURES
    + NQ_MACRO_BREADTH_FEATURES
    + OPTIONAL_MICRO_DEALER_FEATURES
    + SPOT_INTRADAY_PROXY_BASE_FEATURES
)

CORE_PURE_WAVE_COLS: tuple[str, ...] = (
    "gk_vol_20",
    "vol_ratio_5_20",
    "vol_ratio_20_60",
    "zret_252",
    "ret_1",
    "ret_5",
    "ret_20",
    "upper_wick",
    "downside_vol_20",
    "p_stress",
)

CORE_CTX_WAVE_COLS: tuple[str, ...] = (
    "vrp_vix_l1",
    "vrp_vxn_ratio_l1",
    "vxn_vix_ratio_l1",
    "vix_term_l1",
    "vvix_vix_ratio_l1",
    "cor1m_l1",
    "us10y_z60_l1",
    "yc_10_2_chg20_l1",
    "es_vol20",
    "nq_es_ret5",
    "nq_ym_ret20",
    "vrp_vxn_var_l1",
    "skew_x_inversion_l1",
    "short_term_inversion_l1",
    "hy_oas_z60_l1",
    "nq_rty_ret20",
)

META_COLUMNS: tuple[str, ...] = (
    "meta_di_phase",
    "meta_di_pattern",
    "meta_di_dir",
    "meta_di_episode_id",
    "meta_wk_phase",
    "meta_wk_dir",
    "meta_ext5_stage",
    "meta_ext5_dir",
)

_CORRECTIVE_CODE = {
    "zigzag": 1.0,
    "flat": 2.0,
    "triangle": 3.0,
    "combination": 4.0,
}

_RET_PHASES = frozenset({"in_w2", "in_w4", "abc_b", "post_ext_a"})
_EXT_PHASES = frozenset({"in_w3", "in_w5", "abc_c", "post_ext_c"})


def _clip(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return math.nan
    return max(lo, min(hi, value))


def build_wave_features(market: pd.DataFrame, *, ordinary_control: bool = False) -> pd.DataFrame:
    """Build compact strictly causal wave features in a single O(N) forward pass.

    Output row `t` is bit-for-bit invariant to any modification of rows `> t`.
    """
    df = market.reset_index(drop=True)
    if df.empty:
        cols = ["eligible", *ALL_WAVE_FEATURES, *META_COLUMNS]
        return pd.DataFrame(columns=cols)
    if "date" in df.columns:
        from ..calibration import validate_market_timeline

        validate_market_timeline(df, require_monotonic_avail=True, allow_nat_avail=True)

    output = pd.DataFrame(index=df.index)
    for _, section in df.groupby("segment", sort=False):
        close = section["index_close"].astype(float)
        high = section["index_high"].astype(float)
        low = section["index_low"].astype(float)
        prev = close.shift(1)
        tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=14).mean()
        returns = close.pct_change(fill_method=None)

        base = pd.DataFrame(index=section.index)
        base["ret_1"] = close.pct_change(1, fill_method=None)
        base["ret_5"] = close.pct_change(5, fill_method=None)
        base["ret_21"] = close.pct_change(21, fill_method=None)
        base["vol_20"] = returns.rolling(20, min_periods=20).std()
        base["atr_frac"] = atr / close
        rng = (high - low).replace(0.0, np.nan)
        base["close_loc"] = (close - low) / rng
        sma20 = close.rolling(20, min_periods=20).mean()
        base["sma20_dist"] = close / sma20 - 1.0

        # Zero or negative EOD volumes are treated as unavailable (NaN), never as 0x shrinkage.
        raw_vol = pd.to_numeric(section["volume"], errors="coerce")
        clean_vol = raw_vol.where(raw_vol > 0.0, np.nan)
        vol_ma20 = clean_vol.rolling(20, min_periods=5).mean()
        base["vol_rel"] = clean_vol / vol_ma20
        for col in BASIC_WAVE:
            output.loc[section.index, col] = base[col]

    # Single-pass multi-degree swing + wave parser
    engine = MultiDegreeEngine()
    dates = df["date"].to_numpy()
    segments = df["segment"].to_numpy()
    valid_arr = df["valid_contract"].to_numpy(dtype=bool)
    o_raw = df["open"].to_numpy(dtype=float)
    h_raw = df["high"].to_numpy(dtype=float)
    l_raw = df["low"].to_numpy(dtype=float)
    c_raw = df["close"].to_numpy(dtype=float)
    io = df["index_open"].to_numpy(dtype=float)
    ih = df["index_high"].to_numpy(dtype=float)
    il = df["index_low"].to_numpy(dtype=float)
    ic = df["index_close"].to_numpy(dtype=float)
    vol_arr = df["volume"].to_numpy(dtype=float)

    n = len(df)
    eligible = np.zeros(n, dtype=bool)
    num_cols = {name: np.full(n, np.nan, dtype=float) for name in FAITHFUL_WAVE}
    meta_di_phase = np.empty(n, dtype=object)
    meta_di_pattern = np.empty(n, dtype=object)
    meta_di_dir = np.zeros(n, dtype=int)
    meta_di_ep = np.empty(n, dtype=object)
    meta_wk_phase = np.empty(n, dtype=object)
    meta_wk_dir = np.zeros(n, dtype=int)
    meta_ext5_stage = np.zeros(n, dtype=int)
    meta_ext5_dir = np.zeros(n, dtype=int)

    for i in range(n):
        snaps = engine.step(
            daily_index=i,
            date=str(dates[i]),
            segment=segments[i],
            valid_contract=bool(valid_arr[i]),
            open_raw=float(o_raw[i]),
            high_raw=float(h_raw[i]),
            low_raw=float(l_raw[i]),
            close_raw=float(c_raw[i]),
            index_open=float(io[i]),
            index_high=float(ih[i]),
            index_low=float(il[i]),
            index_close=float(ic[i]),
            volume=sanitize_volume(vol_arr[i]),
        )
        eligible[i] = engine.local_index >= 252 and bool(valid_arr[i])
        parsed = analyze_snapshot(snaps, ordinary_control=ordinary_control)

        dm = parsed["daily_minor"].primary
        di = parsed["daily_intermediate"].primary
        dj = parsed["daily_major"].primary
        wk = parsed["weekly_primary"].primary

        dm_tr = dm.direction * dm.score
        dm_ac = dm.active_leg_direction * dm.score
        di_tr = di.direction * di.score
        di_ac = di.active_leg_direction * di.score
        dj_tr = dj.direction * dj.score
        dj_ac = dj.active_leg_direction * dj.score
        wk_tr = wk.direction * wk.score
        wk_ac = wk.active_leg_direction * wk.score

        num_cols["dm_trend_dir"][i] = dm_tr
        num_cols["dm_active_dir"][i] = dm_ac
        num_cols["di_trend_dir"][i] = di_tr
        num_cols["di_active_dir"][i] = di_ac
        num_cols["dj_trend_dir"][i] = dj_tr
        num_cols["dj_active_dir"][i] = dj_ac
        num_cols["wk_trend_dir"][i] = wk_tr
        num_cols["wk_active_dir"][i] = wk_ac
        num_cols["degree_alignment"][i] = 0.25 * (dm_ac + di_ac + dj_ac + wk_ac)
        num_cols["weekly_daily_conflict"][i] = 1.0 if (wk.active_leg_direction * di.active_leg_direction < 0) else 0.0

        # Signed real-time 5th-wave extension features
        ext_di = parsed["daily_intermediate"].extension_alert
        ext_dj = parsed["daily_major"].extension_alert
        ext_wk = parsed["weekly_primary"].extension_alert
        major_risk = ext_dj.signed_risk if abs(ext_dj.signed_risk) >= abs(ext_wk.signed_risk) else ext_wk.signed_risk
        # Pick highest-stage alert across daily_intermediate and daily_major for meta diagnostics
        top_ext = ext_di if ext_di.stage >= ext_dj.stage else ext_dj

        num_cols["ext5_signed_risk"][i] = ext_di.signed_risk
        num_cols["ext5_major_signed_risk"][i] = major_risk
        num_cols["ext5_stage"][i] = float(ext_di.direction * ext_di.stage)
        num_cols["ext5_a_retrace_frac"][i] = _clip(ext_di.a_retrace_frac, 0.0, 2.5)
        num_cols["ext5_vol_divergence"][i] = (
            ext_di.volume_divergence if math.isfinite(ext_di.volume_divergence) else 0.0
        )

        # Progressive parallel channel features
        ch_di = di.channel
        if ch_di is not None and ch_di.valid:
            num_cols["ch_pos_di"][i] = _clip(ch_di.channel_position, -3.0, 4.0)
            num_cols["ch_throw_over_di"][i] = -ch_di.direction * _clip(ch_di.throw_over, 0.0, 3.0)
            num_cols["ch_breakdown_di"][i] = -ch_di.direction * _clip(ch_di.channel_breakdown, 0.0, 3.0)
            num_cols["ch_shortfall_di"][i] = -ch_di.direction * ch_di.channel_shortfall
        else:
            num_cols["ch_pos_di"][i] = 0.5
            num_cols["ch_throw_over_di"][i] = 0.0
            num_cols["ch_breakdown_di"][i] = 0.0
            num_cols["ch_shortfall_di"][i] = 0.0

        ch_wk = wk.channel
        num_cols["ch_pos_wk"][i] = (
            _clip(ch_wk.channel_position, -3.0, 4.0) if (ch_wk is not None and ch_wk.valid) else 0.5
        )

        # Wave-anchored time/price & corrective/terminal features
        ret_hit = (
            di.direction * math.exp(-4.0 * di.anchored_retracement_dist)
            if di.phase in _RET_PHASES and math.isfinite(di.anchored_retracement_dist)
            else 0.0
        )
        ext_hit = (
            -di.direction * math.exp(-4.0 * di.anchored_extension_dist)
            if di.phase in _EXT_PHASES and math.isfinite(di.anchored_extension_dist)
            else 0.0
        )
        fib_hit = (
            -di.active_leg_direction * math.exp(-0.5 * di.anchored_fib_time_dist)
            if di.active_leg_direction != 0 and di.anchored_fib_time_dist < 9.5
            else 0.0
        )
        luc_hit = (
            -di.active_leg_direction * math.exp(-0.5 * di.anchored_lucas_time_dist)
            if di.active_leg_direction != 0 and di.anchored_lucas_time_dist < 9.5
            else 0.0
        )
        num_cols["anchored_ret_hit"][i] = ret_hit
        num_cols["anchored_ext_hit"][i] = ext_hit
        num_cols["anchored_fib_time_hit"][i] = fib_hit
        num_cols["anchored_lucas_time_hit"][i] = luc_hit
        num_cols["alternation_gap"][i] = _clip(di.alternation_gap, -2.0, 2.0)
        num_cols["corrective_type_code"][i] = _CORRECTIVE_CODE.get(di.pattern, 0.0)
        num_cols["w5_terminal_signed"][i] = (
            float(-di.direction) if di.wave_5_terminal in ("ending_diagonal", "truncated_fifth") else 0.0
        )
        live_di = parsed["daily_intermediate"].live
        num_cols["live_pullback_atr_di"][i] = (
            -live_di.direction * _clip(live_di.pullback_atr, 0.0, 5.0) if live_di.direction != 0 else 0.0
        )

        meta_di_phase[i] = di.phase
        meta_di_pattern[i] = di.pattern
        meta_di_dir[i] = di.direction
        meta_di_ep[i] = di.episode_id
        meta_wk_phase[i] = wk.phase
        meta_wk_dir[i] = wk.direction
        meta_ext5_stage[i] = top_ext.stage
        meta_ext5_dir[i] = top_ext.direction

    output["eligible"] = eligible
    for name, arr in num_cols.items():
        output[name] = arr
    output["meta_di_phase"] = meta_di_phase
    output["meta_di_pattern"] = meta_di_pattern
    output["meta_di_dir"] = meta_di_dir
    output["meta_di_episode_id"] = meta_di_ep
    output["meta_wk_phase"] = meta_wk_phase
    output["meta_wk_dir"] = meta_wk_dir
    output["meta_ext5_stage"] = meta_ext5_stage
    output["meta_ext5_dir"] = meta_ext5_dir

    numeric_names = list(ALL_WAVE_FEATURES)
    output[numeric_names] = output[numeric_names].replace([np.inf, -np.inf], np.nan)
    return output


def resolve_wave_context_dir(
    project: Project | None,
    context_dir: Path | str | None = None,
) -> Path | None:
    """Resolve context directory hermetically so tmp_path test projects stay offline."""
    if context_dir is not None:
        return Path(context_dir)
    if project is not None and project.root.resolve() != ROOT.resolve():
        return project.root / "data" / "context"
    return None


def lock_wave_context_snapshot(
    project: Project | None,
    context_dir: Path | str | None = None,
) -> Path | None:
    """Resolve and pin a symlinked context directory or ``latest`` context snapshot once per run."""
    base = resolve_wave_context_dir(project, context_dir)
    eff_base = base if base is not None else DEFAULT_CONTEXT_DIR
    if eff_base.is_symlink():
        try:
            resolved_self = eff_base.resolve()
            if resolved_self.is_dir():
                return resolved_self
        except OSError:
            pass
    latest_candidate = eff_base / "latest"
    if latest_candidate.is_symlink():
        try:
            resolved = latest_candidate.resolve()
            if resolved.is_dir():
                return resolved
        except OSError:
            pass
    return base


def build_enriched_wave_features(
    market: pd.DataFrame,
    *,
    context_dir: Path | str | None = None,
    base_wave: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach strictly causal pure-NQ extra, Jump-Model regime, Overnight/RTH proxy, Lag-1 context, macro/breadth, and optional Phase-3 features."""
    df = market.reset_index(drop=True)
    wave_df = (
        base_wave.reset_index(drop=True).copy()
        if base_wave is not None
        else build_wave_features(df, ordinary_control=False)
    )
    new_panel_cols = [c for c in PANEL_FEATURES if c not in ALL_WAVE_FEATURES]
    if df.empty:
        missing_empty = {
            col: pd.Series(dtype=float)
            for col in (
                *new_panel_cols,
                "p_stress",
                *JUMP_MODEL_FEATURE_COLUMNS,
                *INTRADAY_PROXY_FEATURES,
                *SPOT_INTRADAY_PROXY_BASE_FEATURES,
                *BARRIER_CORE_FEATURES,
                *NQ_CONTEXT_FEATURES,
                *NQ_MACRO_BREADTH_FEATURES,
                *OPTIONAL_MICRO_DEALER_FEATURES,
                "vxn_daily_vol_l1",
                "support_stop_ret_h1",
                "support_stop_ret_h5",
                "support_stop_ret_h21",
            )
            if col not in wave_df.columns
        }
        if missing_empty:
            wave_df = pd.concat([wave_df, pd.DataFrame(missing_empty)], axis=1)
        return wave_df

    panel_df = build_panel_feature_matrix(df)
    p_stress = compute_segmented_stress_prob(df)
    ctx_df = build_nq_context_features(df, context_dir=context_dir)
    macro_breadth_df = build_nq_macro_breadth_features(df, context_dir=context_dir)
    opt_micro_dealer_df = load_optional_micro_dealer_features(df, context_dir=context_dir)
    jm_df = build_jump_model_features(df, context_df=ctx_df)
    peer_frames = build_peer_panel_frames(df, context_dir=context_dir)
    intraday_df = build_intraday_proxy_features(df, peer_frames=peer_frames)
    spot_base_df: pd.DataFrame | None = None
    ndx_path = _resolve_file("tv_ndx.parquet", context_dir=context_dir)
    if ndx_path is not None:
        try:
            spot_ndx_df = (
                pd.read_csv(ndx_path)
                if ndx_path.suffix.lower() == ".csv"
                else pd.read_parquet(ndx_path)
            )
            if spot_ndx_df is not None and not spot_ndx_df.empty:
                spot_base_df = build_intraday_proxy_features(
                    df,
                    peer_frames=None,
                    spot_ndx_df=spot_ndx_df,
                    spot_session_verified_regular=True,
                )[list(INTRADAY_PROXY_BASE_FEATURES)]
        except Exception:
            spot_base_df = None
    if spot_base_df is None:
        spot_base_df = intraday_df[list(INTRADAY_PROXY_BASE_FEATURES)].copy()
    spot_base_df = spot_base_df.rename(
        columns={c: f"spot_{c}" for c in INTRADAY_PROXY_BASE_FEATURES}
    ).reset_index(drop=True)
    barrier_df = build_barrier_risk_features(
        df,
        context_df=ctx_df,
        macro_breadth_df=macro_breadth_df,
        jm_df=jm_df,
        intraday_df=intraday_df,
    )
    iv_daily = get_lagged_implied_daily_vol(df, context_dir=context_dir)

    c_col, l_col = (
        ("index_close", "index_low")
        if {"index_close", "index_low"}.issubset(df.columns)
        else ("close", "low")
    )
    seg_arr = df["segment"].to_numpy() if "segment" in df.columns else None
    support_stop_cols: dict[str, np.ndarray] = {}
    for h_stop in (1, 5, 21):
        sb = compute_support_breach_labels(
            df[c_col].to_numpy(dtype=float),
            df[l_col].to_numpy(dtype=float),
            h_stop,
            segments=seg_arr,
            fit_idx=len(df) - 1,
        )
        support_stop_cols[f"support_stop_ret_h{h_stop}"] = sb["stop_return"]

    extra_block = pd.concat(
        [
            panel_df[new_panel_cols].reset_index(drop=True),
            pd.DataFrame({"p_stress": p_stress}),
            jm_df[list(JUMP_MODEL_FEATURE_COLUMNS)].reset_index(drop=True),
            intraday_df[list(INTRADAY_PROXY_FEATURES)].reset_index(drop=True),
            spot_base_df[list(SPOT_INTRADAY_PROXY_BASE_FEATURES)].reset_index(drop=True),
            barrier_df[list(BARRIER_CORE_FEATURES)].reset_index(drop=True),
            ctx_df[list(NQ_CONTEXT_FEATURES)].reset_index(drop=True),
            macro_breadth_df[list(NQ_MACRO_BREADTH_FEATURES)].reset_index(drop=True),
            opt_micro_dealer_df[list(OPTIONAL_MICRO_DEALER_FEATURES)].reset_index(drop=True),
            pd.DataFrame({"vxn_daily_vol_l1": iv_daily, **support_stop_cols}),
        ],
        axis=1,
    )
    extra_block = extra_block.replace([np.inf, -np.inf], np.nan)
    dup_cols = [c for c in extra_block.columns if c in wave_df.columns]
    if dup_cols:
        extra_block = extra_block.drop(columns=dup_cols)
    return pd.concat([wave_df, extra_block], axis=1)
