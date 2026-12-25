"""Causal scheduled tail-signal extension bridging sealed `wave-studies` up to the latest T-1 session.

`wave-backtest` scores `h1/h5/h21-scored.parquet` only up to `len(market) - 21 - 1` so all
three horizons have matured 21-day accuracy labels. However, daily `T -> T+1` trading
simulation only requires the `T+1` bar (`1` session) to settle day `T`'s order.

This bridge walks the exact scheduled `h=1` and `h=5` models forward from the last scored
study origin through `len(market) - 2` using the study's sealed `aci-checkpoints.json`,
allowing `wave-sim` to cover every completed trading session right up to the latest close.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from violet_nas_preview_gen.calibration import AdaptiveConformalInterval, NAT_NS, parse_avail_ns
from violet_nas_preview_gen.project import Project, frame_digest, write_json

from .artifacts import _context_fingerprint
from .backtest import (
    _restore_aci_state,
    _walk_forward_arm,
    default_schedule_anchor,
    matured_labels,
)
from .constants import CALIBRATION_SESSIONS, RETRAIN_CADENCE, TRAINING_SESSIONS, WAVE_HORIZONS
from .features import build_enriched_wave_features, build_wave_features, lock_wave_context_snapshot
from .nq_arms import NQ_WAVE_ARMS, build_peer_panel_cache

TAIL_CACHE_FILENAME = "sim-tail-preds.json"


def _walk_tail_horizon(
    df: pd.DataFrame,
    feats: pd.DataFrame,
    horizon: int,
    arm: str,
    start_idx: int,
    end_idx: int,
    *,
    training_sessions: int,
    calibration_sessions: int,
    retrain_cadence: int,
    peer_cache: Any,
    context_dir: Path | None,
    aci_checkpoints: dict[str, Any],
) -> pd.DataFrame:
    avail_ns = parse_avail_ns(df["available_at"])
    eligible = feats["eligible"].fillna(False).to_numpy(dtype=bool) & (avail_ns != NAT_NS)
    anchor = default_schedule_anchor(
        training_sessions, calibration_sessions, max_horizon=max(WAVE_HORIZONS)
    )
    full_labels = matured_labels(df, horizon).to_numpy(dtype=float)

    if arm not in NQ_WAVE_ARMS:
        out = _walk_forward_arm(
            df,
            feats,
            horizon,
            arm,
            start_idx,
            end_idx,
            training_sessions=training_sessions,
            calibration_sessions=calibration_sessions,
            retrain_cadence=retrain_cadence,
            fit_intervals=True,
            avail_ns=avail_ns,
            full_labels=full_labels,
            peer_cache=peer_cache,
            context_dir=context_dir,
            schedule_anchor=anchor,
        )
    else:
        start_epoch = (
            anchor + ((start_idx - anchor) // retrain_cadence) * retrain_cadence
            if start_idx >= anchor
            else start_idx
        )
        arm_ckpts = ((aci_checkpoints.get(str(horizon)) or {}).get(arm) or {}) if isinstance(aci_checkpoints, dict) else {}
        expected_aci = AdaptiveConformalInterval.for_horizon(horizon, alpha=0.20, mode="symmetric")
        close_col = "index_close" if {"index_close", "index_high", "index_low"}.issubset(df.columns) else "close"

        best_ckpt_pos: int | None = None
        best_ckpt_epoch: int | None = None
        best_ckpt_data: dict[str, Any] | None = None
        for raw_k, ckpt in arm_ckpts.items():
            if not isinstance(ckpt, dict):
                continue
            try:
                ckpt_pos = int(raw_k)
                ckpt_close = float(ckpt["index_close"])
                ckpt_date = str(ckpt["date"])
                ckpt_cutoff_ns = int(ckpt["last_cutoff_ns"])
            except (TypeError, ValueError, KeyError):
                continue
            if ckpt_pos > start_epoch or not (0 <= ckpt_pos < len(df)):
                continue
            ckpt_epoch = (
                anchor + ((ckpt_pos - anchor) // retrain_cadence) * retrain_cadence
                if ckpt_pos >= anchor
                else ckpt_pos
            )
            ckpt_limit = min(end_idx + 1, ckpt_epoch + retrain_cadence)
            first_elig = ckpt_epoch
            while first_elig < ckpt_limit and not eligible[first_elig]:
                first_elig += 1
            if first_elig != ckpt_pos or ckpt_cutoff_ns > int(avail_ns[ckpt_pos]):
                continue
            if "gamma" in ckpt and (
                abs(float(ckpt.get("alpha", expected_aci.alpha)) - expected_aci.alpha) > 1e-12
                or abs(float(ckpt.get("gamma", expected_aci.gamma)) - expected_aci.gamma) > 1e-12
                or str(ckpt.get("mode", expected_aci.mode)) != expected_aci.mode
            ):
                continue
            if ckpt_date != str(df["date"].iloc[ckpt_pos]):
                continue
            mkt_close = float(df[close_col].iloc[ckpt_pos])
            if not (math.isfinite(ckpt_close) and math.isfinite(mkt_close)) or abs(ckpt_close - mkt_close) > 1e-9:
                continue
            if best_ckpt_pos is None or ckpt_pos > best_ckpt_pos:
                best_ckpt_pos = ckpt_pos
                best_ckpt_epoch = ckpt_epoch
                best_ckpt_data = ckpt

        if best_ckpt_pos is not None and best_ckpt_epoch is not None and best_ckpt_data is not None:
            init_aci = _restore_aci_state(horizon, best_ckpt_data)
            out = _walk_forward_arm(
                df,
                feats,
                horizon,
                arm,
                start_idx,
                end_idx,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                retrain_cadence=retrain_cadence,
                fit_intervals=True,
                avail_ns=avail_ns,
                full_labels=full_labels,
                peer_cache=peer_cache,
                context_dir=context_dir,
                schedule_anchor=anchor,
                walk_from=best_ckpt_epoch,
                initial_aci=init_aci,
            )
        else:
            out = _walk_forward_arm(
                df,
                feats,
                horizon,
                arm,
                start_idx,
                end_idx,
                training_sessions=training_sessions,
                calibration_sessions=calibration_sessions,
                retrain_cadence=retrain_cadence,
                fit_intervals=True,
                avail_ns=avail_ns,
                full_labels=full_labels,
                peer_cache=peer_cache,
                context_dir=context_dir,
                schedule_anchor=anchor,
            )

    if isinstance(out, tuple):
        out = out[0]
    if not out.empty:
        out = out.copy()
        out["arm"] = arm
        out["split"] = "holdout"
    return out


def compute_tail_sim_predictions(
    project: Project,
    market_df: pd.DataFrame,
    study_dir: Path | str | None,
    *,
    context_dir: Path | str | None = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return `(extra_h1_df, extra_h5_df)` covering unmatured origins `(last_scored .. len(df)-2]`."""
    if study_dir is None:
        latest = project.artifacts / "wave-studies" / "latest"
        if not latest.exists():
            return None, None
        resolved_study = latest.resolve()
    else:
        cand = Path(study_dir)
        if not cand.is_dir():
            cand = project.artifacts / "wave-studies" / str(study_dir)
        if not cand.is_dir():
            return None, None
        resolved_study = cand.resolve()

    h5_path = resolved_study / "h5-scored.parquet"
    sum_path = resolved_study / "summary.json"
    ckpt_path = resolved_study / "aci-checkpoints.json"
    seal_path = resolved_study / "seal.json"
    if not (h5_path.is_file() and sum_path.is_file()):
        return None, None

    df = market_df.reset_index(drop=True)
    if len(df) < 3:
        return None, None

    h5_scored = pd.read_parquet(h5_path, columns=["date"])
    if h5_scored.empty:
        return None, None
    last_scored_date = str(h5_scored["date"].max())
    penultimate_date = str(df["date"].iloc[-2])
    if penultimate_date <= last_scored_date:
        return None, None

    tail_indices = df.index[df["date"] > last_scored_date].tolist()
    end_idx = len(df) - 2
    tail_indices = [i for i in tail_indices if i <= end_idx]
    if not tail_indices:
        return None, None
    start_idx = int(tail_indices[0])

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8")) if seal_path.is_file() else {}
    req = seal.get("request") or {}
    study_is_offline = str(req.get("context_fingerprint") or "") == "offline"
    resolved_ctx = (
        (project.artifacts / ".offline-empty-context")
        if study_is_offline
        else (Path(context_dir) if context_dir is not None else lock_wave_context_snapshot(project, None))
    )
    ctx_fp = _context_fingerprint(resolved_ctx)
    mkt_sha = frame_digest(df)
    study_id = str(summary.get("study_id") or resolved_study.name)

    cache_file = resolved_study / TAIL_CACHE_FILENAME
    cache_key = {
        "study_id": study_id,
        "market_sha256": mkt_sha,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "offline": study_is_offline,
    }
    if use_cache and cache_file.is_file():
        try:
            blob = json.loads(cache_file.read_text(encoding="utf-8"))
            if blob.get("cache_key") == cache_key:
                return pd.DataFrame(blob["h1"]), pd.DataFrame(blob["h5"])
        except Exception:
            pass

    train_s = int(req.get("training_sessions") or TRAINING_SESSIONS)
    cal_s = int(req.get("calibration_sessions") or CALIBRATION_SESSIONS)
    cad_s = int(req.get("retrain_cadence") or RETRAIN_CADENCE)
    ckpts = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.is_file() else {}

    base_wave = build_wave_features(df, ordinary_control=False)
    feats = build_enriched_wave_features(df, context_dir=resolved_ctx, base_wave=base_wave)
    peer_cache = (
        None
        if study_is_offline
        else build_peer_panel_cache(df, horizons=(1, 5), context_dir=resolved_ctx)
    )

    out_frames: dict[int, pd.DataFrame] = {}
    for h in (1, 5):
        arm = str(((summary.get("horizons") or {}).get(str(h)) or {}).get("selected_wave_arm") or "nq_macro_wave")
        if ctx_fp == "offline" and arm == "nq_macro_wave":
            arm = "nq_pure_wave"
        out_frames[h] = _walk_tail_horizon(
            df,
            feats,
            h,
            arm,
            start_idx,
            end_idx,
            training_sessions=train_s,
            calibration_sessions=cal_s,
            retrain_cadence=cad_s,
            peer_cache=peer_cache,
            context_dir=resolved_ctx,
            aci_checkpoints=ckpts,
        )

    try:
        write_json(
            cache_file,
            {
                "cache_key": cache_key,
                "h1": out_frames[1].to_dict(orient="records"),
                "h5": out_frames[5].to_dict(orient="records"),
            },
        )
    except Exception:
        pass

    return out_frames[1], out_frames[5]


__all__ = ["TAIL_CACHE_FILENAME", "compute_tail_sim_predictions"]
