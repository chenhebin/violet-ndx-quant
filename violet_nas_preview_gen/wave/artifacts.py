"""Wave artifact storage: context fingerprinting, sealed cache reuse, atomic symlinks, and pruning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any

import pandas as pd

from violet_nas_preview_gen.project import Project, atomic_symlink, digest, frame_digest, now, write_json

from ..nq_context import (
    DEALER_FLOW_FILENAMES,
    INTRADAY_SUMMARY_FILENAMES,
    TV_SYMBOLS,
    _CSV_SERIES_SPECS,
    _TV_SERIES_SPECS,
    _resolve_file,
)
from .constants import SEED


def _context_fingerprint(context_dir: Path | str | None) -> str:
    from ..nq_context import _AUX_CSV_SERIES_SPECS

    seen: set[str] = set()
    filenames: list[str] = []
    for _, fname, *_ in (*_CSV_SERIES_SPECS, *_AUX_CSV_SERIES_SPECS, *_TV_SERIES_SPECS):
        if fname not in seen:
            seen.add(fname)
            filenames.append(fname)
    for fname in (*TV_SYMBOLS.keys(), *INTRADAY_SUMMARY_FILENAMES, *DEALER_FLOW_FILENAMES):
        if fname not in seen:
            seen.add(fname)
            filenames.append(fname)

    entries: list[str] = []
    for fname in filenames:
        path = _resolve_file(fname, context_dir=context_dir)
        if path is not None:
            entries.append(f"{fname}:{hashlib.sha256(path.read_bytes()).hexdigest()}")
    if not entries:
        return "offline"
    return hashlib.sha256("|".join(entries).encode("utf-8")).hexdigest()[:16]


def _promote_wave_symlink(parent_dir: Path, target_name: str, link_name: str = "latest") -> None:
    """Atomically point ``parent_dir / link_name`` at relative directory ``target_name``."""
    try:
        atomic_symlink(parent_dir, target_name, link_name=link_name)
    except OSError:
        pass


def _verify_cached_study(
    directory: Path, expected_request: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    seal_path = directory / "seal.json"
    if not seal_path.exists():
        return None
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("request") != expected_request:
        return None
    for name, expected_sha in seal.get("files", {}).items():
        path = directory / name
        if not path.exists() or digest(path) != expected_sha:
            raise ValueError(f"Sealed wave backtest artifact tampered or missing: {name}")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    events = json.loads((directory / "event-stats.json").read_text(encoding="utf-8"))
    ckpt_path = directory / "aci-checkpoints.json"
    aci_checkpoints = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    return summary, events, aci_checkpoints


def _try_reuse_latest_epoch_study(
    project: Project,
    df: pd.DataFrame,
    *,
    code_hash: str,
    ctx_fp: str,
    horizons: tuple[int, ...],
    training_sessions: int,
    calibration_sessions: int,
    retrain_cadence: int,
    holdout_sessions: int,
    dev_first: int,
) -> dict[str, Any] | None:
    """Reuse ``wave-studies/latest`` when still inside the same 21-day retrain epoch."""
    latest_link = project.artifacts / "wave-studies" / "latest"
    if not latest_link.exists():
        return None
    try:
        latest_dir = latest_link.resolve()
    except OSError:
        return None

    seal_path = latest_dir / "seal.json"
    summary_path = latest_dir / "summary.json"
    events_path = latest_dir / "event-stats.json"
    ckpt_path = latest_dir / "aci-checkpoints.json"
    if not (seal_path.is_file() and summary_path.is_file() and events_path.is_file() and ckpt_path.is_file()):
        return None

    try:
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        for name, expected_sha in (seal.get("files") or {}).items():
            fpath = latest_dir / name
            if not fpath.is_file() or digest(fpath) != expected_sha:
                return None

        req = seal.get("request") or {}
        if (
            req.get("wave_code_sha256") != code_hash
            or req.get("horizons") != list(horizons)
            or int(req.get("training_sessions", -1)) != int(training_sessions)
            or int(req.get("calibration_sessions", -1)) != int(calibration_sessions)
            or int(req.get("retrain_cadence", -1)) != int(retrain_cadence)
            or int(req.get("holdout_sessions", -1)) != int(holdout_sessions)
            or int(req.get("seed", -1)) != int(SEED)
            or (str(req.get("context_fingerprint")) == "offline") != (str(ctx_fp) == "offline")
        ):
            return None

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        events = json.loads(events_path.read_text(encoding="utf-8"))
        aci_checkpoints = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if not (isinstance(aci_checkpoints, dict) and bool(aci_checkpoints)):
        return None

    sealed_rows = int(summary.get("rows") or 0)
    if not (0 < sealed_rows <= len(df)):
        return None
    new_sessions = len(df) - sealed_rows
    if not (0 <= new_sessions < int(retrain_cadence)):
        return None

    prev_idx = sealed_rows - 1
    curr_idx = len(df) - 1
    if prev_idx < dev_first or curr_idx < dev_first:
        return None
    prev_epoch = (prev_idx - dev_first) // int(retrain_cadence)
    curr_epoch = (curr_idx - dev_first) // int(retrain_cadence)
    if curr_epoch != prev_epoch:
        return None

    prefix_sha = seal.get("prefix_frame_sha256")
    if prefix_sha:
        if frame_digest(df.iloc[:sealed_rows]) != str(prefix_sha):
            return None
    else:
        if (
            str(df["date"].iloc[0]) != str(summary.get("data_start"))
            or str(df["date"].iloc[sealed_rows - 1]) != str(summary.get("data_end"))
        ):
            return None

    return {
        "study_id": str(summary.get("study_id") or latest_dir.name),
        "directory": str(latest_dir),
        "report_path": str(latest_dir / "report.md"),
        "cached": True,
        "reused_epoch_study": bool(new_sessions > 0),
        "study_lag_sessions": int(new_sessions),
        "summary": summary,
        "event_stats": events,
        "aci_checkpoints": aci_checkpoints,
    }


def seal_wave_study(
    directory: Path,
    *,
    request: dict[str, Any],
    df: pd.DataFrame,
    summary: dict[str, Any],
    event_stats: dict[str, Any],
    aci_checkpoints: dict[str, Any],
    scored_tables: dict[int, pd.DataFrame],
    horizons: tuple[int, ...],
    report_text: str,
) -> None:
    """Persist and SHA-256 seal a completed wave backtest study directory."""
    directory.mkdir(parents=True, exist_ok=True)
    sealed_files: list[str] = ["summary.json", "event-stats.json", "aci-checkpoints.json", "report.md"]
    write_json(directory / "summary.json", summary)
    write_json(directory / "event-stats.json", {str(h): event_stats[str(h)] for h in horizons})
    write_json(directory / "aci-checkpoints.json", aci_checkpoints)
    for h in horizons:
        fname = f"h{h}-scored.parquet"
        scored_tables[h].to_parquet(directory / fname, index=False)
        sealed_files.append(fname)
    (directory / "report.md").write_text(report_text, encoding="utf-8")

    write_json(
        directory / "seal.json",
        {
            "sealed_at": now(),
            "request": request,
            "prefix_frame_sha256": frame_digest(df),
            "files": {name: digest(directory / name) for name in sealed_files},
        },
    )


def prune_wave_studies(
    project: Project,
    *,
    keep: int | None = 20,
    protect_ids: set[str] | None = None,
) -> list[str]:
    """Prune old ``artifacts/wave-studies`` folders while protecting ``latest`` and forecast references."""
    if keep is None or int(keep) <= 0:
        return []
    studies_root = project.artifacts / "wave-studies"
    if not studies_root.is_dir():
        return []

    protected: set[str] = set(protect_ids or ())
    latest_link = studies_root / "latest"
    if latest_link.is_symlink():
        try:
            protected.add(latest_link.resolve().name)
        except OSError:
            pass

    wf_root = project.artifacts / "wave-forecasts"
    if wf_root.is_dir():
        study_attr_re = re.compile(r'data-backtest-study-id="([^"]+)"')
        for entry in wf_root.iterdir():
            if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
                continue
            fjson = entry / "forecast.json"
            if fjson.is_file():
                try:
                    fdata = json.loads(fjson.read_text(encoding="utf-8"))
                    bs = fdata.get("backtest_summary")
                    if isinstance(bs, dict) and bs.get("study_id"):
                        protected.add(str(bs["study_id"]))
                    brp = fdata.get("backtest_report_path")
                    if brp:
                        protected.add(Path(str(brp)).parent.name)
                except Exception:
                    pass
            fhtml = entry / "chart.html"
            if fhtml.is_file():
                try:
                    htext = fhtml.read_text(encoding="utf-8", errors="ignore")
                    for m in study_attr_re.finditer(htext):
                        sid = m.group(1).strip()
                        if sid:
                            protected.add(sid)
                except Exception:
                    pass

    candidates: list[tuple[float, Path]] = []
    for entry in studies_root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            mtime = (entry / "seal.json").stat().st_mtime if (entry / "seal.json").is_file() else entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        candidates.append((mtime, entry))

    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    kept_names = {entry.name for _m, entry in candidates[: int(keep)]} | protected
    pruned: list[str] = []
    for _m, entry in candidates:
        if entry.name not in kept_names:
            shutil.rmtree(entry, ignore_errors=True)
            pruned.append(entry.name)
    return sorted(pruned)


def prune_wave_forecasts(
    project: Project,
    *,
    keep: int | None = 60,
    protect_ids: set[str] | None = None,
) -> list[str]:
    """Prune old ``artifacts/wave-forecasts`` folders while preserving ``latest`` and ``keep`` newest runs."""
    if keep is None or int(keep) <= 0:
        return []
    wf_root = project.artifacts / "wave-forecasts"
    if not wf_root.is_dir():
        return []

    protected: set[str] = set(protect_ids or ())
    latest_link = wf_root / "latest"
    if latest_link.is_symlink():
        try:
            protected.add(latest_link.resolve().name)
        except OSError:
            pass

    candidates: list[tuple[float, Path]] = []
    for entry in wf_root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            if (entry / "chart.html").is_file():
                mtime = (entry / "chart.html").stat().st_mtime
            elif (entry / "seal.json").is_file():
                mtime = (entry / "seal.json").stat().st_mtime
            else:
                mtime = entry.stat().st_mtime
        except OSError:
            mtime = 0.0
        candidates.append((mtime, entry))

    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    kept_names = {entry.name for _m, entry in candidates[: int(keep)]} | protected
    pruned: list[str] = []
    for _m, entry in candidates:
        if entry.name not in kept_names:
            shutil.rmtree(entry, ignore_errors=True)
            pruned.append(entry.name)
    return sorted(pruned)


__all__ = [
    "_context_fingerprint",
    "_promote_wave_symlink",
    "_try_reuse_latest_epoch_study",
    "_verify_cached_study",
    "prune_wave_forecasts",
    "prune_wave_studies",
    "seal_wave_study",
]
