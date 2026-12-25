"""Command 1 orchestrator: standalone Virtual Portfolio & Profitability Workbench (`sim.html`).

Generates a single self-contained HTML artifact in ``artifacts/wave-sims/<sim_id>/sim.html``
(with ``artifacts/wave-sims/latest`` atomic symlink and cross-reference-safe pruning),
which can both be opened directly on its own and embedded inside ``wave-forecast``'s
``chart.html`` (`HTML 2`).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from typing import Any, Mapping
import uuid

import pandas as pd

from violet_nas_preview_gen.market import resolve_market_path
from violet_nas_preview_gen.project import Project, atomic_symlink

from .html_report import render_standalone_sim_html
from .paper_ledger import reconcile_and_stage_paper_portfolio
from .ports import DEFAULT_INITIAL_CAPITAL, SignalSnapshot
from .study_runner import (
    build_signal_snapshot_from_forecast_payload,
    build_signals_from_study_tables,
    resolve_study_directory,
    run_historical_simulation,
)

_AUDIT_JSON_RE = re.compile(
    r'<script[^>]+id="forecast-audit-json"[^>]*>(.*?)</script>',
    flags=re.S,
)
_SIM_ID_ATTR_RE = re.compile(r'data-sim-id="([0-9a-fA-F]{8,32})"')


def _promote_sim_symlink(parent_dir: Path, target_name: str, link_name: str = "latest") -> None:
    try:
        atomic_symlink(parent_dir, target_name, link_name=link_name)
    except OSError:
        pass


def _extract_latest_forecast_signal(
    project: Project,
    market_df: pd.DataFrame,
    effective_date: str,
) -> SignalSnapshot | None:
    """Recover the latest forecast signal from ``wave-forecasts/latest/chart.html`` when run standalone."""
    latest_chart = project.artifacts / "wave-forecasts" / "latest" / "chart.html"
    if not latest_chart.is_file():
        return None
    try:
        html_text = latest_chart.read_text(encoding="utf-8", errors="ignore")
        match = _AUDIT_JSON_RE.search(html_text)
        if match is None:
            return None
        audit_payload = json.loads(match.group(1).replace("<\\/", "</"))
        if not isinstance(audit_payload, dict):
            return None
        if str(audit_payload.get("effective_date") or "") != effective_date:
            return None
        return build_signal_snapshot_from_forecast_payload(audit_payload, market_df)
    except Exception:
        return None


def _extract_study_tail_signal(
    project: Project,
    market_df: pd.DataFrame,
    effective_date: str,
    study_dir: Path | str | None,
) -> SignalSnapshot | None:
    """Fallback signal recovery from sealed study scored tables when matching ``effective_date``."""
    resolved_study = resolve_study_directory(project, study_dir)
    if resolved_study is None:
        return None
    h1_path = resolved_study / "h1-scored.parquet"
    h5_path = resolved_study / "h5-scored.parquet"
    sum_path = resolved_study / "summary.json"
    if not (h1_path.is_file() and h5_path.is_file()):
        return None
    try:
        study_sum = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}
        signals = build_signals_from_study_tables(
            market_df,
            pd.read_parquet(h1_path),
            pd.read_parquet(h5_path),
            study_summary=study_sum,
        )
        for sig in reversed(signals):
            if sig.date == effective_date:
                return sig
    except Exception:
        return None
    return None


def prune_wave_sims(
    project: Project,
    *,
    keep: int | None = 60,
    protect_ids: set[str] | None = None,
) -> list[str]:
    """Prune old ``artifacts/wave-sims`` folders while preserving ``latest`` and forecast references."""
    if keep is None or int(keep) <= 0:
        return []
    sims_root = project.artifacts / "wave-sims"
    if not sims_root.is_dir():
        return []

    protected: set[str] = set(protect_ids or ())
    latest_link = sims_root / "latest"
    if latest_link.is_symlink():
        try:
            protected.add(latest_link.resolve().name)
        except OSError:
            pass

    wf_root = project.artifacts / "wave-forecasts"
    if wf_root.is_dir():
        for entry in wf_root.iterdir():
            if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
                continue
            fhtml = entry / "chart.html"
            if fhtml.is_file():
                try:
                    head_chunk = fhtml.read_text(encoding="utf-8", errors="ignore")
                    for m in _SIM_ID_ATTR_RE.finditer(head_chunk):
                        sid = m.group(1).strip()
                        if sid:
                            protected.add(sid)
                except Exception:
                    pass

    candidates: list[tuple[float, Path]] = []
    for entry in sims_root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            shtml = entry / "sim.html"
            mtime = shtml.stat().st_mtime if shtml.is_file() else entry.stat().st_mtime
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


def generate_sim_workbench(
    project: Project,
    market_df: pd.DataFrame | None = None,
    *,
    as_of: str = "latest",
    study_dir: Path | str | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    forecast_payload: Mapping[str, Any] | None = None,
    extra_h1_scored: pd.DataFrame | None = None,
    extra_h5_scored: pd.DataFrame | None = None,
    include_historical_sim: bool = True,
    use_cache: bool = True,
    allow_persist_ledger: bool | None = None,
    promote_latest: bool | None = None,
    retain_sims: int | None = 60,
) -> dict[str, Any]:
    """Execute Command 1: run profitability simulation, reconcile virtual account, and write `sim.html`."""
    has_override = market_df is not None
    if market_df is None:
        full_market = pd.read_parquet(resolve_market_path(project)).reset_index(drop=True)
    else:
        full_market = market_df.reset_index(drop=True)
    if full_market.empty:
        raise ValueError("Empty market dataframe for simulation workbench")

    if as_of != "latest":
        market = full_market[full_market["date"] <= str(as_of)].reset_index(drop=True)
        if market.empty:
            raise ValueError(f"No market sessions on or before as_of={as_of!r}")
    else:
        market = full_market

    effective_date = str(market["date"].iloc[-1])
    anchor_close = float(market["close"].iloc[-1])
    contract = str(market["contract"].iloc[-1]) if "contract" in market.columns else "NQ1!"

    sim_summary = (
        run_historical_simulation(
            project,
            market,
            study_dir=study_dir,
            initial_capital=initial_capital,
            extra_h1_scored=extra_h1_scored,
            extra_h5_scored=extra_h5_scored,
            use_cache=use_cache,
        )
        if include_historical_sim
        else None
    )

    if forecast_payload is not None:
        current_signal: SignalSnapshot | None = build_signal_snapshot_from_forecast_payload(
            forecast_payload, market
        )
    else:
        current_signal = _extract_latest_forecast_signal(project, market, effective_date)
        if current_signal is None:
            current_signal = _extract_study_tail_signal(project, market, effective_date, study_dir)

    do_persist = (
        bool(as_of == "latest" and not has_override and current_signal is not None)
        if allow_persist_ledger is None
        else bool(allow_persist_ledger)
    )
    paper_portfolio = reconcile_and_stage_paper_portfolio(
        project,
        market,
        current_signal,
        allow_persist=do_persist,
        initial_capital=initial_capital,
    )

    sim_id = uuid.uuid4().hex[:16]
    sim_out_dir = project.artifacts / "wave-sims" / sim_id
    sim_out_dir.mkdir(parents=True, exist_ok=True)
    sim_html_path = sim_out_dir / "sim.html"

    sim_html = render_standalone_sim_html(
        sim_summary,
        paper_portfolio,
        effective_date=effective_date,
        anchor_close=anchor_close,
        contract=contract,
        sim_id=sim_id,
    )
    sim_html_path.write_text(sim_html, encoding="utf-8")

    do_promote = (
        bool(as_of == "latest" and not has_override)
        if promote_latest is None
        else bool(promote_latest)
    )
    if do_promote:
        _promote_sim_symlink(project.artifacts / "wave-sims", sim_id)
    prune_wave_sims(project, keep=retain_sims, protect_ids={sim_id})

    return {
        "sim_id": sim_id,
        "effective_date": effective_date,
        "anchor_close": anchor_close,
        "contract": contract,
        "output_dir": str(sim_out_dir),
        "sim_html_path": str(sim_html_path),
        "sim_html": sim_html,
        "simulation_summary": sim_summary,
        "paper_portfolio": paper_portfolio,
    }


__all__ = [
    "generate_sim_workbench",
    "prune_wave_sims",
]
