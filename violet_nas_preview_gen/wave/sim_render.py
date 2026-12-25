"""Compatibility facade bridging standalone `sim.html_report` into `wave.render`."""

from __future__ import annotations

from typing import Any

from violet_nas_preview_gen.sim.html_report import (
    SIM_EMBED_HOST_CSS,
    SIM_EMBED_PARENT_RESIZE_JS,
    SIM_STANDALONE_PAGE_CSS,
    SIM_WORKBENCH_CSS,
    SIM_WORKBENCH_JS,
    compact_sim_summary_for_audit,
    format_sim_terminal_line,
    render_embedded_sim_iframe_host,
    render_sim_header_pill,
    render_sim_workbench_section,
    render_standalone_sim_html,
)


def build_embedded_sim_blocks(
    payload: dict[str, Any],
    anchor_close: float,
    embedded_sim_html: str | None = None,
) -> tuple[str, str]:
    """Return `(sim_pill_html, sim_workbench_iframe_host_html)` for `HTML 2` (`chart.html`)."""
    sim_sum, paper_port = payload.get("simulation_summary"), payload.get("paper_portfolio")
    pill_html = render_sim_header_pill(sim_sum, paper_port)
    sim_id = str(payload.get("sim_id") or "")
    resolved_html = embedded_sim_html or (
        render_standalone_sim_html(
            sim_sum,
            paper_port,
            effective_date=str(payload.get("effective_date") or ""),
            anchor_close=anchor_close,
            contract=str(payload.get("contract") or "NQ1!"),
            sim_id=sim_id,
        )
        if (sim_sum is not None or paper_port is not None)
        else ""
    )
    return pill_html, render_embedded_sim_iframe_host(resolved_html, sim_id=sim_id)


__all__ = [
    "SIM_EMBED_HOST_CSS",
    "SIM_EMBED_PARENT_RESIZE_JS",
    "SIM_STANDALONE_PAGE_CSS",
    "SIM_WORKBENCH_CSS",
    "SIM_WORKBENCH_JS",
    "build_embedded_sim_blocks",
    "compact_sim_summary_for_audit",
    "format_sim_terminal_line",
    "render_embedded_sim_iframe_host",
    "render_sim_header_pill",
    "render_sim_workbench_section",
    "render_standalone_sim_html",
]
