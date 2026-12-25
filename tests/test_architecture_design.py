"""AST-enforced layered architecture boundaries, cohesive module budgets, and facade parity tests."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from violet_nas_preview_gen import cli, market, project, tradingview, wave
from violet_nas_preview_gen.providers import transport
from violet_nas_preview_gen.wave import (
    artifacts,
    backtest,
    constants,
    forecast,
    playbook,
    policy,
    render,
    scoring,
    svg_chart,
)

PKG_ROOT = Path(project.ROOT) / "violet_nas_preview_gen"


def _iter_imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    rel_parts = py_file.relative_to(PKG_ROOT).parts
    pkg_parts = rel_parts[:-1]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_len = len(pkg_parts) - (node.level - 1)
                prefix = ".".join(("violet_nas_preview_gen", *pkg_parts[: max(0, base_len)]))
                target = f"{prefix}.{node.module}" if node.module else prefix
                found.add(target)
                for alias in node.names:
                    found.add(f"{target}.{alias.name}")
            elif node.module:
                found.add(node.module)
                for alias in node.names:
                    found.add(f"{node.module}.{alias.name}")
    return found


def test_no_library_module_imports_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    violations: list[str] = []
    for py_file in sorted(PKG_ROOT.rglob("*.py")):
        rel = py_file.relative_to(PKG_ROOT).as_posix()
        if rel in {"__main__.py", "cli.py"}:
            continue
        imported = _iter_imported_modules(py_file)
        bad = sorted(
            m
            for m in imported
            if m == "cli" or m == "violet_nas_preview_gen.cli" or m.startswith("violet_nas_preview_gen.cli.")
        )
        if bad:
            violations.append(f"{rel}: {bad}")
    assert violations == [], f"Library modules must not import cli: {violations}"

    # market.resolve_market_path still honors legacy monkeypatch.setattr(cli, 'load_market', ...)
    sentinel = tmp_path / "custom.parquet"
    monkeypatch.setattr(cli, "load_market", lambda _proj: sentinel)
    assert market.resolve_market_path(project.Project(tmp_path)) == sentinel


def test_domain_and_provider_layers_never_import_ui_renderers() -> None:
    forbidden_ui = {
        "violet_nas_preview_gen.wave.render",
        "violet_nas_preview_gen.wave.svg_chart",
        "violet_nas_preview_gen.wave.html_assets",
    }
    checked_files: list[Path] = sorted((PKG_ROOT / "providers").glob("*.py"))
    for name in (
        "constants.py",
        "swings.py",
        "rules.py",
        "parser.py",
        "features.py",
        "nq_arms.py",
        "policy.py",
        "playbook.py",
        "artifacts.py",
        "scoring.py",
        "backtest.py",
        "ledger.py",
    ):
        checked_files.append(PKG_ROOT / "wave" / name)

    ui_violations: list[str] = []
    for py_file in checked_files:
        imported = _iter_imported_modules(py_file)
        bad = sorted(m for m in imported if any(m == ui or m.startswith(f"{ui}.") for ui in forbidden_ui))
        if bad:
            ui_violations.append(f"{py_file.relative_to(PKG_ROOT).as_posix()}: {bad}")
    assert ui_violations == [], f"Domain/provider modules must not import UI renderers: {ui_violations}"

    transport_imports = _iter_imported_modules(PKG_ROOT / "providers" / "transport.py")
    forbidden_transport_deps = (
        "violet_nas_preview_gen.tradingview",
        "violet_nas_preview_gen.nq_context",
        "violet_nas_preview_gen.market",
        "violet_nas_preview_gen.wave",
        "violet_nas_preview_gen.cli",
    )
    bad_transport = sorted(
        m for m in transport_imports if any(m == d or m.startswith(f"{d}.") for d in forbidden_transport_deps)
    )
    assert bad_transport == [], f"providers/transport.py must stay pure: {bad_transport}"


def test_god_modules_decomposed_within_cohesive_line_budgets() -> None:
    budgets: dict[str, int] = {
        "wave/render.py": 920,
        "wave/forecast.py": 700,
        "wave/policy.py": 450,
        "wave/playbook.py": 600,
        "wave/artifacts.py": 400,
        "wave/scoring.py": 600,
        "wave/svg_chart.py": 750,
        "wave/html_assets.py": 750,
        "wave/sim_render.py": 100,
        "sim/workbench.py": 350,
        "providers/transport.py": 300,
        "tradingview.py": 250,
        "wave/backtest.py": 1850,
    }
    overages: list[str] = []
    for rel, max_lines in budgets.items():
        actual = len((PKG_ROOT / rel).read_text(encoding="utf-8").splitlines())
        if actual >= max_lines:
            overages.append(f"{rel}: {actual} >= {max_lines}")
    assert overages == [], f"Module line budget exceeded: {overages}"


def test_facade_reexports_and_wave_code_digest_coverage() -> None:
    assert cli.load_market is market.load_continuous_market
    assert tradingview.open_tradingview_websocket is transport.open_tradingview_websocket
    assert tradingview.resolve_proxy_config is transport.resolve_proxy_config
    assert tradingview.urlopen_with_proxy is transport.urlopen_with_proxy

    assert wave.build_horizon_execution_guidance is policy.build_horizon_execution_guidance
    assert wave.prune_wave_forecasts is artifacts.prune_wave_forecasts
    assert wave.prune_wave_studies is artifacts.prune_wave_studies

    assert render.build_horizon_execution_guidance is policy.build_horizon_execution_guidance
    assert render._build_svg_panel is svg_chart._build_svg_panel
    assert render._layout_right_labels is svg_chart._layout_right_labels

    assert backtest.ARMS is constants.ARMS
    assert backtest._score_arm is scoring._score_arm
    assert backtest.compute_event_stats is scoring.compute_event_stats
    assert backtest.render_backtest_markdown is scoring.render_backtest_markdown
    assert backtest.prune_wave_studies is artifacts.prune_wave_studies
    assert backtest._context_fingerprint is artifacts._context_fingerprint

    assert forecast.PHASE_ZH is constants.PHASE_ZH
    assert forecast._build_strategy_playbooks is playbook._build_strategy_playbooks
    assert forecast._historical_analogs is playbook._historical_analogs
    assert forecast.prune_wave_forecasts is artifacts.prune_wave_forecasts

    for rel in ("constants.py", "policy.py", "playbook.py", "artifacts.py", "scoring.py", "backtest.py", "forecast.py"):
        assert rel in backtest._MODEL_FILES
    assert "providers/transport.py" in backtest._PARENT_MODEL_FILES


def test_hexagonal_sim_package_isolation_and_stance_parity() -> None:
    from violet_nas_preview_gen import sim

    # 1. sim/*.py must NEVER import wave.* or cli
    sim_violations: list[str] = []
    for py_file in sorted((PKG_ROOT / "sim").glob("*.py")):
        imported = _iter_imported_modules(py_file)
        bad = sorted(
            m
            for m in imported
            if m == "violet_nas_preview_gen.wave"
            or m.startswith("violet_nas_preview_gen.wave.")
            or m == "violet_nas_preview_gen.cli"
            or m.startswith("violet_nas_preview_gen.cli.")
        )
        if bad:
            sim_violations.append(f"{py_file.relative_to(PKG_ROOT).as_posix()}: {bad}")
    assert sim_violations == [], f"sim/ must remain 100% decoupled from wave/ and cli: {sim_violations}"

    # 2. Pure sim domain modules must NEVER import sim.html_report or sim.workbench
    pure_sim_files = ("ports.py", "policies.py", "execution.py", "metrics.py", "paper_ledger.py", "study_runner.py")
    sim_ui_violations: list[str] = []
    for fname in pure_sim_files:
        imported = _iter_imported_modules(PKG_ROOT / "sim" / fname)
        bad = sorted(
            m
            for m in imported
            if m in {"violet_nas_preview_gen.sim.html_report", "violet_nas_preview_gen.sim.workbench"}
            or m.startswith("violet_nas_preview_gen.sim.html_report.")
            or m.startswith("violet_nas_preview_gen.sim.workbench.")
        )
        if bad:
            sim_ui_violations.append(f"sim/{fname}: {bad}")
    assert sim_ui_violations == [], f"Pure sim domain modules must not import sim UI/workbench: {sim_ui_violations}"

    # 3. Core wave prediction/backtest modules must NEVER import sim/
    # (Only top-level orchestrators wave/forecast.py and wave/sim_render.py may bridge sim/)
    wave_prediction_files = (
        "constants.py",
        "swings.py",
        "rules.py",
        "parser.py",
        "features.py",
        "nq_arms.py",
        "policy.py",
        "playbook.py",
        "artifacts.py",
        "scoring.py",
        "backtest.py",
        "ledger.py",
        "svg_chart.py",
        "html_assets.py",
    )
    wave_violations: list[str] = []
    for fname in wave_prediction_files:
        py_file = PKG_ROOT / "wave" / fname
        imported = _iter_imported_modules(py_file)
        bad = sorted(
            m
            for m in imported
            if m == "violet_nas_preview_gen.sim" or m.startswith("violet_nas_preview_gen.sim.")
        )
        if bad:
            wave_violations.append(f"wave/{fname}: {bad}")
    assert wave_violations == [], f"Wave prediction modules must never import sim/: {wave_violations}"

    # 3. Verify exact 1:1 stance_code parity between sim.derive_card_stance_code and wave.policy
    for p_up in (0.38, 0.45, 0.49, 0.51, 0.55, 0.61):
        for act in (None, "act_long", "act_short", "hedge_downside_risk", "abstain"):
            for rank in (None, "top30", "mid40"):
                for p_br in (0.08, 0.22, 0.36):
                    for h1_br in (0.10, 0.35):
                        for conflict in (False, True):
                            for dev_q in (True, False):
                                item = {
                                    "horizon": 5,
                                    "p_up": p_up,
                                    "selective_action": act,
                                    "meta_rank_tier": rank,
                                    "p_downside_breach": p_br,
                                    "barrier_moderate_threshold": 0.15,
                                    "barrier_elevated_threshold": 0.30,
                                    "direction_median_conflict": conflict,
                                    "dev_qualified": dev_q,
                                    "q10_price": 27500.0,
                                    "q90_price": 28800.0,
                                    "path_low_q20_price": 27100.0,
                                }
                                h1_item = {
                                    "p_downside_breach": h1_br,
                                    "barrier_moderate_threshold": 0.15,
                                    "barrier_elevated_threshold": 0.30,
                                }
                                expected = policy.build_horizon_execution_guidance(
                                    item, h1_item=h1_item, radar_stage=1, is_month=False
                                )["stance_code"]
                                actual = sim.derive_card_stance_code(
                                    p_up=p_up,
                                    selective_action=act,
                                    meta_rank_tier=rank,
                                    p_breach=p_br,
                                    moderate_thr=0.15,
                                    elevated_thr=0.30,
                                    h1_p_breach=h1_br,
                                    h1_moderate_thr=0.15,
                                    h1_elevated_thr=0.30,
                                    dev_qualified=dev_q,
                                    holdout_verified=None,
                                    conflict=conflict,
                                    radar_stage=1,
                                    is_month=False,
                                )
                                assert actual == expected
