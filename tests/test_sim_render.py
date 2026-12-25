"""Unit tests for the offline Inspira UI Profitability & Virtual Paper Portfolio Workbench renderer."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from violet_nas_preview_gen.wave.sim_render import (
    SIM_WORKBENCH_CSS,
    SIM_WORKBENCH_JS,
    render_sim_header_pill,
    render_sim_workbench_section,
)


def _build_split_fixture(
    *,
    start_date: str = "2024-04-01",
    end_date: str = "2026-04-01",
    sessions: int = 504,
    cost_mult: float = 1.0,
    futures_scale: float = 1.0,
) -> dict[str, Any]:
    dates = [
        "2024-04-01",
        "2024-08-05",
        "2024-12-20",
        "2025-04-08",
        "2025-09-15",
        "2026-04-01",
    ]
    drag = 0.004 * cost_mult
    a_ret = (0.412 - drag) * futures_scale
    b_ret = (0.335 - drag * 1.4) * futures_scale
    c_ret = (0.281 - drag * 0.9) * futures_scale
    bh_ret = (0.365 - drag * 0.25) * futures_scale

    def _strat_block(
        ret: float,
        cagr: float,
        act_cagr: float,
        sharpe: float,
        sortino: float,
        mdd: float,
        calmar: float,
        uw_days: int,
        turnover: float,
        costs: float,
        pf: float,
        wr: float,
        stops: int,
        gaps: int,
        mcaps: int,
        exp: float,
    ) -> dict[str, Any]:
        eq = 100_000.0 * (1.0 + ret)
        return {
            "ending_equity_usd": round(eq, 2),
            "net_profit_usd": round(eq - 100_000.0, 2),
            "total_return": round(ret, 4),
            "cagr": round(cagr, 4),
            "active_cagr_vs_bh": round(act_cagr, 4),
            "sharpe": round(sharpe, 3),
            "sortino": round(sortino, 3),
            "max_drawdown": round(mdd, 4),
            "calmar": round(calmar, 3),
            "max_underwater_days": uw_days,
            "annual_turnover": round(turnover, 2),
            "total_costs_usd": round(costs * cost_mult, 2),
            "cost_drag_pct": round((costs * cost_mult) / 100_000.0, 5),
            "profit_factor": round(pf, 2),
            "win_rate": round(wr, 3),
            "stop_triggers": stops,
            "gap_stops": gaps,
            "margin_caps": mcaps,
            "avg_exposure": round(exp, 3),
        }

    return {
        "start_date": start_date,
        "end_date": end_date,
        "sessions": sessions,
        "strategies": {
            "long_only_risk_managed": _strat_block(
                a_ret, 0.188, 0.021, 1.42, 2.08, -0.094, 2.00, 38, 4.6, 842.0, 1.68, 0.578, 3, 1, 0, 0.78
            ),
            "vol_target_cta": _strat_block(
                b_ret, 0.155, -0.012, 1.24, 1.79, -0.112, 1.38, 52, 6.9, 1290.0, 1.51, 0.541, 4, 1, 1, 0.65
            ),
            "card_discipline": _strat_block(
                c_ret, 0.131, -0.036, 1.11, 1.54, -0.128, 1.02, 64, 3.8, 690.0, 1.43, 0.552, 2, 0, 0, 0.61
            ),
            "benchmark_bh": _strat_block(
                bh_ret, 0.167, 0.0, 1.05, 1.44, -0.218, 0.77, 94, 0.4, 195.0, 1.35, 0.548, 0, 0, 0, 1.0
            ),
        },
        "curves": {
            "dates": dates,
            "strategies": {
                "long_only_risk_managed": {
                    "equity": [100_000.0, 108_400.0, 121_200.0, 114_800.0, 129_500.0, round(100_000.0 * (1.0 + a_ret), 2)],
                    "drawdown": [0.0, -0.021, 0.0, -0.094, -0.012, 0.0],
                    "exposure": [0.8, 0.5, 1.0, 0.4, 0.9, 0.85],
                },
                "vol_target_cta": {
                    "equity": [100_000.0, 105_200.0, 117_000.0, 110_400.0, 123_100.0, round(100_000.0 * (1.0 + b_ret), 2)],
                    "drawdown": [0.0, -0.035, 0.0, -0.112, -0.025, 0.0],
                    "exposure": [0.7, 0.2, 0.85, -0.25, 0.8, 0.75],
                },
                "card_discipline": {
                    "equity": [100_000.0, 104_100.0, 114_500.0, 106_800.0, 119_200.0, round(100_000.0 * (1.0 + c_ret), 2)],
                    "drawdown": [0.0, -0.042, 0.0, -0.128, -0.031, 0.0],
                    "exposure": [0.6, 0.5, 1.0, 0.3, 0.7, 0.6],
                },
                "benchmark_bh": {
                    "equity": [100_000.0, 103_900.0, 122_500.0, 99_800.0, 124_600.0, round(100_000.0 * (1.0 + bh_ret), 2)],
                    "drawdown": [0.0, -0.085, 0.0, -0.218, -0.040, 0.0],
                    "exposure": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                },
            },
        },
        "yearly": [
            {
                "year": "2022",
                "sessions": 251,
                "is_regime_focus": True,
                "strategies": {
                    "long_only_risk_managed": {"return": -0.082, "max_drawdown": -0.145, "sharpe": -0.42},
                    "vol_target_cta": {"return": 0.045, "max_drawdown": -0.108, "sharpe": 0.31},
                    "card_discipline": {"return": -0.124, "max_drawdown": -0.179, "sharpe": -0.68},
                    "benchmark_bh": {"return": -0.326, "max_drawdown": -0.352, "sharpe": -1.18},
                },
            },
            {
                "year": "2025",
                "sessions": 252,
                "is_regime_focus": True,
                "strategies": {
                    "long_only_risk_managed": {"return": 0.246, "max_drawdown": -0.094, "sharpe": 1.48},
                    "vol_target_cta": {"return": 0.198, "max_drawdown": -0.112, "sharpe": 1.29},
                    "card_discipline": {"return": 0.165, "max_drawdown": -0.128, "sharpe": 1.12},
                    "benchmark_bh": {"return": 0.201, "max_drawdown": -0.218, "sharpe": 0.98},
                },
            },
            {
                "year": "2026",
                "sessions": 62,
                "is_regime_focus": True,
                "strategies": {
                    "long_only_risk_managed": {"return": 0.072, "max_drawdown": -0.041, "sharpe": 1.62},
                    "vol_target_cta": {"return": 0.054, "max_drawdown": -0.049, "sharpe": 1.22},
                    "card_discipline": {"return": 0.048, "max_drawdown": -0.052, "sharpe": 1.05},
                    "benchmark_bh": {"return": 0.059, "max_drawdown": -0.086, "sharpe": 0.89},
                },
            },
        ],
    }


def _make_sim_summary_fixture() -> dict[str, Any]:
    def _profile_payload(key: str, label_zh: str, futures_scale: float) -> dict[str, Any]:
        return {
            "profile": {"key": key, "label_zh": label_zh},
            "by_cost": {
                cost: {
                    "splits": {
                        "holdout": _build_split_fixture(
                            start_date="2024-04-01", end_date="2026-04-01", sessions=504, cost_mult=float(cost), futures_scale=futures_scale
                        ),
                        "development": _build_split_fixture(
                            start_date="2006-04-01", end_date="2024-03-31", sessions=4520, cost_mult=float(cost), futures_scale=futures_scale
                        ),
                        "full": _build_split_fixture(
                            start_date="2006-04-01", end_date="2026-04-01", sessions=5024, cost_mult=float(cost), futures_scale=futures_scale
                        ),
                    }
                }
                for cost in ("1.0", "2.0", "3.0")
            },
        }

    return {
        "schema": "violet-nas-sim-v1",
        "initial_capital_usd": 100_000.0,
        "study_id": "study-20260401",
        "data_start": "2006-04-01",
        "data_end": "2026-04-01",
        "dev_sessions": 4520,
        "holdout_sessions": 504,
        "featured_strategy_id": "long_only_risk_managed",
        "strategy_order": [
            "long_only_risk_managed",
            "vol_target_cta",
            "card_discipline",
            "benchmark_bh",
        ],
        "strategy_meta": {
            "long_only_risk_managed": {
                "label_zh": "策略 A · 顺势防雷多头 ★",
                "short_zh": "策略A·顺势防雷",
                "featured": True,
                "color": "#34d399",
                "description_zh": "顺势防雷多头策略",
            },
            "vol_target_cta": {
                "label_zh": "策略 B · 波动率目标 CTA",
                "short_zh": "策略B·波动率CTA",
                "featured": False,
                "color": "#38bdf8",
                "description_zh": "波动率目标 CTA 策略",
            },
            "card_discipline": {
                "label_zh": "策略 C · 卡片档位纪律",
                "short_zh": "策略C·卡片纪律",
                "featured": False,
                "color": "#fbbf24",
                "description_zh": "卡片档位纪律策略",
            },
            "benchmark_bh": {
                "label_zh": "基准 · 1x 买入持有",
                "short_zh": "基准·买入持有",
                "featured": False,
                "color": "#94a3b8",
                "description_zh": "买入持有基准",
            },
        },
        "profiles": {
            "qqq_1x": _profile_payload("qqq_1x", "归一化 1x 净值 ($100k)", 1.0),
            "mnq_futures": _profile_payload("mnq_futures", "MNQ 微型期货 ($2/点)", 0.94),
        },
    }


def _make_paper_portfolio_fixture(*, settled_count: int = 3, inject_breakout: bool = False) -> dict[str, Any]:
    reason_base = "1周顺势看涨概率 64%，1日未触发高危破位警报，按 80% 仓位顺势持有。"
    if inject_breakout:
        reason_base += " </script><script>alert('xss')</script> <!-- comment -->"

    if settled_count <= 0:
        qqq_curves = {"dates": [], "equity": [], "drawdown": [], "benchmark_equity": []}
        mnq_curves = {"dates": [], "equity": [], "drawdown": [], "benchmark_equity": []}
        qqq_fills: list[dict[str, Any]] = []
        mnq_fills: list[dict[str, Any]] = []
        eq_q, pnl_q, ret_q = 100_000.0, 0.0, 0.0
        eq_m, pnl_m, ret_m = 100_000.0, 0.0, 0.0
    else:
        dates = [f"2026-03-{25 + i:02d}" for i in range(settled_count)]
        eq_seq = [100_000.0 + 413.67 * (i + 1) for i in range(settled_count)]
        bh_seq = [100_000.0 + 290.0 * (i + 1) for i in range(settled_count)]
        dd_seq = [0.0 if i != 1 else -0.0042 for i in range(settled_count)]
        qqq_curves = {"dates": dates, "equity": eq_seq, "drawdown": dd_seq, "benchmark_equity": bh_seq}
        mnq_curves = {
            "dates": dates,
            "equity": [v - 95.0 for v in eq_seq],
            "drawdown": dd_seq,
            "benchmark_equity": bh_seq,
        }
        qqq_fills = [
            {
                "exec_date": dates[i],
                "signal_date": f"2026-03-{24 + i:02d}",
                "action": "open_long" if i == 0 else ("rebalance" if i == 1 else "hold"),
                "exec_open_raw": 21_120.50 + i * 85.0,
                "exec_close_raw": 21_210.25 + i * 90.0,
                "prev_weight": 0.0 if i == 0 else 0.8,
                "end_weight": 0.8,
                "prev_contracts": 0,
                "end_contracts": 0,
                "total_cost_usd": 14.20 if i == 0 else 4.10,
                "net_pnl_usd": 413.67,
                "ending_equity_usd": eq_seq[i],
                "note_zh": "次日开盘顺势建仓" if i == 0 else "按信号维持多头仓位",
            }
            for i in range(settled_count)
        ]
        mnq_fills = [
            {
                "exec_date": dates[i],
                "signal_date": f"2026-03-{24 + i:02d}",
                "action": "open_long" if i == 0 else "hold",
                "exec_open_raw": 21_120.50 + i * 85.0,
                "exec_close_raw": 21_210.25 + i * 90.0,
                "prev_weight": 0.0 if i == 0 else 0.84,
                "end_weight": 0.84,
                "prev_contracts": 0 if i == 0 else 2,
                "end_contracts": 2,
                "total_cost_usd": 18.70 if i == 0 else 0.0,
                "net_pnl_usd": 382.00,
                "state_after": {"equity_usd": eq_seq[i] - 95.0},
                "note_zh": "MNQ 2手开多" if i == 0 else "持有 2 手 MNQ",
            }
            for i in range(settled_count)
        ]
        eq_q = 101_241.0
        pnl_q = 1_241.0
        ret_q = 0.01241
        eq_m = 101_146.0
        pnl_m = 1_146.0
        ret_m = 0.01146

    return {
        "schema": "violet-nas-paper-portfolio-v1",
        "strategy_id": "long_only_risk_managed",
        "strategy_label_zh": "策略 A · 顺势防雷多头 ★",
        "initial_capital_usd": 100_000.0,
        "ledger_entries_count": settled_count + 1,
        "settled_fills_count": settled_count,
        "has_settled_fills": settled_count > 0,
        "has_pending_order": True,
        "pending_order_sealed": True,
        "tracks": {
            "qqq_1x": {
                "equity_usd": eq_q,
                "cash_usd": eq_q * 0.2,
                "net_profit_usd": pnl_q,
                "total_return": ret_q,
                "drawdown_pct": -0.002 if settled_count > 0 else 0.0,
                "max_drawdown": -0.0042 if settled_count > 0 else 0.0,
                "current_weight": 0.8 if settled_count > 0 else 0.0,
                "current_contracts": 0,
                "margin_used_usd": 0.0,
                "total_costs_usd": 22.40 if settled_count > 0 else 0.0,
                "win_rate": 0.667 if settled_count > 0 else None,
                "curves": qqq_curves,
                "pending_order": {
                    "signal_date": "2026-04-01",
                    "sealed": True,
                    "target_weight": 0.8,
                    "target_contracts_est": 2,
                    "stop_price_raw": 20_980.50,
                    "stance_label_zh": "顺势主力多头",
                    "reason_zh": reason_base,
                },
                "recent_fills": qqq_fills,
            },
            "mnq_futures": {
                "equity_usd": eq_m,
                "cash_usd": eq_m - 4_800.0,
                "net_profit_usd": pnl_m,
                "total_return": ret_m,
                "drawdown_pct": -0.0025 if settled_count > 0 else 0.0,
                "max_drawdown": -0.0048 if settled_count > 0 else 0.0,
                "current_weight": 0.84 if settled_count > 0 else 0.0,
                "current_contracts": 2 if settled_count > 0 else 0,
                "margin_used_usd": 4_800.0 if settled_count > 0 else 0.0,
                "total_costs_usd": 18.70 if settled_count > 0 else 0.0,
                "win_rate": 0.667 if settled_count > 0 else None,
                "curves": mnq_curves,
                "pending_order": {
                    "signal_date": "2026-04-01",
                    "sealed": True,
                    "target_weight": 0.8,
                    "target_contracts_est": 2,
                    "stop_price_raw": 20_980.50,
                    "stance_label_zh": "顺势主力多头",
                    "reason_zh": reason_base,
                },
                "recent_fills": mnq_fills,
            },
        },
    }


def _extract_embedded_json(html_text: str) -> tuple[str, dict[str, Any]]:
    match = re.search(
        r'<script\s+type="application/json"\s+id="sim-workbench-data"\s+data-role="sim-json">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Embedded sim-json script tag not found"
    raw_json = match.group(1)
    return raw_json, json.loads(raw_json)


def test_graceful_none_inputs_return_empty_strings() -> None:
    assert render_sim_header_pill(None, None) == ""
    assert render_sim_workbench_section(None, None) == ""


def test_header_pill_switches_between_settled_paper_and_holdout_sim() -> None:
    sim = _make_sim_summary_fixture()
    unseeded_paper = _make_paper_portfolio_fixture(settled_count=0)
    settled_paper = _make_paper_portfolio_fixture(settled_count=3)

    # Settled paper takes precedence
    pill_settled = render_sim_header_pill(sim, settled_paper)
    assert 'href="#sim-profitability-workbench"' in pill_settled
    assert 'class="shimmer-pill sim-hdr-pill"' in pill_settled
    assert 'data-role="sim-pill"' in pill_settled
    assert "模拟账户：$101,241 (+1.24%) · 已成交 3 笔" in pill_settled

    # Unseeded paper falls back to 2y Holdout 1.0x featured Strategy A
    pill_sim = render_sim_header_pill(sim, unseeded_paper)
    assert 'data-role="sim-pill"' in pill_sim
    assert "近2年模拟：$140,800 (+40.8%)" in pill_sim

    # Only sim_summary present
    pill_sim_only = render_sim_header_pill(sim, None)
    assert "近2年模拟：$140,800 (+40.8%)" in pill_sim_only

    # Only unseeded paper present (no crash, sensible pill)
    pill_paper_only = render_sim_header_pill(None, unseeded_paper)
    assert 'data-role="sim-pill"' in pill_paper_only
    assert "$100,000" in pill_paper_only


def test_full_workbench_contains_all_roles_controls_and_valid_svg() -> None:
    sim = _make_sim_summary_fixture()
    paper = _make_paper_portfolio_fixture(settled_count=3)
    rendered = render_sim_workbench_section(sim, paper)
    pill = render_sim_header_pill(sim, paper)

    required_roles = (
        "sim-workbench",
        "sim-controls",
        "sim-custom-range-bar",
        "sim-start-date",
        "sim-end-date",
        "sim-custom-capital",
        "sim-apply-range",
        "sim-range-profit-strip",
        "sim-order-beam",
        "sim-kpi-grid",
        "sim-dual-chart",
        "sim-attribution-drawer",
        "sim-yearly-table",
        "sim-fills-table",
        "sim-json",
    )
    for role in required_roles:
        assert f'data-role="{role}"' in rendered, f"Missing data-role={role}"
    assert 'data-role="sim-pill"' in pill

    # Control attributes
    for attr in (
        'data-sim-profile="qqq_1x"',
        'data-sim-profile="mnq_futures"',
        'data-sim-split="holdout"',
        'data-sim-split="development"',
        'data-sim-split="full"',
        'data-sim-split="custom"',
        'data-sim-split="paper"',
        'data-sim-quick="1m"',
        'data-sim-quick="ytd"',
        'data-sim-log-toggle="1"',
        'data-sim-cost="1.0"',
        'data-sim-cost="2.0"',
        'data-sim-cost="3.0"',
    ):
        assert attr in rendered, f"Missing control attribute {attr}"

    # Methodology footnote, scheme tooltip hooks, and key regime labels (plain-Chinese copy)
    assert "算账铁律（绝不注水）：一律按今天收盘出信号、明天开盘价才成交" in rendered
    assert 'data-sim-tip-sid="long_only_risk_managed"' in rendered
    assert 'data-sim-tip-sid="vol_target_cta"' in rendered
    assert 'data-sim-tip-sid="card_discipline"' in rendered
    assert 'data-sim-tip-sid="benchmark_bh"' in rendered
    assert 'class="sim-help-q"' in rendered
    assert "SCHEME_TOOLTIPS" in SIM_WORKBENCH_JS
    assert "2022 暴力加息熊市" in rendered
    assert "2025 真题第1年" in rendered

    # Server-rendered initial dual-deck SVG checks
    svg_match = re.search(r'<svg\s+id="sim-equity-svg"[^>]*>.*?</svg>', rendered, flags=re.DOTALL)
    assert svg_match is not None, "Initial server-rendered <svg id='sim-equity-svg'> missing"
    svg_block = svg_match.group(0)
    assert 'viewBox="0 0 1120 390"' in svg_block
    paths = re.findall(r'<path\s+d="([^"]+)"', svg_block)
    assert len(paths) >= 4, f"Expected multiple strategy <path> elements, got {len(paths)}"
    for d_attr in paths:
        assert d_attr.strip().startswith("M")
        assert "NaN" not in d_attr and "Infinity" not in d_attr and "inf" not in d_attr.lower()
        nums = re.findall(r"-?\d+(?:\.\d+)?", d_attr)
        assert len(nums) >= 4
        for token in nums:
            val = float(token)
            assert math.isfinite(val)
    assert "NaN" not in svg_block and "Infinity" not in svg_block


def test_embedded_json_parses_cleanly_and_blocks_script_breakout() -> None:
    sim = _make_sim_summary_fixture()
    paper = _make_paper_portfolio_fixture(settled_count=3, inject_breakout=True)
    # Inject non-finite float to verify sanitizer converts NaN/Inf safely to null
    sim["profiles"]["qqq_1x"]["by_cost"]["1.0"]["splits"]["holdout"]["strategies"]["vol_target_cta"]["calmar"] = float("nan")
    sim["profiles"]["qqq_1x"]["by_cost"]["1.0"]["splits"]["holdout"]["strategies"]["card_discipline"]["profit_factor"] = float("inf")

    rendered = render_sim_workbench_section(sim, paper)
    raw_json, parsed = _extract_embedded_json(rendered)

    assert "</script>" not in raw_json.lower()
    assert "</" not in raw_json
    assert "<!--" not in raw_json
    assert parsed["sim_summary"]["schema"] == "violet-nas-sim-v1"
    assert parsed["paper_portfolio"]["schema"] == "violet-nas-paper-portfolio-v1"
    assert "</script>" in parsed["paper_portfolio"]["tracks"]["qqq_1x"]["pending_order"]["reason_zh"]
    assert parsed["sim_summary"]["profiles"]["qqq_1x"]["by_cost"]["1.0"]["splits"]["holdout"]["strategies"]["vol_target_cta"]["calmar"] is None
    assert parsed["sim_summary"]["profiles"]["qqq_1x"]["by_cost"]["1.0"]["splits"]["holdout"]["strategies"]["card_discipline"]["profit_factor"] is None


def test_zero_external_urls_offline_invariant() -> None:
    sim = _make_sim_summary_fixture()
    paper = _make_paper_portfolio_fixture(settled_count=3)
    pill = render_sim_header_pill(sim, paper)
    section = render_sim_workbench_section(sim, paper)

    for label, blob in (
        ("SIM_WORKBENCH_CSS", SIM_WORKBENCH_CSS),
        ("SIM_WORKBENCH_JS", SIM_WORKBENCH_JS),
        ("header_pill", pill),
        ("workbench_section", section),
    ):
        low = blob.lower()
        assert "http://" not in low, f"External http:// URL found in {label}"
        assert "https://" not in low, f"External https:// URL found in {label}"
        assert "<link " not in low, f"External <link> found in {label}"
        assert "<script src" not in low, f"External <script src> found in {label}"

    # Verify CSS uses .sim-* namespace and JS is wrapped in an IIFE
    assert ".sim-workbench" in SIM_WORKBENCH_CSS
    assert ".sim-order-beam" in SIM_WORKBENCH_CSS
    assert SIM_WORKBENCH_JS.strip().startswith("(function()")
    assert SIM_WORKBENCH_JS.strip().endswith("})();")


def test_unseeded_and_seeded_paper_portfolio_states() -> None:
    sim = _make_sim_summary_fixture()

    # Case 1: unseeded (0 settled fills) alongside sim_summary
    unseeded = _make_paper_portfolio_fixture(settled_count=0)
    html_unseeded = render_sim_workbench_section(sim, unseeded)
    assert "待首笔实盘运行自动建账" in html_unseeded
    assert "暂无已核销实盘虚拟成交" in html_unseeded
    assert "下个开盘日操作参考" in html_unseeded
    assert 'data-sim-select-strategy="vol_target_cta"' in html_unseeded
    assert "20,980.50" in html_unseeded

    # Case 2: unseeded paper ONLY (no sim_summary) -> renders clean paper empty-state card in chart stage
    html_paper_only_empty = render_sim_workbench_section(None, unseeded)
    assert 'data-role="sim-workbench"' in html_paper_only_empty
    assert 'data-role="sim-paper-empty"' in html_paper_only_empty
    assert "虚拟净值曲线将在累计 2 个已成交交易日后自动绘制" in html_paper_only_empty

    # Case 3: seeded paper (>= 3 settled fills) -> fills table populated + settled badge shown
    seeded = _make_paper_portfolio_fixture(settled_count=4)
    html_seeded = render_sim_workbench_section(sim, seeded)
    assert "已核销成交 4 笔" in html_seeded
    assert "2026-03-28" in html_seeded
    assert "开多建仓" in html_seeded
    assert "暂无已核销实盘虚拟成交" not in html_seeded

    # Case 4: seeded paper ONLY (no sim_summary) -> draws dual-deck SVG from paper curves!
    html_paper_only_seeded = render_sim_workbench_section(None, seeded)
    assert '<svg id="sim-equity-svg"' in html_paper_only_seeded
    assert 'data-role="sim-paper-empty"' not in html_paper_only_seeded


def test_partial_empty_dicts_do_not_crash() -> None:
    assert 'data-role="sim-workbench"' in render_sim_workbench_section({}, None)
    assert 'data-role="sim-workbench"' in render_sim_workbench_section(None, {})
    assert 'data-role="sim-workbench"' in render_sim_workbench_section({"profiles": {"qqq_1x": {}}}, {"tracks": {}})
    pill = render_sim_header_pill({}, None)
    assert pill == "" or 'data-role="sim-pill"' in pill


def test_end_to_end_forecast_wave_embeds_sim_workbench_and_respects_live_vs_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import html as html_mod
    from pathlib import Path
    import re
    from test_wave_engine import synthetic_ohlcv
    from violet_nas_preview_gen import cli as cli_mod
    from violet_nas_preview_gen.project import Project
    from violet_nas_preview_gen.sim import (
        PAPER_PORTFOLIO_FILENAME,
        generate_sim_workbench,
        load_paper_ledger_entries,
        prune_wave_sims,
    )
    from violet_nas_preview_gen.wave import forecast as forecast_mod
    from violet_nas_preview_gen.wave.forecast import forecast_wave

    proj = Project(tmp_path / "proj_sim_e2e")
    mkt = synthetic_ohlcv(520, seed=77)

    # 1. Override / historical run: Command 2 invokes Command 1 -> writes HTML 1 (sim.html) & embeds it inside HTML 2 (chart.html)!
    res_hist = forecast_wave(
        proj,
        as_of=str(mkt["date"].iloc[-2]),
        market_override=mkt,
        sync_first=False,
        offline_context=True,
        run_backtest=True,
        training_sessions=70,
        calibration_sessions=25,
        holdout_sessions=30,
    )
    assert res_hist["simulation_summary"] is not None
    assert res_hist["simulation_summary"]["schema"] == "violet-nas-sim-v1"
    assert res_hist["paper_portfolio"]["schema"] == "violet-nas-paper-portfolio-v1"
    assert not (proj.data / PAPER_PORTFOLIO_FILENAME).exists()

    # HTML 1 (standalone sim.html) exists as a single file in artifacts/wave-sims/<sim_id>/sim.html
    sim_html_path = Path(res_hist["sim_html_path"])
    assert sim_html_path.is_file()
    assert [p.name for p in sim_html_path.parent.iterdir()] == ["sim.html"]
    standalone_sim_html = sim_html_path.read_text(encoding="utf-8")
    assert 'data-role="sim-standalone-header"' in standalone_sim_html
    assert '<svg id="sim-equity-svg"' in standalone_sim_html
    assert "<script src" not in standalone_sim_html and "<link " not in standalone_sim_html and "https://" not in standalone_sim_html

    # HTML 2 (chart.html) exists as a single file in artifacts/wave-forecasts/<id>/chart.html and embeds HTML 1 verbatim!
    out_files = [p.name for p in Path(res_hist["output_dir"]).iterdir()]
    assert out_files == ["chart.html"]
    chart_text = Path(res_hist["chart_path"]).read_text(encoding="utf-8")
    assert 'data-role="sim-workbench"' in chart_text
    assert 'data-role="sim-embed-frame"' in chart_text
    assert 'data-role="sim-standalone-link"' in chart_text
    assert 'data-role="sim-pill"' in chart_text
    assert "<script src" not in chart_text and "<link " not in chart_text and "https://" not in chart_text

    srcdoc_match = re.search(r'id="sim-workbench-iframe"[^>]*srcdoc="([^"]+)"', chart_text)
    assert srcdoc_match is not None
    embedded_html1 = html_mod.unescape(srcdoc_match.group(1))
    assert embedded_html1 == standalone_sim_html

    # Cross-reference protection: prune_wave_sims(keep=1) must NEVER delete a sim_id embedded in retained chart.html
    extra_sim = generate_sim_workbench(
        proj,
        mkt,
        as_of=str(mkt["date"].iloc[-1]),
        include_historical_sim=False,
        allow_persist_ledger=False,
        promote_latest=False,
        retain_sims=60,
    )
    assert Path(extra_sim["sim_html_path"]).is_file()
    prune_wave_sims(proj, keep=1)
    assert sim_html_path.is_file(), "Cross-referenced sim.html linked by chart.html must be protected from pruning"

    # 2. Live run across 2 consecutive days + standalone Command 1 (`generate_sim_workbench`) check!
    mkt_d1 = mkt.iloc[:-1].reset_index(drop=True)
    state = {"df": mkt_d1, "today": str(mkt_d1["date"].iloc[-1])}
    market_path = tmp_path / "live_sim_market.parquet"

    def _load_market(_proj: Project) -> Path:
        state["df"].to_parquet(market_path, index=False)
        return market_path

    monkeypatch.setattr(cli_mod, "load_market", _load_market)
    monkeypatch.setattr(forecast_mod, "exchange_today", lambda: state["today"])
    monkeypatch.setattr(forecast_mod, "check_market_staleness", lambda *_a, **_kw: None)
    monkeypatch.setattr(forecast_mod, "pre_forecast_sync", lambda *_a, **_kw: {"status_note_zh": "同步正常"})

    res_live1 = forecast_wave(
        proj,
        as_of="latest",
        sync_first=False,
        offline_context=True,
        run_backtest=False,
        training_sessions=70,
        calibration_sessions=25,
    )
    assert (proj.data / PAPER_PORTFOLIO_FILENAME).is_file()
    assert res_live1["paper_portfolio"]["pending_order_sealed"] is True
    assert res_live1["paper_portfolio"]["settled_fills_count"] == 0
    assert (proj.artifacts / "wave-sims" / "latest" / "sim.html").is_file()
    assert len(load_paper_ledger_entries(proj, verify_integrity=True)) == 1

    # Running standalone Command 1 (`generate_sim_workbench`) on same day recovers signal from latest chart.html idempotently!
    standalone_cmd1 = generate_sim_workbench(proj, as_of="latest", include_historical_sim=False)
    assert Path(standalone_cmd1["sim_html_path"]).is_file()
    assert len(load_paper_ledger_entries(proj, verify_integrity=True)) == 1

    # Advance market by 1 session -> Command 2 invokes Command 1, settles day T-1 fill, stages day T, and embeds HTML 1 in HTML 2!
    state["df"] = mkt
    state["today"] = str(mkt["date"].iloc[-1])
    res_live2 = forecast_wave(
        proj,
        as_of="latest",
        sync_first=False,
        offline_context=True,
        run_backtest=False,
        training_sessions=70,
        calibration_sessions=25,
    )
    assert res_live2["paper_portfolio"]["settled_fills_count"] == 1
    assert res_live2["paper_portfolio"]["has_settled_fills"] is True
    assert len(load_paper_ledger_entries(proj, verify_integrity=True)) == 3
    live2_sim_html = Path(res_live2["sim_html_path"]).read_text(encoding="utf-8")
    live2_chart_html = Path(res_live2["chart_path"]).read_text(encoding="utf-8")
    assert "已核销成交 1 笔" in live2_sim_html
    assert "已核销成交 1 笔" in live2_chart_html
