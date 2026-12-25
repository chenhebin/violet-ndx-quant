"""Static CSS, client-side interactive runtime, and HTML shell assembly for the single-file workbench."""

from __future__ import annotations

import html

WORKBENCH_CSS = """
  :root {
    --bg: #030712;
    --surface: rgba(10, 17, 32, 0.78);
    --surface-solid: #0a1120;
    --border: rgba(148, 163, 184, 0.14);
    --border-strong: rgba(56, 189, 248, 0.34);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --dim: #64748b;
    --bull: #34d399;
    --bear: #fb7185;
    --warn: #fbbf24;
    --info: #38bdf8;
    --accent: #22d3ee;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    min-height: 100%;
    background-color: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  /* Inspira UI Ambient Dot Background + Aurora Radial Glow */
  body::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
      radial-gradient(ellipse 75% 42% at 50% -8%, rgba(56, 189, 248, 0.16), transparent 68%),
      radial-gradient(ellipse 45% 32% at 86% 6%, rgba(99, 102, 241, 0.13), transparent 70%),
      radial-gradient(rgba(148, 163, 184, 0.12) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 24px 24px;
  }
  .wrap {
    position: relative;
    z-index: 1;
    width: 100%;
    max-width: min(97vw, 1920px);
    margin: 0 auto;
    padding: clamp(18px, 1.8vw, 30px) clamp(16px, 2.2vw, 36px) 40px;
  }
  .mono {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }
  @keyframes blurReveal {
    from { opacity: 0; transform: translateY(6px); filter: blur(4px); }
    to { opacity: 1; transform: translateY(0); filter: blur(0); }
  }
  @keyframes borderBeamSpin {
    from { transform: translate(-50%, -50%) rotate(0deg); }
    to { transform: translate(-50%, -50%) rotate(360deg); }
  }
  @keyframes shimmerSweep {
    0% { background-position: -180% 0; }
    100% { background-position: 180% 0; }
  }
  @keyframes pulseRing {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.45); }
    50% { box-shadow: 0 0 0 5px rgba(52, 211, 153, 0); }
  }
  .hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px 16px;
    margin-bottom: 16px;
  }
  .hdr-title {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
  }
  .hdr h1 {
    margin: 0;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.015em;
    background: linear-gradient(120deg, #f8fafc 15%, #bae6fd 70%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .hdr-sub { font-size: 13px; color: var(--muted); }
  .hdr-pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .shimmer-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.20);
    background: linear-gradient(110deg, rgba(15, 23, 42, 0.88) 40%, rgba(56, 189, 248, 0.16) 50%, rgba(15, 23, 42, 0.88) 60%);
    background-size: 220% 100%;
    animation: shimmerSweep 6s linear infinite;
    backdrop-filter: blur(10px);
  }
  .pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    display: inline-block;
    animation: pulseRing 2.6s ease-in-out infinite;
  }
  .dot-tone { width: 8px; height: 8px; border-radius: 999px; display: inline-block; flex: none; }
  .tone-bull { color: var(--bull); }
  .tone-bear { color: var(--bear); }
  .tone-warn { color: var(--warn); }
  .tone-neutral { color: #cbd5e1; }
  .tone-bg-bull { background: var(--bull); }
  .tone-bg-bear { background: var(--bear); }
  .tone-bg-warn { background: var(--warn); }
  .tone-bg-info { background: var(--info); }
  .tone-bg-neutral { background: #94a3b8; }
  .tone-pill-bull { color: #a7f3d0; background: rgba(16, 185, 129, 0.14); border-color: rgba(52, 211, 153, 0.35); }
  .tone-pill-bear { color: #fecdd3; background: rgba(244, 63, 94, 0.14); border-color: rgba(251, 113, 133, 0.35); }
  .tone-pill-warn { color: #fde68a; background: rgba(245, 158, 11, 0.14); border-color: rgba(251, 191, 36, 0.35); }
  .tone-pill-neutral { color: #cbd5e1; background: rgba(148, 163, 184, 0.12); border-color: rgba(148, 163, 184, 0.28); }
  .alert-strip {
    border-radius: 12px;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 13px;
    line-height: 1.5;
    border: 1px solid rgba(251, 191, 36, 0.32);
    background: rgba(245, 158, 11, 0.10);
    color: #fde68a;
  }
  .tone-strip-bear {
    border-color: rgba(251, 113, 133, 0.42);
    background: rgba(244, 63, 94, 0.12);
    color: #fecdd3;
  }
  .bento-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 18px;
  }
  .bento-card {
    position: relative;
    overflow: hidden;
    border-radius: 18px;
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 18px 20px 16px;
    backdrop-filter: blur(14px);
    display: flex;
    flex-direction: column;
    gap: 11px;
    transition: border-color 0.25s ease, transform 0.25s ease;
  }
  .bento-card:hover {
    border-color: rgba(56, 189, 248, 0.36);
    transform: translateY(-1px);
  }
  .spotlight-card::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: inherit;
    opacity: 0;
    transition: opacity 0.28s ease;
    background: radial-gradient(320px circle at var(--mx, 50%) var(--my, 50%), rgba(56, 189, 248, 0.13), transparent 62%);
  }
  .spotlight-card:hover::after { opacity: 1; }
  .border-beam-card {
    border-color: rgba(56, 189, 248, 0.30);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.08), 0 12px 32px -16px rgba(14, 165, 233, 0.35);
  }
  .border-beam {
    position: absolute;
    inset: 0 0 auto 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #38bdf8, #818cf8, transparent);
    background-size: 200% 100%;
    animation: shimmerSweep 4.2s linear infinite;
  }
  .card-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
  }
  .card-kicker {
    font-size: 14px;
    font-weight: 700;
    color: #f8fafc;
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .feat-tag {
    font-size: 10.5px;
    font-weight: 600;
    padding: 1px 7px;
    border-radius: 999px;
    color: #bae6fd;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .card-date { font-size: 11.5px; color: var(--dim); margin-top: 2px; }
  .action-pill {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .card-verdict {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
  }
  .prob-wrap { display: flex; flex-direction: column; gap: 5px; }
  .prob-labels {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }
  .prob-bar {
    display: flex;
    height: 6px;
    border-radius: 999px;
    overflow: hidden;
    background: rgba(30, 41, 59, 0.9);
    gap: 2px;
  }
  .prob-up {
    background: linear-gradient(90deg, #10b981, #34d399);
    border-radius: 999px 0 0 999px;
  }
  .prob-dn {
    background: linear-gradient(90deg, #f43f5e, #fb7185);
    border-radius: 0 999px 999px 0;
  }
  .metric-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .metric-tile {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.10);
    border-radius: 10px;
    padding: 9px 10px;
  }
  .metric-label { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  .metric-val { font-size: 13.5px; font-weight: 700; color: #f8fafc; line-height: 1.25; }
  .metric-sub { font-size: 11px; color: var(--dim); margin-top: 3px; line-height: 1.35; }
  .exec-strip {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 10px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .exec-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 11.5px;
  }
  .exec-lbl { color: var(--muted); font-weight: 500; }
  .exec-tier { font-weight: 700; white-space: nowrap; }
  .exec-rule { font-size: 11.5px; color: #cbd5e1; line-height: 1.4; }
  .div-callout {
    font-size: 11.5px;
    line-height: 1.45;
    color: #fde68a;
    background: rgba(245, 158, 11, 0.09);
    border: 1px solid rgba(251, 191, 36, 0.25);
    border-radius: 9px;
    padding: 7px 10px;
  }
  .div-callout span { font-weight: 600; }
  .role-callout {
    font-size: 11.5px;
    line-height: 1.45;
    color: var(--muted);
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.10);
    border-radius: 9px;
    padding: 7px 10px;
  }
  .card-foot {
    margin-top: auto;
    padding-top: 9px;
    border-top: 1px solid rgba(148, 163, 184, 0.10);
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 4px 8px;
    font-size: 11.5px;
    color: var(--muted);
  }
  .card-foot b { color: #e2e8f0; }
  .foot-hint { font-size: 11px; color: var(--dim); }
  .glass-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 16px;
    backdrop-filter: blur(14px);
  }
  .sec-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
  }
  .sec-head h2 { margin: 0; font-size: 15px; font-weight: 700; color: #f8fafc; }
  .sec-head p { margin: 3px 0 0; font-size: 12px; color: var(--muted); }
  .tbl-wrap { overflow-x: auto; }
  .chk-tbl { width: 100%; border-collapse: collapse; font-size: 12.5px; line-height: 1.55; }
  .chk-tbl th {
    text-align: left;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    padding: 7px 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    white-space: nowrap;
  }
  .chk-tbl td {
    padding: 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    vertical-align: top;
  }
  .chk-tbl tr:last-child td { border-bottom: none; }
  .time-col { white-space: nowrap; color: #fde047; font-weight: 600; }
  .time-sub { font-family: inherit; font-weight: 400; font-size: 11.5px; color: var(--muted); margin-top: 3px; }
  .wave-win-hint {
    font-family: inherit;
    font-weight: 400;
    font-size: 11px;
    color: var(--dim);
    margin-top: 4px;
    white-space: normal;
  }
  .node-tag {
    display: inline-block;
    padding: 0 6px;
    border-radius: 4px;
    font-size: 10.5px;
    background: rgba(250, 204, 21, 0.12);
    border: 1px solid rgba(250, 204, 21, 0.28);
    color: #fde68a;
  }
  .phase-col { color: #cbd5e1; white-space: nowrap; }
  .chk-tbl .ok { color: #a7f3d0; }
  .chk-tbl .sw { color: #fed7aa; }
  .tbl-div { margin-top: 5px; font-size: 11.5px; color: #fde68a; }
  .tabs {
    display: inline-flex;
    padding: 3px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.14);
    gap: 3px;
  }
  .tab-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.2s ease;
  }
  .tab-btn:hover { color: #f8fafc; }
  .tab-btn.active {
    color: #f8fafc;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.24), rgba(99, 102, 241, 0.24));
    box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.35);
  }
  .legend-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 12px;
    padding: 8px 12px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.09);
  }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
  .chart-stack { display: flex; flex-direction: column; gap: 14px; }
  .panel { position: relative; }
  .panel.is-hidden { display: none; }
  .ledger-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
  }
  .ledger-card {
    background: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .ledger-card-head { font-size: 13px; font-weight: 700; color: #f8fafc; }
  .ledger-pending { font-size: 12px; color: var(--dim); padding: 6px 0 2px; }
  .ledger-matured-sub { font-size: 11.5px; color: var(--muted); }
  .ledger-stats { display: flex; flex-direction: column; gap: 5px; }
  .ledger-stat-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    font-size: 12px;
    color: var(--muted);
  }
  .ledger-stat-row b { color: #e2e8f0; font-weight: 600; }
  .audit-drawer {
    margin-top: 18px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.10);
    background: rgba(10, 17, 32, 0.45);
    color: var(--dim);
    font-size: 12px;
  }
  .audit-drawer > summary {
    cursor: pointer;
    padding: 10px 14px;
    list-style: none;
    user-select: none;
    display: flex;
    align-items: center;
    gap: 8px;
    color: var(--dim);
    transition: color 0.2s ease;
  }
  .audit-drawer > summary::-webkit-details-marker { display: none; }
  .audit-drawer > summary::before { content: "▸"; font-size: 11px; transition: transform 0.2s ease; }
  .audit-drawer[open] > summary::before { transform: rotate(90deg); }
  .audit-drawer > summary:hover { color: var(--muted); }
  .audit-drawer code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #7dd3fc;
    background: rgba(56, 189, 248, 0.08);
    padding: 1px 5px;
    border-radius: 4px;
  }
  .audit-body {
    padding: 0 14px 14px;
    border-top: 1px solid rgba(148, 163, 184, 0.08);
    color: var(--muted);
  }
  .audit-meta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 8px;
    padding: 10px 0;
  }
  .audit-meta-grid div {
    background: rgba(15, 23, 42, 0.55);
    border-radius: 8px;
    padding: 7px 10px;
    border: 1px solid rgba(148, 163, 184, 0.08);
  }
  .audit-meta-grid span { display: block; font-size: 10.5px; color: var(--dim); margin-bottom: 2px; }
  .audit-meta-grid b { font-size: 11.5px; color: #cbd5e1; }
  .audit-note { font-size: 11.5px; line-height: 1.5; padding: 4px 0; color: var(--muted); }
  .audit-tbl { width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 8px; }
  .audit-tbl th, .audit-tbl td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    white-space: nowrap;
  }
  .audit-tbl th { color: var(--dim); font-weight: 600; }
  .audit-tbl td { color: #cbd5e1; }
  #tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(7, 13, 26, 0.96);
    border: 1px solid rgba(56, 189, 248, 0.30);
    box-shadow: 0 14px 36px -12px rgba(0, 0, 0, 0.75);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 12px;
    line-height: 1.55;
    color: #f1f5f9;
    display: none;
    z-index: 99;
    max-width: 300px;
    backdrop-filter: blur(12px);
  }
  @media (max-width: 920px) {
    .bento-grid { grid-template-columns: 1fr; }
    .ledger-grid { grid-template-columns: 1fr; }
  }
"""

WORKBENCH_JS_TEMPLATE = """
(function() {
  const DATA = __META_JSON__;
  const tip = document.getElementById('tooltip');

  document.querySelectorAll('.spotlight-card').forEach(function(card) {
    card.addEventListener('mousemove', function(e) {
      const r = card.getBoundingClientRect();
      card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
      card.style.setProperty('--my', (e.clientY - r.top) + 'px');
    });
  });

  document.querySelectorAll('.tab-btn').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const mode = btn.getAttribute('data-tab');
      document.querySelectorAll('.tab-btn').forEach(function(b) { b.classList.toggle('active', b === btn); });
      document.querySelectorAll('.panel[data-panel]').forEach(function(p) {
        const k = p.getAttribute('data-panel');
        p.classList.toggle('is-hidden', mode !== 'all' && k !== mode);
      });
    });
  });

  function fmtP(v) {
    return (v !== null && v !== undefined && isFinite(v)) ? Number(v).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2}) : '—';
  }
  function fmtPct(v) {
    return (v !== null && v !== undefined && isFinite(v)) ? (Number(v) * 100).toFixed(1) + '%' : '—';
  }
  function placeTip(e, fallbackW, fallbackH) {
    tip.style.display = 'block';
    const tw = tip.offsetWidth || fallbackW;
    const th = tip.offsetHeight || fallbackH;
    let lx = e.clientX + 14;
    if (lx + tw > window.innerWidth - 12) lx = Math.max(10, e.clientX - tw - 14);
    let ty = e.clientY - 20;
    if (ty + th > window.innerHeight - 10) ty = Math.max(10, window.innerHeight - th - 10);
    tip.style.left = lx + 'px';
    tip.style.top = Math.max(10, ty) + 'px';
  }
  function bind(svgId, series, futureCount) {
    const svg = document.getElementById(svgId);
    const hit = document.getElementById(svgId + '-hit');
    const xh = document.getElementById(svgId + '-xhair');
    if (!svg || !hit || !series.length) return;
    const PL = 76, PR = 128, W = 1160, plotW = W - PL - PR;
    const totalX = Math.max(series.length + futureCount, 10);
    const fItems = (DATA.forecast && DATA.forecast[svgId]) ? DATA.forecast[svgId] : [];
    hit.addEventListener('mousemove', function(e) {
      const rect = svg.getBoundingClientRect();
      const vx = ((e.clientX - rect.left) / rect.width) * W;
      const rawIdx = ((vx - PL) / plotW) * (totalX - 1);
      const idx = Math.round(rawIdx);
      if (idx >= 0 && idx < series.length) {
        const b = series[idx];
        const xp = PL + (idx / Math.max(totalX - 1, 1)) * plotW;
        xh.setAttribute('x1', xp.toFixed(1));
        xh.setAttribute('x2', xp.toFixed(1));
        xh.setAttribute('visibility', 'visible');
        const dtHdr = (b.start_date && b.start_date !== b.date) ? (b.start_date + ' ～ ' + b.date) : b.date;
        tip.innerHTML = '<b>' + dtHdr + '</b><br>开: ' + fmtP(b.open) + ' · 高: ' + fmtP(b.high) +
          '<br>低: ' + fmtP(b.low) + ' · 收: ' + fmtP(b.close);
        placeTip(e, 240, 90);
      } else if (rawIdx >= series.length - 0.5 && fItems.length) {
        const relOff = rawIdx - (series.length - 1);
        let best = fItems[0], bestDist = Math.abs(relOff - fItems[0].offset);
        for (let k = 1; k < fItems.length; k++) {
          const d = Math.abs(relOff - fItems[k].offset);
          if (d < bestDist) { best = fItems[k]; bestDist = d; }
        }
        const xp = PL + ((series.length - 1 + best.offset) / Math.max(totalX - 1, 1)) * plotW;
        xh.setAttribute('x1', xp.toFixed(1));
        xh.setAttribute('x2', xp.toFixed(1));
        xh.setAttribute('visibility', 'visible');
        let htmlTip = '<b>' + best.label + '（' + best.date + '）</b>' +
          '<br>方向倾向：涨 ' + fmtPct(best.p_up) + ' / 跌 ' + fmtPct(best.p_down) +
          '<br>到期收盘范围：' + fmtP(best.q10) + ' ～ ' + fmtP(best.q90) +
          '<br>区间中轴：' + fmtP(best.q50);
        if (best.path_low_q20 !== null && best.path_low_q20 !== undefined && isFinite(best.path_low_q20)) {
          htmlTip += '<br>盘中防插针下沿：' + fmtP(best.path_low_q20);
        }
        if (best.primary_end !== null && best.primary_end !== undefined) {
          htmlTip += '<br>顺势主看：' + fmtP(best.primary_end) + ' ｜ 反向备选：' + fmtP(best.alt_end);
        }
        if (best.p_downside_breach !== null && best.p_downside_breach !== undefined) {
          htmlTip += '<br>短期破位风险：' + fmtPct(best.p_downside_breach) + '（支撑轨 ' + fmtP(best.barrier_stop_price) + '）';
        }
        tip.innerHTML = htmlTip;
        placeTip(e, 295, 135);
      } else {
        xh.setAttribute('visibility', 'hidden');
        tip.style.display = 'none';
      }
    });
    hit.addEventListener('mouseleave', function() {
      xh.setAttribute('visibility', 'hidden');
      tip.style.display = 'none';
    });
  }
  bind('daily-svg', DATA.daily, 8);
  bind('weekly-svg', DATA.weekly, 6);
})();
"""


def render_workbench_page(
    *,
    effective_date_escaped: str,
    close_text_escaped: str,
    contract_text: str,
    sync_status_badge: str,
    radar_tone: str,
    radar_short: str,
    ledger_pill_html: str,
    alert_banners_html: str,
    cards_html: str,
    checklist_block: str,
    daily_svg: str,
    weekly_svg: str,
    forward_ledger_block: str,
    audit_footer_html: str,
    meta_json: str,
    sim_pill_html: str = "",
    sim_workbench_block: str = "",
    extra_css: str = "",
    extra_js: str = "",
) -> str:
    """Assemble the complete offline single-file HTML/SVG workbench document."""
    script_body = WORKBENCH_JS_TEMPLATE.replace("__META_JSON__", meta_json) + extra_js
    return (
        f'<!DOCTYPE html>\n'
        f'<html lang="zh-CN">\n'
        f'<head>\n'
        f'<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<title>纳指 100（NQ1!）行情预判 — {effective_date_escaped}</title>\n'
        f'<style>{WORKBENCH_CSS}{extra_css}</style>\n'
        f'</head>\n'
        f'<body>\n'
        f'<div class="wrap">\n'
        f'  <header class="hdr">\n'
        f'    <div class="hdr-title">\n'
        f'      <h1>纳指 100 期货（NQ1!）行情预判</h1>\n'
        f'      <span class="hdr-sub mono">{effective_date_escaped} 收盘 {close_text_escaped} · {html.escape(contract_text)}</span>\n'
        f'    </div>\n'
        f'    <div class="hdr-pills">\n'
        f'      {sync_status_badge}\n'
        f'      <span class="shimmer-pill"><span class="dot-tone tone-bg-{radar_tone}"></span>过热反转：{html.escape(radar_short)}</span>\n'
        f'      {sim_pill_html}\n'
        f'      {ledger_pill_html}\n'
        f'    </div>\n'
        f'  </header>\n'
        f'  {alert_banners_html}\n'
        f'  <section class="bento-grid" aria-label="多周期预判卡片">{cards_html}</section>\n'
        f'  {checklist_block}\n'
        f'  <section class="glass-panel" aria-label="波浪与通道交互图">\n'
        f'    <div class="sec-head">\n'
        f'      <div>\n'
        f'        <h2>走势结构与目标路径图</h2>\n'
        f'        <p>悬停历史 K 线查看当日价格；悬停右侧预测区查看各周期到期收盘范围与防守参考位。</p>\n'
        f'      </div>\n'
        f'      <div class="tabs" role="tablist" aria-label="图表视图切换">\n'
        f'        <button class="tab-btn active" type="button" data-tab="all">全部展开</button>\n'
        f'        <button class="tab-btn" type="button" data-tab="daily">仅看日线</button>\n'
        f'        <button class="tab-btn" type="button" data-tab="weekly">仅看周线</button>\n'
        f'      </div>\n'
        f'    </div>\n'
        f'    <div class="legend-bar">\n'
        f'      <span><i class="dot" style="background:#facc15"></i>波浪结构（0→5）</span>\n'
        f'      <span><i class="dot" style="background:#38bdf8"></i>平行通道（锚点蓝圈）</span>\n'
        f'      <span><i class="dot" style="background:#22d3ee"></i>到期收盘范围与中轴</span>\n'
        f'      <span><i class="dot" style="background:#fb923c"></i>青/橙线：波浪情景示意线（非逐日预测）</span>\n'
        f'      <span><i class="dot" style="background:#f59e0b"></i>短期支撑防守轨</span>\n'
        f'      <span><i class="dot" style="background:#94a3b8"></i>波浪结构失效位</span>\n'
        f'      <span><i class="dot" style="background:#fbbf24"></i>关键时间窗口</span>\n'
        f'    </div>\n'
        f'    <div class="chart-stack">\n'
        f'      <div class="panel" data-panel="daily">{daily_svg}</div>\n'
        f'      <div class="panel" data-panel="weekly">{weekly_svg}</div>\n'
        f'    </div>\n'
        f'  </section>\n'
        f'  {sim_workbench_block}\n'
        f'  {forward_ledger_block}\n'
        f'  {audit_footer_html}\n'
        f'</div>\n'
        f'<div id="tooltip"></div>\n'
        f'<script>{script_body}</script>\n'
        f'</body>\n'
        f'</html>\n'
    )


__all__ = [
    "WORKBENCH_CSS",
    "WORKBENCH_JS_TEMPLATE",
    "render_workbench_page",
]
