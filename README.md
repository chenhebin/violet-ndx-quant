<div align="center">

# `violet-nas-preview-gen`

**纳指 100 期货（`CME_MINI:NQ1!`）多周期因果量化预测、左尾破位预警与模拟盈利工作台**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Architecture](https://img.shields.io/badge/Architecture-Hexagonal%20%7C%20Ports%20%26%20Adapters-0F766E)](#系统架构与依赖门禁)
[![Causal PIT](https://img.shields.io/badge/Causality-Strict%20PIT%20%7C%20Zero--Lookahead-1D4ED8)](#27-年闭卷实测与诚实边界)
[![Offline UI](https://img.shields.io/badge/Delivery-Single--File%20Offline%20HTML-7C3AED)](#双-html-交付体系与模拟工作台)
[![Ledger](https://img.shields.io/badge/Audit-SHA--256%20Hash--Chained-B45309)](#永久防篡改账本与自动清理机制)

[核心能力](#核心能力一览) · [快速上手](#快速上手与日常实盘流) · [双 HTML 工作台](#双-html-交付体系与模拟工作台) · [四大模拟方案](#四大模拟方案解读大白话) · [命令手册](#命令行完整手册) · [系统架构](#系统架构与依赖门禁) · [闭卷实测](#27-年闭卷实测与诚实边界) · [扩展开发](#扩展性设计端口与适配器) · [测试门禁](#质量门禁与测试套件)

</div>

---

> **项目定位**：面向纳斯达克 100 指数期货（`NQ1!` / `MNQ`）与纳指现货（`NDX` / `QQQ`）的**本地化、零外部 CDN 依赖、严格防未来泄露（PIT）**量化研究与实盘辅助决策系统。集成了「**数据同步 → 多周期波浪与统计预测 → 左尾破位雷达 → 双轨模拟盈利计算 → 永久防篡改前向账本**」全链路闭环。

---

## 核心能力一览

| 能力域 | 核心产出 | 关键工程与数学保障 |
| :--- | :--- | :--- |
| **1. 多周期因果方向与区间预测** | **未来 1 天 / 1 周（5d） / 1 个月（21d）** 涨跌概率、80% 到期收盘区间与盘中防插针下限（`path_low_q20`） | `21` 交易日固定锚点调度（回测与实盘 0-ULP 同引擎）、`NDX` 现货真隔夜/日内拆解、Split-CQR + 连续滚动 ACI 自适应校准 |
| **2. 左尾支撑破位雷达** | 全三周期结构支撑破位概率与分档预警（`平稳 / 关注 / 偏高`） | 非对称 GJR-EWMA + Viterbi DP Jump Model + 在线正交化专家；纯因果分周期阈值与历史报警命中率透明披露 |
| **3. 模拟盈利能力与虚拟跟单工作台** | 独立交互工作台 `sim.html` + 内嵌至预测报告 `chart.html`；支持**任意日期区间与自定义本金**实时算账 | 严格 **今日收盘出信号 → 明天开盘价撮合**；剥离季度换月虚盈；双轨账本（`普通 1 倍买指数` / `微型期货 MNQ $2/点`）；支持 `1x / 2x / 3x` 手续费滑点压力测试 |
| **4. 艾略特波浪结构可视化** | 日线 + 周线交互式双联 SVG 波浪图（拐点 `0–5*`、平行通道、到期结算区间、斐波那契/卢卡斯变盘窗口） | 严格解耦「到期结算日」与「波浪节奏窗口」；显式标注波浪情景示意线与方向/中轴冲突护栏 |
| **5. 永久防篡改前向验证账本** | `data/wave_forward_ledger.jsonl`（预测账本）与 `data/wave_paper_portfolio.jsonl`（`$100k` 虚拟存折） | Append-Only 原子落盘 + 逐行 **SHA-256 哈希链校验**；只封存真实最新实盘日，历史回查永不污染账本且永不被清理器删除 |

---

## 快速上手与日常实盘流

### 1. 环境准备

项目支持 **Python 3.11+**（当前生产验证环境为 Python 3.13），全套运行无需数据库或云端服务。

```bash
# 1. 创建并激活本地虚拟环境
python3 -m venv .venv

# 2. 安装锁定依赖与可编辑包（含 pytest 开发依赖）
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install -e '.[dev]'

# 3. 验证核心架构与模拟引擎测试门禁
PYTHONPATH=.:tests .venv/bin/pytest -q tests/test_architecture_design.py tests/test_sim_engine.py tests/test_paper_portfolio.py tests/test_sim_render.py
```

### 2. 日常实盘 2 条核心命令

系统采用 **命令职责解耦、报告无缝联动** 的双命令设计：

```bash
# 【主力预测命令】自动同步最新行情 → 多周期预测 → 自动联动生成 sim.html 并内嵌进 chart.html → 浏览器打开
./scripts/wave_forecast.sh --open

# 【独立模拟工作台命令】只刷新/查看模拟盈利工作台与虚拟跟单账本，独立产出单文件 sim.html
.venv/bin/violet-nas wave-sim --open
```

> [!TIP]
> **秒开与高频复用**：
> - 同一天刚跑过一次后，加 `--no-sync` 可跳过联网直接复用本地快照与同 21 日训练纪元缓存（约 4~5 秒出图）：`./scripts/wave_forecast.sh --no-sync --open`。
> - 跨代理网络环境（如 Clash / Mihomo / 企业代理）：系统会自动按 `VIOLET_NAS_PROXY` → `HTTPS_PROXY / HTTP_PROXY` → 系统代理的顺序自动感知，无需手动改代码；如需显式指定，直接设置 `export VIOLET_NAS_PROXY="http://127.0.0.1:7897"`。

### 3. 固定快捷产出路径

每次运行都会在独立运行目录下生成 **严格单文件、零外部 CDN 依赖** 的离线 HTML，并原子刷新 `latest` 软链接：

| 快捷路径 | 类型 | 用途与包含内容 |
| :--- | :--- | :--- |
| `artifacts/wave-forecasts/latest/chart.html` | **HTML 2（主报告）** | 多周期预测卡片、日/周交互波浪图、应对清单、实盘跟踪账本，以及无缝内嵌的完整 `sim.html` 模拟工作台 |
| `artifacts/wave-sims/latest/sim.html` | **HTML 1（独立工作台）** | 4 套策略模拟盈利对比、任意时间区间与本金计算器、双轨账户切换、净值/回撤联动图、下个开盘日操作参考与逐年归因明细 |
| `artifacts/wave-studies/latest/report.md` | **27 年闭卷成绩单** | 严格因果 27 年 Walk-Forward 回测 Markdown 报告（同目录下附封存 `summary.json`、`aci-checkpoints.json` 与 `sim-summary.json`） |

---

## 双 HTML 交付体系与模拟工作台

为了兼顾「**单文件一键分享**」与「**预测和模拟完全解耦**」，系统采用双层内嵌架构：

```mermaid
flowchart LR
    CMD1["Command 1: violet-nas wave-sim"] --> HTML1["HTML 1: artifacts/wave-sims/<id>/sim.html"]
    CMD2["Command 2: violet-nas wave-forecast"] --> BRIDGE["21日未成熟尾段接力 + 前向账本对账"]
    BRIDGE --> CMD1
    HTML1 -- "verbatim srcdoc 内嵌 + ResizeObserver 自适应高度" --> HTML2["HTML 2: artifacts/wave-forecasts/<id>/chart.html"]
    HTML1 -. "顶部快捷按钮: 单独全屏打开" .-> HTML2
```

### 交互工作台核心体验（离线原生 Inspira UI 风格）

- **宽屏满幅沉浸布局**：`max-width: min(97vw, 1920px)` 自适应大屏显示，无外部字体/JS 依赖，断网双击秒开。
- **自定义区间与本金实时算账**：支持手动选择任意 `[开始日期, 结束日期]`（内置 `近1个月 / 近3个月 / 近半年 / 近1年 / 今年以来 / 2022大熊市 / 2020疫情深V / 恢复近2年默认` 快捷胶囊）及任意美元本金，毫秒级重算 4 套方案的真实扣费后净赚金额、年化、夏普分与最大回撤。
- **顶部方案卡片 → 底部明细全联动**：点击上方 4 张方案卡片中的任意一张，下方 4 张精细指标卡（账上余额、夏普性价比、最大回撤、总扣费）、双层净值/水下回撤图的高亮曲线、以及底部「**下个开盘日操作参考**」卡片都会同步实时切换。
- **双轨账户与摩擦压力测试**：一键切换 **`普通 1 倍买指数（QQQ 口径）`** 与 **`微型期货 MNQ（$2/点，整张合约 + 65% 初始保证金上限 + 维持保证金强减）`**，并可开启 **`1x / 2x / 3x`** 极端佣金滑点压测。

---

## 四大模拟方案解读（大白话）

工作台默认对比 3 套基于模型信号的实盘模拟方案与 1 套「买完死拿」基准，**全部严格按「今天收盘出信号 → 明天开盘价买卖」执行，且不靠未来数据调参**：

| 方案名称 | 一句话大白话解释 | 核心仓位与风控机制 | 适用人群与特点 |
| :--- | :--- | :--- | :--- |
| **方案 A · 顺势防雷** ★<br>(`long_only_risk_managed`) | **只做多不做空，嗅到暴跌味就先减仓** | 基础底仓 `65%`；看涨信号加码至 `100%`；破位雷达拉响时直接砍到 `25%` 避险；配盘中防插针保命止损线 | **默认推荐**：最贴近普通人投资纳指习惯，大熊市能把回撤砍掉近一半 |
| **方案 B · 按波动控仓**<br>(`vol_target_cta`) | **行情晃得越厉害，仓位自动压得越轻** | 按 `14%` 目标年化波动率动态倒推仓位（机构 CTA 经典做法）；高波暴跌期轻仓抗震，极强空头信号允许轻仓反手对冲（`[-50%, +100%]`） | **稳健抗震**：20 年实测最大回撤仅 `-21.4%`（同期死拿 `-54.9%`），心态最稳 |
| **方案 C · 照卡片做**<br>(`card_discipline`) | **完全按预测卡片建议操作，没把握就空仓** | 信号明确看多才进场（`55% ~ 100%`），方向和中轴打架或把握不足时强制 `0%` 空仓等待，配合防插针止损 | **纪律严明**：近 2 年震荡市夏普比最高（`0.77`），不乱出手 |
| **对照 · 一直死拿**<br>(`benchmark_bh`) | **第一天满仓买入纳指，跌再狠也不动** | 全程 `100%` 满仓不择时、不止损（期货轨仅扣季度换月滑点） | **诚实标尺**：用来检验模型到底是在帮你抗跌赚钱，还是白交手续费 |

> [!NOTE]
> **关于「从今往后每日跟单虚拟存折」与「下个开盘日操作参考」**：
> - **历史模拟区**：拿过去 20 年 / 近 2 年的历史行情做假设复盘。
> - **虚拟存折区**：从你开始每天运行实盘命令起，独立维护一本 `$100,000` 起步的永久防篡改账本（`data/wave_paper_portfolio.jsonl`）。今天收盘后系统把「明天开盘打算调到几成仓、跌破哪条保命线止损」写进账本封存，等明天真正收盘后再按真实开盘价与盘中最低价老实结算，彻底杜绝事后改口。

---

## 命令行完整手册

所有子命令统一由 `.venv/bin/violet-nas` 提供，并配有常用 Shell 封装脚本（位于 [`scripts/`](scripts/)）：

### 核心工作流命令

| 命令 / 脚本 | 核心用途 | 常用参数说明 |
| :--- | :--- | :--- |
| `./scripts/wave_forecast.sh --open`<br>`violet-nas wave-forecast` | **日常主力预测**（前置自动同步 + 波浪预测 + 联动生成并内嵌 `sim.html`） | `--as-of latest\|YYYY-MM-DD` · `--no-sync`（跳过联网） · `--skip-backtest`（跳过重刷成绩单） · `--refresh-backtest`（强刷 27 年回测） · `--offline-context`（纯纳指降级） · `--provider local --provider-dir PATH` · `--open` · `--json` |
| `violet-nas wave-sim` | **独立模拟盈利工作台**（单独生成 `sim.html` 并支持 CLI 自定义区间算账） | `--start-date YYYY-MM-DD` · `--end-date YYYY-MM-DD` · `--initial-capital 100000` · `--profile qqq_1x\|mnq_futures\|both` · `--cost-mult 1.0\|2.0\|3.0` · `--as-of latest\|YYYY-MM-DD` · `--no-cache` · `--open` · `--json` |
| `./scripts/wave_backtest.sh`<br>`violet-nas wave-backtest` | **27 年闭卷回测引擎**（重算并封存 `summary.json` 与 `aci-checkpoints.json`） | `--as-of latest\|YYYY-MM-DD` · `--sync` · `--offline-context` · `--force` · `--keep-studies 10` · `--json` |
| `./scripts/sync_nq.sh`<br>`violet-nas update-data` | **全链路数据同步**（`NQ1!` 主连 + 季月到期合约 + 连续链构建 + 21 源宏观/现货上下文） | `--full`（全量重建） · `--refresh-contracts` · `--skip-context` · `--keep-snapshots 20` · `--keep-market-snapshots 90` · `--provider ...` |

### 典型场景速查

```bash
# 1. 在命令行直接按自定义日期和本金算账（例如回测 2022 大熊市投入 $50,000）
.venv/bin/violet-nas wave-sim --start-date 2022-01-03 --end-date 2022-12-30 --initial-capital 50000 --open

# 2. 离线断网模式（纯本地快照 + 纯纳指量价波浪，不访问外部网络）
./scripts/wave_forecast.sh --no-sync --offline-context --open

# 3. 历史某一天严格时点复盘（只读取该日及之前行情，且绝不写入实盘永久账本）
./scripts/wave_forecast.sh --as-of 2026-06-15 --no-sync --open

# 4. 切换自定义本地 CSV/Parquet 数据目录（Ports & Adapters 零代码改造）
./scripts/wave_forecast.sh --provider local --provider-dir /path/to/vendor_csv_folder --open
```

---

## 系统架构与依赖门禁

项目采用 **严格分层 + 六边形架构（Hexagonal Architecture / Ports & Adapters）**，并由 [`tests/test_architecture_design.py`](tests/test_architecture_design.py) 通过 **Python AST 静态分析** 在每次测试中强制执行依赖方向，杜绝领域逻辑与 UI / CLI 相互污染。

```mermaid
flowchart TD
    subgraph L1["Layer 1: 数据适配层 (providers/)"]
        P_PORTS["抽象端口 (ports.py)"]
        P_CONV["通用转换器与 CME 日历 (converters.py / calendar.py)"]
        P_ADAPT["TradingView / 21源宏观 / LocalDir / Callback 适配器"]
        P_TRANS["统一代理感知网络传输 (transport.py)"]
        P_REG["控制反转注册表 (registry.py)"]
    end

    subgraph L2["Layer 2: 因果预测与波浪领域 (wave/ & core)"]
        W_FEAT["PIT 特征与 NDX 真隔夜代理 (wave/features.py, intraday_proxy.py)"]
        W_ARMS["NQ 宏观/波浪多专家与左尾雷达 (wave/nq_arms.py, barrier_risk.py)"]
        W_BT["21日锚定回测与连续 ACI 状态 (wave/backtest.py, calibration.py)"]
        W_LEDGER["前向预测 SHA-256 账本 (wave/ledger.py)"]
        W_BRIDGE["21日未成熟尾段桥接 (wave/sim_bridge.py)"]
    end

    subgraph L3["Layer 3: 独立盈利模拟域 (sim/ — 零 wave 依赖)"]
        S_PORTS["StrategyPolicyPort / ExecutionVenuePort (sim/ports.py)"]
        S_POL["4套固定仓位与止损策略 (sim/policies.py)"]
        S_EXEC["次日开盘撮合与换月剥离引擎 (sim/execution.py)"]
        S_MET["净值/回撤/夏普/逐年归因 (sim/metrics.py)"]
        S_PAPER["虚拟$100k SHA-256 账本 (sim/paper_ledger.py)"]
    end

    subgraph L4["Layer 4: 离线 UI 交付与 CLI 编排"]
        UI_SIM["独立工作台渲染 (sim/html_report.py → sim.html)"]
        UI_WAVE["波浪主报告渲染 (wave/render.py + svg_chart.py → chart.html)"]
        CLI["统一命令行入口 (cli.py)"]
    end

    P_TRANS --> P_ADAPT --> P_CONV --> P_PORTS --> P_REG
    P_REG --> W_FEAT --> W_ARMS --> W_BT
    W_BT --> W_LEDGER
    W_BT --> W_BRIDGE
    S_PORTS --> S_POL --> S_EXEC --> S_MET
    S_EXEC --> S_PAPER
    W_BRIDGE -. "纯 dict / DataFrame 数据契约" .-> S_MET
    S_MET --> UI_SIM
    S_PAPER --> UI_SIM
    W_LEDGER --> UI_WAVE
    UI_SIM -- "内嵌 srcdoc" --> UI_WAVE
    CLI --> UI_SIM
    CLI --> UI_WAVE
```

### 核心目录结构

```text
violet-nas-preview-gen/
├── violet_nas_preview_gen/
│   ├── providers/              # 数据源四层解耦 (ports / converters / calendar / transport / adapters / registry)
│   ├── wave/                   # 多周期波浪与量化预测域
│   │   ├── swings.py / parser.py / rules.py     # 艾略特波浪拐点、结构语法与几何通道
│   │   ├── features.py / nq_arms.py             # PIT 特征、NDX 现货隔夜特征与多专家集成
│   │   ├── backtest.py / scoring.py / policy.py # 21 日锚定回测、因果评分与周期验证门禁
│   │   ├── forecast.py / playbook.py / ledger.py# 实盘预测编排、应对清单与 SHA-256 预测账本
│   │   ├── sim_bridge.py / sim_render.py        # 21 日尾段接力桥接与 iframe 嵌入封装
│   │   └── svg_chart.py / html_assets.py / render.py  # 日/周 SVG 波浪图与主报告 HTML 渲染
│   ├── sim/                    # 完全独立解耦的模拟盈利与虚拟账本域（零导入 wave/ 或 cli）
│   │   ├── ports.py            # StrategyPolicyPort / ExecutionVenuePort / Roll-Free 契约
│   │   ├── policies.py         # 方案 A / B / C / 对照基准 4 套确定性策略
│   │   ├── execution.py        # NextOpenBarSimVenue（次日开盘、跳空止损、MNQ 保证金护栏）
│   │   ├── metrics.py          # 机构级指标、LTTB/MaxDD 保留降采样、逐年归因
│   │   ├── paper_ledger.py     # SHA-256 哈希链虚拟账户事件溯源账本
│   │   ├── study_runner.py     # 回测 CSV + 尾段桥接 → 模拟网格缓存器
│   │   └── html_report.py / workbench.py        # 独立离线 sim.html 渲染器与 Command 1 入口
│   ├── market.py / nq_context.py / intraday_proxy.py / barrier_risk.py / calibration.py / regime.py
│   └── cli.py                  # 统一命令行入口 (violet-nas)
├── scripts/                    # 日常一键脚本 (wave_forecast.sh / wave_backtest.sh / sync_nq.sh)
├── tests/                      # 生产测试、AST 架构边界门禁、PIT 因果与账本防篡改测试
├── data/                       # 本地行情快照、21 源上下文与永久 SHA-256 账本（JSONL）
├── artifacts/                  # wave-forecasts/ (HTML 2) · wave-sims/ (HTML 1) · wave-studies/ (回测)
└── docs/                       # 历史研究方法论、消融实验与阶段性结论归档
```

### AST 强制执行的架构边界规则

[`tests/test_architecture_design.py`](tests/test_architecture_design.py) 自动校验以下 5 条不可破坏的红线：
1. **库层禁止反向依赖 CLI**：核心包内任何模块不得导入 `violet_nas_preview_gen.cli`。
2. **领域层禁止依赖 UI 渲染器**：建模、特征、回测、评分与账本模块不得导入 `render.py` / `svg_chart.py` / `html_assets.py` / `html_report.py`。
3. **模拟域与波浪域彻底隔离**：`violet_nas_preview_gen.sim.*` **禁止导入** `violet_nas_preview_gen.wave.*`；`wave/` 核心预测模块（除编排与桥接层外）亦**禁止导入** `sim.*`。
4. **单文件内聚行数上限**：防止巨石文件回归，保持渲染与业务模块高内聚、可维护。
5. **零外部网络 UI 契约**：单测校验生成的 `sim.html` 与 `chart.html` 不含任何 `<script src>`、`<link>` 或 `https://` 外部资源依赖。

---

## 27 年闭卷实测与诚实边界

以下所有数据均直接取自当前最新封存的 27 年严格因果回测研究（`study_id: 0d4a179729d33968`，覆盖 `1999-06-30` → `2026-12-23`，共 `6,951` 个交易日；Purged Holdout 留出期 `2024-11-21` → `2026-11-23` 共 `504` 个独立起点，模拟盈利延展至最新完结日 `2026-12-23` 共 `524` 个交易日）。

### 1. 多周期预测能力（近 2 年 Purged Holdout 闭卷实测）

| 预测周期 | `nq_macro_wave` 方向胜率 | 一直看涨基准 | Brier 分数（越低越好） | 80% 收盘区间覆盖率 | 盘中防插针守住率 | 左尾破位 ROC-AUC | 实战定位 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **未来 1 天** | **54.76%** | 52.98% | **0.2478** *(vs 0.2495)* | **79.8%** | **90.3%** | **0.810** | 短线择时与防插针排雷 |
| **未来 1 周 (5d)** | **58.93%** | 55.75% | **0.2396** *(vs 0.2486)* | **80.0%** | **89.9%** | **0.658** | 核心方向参考（震荡市优势显著） |
| **未来 1 个月 (21d)** | 57.14% | 57.14% | **0.2494** *(vs 0.2627)* | **80.8%** | 86.5% | **0.599** | **侧重区间与破位风控**（不作重仓方向押注） |

### 2. 模拟盈利能力实测（`$100,000` 起步，`1.0x` 真实扣费，次日开盘成交）

#### 近 2 年留出期实测（`2024-11-21` → `2026-12-23`，`524` 个交易日）

| 账户轨道 | 策略方案 | 期末账上资产 | 区间总收益 | 年化收益 (CAGR) | 夏普比 (Sharpe) | 最大回撤 (MaxDD) | 累计扣费 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **普通 1 倍买指数**<br>(`qqq_1x`) | **方案 A · 顺势防雷** ★ | `$118,326` | `+18.33%` | `+8.43%` | `0.66` | `-17.78%` | `$1,145` |
| | **方案 B · 按波动控仓** | `$119,470` | `+19.47%` | `+8.93%` | **`0.77`** | `-16.33%` | `$948` |
| | **方案 C · 照卡片做** | `$119,623` | `+19.62%` | `+9.00%` | **`0.77`** | **`-15.34%`** | `$1,088` |
| | 对照 · 一直死拿 | `$123,492` | `+23.49%` | `+10.68%` | `0.54` | `-23.91%` | `$167` |
| **微型期货 MNQ**<br>(`$2/点`，整张合约) | **方案 A · 顺势防雷** ★ | `$118,348` | `+18.35%` | `+8.44%` | `0.65` | `-16.99%` | `$184` |
| | **方案 B · 按波动控仓** | `$114,081` | `+14.08%` | `+6.54%` | `0.58` | `-15.32%` | `$220` |
| | **方案 C · 照卡片做** | `$118,736` | `+18.74%` | `+8.61%` | **`0.74`** | **`-14.95%`** | `$173` |
| | 对照 · 一直死拿 | `$120,448` | `+20.45%` | `+9.36%` | `0.53` | `-20.46%` | `$51` |

#### 四次极端行情压力测试（`qqq_1x`，当年收益 / 当年最大回撤）

| 极端年份 | 行情特征 | 方案 A · 顺势防雷 | 方案 B · 按波动控仓 | 方案 C · 照卡片做 | 对照 · 一直死拿 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **2008** | 全球金融危机 | `-27.3%` / `-31.5%` | **`-16.6%` / `-17.6%`** | `-23.9%` / `-29.5%` | `-43.2%` / `-51.2%` |
| **2020** | 疫情熔断深 V | `+39.9%` / `-11.9%` | `+20.6%` / **`-11.1%`** | **`+41.0%`** / `-12.6%` | `+47.4%` / `-28.7%` |
| **2022** | 美联储暴力加息熊市 | `-24.4%` / `-25.3%` | **`-15.0%` / `-16.4%`** | `-16.0%` / `-17.2%` | `-33.7%` / `-35.9%` |
| **2026** | 双向高波震荡市 | `+7.4%` / `-13.5%` | **`+11.5%`** / `-10.7%` | `+8.5%` / **`-7.9%`** | `+6.6%` / `-19.7%` |

> [!IMPORTANT]
> **诚实边界与客观权衡（请务必知悉）**：
> 1. **抗跌换弹性**：本系统的核心强项是**左尾暴跌预警与回撤控制**（近 2 年与极端危机年中风险调整收益夏普比显著高于死拿）；在 20 年超长单边大牛市（`2006–2026`）中，主动风控策略因防雷减仓会牺牲一部分牛市上行弹性（20 年年化 `+6.8% ~ +7.7%` vs 死拿 `+13.8%`，但最大回撤从 `-54.9%` 压降至 `-21.4% ~ -36.5%`）。
> 2. **统计显著性与未来验证**：504 天留出集在架构迭代中曾被反复检视，真正的硬核检验标准是**从今往后逐日封存的 `wave_forward_ledger.jsonl` 与 `wave_paper_portfolio.jsonl` 真实前向样本**。
> 3. **非盘中高频系统**：当前模型基于已完结日线与跨市场宏观上下文运行；`80% 到期收盘范围` 约束的是期末收盘价，盘中风险防护请结合 `盘中防插针下限 (path_low_q20)` 与破位概率综合参考。

---

## 扩展性设计（端口与适配器）

系统对「**外部数据源**」与「**未来交易执行通道**」均预留了标准六边形端口，替换底层实现无需改动核心模型与回测代码：

### 1. 接入第三方行情 / 宏观数据源（`providers/`）

- **零代码接入本地文件**：直接把 CSV/Parquet 放进文件夹，运行 `--provider local --provider-dir /path/to/dir`。
- **代码注册自定义 SDK**（如 IBKR / Databento / Polygon / Wind）：使用 [`providers/adapters.py`](violet_nas_preview_gen/providers/adapters.py) 的 `CallbackMarketAdapter` / `CallbackContextAdapter` 并注册到 `DEFAULT_PROVIDER_REGISTRY`：

```python
from violet_nas_preview_gen.providers import (
    CallbackMarketAdapter,
    DEFAULT_PROVIDER_REGISTRY,
    ProviderBundle,
)

DEFAULT_PROVIDER_REGISTRY.register(
    "my_vendor",
    lambda **kwargs: ProviderBundle(
        market=CallbackMarketAdapter(fetch_bars=my_sdk_fetch_fn),
    ),
)
```

### 2. 未来平滑接入实盘券商执行引擎（`sim/ports.py`）

模拟盈利引擎已将「策略决策」与「订单撮合」抽象为两个纯协议：
- **`StrategyPolicyPort`**：接收当日因果 `SignalSnapshot` 与当前账户 `PortfolioState`，输出纯目标仓位与止损指令 `TargetOrder`。
- **`ExecutionVenuePort`**：当前由离线次日开盘撮合器 `NextOpenBarSimVenue` 实现；未来如需对接盈透 IBKR / 富途 / 老虎等实盘或模拟盘 API，只需实现同名 `ExecutionVenuePort` 适配器并替换注入即可，策略逻辑与账本校验零改动。

---

## 永久防篡改账本与自动清理机制

- **防盘中污染**：同步流程只吸纳 `complete == True` 的已收盘完结交易日，盘中运行绝不会把半根未走完的 K 线写入主链。
- **跨年自动换月**：`NQ`、`ES`、`YM`、`RTY` 自动按 `最新行情年份 + 2` 生成季度合约（`H / M / U / Z`），并用新合约自身前收计算真实收益率，剔除换月跳空虚盈。
- **永久账本保护**：`data/wave_forward_ledger.jsonl` 与 `data/wave_paper_portfolio.jsonl` 永不参与滚动裁剪，任意单字节篡改、删行或伪造重复日期都会在加载时触发 SHA-256 哈希链报错。
- **磁盘防膨胀**：自动保留最近 `20` 份上下文快照、`90` 份行情快照（自动保护被历史研究与账本引用的快照）、`60` 份 `wave-forecasts`、`60` 份 `wave-sims` 以及 `10` 份 `wave-studies`。

---

## 质量门禁与测试套件

项目内置 **16+ 生产与架构回归测试套件（256+ 用例）**，覆盖 AST 分层边界、时间点零泄露（PIT）、21 日回测/实盘逐位一致、换月剥离免疫、保证金与跳空止损物理约束、SHA-256 账本防篡改及离线单文件 HTML 断言：

```bash
# 一键运行全套生产核心与架构门禁测试
PYTHONPATH=.:tests .venv/bin/pytest -q \
  tests/test_architecture_design.py \
  tests/test_sim_engine.py \
  tests/test_paper_portfolio.py \
  tests/test_sim_render.py \
  tests/test_v3_engine_parity.py \
  tests/test_v3_forecast_render_ledger.py \
  tests/test_v3_review_fixes.py \
  tests/test_v3_workflow_polish.py \
  tests/test_wave_engine.py \
  tests/test_wave_ledger.py \
  tests/test_wave_nq_upgrade.py \
  tests/test_barrier_risk.py \
  tests/test_calibration_aci.py \
  tests/test_intraday_proxy.py \
  tests/test_market_update.py \
  tests/test_providers_di.py
```

---

## 历史研究沿革与文档索引

本项目由早期严格因果实验（v0.1 → v0.4）逐步演进而来，所有历史消融记录、负面结论与实验归档均完整保留于 `docs/` 与 `artifacts/studies/`，便于学术审计与方法复核：

<details>
<summary><b>展开查看全部历史方法论文档与阶段性研究报告（docs/ 索引）</b></summary>

### 基础方法论与数据流
- [方法论与实验定义](docs/methodology.md) · [数据流设计与时间边界](docs/data-flow.md) · [目标日解读与概率平票说明](docs/direction-and-target.md) · [波动率与精确时刻 PIT 重建](docs/volatility-results.md)

### 阶段性里程碑与前向验证
- [第一轮 54 组对照与 504 起点留出评估](docs/first-study.md)
- [v0.2 工程修复记录](docs/fixes-v0.2.md) · [v0.3 下跌识别优化计划](docs/optimization-plan-v2.md) · [v0.3 实际结果与消融](docs/optimization-results-v0.3.md)
- [v0.4 样本外概率校准机制设计](docs/optimization-plan-v0.4.md) · [v0.4 机制结论](docs/mechanism-results-v0.4.md)
- [真实前向研究采集与续接批次说明](docs/forward-validation.md)

### 波浪几何、支撑破位与跨市场信号消融
- [趋势决策主线与验收规则](docs/trend-decision-path.md) · [最新支撑破位时机实验](docs/support-timing-results.md)
- [波浪向量构造与历史配对](docs/wave-vector-results.md) · [两级嵌套波浪推进/调整实验](docs/nested-wave-results.md) · [概率校准与数学上限](docs/wave-reliability-results.md) · [成交量与五日终点路径](docs/wave-volume-and-endpoint.md)
- [终点预测优化汇总](docs/endpoint-research-results.md) · [后四日 AUC 诊断](docs/remainder-signal-results.md) · [公开 NQ 盘中数据核验](docs/intraday-remainder-comparison.md)

### 经典独立引擎与 v0.4 复现命令（归档保留）
```bash
# 经典 ForecastEngine 1d/5d 预测与时点回查
.venv/bin/violet-nas predict --as-of latest
.venv/bin/python -m violet_nas_preview_gen.pit --target-date both

# 校验并复用 v0.4 封存机制实验（不覆盖原结果）
.venv/bin/python -m experiments.v0_4.run --study artifacts/studies/6b3e1519fde443318bc7e60f7ef46711
PYTHONPATH=. .venv/bin/python scripts/report_mechanism_v0_4.py
```

</details>

---

## 免责声明

本项目为个人量化方法论研究、历史数据因果验证与离线模拟账本工具，所有输出概率、波浪结构、价格区间、破位警报及虚拟账户模拟收益均基于历史统计规律，**仅供参考与科研复盘，不构成任何证券、期货或衍生品的投资建议**。金融市场存在极端跳空与流动性枯竭风险，历史模拟收益不代表未来实盘表现。
