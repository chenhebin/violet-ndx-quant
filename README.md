<div align="center">

# 🌌 `violet-nas-preview-gen`

**纳指 100（`NQ1!` / `MNQ` / `QQQ`）严格因果量化预测、左尾防雷预警与模拟盈利系统**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Causal PIT](https://img.shields.io/badge/Causality-Strict%20PIT%20%7C%20Zero--Lookahead-1D4ED8)](#-量化预测能力27-年闭卷实测)
[![Offline UI](https://img.shields.io/badge/Delivery-Single--File%20HTML-7C3AED)](#-正式上手与日常命令)
[![Architecture](https://img.shields.io/badge/Architecture-Hexagonal%20%7C%20AST--Guarded-0F766E)](#-系统架构与扩展)
[![Ledger](https://img.shields.io/badge/Audit-SHA--256%20Ledger-B45309)](#-后续闭环与历史数据存储)

[💰 盈利能力](#-盈利能力拿-10-万美金照着做能赚多少) · [🎯 量化概率](#-量化预测能力27-年闭卷实测) · [🚀 正式上手](#-正式上手与日常命令) · [🗄️ 后续闭环与数据存储](#-后续闭环与历史数据存储) · [🏛️ 架构与扩展](#-系统架构与扩展) · [✅ 测试与归档](#-测试门禁与历史文档)

</div>

---

## 💰 盈利能力：拿 10 万美金照着做，能赚多少？

> 💡 **为什么先看钱？** 预测再花哨，最终都要落到「**扣完手续费和滑点后，能不能稳稳赚钱、暴跌时能不能少亏**」。以下全部数据基于 **严格因果（今天收盘出信号 → 明天开盘价撮合）**、**剥离期货换月虚盈**、**`1.0x` 真实佣金滑点** 实测（最新封存研究 `0d4a179729d33968`）。

### 1. 近 2 年闭卷模拟战绩（`2024-11-21` → `2026-12-23`，起始 `$100,000`）

| 账户轨道 | 🟢 方案 A · 顺势防雷 ★ | 🔵 方案 B · 按波动控仓 | 🟡 方案 C · 照卡片做 | ⚪ 对照 · 一直死拿 |
| :--- | :---: | :---: | :---: | :---: |
| **普通 1 倍买指数 (`qqq_1x`)** | **`$118,326`** (`+8.4%`/年)<br>夏普 `0.66` · 最大回撤 `-17.8%` | **`$119,470`** (`+8.9%`/年)<br>夏普 **`0.77`** · 最大回撤 `-16.3%` | **`$119,623`** (`+9.0%`/年)<br>夏普 **`0.77`** · 最大回撤 **`-15.3%`** | `$123,492` (`+10.7%`/年)<br>夏普 `0.54` · 最大回撤 `-23.9%` |
| **微型期货 (`MNQ $2/点`)** | **`$118,348`** (`+8.4%`/年)<br>夏普 `0.65` · 最大回撤 `-17.0%` | **`$114,081`** (`+6.5%`/年)<br>夏普 `0.58` · 最大回撤 `-15.3%` | **`$118,736`** (`+8.6%`/年)<br>夏普 **`0.74`** · 最大回撤 **`-15.0%`** | `$120,448` (`+9.4%`/年)<br>夏普 `0.53` · 最大回撤 `-20.5%` |

### 2. 四次极端行情抗跌压力测试（`qqq_1x` 当年收益 / 当年最大回撤）

| 极端年份 | 行情特征 | 🟢 方案 A · 顺势防雷 | 🔵 方案 B · 按波动控仓 | 🟡 方案 C · 照卡片做 | ⚪ 对照 · 一直死拿 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **2008** | 全球金融危机 | `-27.3%` / `-31.5%` | **`-16.6%` / `-17.6%`** | `-23.9%` / `-29.5%` | `-43.2%` / `-51.2%` |
| **2020** | 疫情熔断深 V | `+39.9%` / `-11.9%` | `+20.6%` / **`-11.1%`** | **`+41.0%`** / `-12.6%` | `+47.4%` / `-28.7%` |
| **2022** | 加息大熊市 | `-24.4%` / `-25.3%` | **`-15.0%` / `-16.4%`** | `-16.0%` / `-17.2%` | `-33.7%` / `-35.9%` |
| **2026** | 双向高波震荡市 | `+7.4%` / `-13.5%` | **`+11.5%`** / `-10.7%` | `+8.5%` / **`-7.9%`** | `+6.6%` / `-19.7%` |

### 3. 四大方案大白话解读（交互工作台一键切换与自定义日期算账）

| 方案 | 一句话怎么赚钱 / 防亏 | 仓位与止损机制 |
| :--- | :--- | :--- |
| 🟢 **方案 A · 顺势防雷** ★ (`long_only_risk_managed`) | **只做多，嗅到暴跌味就先减仓** | 底仓 `65%`，看涨加至 `100%`，破位警报砍至 `25%` + 盘中防插针止损 |
| 🔵 **方案 B · 按波动控仓** (`vol_target_cta`) | **行情晃得越猛，仓位压得越轻** | `14%` 目标波动率动态控仓（`-50% ~ +100%`），20 年最大回撤仅 `-21.4%` *(死拿 `-54.9%`)* |
| 🟡 **方案 C · 照卡片做** (`card_discipline`) | **只按卡片明确信号出手，没把握就空仓** | 信号明确看多入场（`55% ~ 100%`），方向冲突强制 `0%` 空仓等待 |
| ⚪ **对照 · 一直死拿** (`benchmark_bh`) | **第一天满仓买入，跌再狠也不动** | 全程 `100%` 满仓，用作检验模型真实超额与抗跌价值的诚实标尺 |

> ⚠️ **先把话说透**：本系统的核心盈利方式是**「保命抗跌 + 震荡市提夏普」**，而不是单边疯牛里加杠杆赌暴富。近 2 年与极端危机中风险调整收益显著优于死拿；但在 20 年超长单边牛市里，防雷减仓会牺牲部分弹性（20 年年化 `+6.8%~+7.7%` vs 死拿 `+13.8%`，换来最大回撤腰斩）。

---

## 🎯 量化预测能力（27 年闭卷实测）

盈利与抗跌的底层驱动力，来自 **`1999-06-30` → `2026-12-23`（`6,951` 交易日）** 严格因果建模——融合 `NDX` 现货真隔夜拆解、21 源期权/宏观面板、GJR-EWMA + Viterbi Jump Model 左尾雷达与艾略特波浪结构，并在近 2 年 Purged Holdout（`504` 个独立起点）闭卷检验：

| 预测周期 | 方向胜率 *(vs 一直看涨)* | Brier 分数 *(越低越准)* | 80% 收盘区间覆盖 | 盘中防插针守住率 | 左尾破位 ROC-AUC | 实战定位 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **未来 1 天** | **54.76%** *(52.98%)* | **0.2478** *(vs 0.2495)* | **79.8%** | **90.3%** | **0.810** | 🎯 短线择时与防插针排雷 |
| **未来 1 周 (5d)** | **58.93%** *(55.75%)* | **0.2396** *(vs 0.2486)* | **80.0%** | **89.9%** | **0.658** | ⭐ 核心方向与仓位锚点 |
| **未来 1 个月 (21d)** | 57.14% *(57.14%)* | **0.2494** *(vs 0.2627)* | **80.8%** | 86.5% | **0.599** | 🧭 侧重区间边界与破位风控 |

- 📐 **零口径分裂**：固定 `21` 交易日锚点重训 + 连续滚动 ACI 状态，**历史回测与每日实盘 0-ULP 同引擎一致**；严格解耦「到期结算日」与「波浪变盘窗口」。

---

## 🚀 正式上手与日常命令

### 1. 环境安装（Python 3.11+，零数据库 / 零 CDN）

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install -e '.[dev]'
```

### 2. 日常 2 条核心命令（双 HTML 解耦联动）

```bash
# 🔮【主力命令】自动同步最新行情 → 三周期预测 → 自动联动生成 sim.html 并内嵌进 chart.html → 打开浏览器
./scripts/wave_forecast.sh --open

# 💹【独立工作台】单独刷新/查看模拟盈利工作台（支持手动选日期与本金算账）→ 打开 sim.html
.venv/bin/violet-nas wave-sim --open
```

```mermaid
flowchart LR
    CMD1["violet-nas wave-sim"] --> HTML1["HTML 1: artifacts/wave-sims/latest/sim.html"]
    CMD2["violet-nas wave-forecast"] --> CMD1
    HTML1 -- "srcdoc 无缝内嵌 + 自适应高度" --> HTML2["HTML 2: artifacts/wave-forecasts/latest/chart.html"]
```

> 💡 **高频提速 & 代理**：同一天复跑加 `--no-sync` 约 4 秒秒开；代理环境自动感知 `VIOLET_NAS_PROXY` / `HTTPS_PROXY` / 系统代理。

### 3. 常用命令与场景速查

| 命令 | 核心用途 | 常用参数 |
| :--- | :--- | :--- |
| `./scripts/wave_forecast.sh` | 🔮 每日实盘主报告 (`chart.html`) | `--open` · `--no-sync` · `--skip-backtest` · `--offline-context` · `--as-of YYYY-MM-DD` · `--provider local --provider-dir PATH` |
| `.venv/bin/violet-nas wave-sim` | 💹 独立模拟盈利工作台 (`sim.html`) | `--open` · `--start-date 2022-01-03 --end-date 2022-12-30` · `--initial-capital 50000` · `--cost-mult 1.0\|2.0\|3.0` |
| `./scripts/wave_backtest.sh` | 🧪 27 年闭卷回测 (`report.md`) | `--sync` · `--force` · `--offline-context` |
| `./scripts/sync_nq.sh` | 🔄 全链路同步行情与 21 源上下文 | `--full` · `--refresh-contracts` · `--skip-context` |

---

## 🗄️ 后续闭环与历史数据存储

### 1. 每日实盘跟踪闭环（杜绝事后诸葛亮）

每天美股收盘后运行一次 `./scripts/wave_forecast.sh --open`，系统会自动完成 4 件事：
1. **增量拉取已收盘日线**：仅收录 `complete == True` 的完结场次，盘中运行绝不污染主链。
2. **自动对账昨日承诺**：拿今天真实开盘价、最低价和收盘价，自动结算昨天封存的预测与 `$100k` 虚拟存折盈亏。
3. **封存「下个开盘日操作参考」**：把明天开盘目标仓位与盘中保命止损线写入永久 SHA-256 哈希链账本，不可篡改。
4. **自动清理防膨胀**：自动保留最近 `90` 份行情、`20` 份上下文、`60` 份 `wave-forecasts`、`60` 份 `wave-sims` 与 `10` 份 `wave-studies`，永久账本永不删除。

### 2. 全部 27 年历史纳指期货数据存在哪里？

所有 **1999-06-30 至今（`6,951` 交易日）** 的历史数据统一本地化存在项目根目录 **`data/`** 下（`data/` 与 `artifacts/` 已写入 [`.gitignore`](.gitignore) 不进 Git；新机器首次运行 `./scripts/sync_nq.sh` 或 `./scripts/wave_forecast.sh --open` 会自动补齐全部历史）：

| 数据资产 | 本地存储路径 | 说明 |
| :--- | :--- | :--- |
| ⭐ **27 年无换月跳空连续主链** | `data/derived/<sha256>/continuous.parquet` | **所有建模、回测与模拟的唯一标准表**（约 `700 KB`，已用到期合约剥离季度换月价差，含 OHLCV、`contract / roll / return / index_*`） |
| 📦 **原始 `NQ1!` 主连快照** | `data/snapshots/<snapshot_id>/bars.parquet` | 不可变版本快照（附 `manifest.json`、`received.parquet` 与原始帧 `raw/`） |
| 📜 **历年真实到期季月合约** | `data/contracts/NQ{H\|M\|U\|Z}{YYYY}/` | `112+` 份真实到期合约（`NQH2000`～`NQZ2028`），跨年自动延展 2 年 |
| 🌐 **21 源宏观与现货上下文** | `data/context/latest/` | 软链至最新快照：含 `tv_ndx.parquet`（纳指现货）、`tv_es/ym/rty/sox`、`us02y/us10y`、CBOE `vxn/vix/skew/cor1m`、FRED 流动性周报及 `peer_contracts/`（258 份跨指数合约） |
| 🗂️ **本地版本索引库** | `data/registry.sqlite3` | 记录每次同步与连续链的 SHA-256 指纹及最新生效指针 |
| 🔐 **永久防篡改前向账本** | `data/wave_forward_ledger.jsonl`<br>`data/wave_paper_portfolio.jsonl` | 实盘预测留痕与 `$100k` 每日虚拟存折（Append-Only + SHA-256 哈希链） |

**4 行 Python 直接读取全部 27 年历史纳指期货连续主链：**

```python
import pandas as pd
from violet_nas_preview_gen.project import Project
from violet_nas_preview_gen.market import load_continuous_market

df = pd.read_parquet(load_continuous_market(Project()))
print(len(df), df["date"].iloc[0], "->", df["date"].iloc[-1])
```

---

## 🏛️ 系统架构与扩展

采用 **六边形分层架构（Ports & Adapters）**，由 [`tests/test_architecture_design.py`](tests/test_architecture_design.py) 通过 **AST 静态检查**强制守住依赖红线（核心库 ↛ CLI、领域层 ↛ UI 渲染、`sim/` ↛ `wave/`）：

```mermaid
flowchart TD
    L1["providers/ 数据适配层: TradingView · 21源宏观 · LocalDir · ProxyTransport"]
    L2["wave/ 因果预测与波浪域: 21日锚定回测 · NDX真隔夜 · 左尾雷达 · 前向账本"]
    L3["sim/ 独立模拟盈利域 (零 wave 依赖): 4套策略 · 次日开盘撮合 · 虚拟$100k账本"]
    L4["离线单文件交付 & CLI: sim.html (HTML 1) 内嵌至 chart.html (HTML 2)"]
    L1 --> L2
    L2 -. "纯 dict / DataFrame 契约" .-> L3
    L3 --> L4
    L2 --> L4
```

- 🔌 **替换数据源零改核心代码**：本地文件直接传 `--provider local --provider-dir <目录>`；自定义 SDK 通过 [`providers/adapters.py`](violet_nas_preview_gen/providers/adapters.py) 注册至 `DEFAULT_PROVIDER_REGISTRY`。
- 🤖 **平滑升级实盘券商 API**：[`sim/ports.py`](violet_nas_preview_gen/sim/ports.py) 已抽象 `StrategyPolicyPort` 与 `ExecutionVenuePort`，未来对接 IBKR / 富途等 API 只需替换撮合适配器，策略与账本校验零改动。

---

## ✅ 测试门禁与历史文档

```bash
# 运行核心架构、模拟引擎、账本防篡改与波浪预测回归测试（16 套件）
PYTHONPATH=.:tests .venv/bin/pytest -q \
  tests/test_architecture_design.py tests/test_sim_engine.py tests/test_paper_portfolio.py tests/test_sim_render.py \
  tests/test_v3_engine_parity.py tests/test_v3_forecast_render_ledger.py tests/test_v3_review_fixes.py tests/test_v3_workflow_polish.py \
  tests/test_wave_engine.py tests/test_wave_ledger.py tests/test_wave_nq_upgrade.py \
  tests/test_barrier_risk.py tests/test_calibration_aci.py tests/test_intraday_proxy.py tests/test_market_update.py tests/test_providers_di.py
```

<details>
<summary><b>📚 展开查看 v0.1–v0.4 历史研究文档索引（docs/）与归档命令</b></summary>

- **方法论与基础**：[方法论与实验定义](docs/methodology.md) · [数据流设计](docs/data-flow.md) · [目标日与平票解读](docs/direction-and-target.md) · [波动率与精确时刻重建](docs/volatility-results.md)
- **阶段里程碑**：[首轮 54 组留出评估](docs/first-study.md) · [v0.2 修复](docs/fixes-v0.2.md) · [v0.3 优化计划](docs/optimization-plan-v2.md) · [v0.3 结果](docs/optimization-results-v0.3.md) · [v0.4 机制设计](docs/optimization-plan-v0.4.md) · [v0.4 结论](docs/mechanism-results-v0.4.md) · [真实前向采集](docs/forward-validation.md)
- **波浪与信号消融**：[趋势决策主线](docs/trend-decision-path.md) · [支撑破位时机](docs/support-timing-results.md) · [波浪向量](docs/wave-vector-results.md) · [两级嵌套波浪](docs/nested-wave-results.md) · [概率校准上限](docs/wave-reliability-results.md) · [成交量与五日路径](docs/wave-volume-and-endpoint.md) · [终点研究汇总](docs/endpoint-research-results.md) · [后四日 AUC](docs/remainder-signal-results.md) · [盘中数据对照](docs/intraday-remainder-comparison.md)
- **归档命令**：`.venv/bin/violet-nas predict --as-of latest` · `.venv/bin/python -m violet_nas_preview_gen.pit --target-date both` · `.venv/bin/python -m experiments.v0_4.run --study artifacts/studies/6b3e1519fde443318bc7e60f7ef46711`

</details>

---

> ⚠️ **免责声明**：本项目仅用于个人量化研究、因果方法验证与离线模拟复盘；历史模拟收益已多次检视，最终硬核检验以每日封存的真实前向账本为准，所有输出**不构成任何投资建议**。
