# violet-nas-preview-gen

纳指 100 期货（`CME_MINI:NQ1!`）多周期因果量化与艾略特波浪预测系统。支持 **未来 1 天、1 周（5 交易日）、1 个月（21 交易日）** 的涨跌方向概率（融合隔夜/日内行为分解、期权宏观与跨指数面板）、80% 自适应价格区间（Split-CQR + ACI）、全三周期左尾支撑破位风险预警（非对称 GJR-EWMA + Viterbi DP Jump Model + 在线正交化）、二阶段今日出手/观望建议，以及零外部依赖的离线交互波浪图。

## 日常实盘一键使用指南（推荐）

所有预测入口（`wave-forecast` / `predict`）现已内置 **Stage-0 前置数据同步流程（`pre_forecast_sync`）**：每次发起实盘预测前都会**自动联网增量同步**最新已完结的美股交易日线、到期季月合约及 21 源期权/宏观/宽度跨市场快照，并校验 CME 交易所完结场次（无需再手动记忆 `--sync`；兼容保留 `--sync`，完全离线复查可显式加 `--no-sync`）。

```bash
# 每日主力命令（默认自动执行前置数据同步 + 生成单文件离线 HTML 交互报告并打开）
./scripts/wave_forecast.sh --open
```

固定最新快捷路径（每次预测目录仅产出 **1 个单文件 `chart.html`**，完整留痕与量化审计 JSON 内嵌于底部 `data-role="audit-trail"` / `data-role="audit-json"` 标签供程序回溯提取）：
- 最新单文件预测报告与交互图：`artifacts/wave-forecasts/latest/chart.html`
- 最新 27 年回测成绩单：`artifacts/wave-studies/latest/report.md`

常用快捷参数与备用入口：

```bash
# 同一天刚跑完、只想跳过联网复用本地快照与回测缓存秒开（约 4.5 秒直接出结果）
./scripts/wave_forecast.sh --no-sync --open

# 新交易日自动前置同步后秒级出最新波浪图与预测（跳过约 2 分钟的 27 年历史成绩单重刷）
./scripts/wave_forecast.sh --skip-backtest --open

# 某个外部免费宏观网源临时维护超过 10 天时，只前置同步纳指主连并显式降级为纯纳指量价+波浪模式
./scripts/wave_forecast.sh --offline-context --open

# 完全断网环境（跳过前置联网同步 + 关闭外部上下文，纯本地运行）
./scripts/wave_forecast.sh --no-sync --offline-context --open

# 仅单独同步纳指主连、跨年到期合约及 21 源外部上下文快照
./scripts/sync_nq.sh

# 核心量化引擎（ForecastEngine 1d/5d，同样默认自动执行前置同步）实盘预测
.venv/bin/violet-nas predict --as-of latest

# 切换外部数据源（端口-适配器 / 依赖注入 IoC）：前置同步自动从本地 CSV/Parquet 文件夹转换入库并预测
./scripts/wave_forecast.sh --provider local --provider-dir /path/to/vendor_csv_folder --open
```

### 数据源分层与依赖注入（Ports & Adapters / IoC）扩展说明

系统采用四层解耦设计（`violet_nas_preview_gen/providers/`）：
1. **抽象端口（`providers/ports.py`）**：`MarketDataProvider`、`ContextDataProvider`、`SessionCalendarPort` 及 Phase-3 可选端口 `IntradayMicrostructureProvider` / `OptionsDealerFlowProvider` 纯领域协议，不绑定任何供应商。
2. **通用数据格式转换器（`providers/converters.py`）**：`BarFrameConverter`、`SeriesFrameConverter`、`WeeklyMacroReleaseConverter`（强制周报 PIT 发布滞后含联邦假期顺延）及 `IntradaySummaryConverter` / `DealerFlowConverter`，自动把第三方 CSV/Parquet/JSON/DataFrame 转换为标准落盘契约，并由纯规则 `RuleBasedCmeCalendar` 自动补齐 CME 收盘时间戳。
3. **可插拔适配器（`providers/adapters.py`）**：内置默认 `TradingViewMarketAdapter` + `PublicMacroContextAdapter`、零配置的本地目录适配器 `LocalDirectoryMarketAdapter` / `LocalDirectoryContextAdapter`，以及十行代码即可接入盈透 IBKR / Databento / Polygon / Wind SDK 的函数式适配器 `CallbackMarketAdapter` / `CallbackContextAdapter`。
4. **注册表控制反转（`providers/registry.py`）**：通过 `DEFAULT_PROVIDER_REGISTRY.register("my_vendor", factory)` 注册新数据源后，业务入库与下游量化/波浪模型代码**零修改**即可通过 `--provider my_vendor` 或 `update_market(project, provider=...)` 运行。

> **防呆与跨年保障**：
> - **强制前置同步 + 未同步硬拦截**：`forecast_wave` 与 `predict_or_train` 默认先执行 `pre_forecast_sync` 同步至最新已完结 CME 场次，并在简报中标注中美时差与盘中未收盘场次的预计北京时间完结时刻；即便显式传 `--no-sync` 跳过同步，1 小时收盘结算门禁也会立即拦截落后于最新完结交易日的旧快照。
> - **盘中防污染**：盘中运行同步只会吸纳 `complete == True`（已收盘完结）的日线，绝不会把未走完的半根 K 线写入历史快照。
> - **跨年自动换合约**：`NQ`、`ES`、`YM`、`RTY` 均按 `最新行情年份 + 2` 动态生成 `H/M/U/Z` 季度合约并剔除换月假跳空，2027、2030 年及以后无需手工改年份。
> - **历史快照自动防膨胀**：系统默认保留最近 20 份外部宏观快照、最近 90 份主行情/连续链快照（自动保护所有被历史实验与前向账本引用的快照）、最近 60 份每日波浪预测以及最近 20 份波浪回测成绩单，长年运行无需手动清盘。

---

## 历史研究沿革与方法论归档

纳指100期货日线预测研究项目。输出未来1个和5个交易日的方向概率，以及期限终点的80%价格区间。模型逻辑在本项目独立编写，历史与增量行情来自 TradingView。

**项目用途是提前预测指定未来时点的走势。** 当前支持在完整交易日行情可用后，分别回答第 1、第 5 个交易日结算价相对本次起点上涨或下跌的概率（以非平盘为条件）。盘中某个钟点或其他期限尚待单独建模与验证。波浪、支撑破位等中间现象对目标时点方向的贡献，须以提前封存的预测检验。[最新支撑实验](docs/support-timing-results.md)

第一轮开发、54组历史比较和504个起点的留出评估已完成。[查看实际结果与运行入口](docs/first-study.md)：一日正确率54.56%，五日55.95%；本轮没有证明优于简单基线。

当前版本为0.3.0。四项工程修复和本轮下跌识别优化实验已完成；新候选没有通过验收，本研究选型保留频率基线。新候选一日仍全部看涨，五日仅识别7/222次下跌，不能宣称优化成功。[本轮实际结果、前后对比与运行入口](docs/optimization-results-v0.3.md) · [此前修复记录](docs/fixes-v0.2.md) · [原优化计划](docs/optimization-plan-v2.md)。原研究与预测文件保留，旧版代码位于 `artifacts/code-archives/`。

按指定目标日查正式概率及波浪证据，打开同时生成的中文报告。[使用方法与实际样例](docs/direction-and-target.md#同时查看正式预判与波浪证据)

## 模型研究主线

先判定近 20 日趋势及近 5 日价格是否回调、破位，再用已确认的波浪结构、逆势成交量和纳指相对期权波动预期逐层修正。每层输出概率、样本支持度及相对上一层的增益。该路径以研究候选身份接受原有验收。[主线、分支和验收规则](docs/trend-decision-path.md)

波浪数学实验将已确认摆动与当前未完成段编码为价格振幅和交易日时长向量，比较相近历史波段，输出有样本依据的终点概率。[离散浪形、向量构造和配对结果](docs/wave-vector-results.md)

两级波浪实验检验同一大浪内的小浪推进和调整能否区分未来终点涨跌。[判断方法与一日、五日结果](docs/nested-wave-results.md) · [概率校准、数学上限和进行中小浪的检验](docs/wave-reliability-results.md) · [成交量与五日终点的路径实验](docs/wave-volume-and-endpoint.md)

价格主模型、五日分段和波浪增量的对照研究，以及完整前向验收入口，见 [终点预测优化结果](docs/endpoint-research-results.md)。 [后四日 AUC 诊断与日线对照](docs/remainder-signal-results.md) · [公开 NQ 盘中数据核验与同日对照](docs/intraday-remainder-comparison.md)。

## 环境

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

本次开发环境使用 Python 3.13。项目支持 Python 3.11及以上，依赖锁文件记录本次实际运行版本。

## 数据同步

在项目根目录一行执行（封装了 `sync -> sync-contracts -> prepare-data -> validate-data` 完整流程，默认统一采用最后成交价 `settlement-as-close=false`，避免 TradingView EOD 口径随时间漂移）：

```bash
# 日常增量更新（仅补齐最近行情与活跃合约）
./scripts/sync_nq.sh

# 全量重建历史并刷新全部到期合约
./scripts/sync_nq.sh --full
```

也可直接调用 CLI 或 Python 函数 `violet_nas_preview_gen.market.update_market()`，或分步执行：

```bash
.venv/bin/violet-nas update-data          # 增量一键更新（加 --full 全量重建）
.venv/bin/violet-nas sync
.venv/bin/violet-nas sync-contracts
.venv/bin/violet-nas prepare-data
.venv/bin/violet-nas validate-data
```

首次同步从1999年开始请求历史，实际覆盖由数据源决定。后续同步重取最近10个交易日并补齐新数据。`sync --full` 创建完整刷新版本，`sync-contracts --refresh` 刷新到期月份合约；若切换收盘口径（`--settlement-as-close`），须以 `--full` 重建。公开 WebSocket 可能失败，原始响应和失败原因会保存在本项目内，重试成功后再推进数据版本。

每根主连日线与实际到期月份合约的开高低结算价匹配。换月收益使用新合约自身的前一交易日结算价作为分母，连续收益重新连接。原始交易日历中的缺口会保留在 manifest，历史节假日元数据的完整性需要结合后续独立数据核对。

## 研究与盲测

```bash
.venv/bin/violet-nas register-study
.venv/bin/violet-nas backtest --study artifacts/studies/返回的研究ID
.venv/bin/violet-nas holdout --study artifacts/studies/返回的研究ID
.venv/bin/violet-nas report --study artifacts/studies/返回的研究ID
```

登记会冻结代码、数据哈希、候选集合及504个预测起点的留出集。开发期末尾按最长标签跨度留出间隔。开发比较包含三个基线，以及六个特征组、两种算法、两种训练窗口，共27个配置，每个期限分别运行。

预测在独立进程中逐日执行。该进程接收截至当日的观测，训练标签按成熟日期过滤。预测先封存，独立评分器随后读取未来结果。留出评估首次开始后冻结选型，失败可以在同一代码、数据和选型下恢复。历史回放使用当前供应商历史版本，记录既往研究暴露情况。

旧研究不能用新代码继续开发或预测；`report`可只读渲染归档结果，输出新的报告文件。新研究须重新登记。重新登记本身不会消除历史数据已经被查看的事实，后续优化需按新计划保留新的独立证据。

首批真实前向研究已登记，按交易日起点封存挑战者和基线概率，待固定检查点一次评分。[查看记录命令、时间窗口与验收规则](docs/forward-validation.md)

2026-11-18 恢复后登记了续接批次，原批次保留 11 月 17 日发行缺失。最新行情已补齐至 11 月 17 日。同步与封存命令以及续接记录见[前向采集说明](docs/forward-validation.md#2026-11-18-恢复后的续接批次)。

## 预测与模型

```bash
.venv/bin/violet-nas predict --as-of latest
.venv/bin/violet-nas predict --as-of latest --study artifacts/studies/返回的研究ID
.venv/bin/violet-nas predict --as-of 2025-01-02 --study artifacts/studies/返回的研究ID
.venv/bin/violet-nas train --as-of latest --study artifacts/studies/返回的研究ID
```

省略 `--study` 时使用预定义的基础逻辑回归研究配置。使用研究选型预测历史日期时，该日期必须晚于该研究的开发期。`latest` 检查本地行情是否达到最近应完成交易日，过期时提示同步。结果保存为 JSON、中文 Markdown 和带哈希的本地模型。

日常预测与回放共用 `ForecastEngine`。研究预测以留出起点为调度起点；默认配置以暖机、训练和校准边界共同确定起点。均按21个观测日重训，`train`也遵守同一调度。首次调用重建到目标日期的状态，后续从校验过的持久化状态继续；历史日期回查会从过去重建，避免使用未来拟合的模型。

0.3版已完成新的有限候选研究，使用本轮研究ID时输出标为 `research_only_no_independent_forward_validation`，选型为频率基线；候选没有通过门槛。省略 `--study` 的输出仍标为 `unvalidated_configuration`。不能把旧研究ID传入新代码来继承旧成绩。

方向概率以非零收益为条件，精确平盘单列。价格区间以预测日结算价为基准，采用剔除换月价差后的连续分析口径。预测正确率与交易盈利能力具有不同评价口径。

按指定目标交易日查询当前归档可给出的概率：`.venv/bin/python -m violet_nas_preview_gen.pit --target-date YYYY-MM-DD`。用 `--target-date both` 查看两个具体日期、涨跌概率、历史底数及当日特征对方向判断的作用。[为什么经常显示看涨，以及如何解读平票](docs/direction-and-target.md)

带时区的精确时刻查询使用 `.venv/bin/python -m violet_nas_preview_gen.pit --as-of <ISO时间>`。它从该时刻之前创建且通过校验的本地行情版本重建预测。[运行示例及时点限制](docs/volatility-results.md#按指定时刻重建预测)

## 结构与定义

Python 包依次包含行情通信、版本化存储、因果特征、模型训练、独立进程回放、评分及研究管理。数据位于 `data/`，模型、报告、预测和实验位于 `artifacts/`，用户资料副本位于 `references/`。

波浪识别采用可复现的几何候选和软特征，包含多尺度摆动、推进、ABC、三角收敛、低方向效率的联合调整候选、延伸后回撤和跨尺度子浪计数。`combination` 表示几何候选，完整WXY语法与无限递归浪级超出当前识别器能力。未匹配结构具有显式状态，形态分数与预测概率分别记录。

研究依据、工程参数和来源差异详见 [方法论与实验定义](docs/methodology.md)。

时间边界、数据版本和材料映射详见 [数据流设计](docs/data-flow.md)。

## v0.4 机制实验（独立研究代码）

本轮固定BASIC特征和逻辑回归，比较A—E五种训练时效／校准流程。实验实现在 `experiments/v0_4/`；生产包仍为0.3.0，旧研究、数据和预测默认配置保持不变。新账本只使用历史上实际发出的样本外概率，结果成熟后才能用于校准。

方案见 [v0.4设计](docs/optimization-plan-v0.4.md)，实验解读见 [v0.4结论](docs/mechanism-results-v0.4.md)，完整结果见 [封存实验报告](artifacts/studies/6b3e1519fde443318bc7e60f7ef46711/results.md)。历史已经暴露，不构成新盲测；盘中路径及新的波浪组合尚未进入本轮训练。

```bash
# 校验并复用封存结果，不重跑或覆盖原实验
.venv/bin/python -m experiments.v0_4.run --study artifacts/studies/6b3e1519fde443318bc7e60f7ef46711

# 复核逐行等价、账本信息边界并生成同内容报告
PYTHONPATH=. .venv/bin/python scripts/report_mechanism_v0_4.py
```
