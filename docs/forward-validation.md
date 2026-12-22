# NQ 前向预测与一次性验收

2026-11-17 已冻结真实前向协议。首个预测起点为 2026-11-17（交易所交易日），第 252 个起点预计是 2027-11-17，第 252 个起点的五日结果预计在 2027-11-24 完成。档案使用注册当时的供应商交易日历，因此未来特别交易安排如与冻结日历冲突，会明确报出不一致。交易所会更新节日时段。[CME 交易时段与节假日日历](https://www.cmegroup.com/trading-hours.html)

使用 v0.3 在打开历史比较期前已指定的下跌结构挑战者，以及频率、始终看涨两项基线。挑战者未通过原开发期晋级门槛，本期是研究侧影子评估。参数、对应旧回放的重训日历、1 日／5 日标签、非零收益规则和 0.5 阈值在前向预测开始前冻结。相对频率基线的 Brier、下跌召回与精确率、平衡正确率和区块置信区间继续使用原口径。同步记录相对始终看涨的成对方向正确率区间。

## 日常运行

以下命令从项目根目录执行。首日预计可记录窗口为北京时间 2026-11-18 06:10 起，到 07:00 前。以后查看 `status` 的 UTC 时间，以归档内记录的实际数据可用时刻及冻结的下一个交易时段开盘为准。

```bash
protocol=artifacts/forward/4a48775dac954dabbac4fc7d3dac0acd-2026-11-17
.venv/bin/python -m violet_nas_preview_gen.forward status --protocol "$protocol"

# 当日起点已完成且下一交易时段尚未开盘时，同步并封存。
.venv/bin/violet-nas sync &&
.venv/bin/violet-nas sync-contracts &&
.venv/bin/violet-nas prepare-data &&
.venv/bin/python -m violet_nas_preview_gen.forward issue --protocol "$protocol"

.venv/bin/python -m violet_nas_preview_gen.forward evaluate --protocol "$protocol"
```

`issue` 使用执行时钟，读取当时最新的已归档行情前缀，通过与回测共享的拟合和预测引擎生成两期限记录。每个起点保存三组方向结果，挑战者和频率基线同时保存 80% 价格区间。记录还含输入版本、训练标签边界、计算开始时刻、发出时刻和内容哈希。同一时段重复运行返回已有记录。错过窗口不会补发。历史按时刻重建命令没有导入前向记录的入口。

`evaluate` 在固定检查点结果完成后读取封存预测，先核验起点、档案哈希和前缀。若供应商修订旧输入或有未核验的换月，评分拒绝使用冲突的档案。任一日缺失即覆盖不足，任一期限实际下跌数不足 100 即证据不足。满足样本条件时按原门槛评分，最终报告封存为 `checkpoint.json`。状态查询只显示日期、覆盖数量和失效窗口。是否通过始终由预登记的验收标准和真实预测决定。

## 本次核验

- 真实协议及源代码指纹已封存。当前实际记录数 0／252。首次数据尚未可用时，真实命令已验证拒绝发行，评分命令返回等待固定检查点。
- 在隔离测试中运行过真实拟合、两期限六条结果登记和重复运行。一日或五日缺失、档案变更、记录内容修改，以及下一交易时段开盘后的迟报都有对应校验。
- 模拟数据只用于验证记录和验收行为。模型性能仍需要真实前向结果。

[前向协议](../artifacts/forward/4a48775dac954dabbac4fc7d3dac0acd-2026-11-17/protocol.json) · [代码留档清单](../artifacts/forward/4a48775dac954dabbac4fc7d3dac0acd-2026-11-17/source-manifest.json) · [原挑战者与验收计划](../artifacts/studies/4a48775dac954dabbac4fc7d3dac0acd/forward-plan.json)

## 2026-11-18 恢复后的续接批次

恢复时已超过 11 月 17 日起点的发行截止时刻。原批次保留该日缺失，覆盖验收无法达标。11 月 18 日 01:29 UTC，在下一起点结果可用前，登记续接批次。其首日起点为交易日 11 月 18 日，仍取 252 个起点、两个期限各至少 100 个实际下跌，模型、重训日历锚点、标签、阈值和验收门槛继承原协议。预计固定检查点为 2027-11-26，以续接批次的冻结日历为准。 [续接协议](../artifacts/forward/4a48775dac954dabbac4fc7d3dac0acd-2026-11-17-continued-2026-11-18/protocol.json) · [原批次缺失与续接记录](../artifacts/forward/4a48775dac954dabbac4fc7d3dac0acd-2026-11-17/continuation.json)

本次同步得到 6,926 根完整日线，截至 2026-11-17，均匹配到实际到期合约。原冻结历史的逐行指纹通过校验。续接登记要求先归档上一个完整交易日，且下一起点尚未到结果可用时刻。它保留原协议的哈希、缺失日期和独立状态，重复执行返回同一登记。

```bash
.venv/bin/python -m scripts.resume_forward \
  --previous artifacts/forward/4a48775dac954dabbac4fc7d3dac0acd-2026-11-17

.venv/bin/python -u -m scripts.capture_forward \
  --protocol artifacts/forward/4a48775dac954dabbac4fc7d3dac0acd-2026-11-17-continued-2026-11-18 \
  --until-checkpoint
```

`capture_forward` 核对实际时钟，等到窗口后同步指定交易日、更新到期合约、构建校验后的行情，再调用原发行引擎。`--until-checkpoint` 进程每 60 秒检查，逐日接续至 252 个起点全部封存，再等待固定检查点的五日结果成熟、同步结果行情并执行原验收。进程锁避免同时启动多个连续采集器。暂时取数失败会重试，过期缺失会终止并保留缺失状态。重启命令从封存记录接续，已有最终报告则验证并返回该报告。`--wait` 仍提供单日起点模式。

首次窗口预计为北京时间 2026-11-19 06:10 至 07:00。运行中的采集日志为 `.cache/forward-capture-2026-11-18.log`。采集依赖当前进程实际运行，发行记录只能在各自窗口内生成。

18 项相关测试通过，覆盖首次发行、重试、未来窗口等待、过期起点、缺失合约、续接登记、连续采集、成熟前等待、结果取数重试和封存报告复用。真实记录当前仍为 0／252，等待完整起点可用。
