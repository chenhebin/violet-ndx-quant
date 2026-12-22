# CFTC E-mini 纳指持仓实验

2026-11-18。用杠杆基金的净持仓份额、周度变化，以及该变化与 NQ 近五日收益的交互，检验期货市场的持仓变化是否能改善方向概率。两个期限均未达到开发期晋级门槛。

## 数据与时点

从 CFTC 的 TFF 期货报告归档了 1,066 条 E-mini Nasdaq-100（209742）记录，持仓日期为 2006-06-13 至 2026-11-10。对源的初查也覆盖合并序列、全尺寸和 Micro。实验只使用 E-mini 的杠杆基金多头、空头与全市场未平仓量，避免合约口径混用。 [CFTC TFF 数据](https://publicreportinghub.cftc.gov/d/gpe5-46if) · [归档清单](../data/external/cftc-tff/057b92912ab11b503d38752f/manifest.json)

持仓日期不是发布日期。CFTC 于 2010 年引入 TFF，随后发布历史回填。历史报告档案没有完整发布日期表。门户的行级系统字段显示，848 条早期记录于 2022-09-13 批量导入，另有一份 2022-10-04 的持仓记录在首次写入后被更新。近期可核对的例子是 2026-11-10 持仓行直到 11 月 16 日才写入，与 CFTC 节假日延后表相符。 [TFF 发布公告](https://www.cftc.gov/PressRoom/PressReleases/5857-10) · [CFTC 发布说明](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm) · [延后公告](https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm) · [2026 发布日期](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm)

采用门户最后更新时间后的下一个纽约日零时，作为当前保留版本的可用时点。这是对门户记录时间的保守使用，原始周报快照和实际接收时刻没有完整归档。计算净持仓变化时，两期数据都要到各自可用时点，周期间隔为 3–10 个自然日，过期阈值为持仓日期后 14 天。停发、补报或修订造成数据超期或不可用时，回退到 NQ 对照。训练窗里可用持仓对应的标签未覆盖涨跌两类时也采用该回退。 [门户时间字段](https://dev.socrata.com/docs/system-fields) · [时点规则](../artifacts/studies/cftc-e-mini-547730280f6dec3c/protocol.json)

每个期限的实验起点为开发期 4,637 个、历史比较期 504 个。持仓特征分别实际用于 492 和 451 个起点，首次使用日为 2022-10-06。其余预测逐条等于 NQ 对照，仍进入原分母。对照模型逐条复现旧研究，概率容差为 1e-10。使用最近 1,260 个已成熟起点，每 21 个观测日重训，方向阈值与收益标签沿用旧协议。

## 回放结果

| 期间 | 期限 | 下跌命中（NQ → 持仓） | 平衡正确率（NQ → 持仓） | Brier（NQ → 持仓） | 频率基线 Brier |
|---|---|---:|---:|---:|---:|
| 开发 | 1 日 | 211/2,058 → 285/2,058 | 49.95% → 50.50% | 0.250149 → 0.251086 | 0.247928 |
| 开发 | 5 日 | 144/1,879 → 195/1,879 | 49.95% → 50.18% | 0.247972 → 0.249712 | 0.244803 |
| 比较 | 1 日 | 19/227 → 28/227 | 49.85% → 50.75% | 0.250544 → 0.251203 | 0.248109 |
| 比较 | 5 日 | 11/222 → 37/222 | 50.00% → 51.24% | 0.249697 → 0.259062 | 0.247929 |

五日比较期召回为 16.67%，看跌精确率为 48.05%，同期下跌比例为 44.05%。相对 NQ 对照的 Brier 改善为 -0.009365，95% 区块区间 [-0.017761, -0.001036]。两个期限在实际使用持仓的日期上，Brier 点估计也较对照差。当前这组三个持仓变量增加了下跌命中，但概率误差与区分度总体未达到验收。历史比较期为已暴露样本。 [开发期明细](../artifacts/studies/cftc-e-mini-547730280f6dec3c/development/summary.json) · [比较期明细](../artifacts/studies/cftc-e-mini-547730280f6dec3c/comparison/summary.json)

独立验证覆盖时点、过期及修订处理、未来数据扰动，以及单一预测起点与批量回放一致性。结果在开发封存后才读取用于比较的历史样本。两阶段各 7 个结果文件通过哈希校验，原回放归档也通过校验。 [封存及晋级结果](../artifacts/studies/cftc-e-mini-547730280f6dec3c/comparison-access.json)

```bash
.venv/bin/python -m experiments.cftc_positions
.venv/bin/python -m experiments.cftc_ablation --snapshot data/external/cftc-tff/057b92912ab11b503d38752f
```
