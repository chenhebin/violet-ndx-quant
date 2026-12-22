# NQ 公开盘中数据与精简方向模型的同日对照

本轮对齐了原来 4,637 个开发期起点和 504 个历史比较起点。每个起点使用原归档的到期合约、截止时间、精简方向模型概率及标签。后四日以第 1 日结算为基准，五日以原起点结算为基准。方向概率以非平盘为条件，判定线为 50%。两份新账本核对了全部原始日期与真值。原封存文件经校验。 [本轮封存目录](../artifacts/studies/intraday-remainder-dbec5e6106df9996/)

## 公开来源的实际核对

| 来源 | 实际检查 | 对照可用范围 |
|---|---|---|
| FFsI 公布在 Hugging Face 的分钟样本 | 下载并校验了 Parquet，内含 286,346 条有到期月代码的 NQ 记录。若暂把原整数按 UTC 毫秒解释，历史比较期有 112 个同合约完整小时，开发期为零。 | 发布方明确未定义原时间戳的时区，也未给历史接收或发布时间。这 112 日只作覆盖线索。 |
| Historical Futures Data 的 NQZ6 公共逐笔样本 | 2026-11-09 的美东 15:00–16:00 有 75,989 行和 60 个有成交分钟，最晚供应商收包为 20:59:59.999006 UTC，早于原截止 22:10 UTC。 | 公开文件于 2026-11-12 发布，供应商收包记录可用于核对一个小时的市场数据，实际只有一个可核对的比较起点。 |
| ticksstart 的 NQU6 市场深度预览 | 页面能核验原始合约、事件和接收时间。下载页面源码中的 100 行均在 2026-08-24 美东 09:30:00 的开盘片段。 | 预览未覆盖比较所需的时段。 |
| MarketParquet 免费分钟样本 | 公开链接的实际 GET 请求返回 HTTP 403。供应商对该样本的说明使用按比例调整的连续序列。 | 无可核对的逐合约原文件。 |

发布者页面及数据规格 [FFsI 样本](https://huggingface.co/datasets/lynx1231/historical-equity-index-futures-data-sample) · [Historical Futures Data 样本](https://historicalfuturesdata.com/samples) · [ticksstart 预览](https://ticksstart.com/) · [MarketParquet 样本说明](https://marketparquet.com/guides/free-nq-mnq-futures-historical-data)

截至本轮检查，没有来源提供足够的合格日期用于拟合和评分。研究保留了公共文件发布和原始行情供应商收包两种时间证据。供应商在截止前收到一条成交，可以用来核对市场数据当时已经到达该供应商，公共样本的下载时间无法据此回溯。

## 前后对照的当前结果

| 时期 | 后四日 AUC，精简方向模型 | 五日命中下跌，精简方向模型 | 加盘中数据后 |
|---|---:|---:|---|
| 开发期 | 49.13% | 53 / 1,879（2.82%） | 无可拟合样本 |
| 已查看的历史比较期 | 56.00% | 8 / 222（3.60%） | 无可拟合样本 |

合格盘中对照起点为零。账本逐日保留基线概率、输入状态和成熟时间；结果文件把优化后指标留空。有效果的完整比较仍依赖新增数据。 [封存的覆盖和指标](../artifacts/studies/intraday-remainder-dbec5e6106df9996/results.json)

## 如何接入可核验的成交文件

目前最合适的接口候选是 Databento `GLBX.MDP3` 的 `trades`。提供原生合约、交易所事件时刻和采集服务器收包时刻，2017-05-21 之前的 CME 数据缺真实收包时间。历史账号需要 API key。注册额度的使用范围与实际账单以账号的官方报价为准。当前工作区没有可用 key，本轮请求仅下载了无需认证的公开样本。 [官方 NQ 目录](https://databento.com/catalog/cme/GLBX.MDP3/futures/NQ) · [官方成交接口](https://databento.com/docs/api-historical/timeseries/timeseries-get-range) · [官方额度说明](https://databento.com/docs/faqs/usage-pricing-and-data-credits)

[逐日起点请求清单](../artifacts/studies/intraday-remainder-dbec5e6106df9996/request-windows.csv) 用原始合约和美东 15:00–16:00 固定窗口列出 UTC 时间，包含 1,869 个开发期起点及 497 个历史比较起点处于真收包时间覆盖年代且原时段包含完整的一小时。此项仅表示可查询范围。请求成交时以 `receive_request_end` 为结束边界，以覆盖窗口结束后、预报截止前收到的尾部成交。

`--trades` 接受项目 `data/` 下的 CSV 或 Parquet。导出须使用 display price、带时区的 UTC 时间或 Unix 纳秒、原生 `symbol`、`instrument_id`、`publisher_id`、`rtype`、`price`、`size`、`flags`、`ts_event` 与 `ts_recv`。接入逐日校验有效收包、合约标识、当日冻结价格范围和完整分钟覆盖。

记录合格后，在同日起点用一小时收益、后半小时相对前半小时的变化和路径效率，分别对后四日及五日的旧概率作小幅更新。拟合使用截止前已成熟的旧预测与已通过核验的盘中输入，固定正则系数，价格信号通过对照后再考虑波浪修正。输出同日配对结果和全样本结果。未收到合格输入的日期继续用旧概率。

```bash
.venv/bin/python -m experiments.intraday.public_remainder
.venv/bin/python -m experiments.intraday.public_remainder --trades data/external/nq-intraday-public/dated-trades.parquet
```
