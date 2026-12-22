# NQ 盘中数据可得性与样本核验

2026-11-17 完成了公开样本核验。**两个样本都没有提供可用于原盘中增量实验的起点。** 样本、检查脚本和逐日结果已经保存在项目内，后续可用同一规则检查完整的分合约导出文件。

| 实际下载样本 | 可复核的结果 | 数据限制 |
|---|---|---|
| Portara／CQG 的 2026 年 6 月合约 | 907 根分钟线。按交易时段分配为 497 根和 410 根。两日样本高低都在本地同一到期合约日线高低范围内。 | 2026-06-15 和 2026-06-16 原主连已使用 9 月合约。分别只有 17／46、14／46 个半小时桶。 |
| FirstRate 的 NQ 样本包 | 15,215 根分钟线，复算的 508 根半小时线与供应商样本的 OHLCV 和时间戳全部一致。对应本地 11 天的日线四价全部相同，成交量 10 天相同。 | 样本不含底层到期合约标识。一分钟线只用于时间和聚合核验；11 个日期均无逐条历史可用时刻。 |

FirstRate 的 11 个日期中有 6 个落在固定 504 起点比较期，没有开发期起点。2026-11-16 本地日线成交量为 881,019，FirstRate 日线为 880,952，CME 初步公告列示 889,753。这三个值作为原样保存，尚未统一成交量定义和数据版本。日线结算价仍来自原冻结行情。盘中末笔交易价单列，不能替代结算价形成新的标签。[FirstRate 样本及格式](https://firstratedata.com/i/futures/NQ) · [FirstRate 日线与盘中口径](https://firstratedata.com/about/FAQ) · [CME 初步公告独立核验](../data/external/cme-bulletin/2026-11-16/audit.json)

Portara 样本用 Chicago 本地开端时刻，FirstRate 用 New York 本地开端时刻。统一转换 UTC 后，只统计原交易时段内、对应到期合约的完整分钟。发布时刻缺失或晚于原预测截止的分钟不能支持模型输入。独立保留每个起点上的拒绝原因及半小时桶覆盖。公开样本不携带实时接收证据，文件的当前下载时刻也不作为历史可用时刻。[Portara 样本与到期合约文件说明](https://portaracqg.com/futures/int/enq/)

## 数据覆盖范围

- Portara 的产品目录显示 NQ 盘中档案起点为 1999-06-21，提供独立合约格式。在查到的来源中，这是有望单独跨过整个原窗口的一个选项。目录日期不能证明早期各合约的完整性，也没有证实日常更新会在本项目预测截止前到达。已有实际样本可用于核验交付字段。[Portara NQ 目录](https://portaracqg.com/futures/int/enq/)
- FirstRate 连续系列目录日期从 2008-01-02 开始，仅按日期能与 4,246／4,637 个开发起点重叠。单合约首列为 NQZ08，实际可用日期仍需逐合约验收。供应商 FAQ 所述常规日更时间约为美东 23:30，晚于本项目常规美东 17:10 的预测输入截止。[FirstRate 目录](https://firstratedata.com/i/futures/NQ) · [更新时刻](https://firstratedata.com/about/FAQ)
- Databento 的 NQ 目录始于 2010-06-06，按日期能与 3,632／4,637 个开发起点重叠。它的实时接口提供发送时刻及区间完成标记，适合将来核验在线收取时点，早期年份需要另有来源。不能把历史 OHLCV 的 `ts_event` 当作发送时间，该字段是区间开始时刻。[NQ 目录](https://databento.com/catalog/cme/GLBX.MDP3/futures/NQ) · [区间完成标记](https://databento.com/docs/api-live/basics/system-messages)
- CME DataMine 的目录存在 2022 年前后的 Time & Sales 分类，可用作另一条历史取数调查线。目录分类不等于已验证 NQ 逐合约日期覆盖，下载接口需要有效的账户与数据授权。[CME 目录](https://datamine.new.cmegroup.com/catalog?category=FE06) · [CME 下载说明](https://cmegroupclientsite.atlassian.net/wiki/display/EPICSANDBOX/CME%2BDataMine%2BPost-Purchase%2BInformation)

## 完整数据验收

已生成为原研究复现实验所需的 110 个到期合约查询清单。窗口覆盖 1999-06-30 至 2026-11-09 的 6,920 个有效交易日，包含开发前的训练历史。目标交付为未调整、逐到期合约的分钟 OHLCV，含条形开端 UTC、时段与特殊交易日日历、合约标识以及历史修订和可用时点依据。首先用已有冻结结果核对三天，包括 2006-06-20、2006-09-12 的实际换月两侧合约以及 2026-11-06。验证合约和时间门槛后，才可预登记盘中路径增量实验。两份公开样本的开发期合格起点均为零，原 4,637／504 起点与历史成绩继续保留。

[逐日审核与文件校验值](../artifacts/diagnostics/intraday-3647e11ddb417fe4/summary.json) · [分合约请求清单](../artifacts/diagnostics/intraday-3647e11ddb417fe4/historical-contract-request.csv) · [输入格式与换月核验样本](../artifacts/diagnostics/intraday-3647e11ddb417fe4/input-spec.json)

在项目根目录可用 `.venv/bin/python -m experiments.intraday.run` 复核公开样本、来源指纹及输出封存。
