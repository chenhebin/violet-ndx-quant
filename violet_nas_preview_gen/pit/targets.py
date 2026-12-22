"""Resolve NQ endpoint dates from the calendar in the selected market archive."""
from datetime import date, timedelta
import gzip
import hashlib
import json

from violet_nas_preview_gen.forward.protocol import HORIZONS
from violet_nas_preview_gen.pit.archive import utc_timestamp
from violet_nas_preview_gen.project import digest
from violet_nas_preview_gen.tradingview import session_calendar


def endpoint_dates(metadata, origin, cutoff, target):
    start = date.fromisoformat(origin)
    sessions = sorted(session_calendar(metadata, start, start+timedelta(days=21)).values())
    if len(sessions)<=max(HORIZONS) or sessions[0][0]!=start:
        raise ValueError("归档日历无法确定该起点之后的目标交易日")
    # A more recent daily bar should exist even if this request is for the fifth session.
    next_end = sessions[1][1]
    if utc_timestamp(cutoff)>=next_end+timedelta(seconds=max(0,int(metadata.get("delay",0)))):
        raise ValueError(f"截至查询时刻，归档行情缺少已完成的交易日 {sessions[1][0]}")
    result = {}
    for h in HORIZONS:
        day, end = sessions[h]
        if target in ("both", day.isoformat()):
            if utc_timestamp(cutoff)>=end:
                raise ValueError(f"目标交易时段 {day} 已结束")
            result[h] = dict(target_session=day.isoformat(), target_session_end=end.isoformat())
    if not result:
        available = "、".join(str(sessions[h][0]) for h in HORIZONS)
        raise ValueError(f"以 {origin} 为起点，可选目标交易日为 {available}")
    return result


def calendar_for_archive(project, archive):
    manifest = json.loads(archive.manifest_path.read_text())
    snapshot = (project.root/manifest["snapshot"]).resolve()
    if snapshot.name!="bars.parquet" or snapshot.parent.parent!=(project.data/"snapshots").resolve():
        raise ValueError("行情归档缺少对应的原始快照")
    source_manifest = snapshot.with_name("manifest.json")
    source = json.loads(source_manifest.read_text())
    received = utc_timestamp(source["retrieved_at"])
    if (received>archive.created_at or source["request"]["symbol"]!="CME_MINI:NQ1!"
            or source["sha256"]!=manifest["inputs"]["snapshot_sha256"] or digest(snapshot)!=source["sha256"]):
        raise ValueError("日历与归档行情的来源或版本不一致")
    path = snapshot.with_name("symbol.json")
    raw = path.read_bytes()
    metadata = json.loads(raw)
    attempts = sorted(snapshot.parent.joinpath("raw").glob("attempt-*.jsonl.gz"))
    if not attempts:
        raise ValueError("缺少该快照的原始日历回执")
    log = attempts[-1]
    with gzip.open(log, "rt") as stream:
        for line in stream:
            entry = json.loads(line)
            event = entry["event"]
            if entry["direction"] == "in" and event.get("m") == "symbol_resolved":
                stamp = utc_timestamp(entry["received_at"])
                if event["p"][2] != metadata or stamp > received:
                    raise ValueError("交易日历与当时收到的行情源回执不符")
                return metadata, dict(path=str(path.relative_to(project.root)),
                                      sha256=hashlib.sha256(raw).hexdigest(),
                                      receipt=str(log.relative_to(project.root)),
                                      receipt_sha256=digest(log), received_at=stamp.isoformat())
    raise ValueError("未找到该日历的原始回执")


def explain_direction(forecast, estimator):
    """Describe the displayed probabilities without changing the scored decision."""
    p = forecast["p_up"]
    prior = forecast["recent_up_frequency"]
    explanation = dict(
        scored_direction=forecast["direction"],
        probability_balance="equal" if p==.5 else ("higher_up" if p>.5 else "higher_down"),
        historical_p_up=prior,
        difference_from_frequency=p-prior,
        model_estimator=estimator,
    )
    if estimator == "frequency":
        n = int(forecast["calibration_samples"])
        up = round(prior*(n+2)-1)
        if p!=prior or not 0<=up<=n or abs(prior-(up+1)/(n+2))>1e-12:
            raise ValueError("频率模型的输出与成熟样本计数不一致")
        explanation.update(mature_up=up, mature_down=n-up, fit_date=forecast["fit_date"],
            direction_uses_today_features=False,
            interpretation="涨跌概率相同，当前没有方向优势。" if p==.5 else
                           "此倾向仅来自已成熟样本的历史频率。")
    return explanation
