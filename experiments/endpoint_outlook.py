"""Render a sealed research run through the same model used by its chronological replay."""
import pandas as pd

from experiments import endpoint_model
from experiments.daily_structure.run import dependencies, read
from experiments.v0_4.run import verify
from violet_nas_preview_gen.pit.archive import utc_timestamp
from violet_nas_preview_gen.project import code_digest, digest

LABELS = {"frequency_long":"长窗频率", "direct":"直接价格模型", "split":"首日与后四日分段",
          "wave":"分段加波浪", "remainder_base":"后四日历史基线", "remainder":"后四日价格模型",
          "remainder_wave":"后四日加波浪"}


def endpoint_outlook(project, market, directory, cutoff, horizons):
    directory = directory.resolve()
    if not directory.is_relative_to((project.artifacts/"studies").resolve()):
        raise ValueError("研究目录须位于项目的 artifacts/studies 内")
    protocol_path = directory/"protocol.json"
    registration = read(directory/"registration.json")
    if digest(protocol_path) != registration["files"]["protocol.json"]:
        raise ValueError("研究协议与登记校验值不一致")
    protocol = read(protocol_path)
    selection_path = directory/"selection.json"
    selection = read(selection_path)
    if digest(selection_path) != read(directory/"selection-seal.json")["sha256"]:
        raise ValueError("研究选型封存校验失败")
    completion = directory/"development/completion.json"
    release = max(map(utc_timestamp, (protocol["registered_at"], selection["at"])))
    if release > utc_timestamp(cutoff):
        return {h: dict(status="unavailable_at_cutoff", available_from=release.isoformat()) for h in horizons}
    if selection["development"] != digest(completion):
        raise ValueError("选型与开发版校验值不符")
    verify(directory/"development")
    if protocol["package"] != code_digest() or protocol["dependencies"] != dependencies():
        raise ValueError("研究运行环境与封存版本不一致")
    for name in ("endpoint_model.py","nested_wave.py","wave_vectors.py","daily_structure/model.py"):
        if digest(project.root/"experiments"/name) != protocol["files"][name]:
            raise ValueError(f"封存研究代码有变更 {name}")
    anchor = pd.Index(market.date).get_loc(protocol["anchor"])
    end = len(market)-1
    rows = endpoint_model.forecast(market,anchor,end,end)
    ref = float(market.close.iat[-1])
    result = {}
    for h in horizons:
        arms = []
        for row in rows[rows.horizon.eq(h)].itertuples(index=False):
            quantiles = dict(q10_return=row.q10_return, q50_return=row.q50_return, q90_return=row.q90_return)
            if not row.arm.startswith("remainder"):
                quantiles.update(q10_price=ref*(1+row.q10_return),q50_price=ref*(1+row.q50_return),
                                 q90_price=ref*(1+row.q90_return))
            arms.append(dict(arm=row.arm,p_up=row.p_up,p_down=row.p_down,p_flat=row.p_flat,
                             fit_date=row.fit_date,
                             latest_label_at=row.latest_label_at,
                             residual_count=row.residual_count,wave_episodes=row.wave_episodes,
                             wave_log_return_shift=row.wave_log_return_shift,fallback=row.fallback,**quantiles))
        result[h] = dict(status="research_only", study=directory.name, protocol_sha256=digest(protocol_path),
                         development_sha256=digest(completion), selected=selection["selected"][str(h)], arms=arms)
    return result


def human_report(report):
    lines = ["## 价格与分段模型的研究预判", "",
             f"行情起点为 {report['origin']}，资料截止 {report['information_as_of']}。方向概率以非平盘为条件。"]
    for row in report["forecasts"]:
        h = row["horizon"]
        research = row["endpoint_research"]
        lines.extend(["", f"### {row.get('target_session', f'{h} 日终点')}", ""])
        if research["status"] == "unavailable_at_cutoff":
            lines.append("该研究的选型在此截止时间之后完成。")
            continue
        lines.extend([f"冻结频率选型上涨概率 **{row['historical_frequency_reference']:.2%}**。",
                      f"开发筛选结果为 **{LABELS[research['selected']] if research['selected'] else '无晋级候选'}**。",
                      "",
                      "| 研究对照 | 上涨 | 下跌 | 标称 80% 价格区间 | 大浪样本数 | 波浪调整的对数收益 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for arm in research["arms"]:
            if arm["arm"].startswith("remainder"):
                continue
            name = LABELS[arm["arm"]] + ("（频率回退）" if arm["fallback"] else "")
            is_wave = arm["arm"] == "wave"
            count = str(arm["wave_episodes"]) if is_wave else "—"
            shift = f"{arm['wave_log_return_shift']:+.3%}" if is_wave else "—"
            lines.append(f"| {name} | {arm['p_up']:.2%} | {arm['p_down']:.2%} | "
                         f"{arm['q10_price']:,.2f}–{arm['q90_price']:,.2f} | {count} | {shift} |")
        if h == 5:
            lines.extend(["", "后四日方向以第一个交易日的结算为基准，三组结果均在原起点发出。"])
            for arm in research["arms"]:
                if arm["arm"].startswith("remainder"):
                    lines.append(f"- {LABELS[arm['arm']]}上涨概率 {arm['p_up']:.2%}。")
    return "\n".join(lines)+"\n"
