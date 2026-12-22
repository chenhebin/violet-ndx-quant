"""Present the sealed two-scale wave experiment alongside the selected forecast."""
import numpy as np
import pandas as pd

from experiments import nested_wave
from experiments.daily_structure.model import WINDOW
from experiments.daily_structure.run import read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import verify
from violet_nas_preview_gen.features import build_features, matured_labels
from violet_nas_preview_gen.pit.archive import utc_timestamp
from violet_nas_preview_gen.project import digest

STUDY = "nested-wave-fed8851d2f6e4712"
# Pin the release of the method and its development evaluation independently.
REGISTRATION = "7d3c67382d517d40269d204c3e945c9f0fd02315ef5671d7416c2627d22c30fe"
EVALUATION = "ee390cfe7c47703a63128fb0384b208dd1640f9d773f32bdca535cd8f0c97d48"


def training_support(market, states, form, phases, row, h):
    fit = pd.Index(market.date).get_loc(row.fit_date)
    y = matured_labels(market.iloc[:fit+1], h).to_numpy()
    train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(y))[-WINDOW:]
    comparable = ((states.trend.to_numpy()[train] == row.trend)
                  & (states.price.to_numpy()[train] == row.price) & (form[train] == row.form)
                  & (y[train] != 0) & (phases[train] >= 0))
    history = phases[train][comparable]
    matches = int((history == row.child_phase).sum())
    types = int(np.unique(history).size)
    return dict(mature_window=len(train), same_parent_resolved=len(history), same_phase=matches,
                distinct_phases=types)


def historical_context(history, row):
    comparable = history[
        history.trend.eq(row.trend) & history.price.eq(row.price) & history.form.eq(row.form)
        & history.child_phase.eq(row.child_phase) & history.realized_return.notna()
        & history.realized_return.ne(0) & history.matured_date.le(row.date) & history.date.lt(row.date)
    ]
    return dict(origins=len(comparable), up=int(comparable.realized_return.gt(0).sum()),
                down=int(comparable.realized_return.lt(0).sum()),
                distinct_parent_episodes=int(comparable.loc[comparable.episode.ge(0), "episode"].nunique()))


def describe_wave(row, metrics, history):
    count = int(row.completed_children)
    sign = int(row.parent_sign)
    phase = int(row.child_phase)
    alignment = "待确认" if phase < 0 else ("顺向" if phase % 2 else "逆向")
    direction = {1: "向上", -1: "向下", 0: "待确认"}[sign]
    forecast_bin = next((b for b in metrics["reliability"] if b["from"] <= row.p_up < b["to"]), None)
    diagnostics = metrics["direction_diagnostics"]
    return dict(
        status="development_candidate", fit_date=row.fit_date, last_label_available_at=row.latest_label_at,
        trend=row.trend, price_state=row.price, parent_form=row.form, parent_direction=direction,
        confirmed_child_legs=count, latest_completed_child=alignment, has_training_support=bool(row.supported),
        parent_p_up=float(row.parent_p_up), candidate_p_up=float(row.p_up), candidate_p_down=float(row.p_down),
        child_change_up_pp=float(100*(row.p_up-row.parent_p_up)),
        development_evidence=dict(n=metrics["n"], correct_down=diagnostics["correct_down"],
                                  actual_down=diagnostics["actual_down"], down_precision=diagnostics["down_precision"],
                                  matched_probability_bin=forecast_bin,
                                  comparable_context=historical_context(history, row),
                                  same_episode_ordering=metrics["ranking"]["episode"]["auc"],
                                  ordering_ci95=metrics["ranking"]["episode"]["ci95"],
                                  qualified=metrics["qualified"]),
    )


def outlook(project, market, cutoff, horizons):
    """Use only the supplied point-in-time prefix and method/evidence released by cutoff."""
    study = project.artifacts/"studies"/STUDY
    evaluation = study/"development"
    if digest(study/"registration.json") != REGISTRATION or digest(evaluation/"completion.json") != EVALUATION:
        raise ValueError("波浪实验版本与已登记版本不符")
    released = max(utc_timestamp(read(path)["sealed_at"]) for path in
                   (study/"registration.json", evaluation/"completion.json"))
    if released > utc_timestamp(cutoff):
        return {h:dict(status="unavailable_at_cutoff", available_from=released.isoformat()) for h in horizons}
    verify(study,"registration.json")
    verify(evaluation)
    protocol = read(study/"protocol.json")
    reference = project.artifacts/"studies"/REFERENCE.name
    source = verify_inputs(reference)
    if digest(reference/"protocol.json") != protocol["reference"]:
        raise ValueError("波浪实验的重训日程不匹配")
    for name, checksum in protocol["files"].items():
        folder = "violet_nas_preview_gen" if name == "features.py" else "experiments"
        if digest(project.root/folder/name) != checksum:
            raise ValueError(f"波浪模型代码发生变更: {name}")
    archive = project.root/read(project.artifacts/"studies"/PARENT.name/"protocol.json")["options_snapshot"]
    if digest(archive/"completion.json") != protocol["archive"]:
        raise ValueError("波浪实验输入版本不匹配")
    verify(archive)
    vintages = pd.read_parquet(archive/"vintages.parquet")
    metrics = read(evaluation/"results.json")
    anchor = pd.Index(market.date).get_loc(source["development_start"])
    end = len(market)-1
    states = nested_wave.trend_path.states(market, vintages)
    diag = build_features(market)
    forms, _, _ = nested_wave.geometry(market, diag)
    phases, _, _ = nested_wave.child_phases(market, diag, forms)
    result = {}
    for h in horizons:
        row = nested_wave.forecast(market, vintages, h, anchor, end, end).iloc[0]
        history = pd.read_parquet(evaluation/f"h{h}/scored.parquet",
                                  columns=["date","matured_date","trend","price","form","child_phase",
                                           "episode","realized_return"])
        support = training_support(market, states, forms, phases, row, h)
        result[h] = dict(study=STUDY, training_support=support, evaluation_sha256=EVALUATION, evidence_available_from=released.isoformat(),
                         **describe_wave(row, metrics[str(h)], history))
    return result


def human_report(report):
    cutoff = utc_timestamp(report["information_as_of"]).tz_convert("Asia/Shanghai")
    lines = ["# 纳指 100 期货终点方向预判", "",
             f"以北京时间 {cutoff:%Y-%m-%d %H:%M} 可用的归档为准，起点为 {report['origin']} 交易日结算。"
             "涨跌概率以目标日结算相对起点的收益非零为条件。"]
    for row in report["forecasts"]:
        wave = row["research_wave"]
        target = row.get("target_session", f"第 {row['horizon']} 个交易日")
        lines += ["", f"## {target}（{row['horizon']} 个交易日）", "",
                  f"正式版给出上涨 {row['p_up']:.2%}、下跌 {row['p_down']:.2%}。"
                  f"该次拟合的历史上涨频率为 {row['historical_frequency_reference']:.2%}。"
                  + ("双方概率相同。" if row["p_up"] == .5 else "")]
        if wave["status"] == "unavailable_at_cutoff":
            lines += ["", "这次查询的截止时刻早于波浪研究的封存时间。"]
            continue
        trend = {"rising":"上行","falling":"下行","flat":"持平"}[wave["trend"]]
        price = {"aligned":"顺势","pullback":"回调","breach":"逆势突破前五日边界",
                 "unresolved":"待确认"}[wave["price_state"]]
        lines += ["", f"近 20 日趋势{trend}，近 5 日价格状态为{price}。当前跟踪的大浪{wave['parent_direction']}，"
                  f"其中有 {wave['confirmed_child_legs']} 段已确认的小浪，最近一段为{wave['latest_completed_child']}。",
                  "", f"研究版在大浪背景下给出上涨 {wave['parent_p_up']:.2%}，"
                  f"小浪修正 {wave['child_change_up_pp']:+.2f} 个百分点，最终为 {wave['candidate_p_up']:.2%}。"
                  + ("" if wave["has_training_support"] else "本次训练中，这个小浪状态缺少可估计的对照。")]
        support = wave["training_support"]
        lines += ["", f"本轮拟合使用最近 {support['mature_window']:,} 个已有结果的有效起点。"
                  f"在相同大浪背景下，有 {support['same_parent_resolved']} 个非平盘起点具备已确认的小浪阶段，"
                  f"其中 {support['same_phase']} 个与当前阶段相同。"]
        evidence = wave["development_evidence"]
        ctx = evidence["comparable_context"]
        lines += ["", f"开发期相同趋势、价格状态、大浪形态和小浪阶段共有 {ctx['origins']} 个可比起点，"
                  f"来自 {ctx['distinct_parent_episodes']} 段已确认大浪，其中 {ctx['up']} 次收高、"
                  f"{ctx['down']} 次收低。这些日期可能来自相邻交易日。"]
        lines += ["", f"该候选在全部开发期下跌中提前识别了 {evidence['correct_down']}/{evidence['actual_down']} 次。"
                  "这项研究尚待独立前向验证。"]
    return "\n".join(lines)+"\n"
