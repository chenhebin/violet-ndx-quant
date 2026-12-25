"""Shared Elliott Wave constants, horizon grids, and plain-Chinese display dictionaries."""

from __future__ import annotations

WAVE_HORIZONS: tuple[int, ...] = (1, 5, 21)
TRAINING_SESSIONS: int = 1260
CALIBRATION_SESSIONS: int = 252
RETRAIN_CADENCE: int = 21
HOLDOUT_SESSIONS: int = 504
SEED: int = 73142

ARMS: tuple[str, ...] = (
    "always_up",
    "frequency",
    "price_basic",
    "wave_faithful_logit",
    "wave_faithful_boost",
    "wave_ordinary_control",
    "nq_pure_wave",
    "nq_macro_wave",
)

WAVE_CANDIDATE_ARMS: tuple[str, ...] = (
    "wave_faithful_logit",
    "wave_faithful_boost",
    "nq_pure_wave",
    "nq_macro_wave",
)

REALITY_CHECK_ARMS: tuple[str, ...] = (
    "price_basic",
    "wave_faithful_logit",
    "wave_faithful_boost",
    "wave_ordinary_control",
    "nq_pure_wave",
    "nq_macro_wave",
)

ARM_LABELS_ZH: dict[str, str] = {
    "always_up": "闭眼一直猜涨（基准线）",
    "frequency": "按过去涨跌老规律猜",
    "price_basic": "只看涨跌和波动（不数浪）",
    "wave_faithful_logit": "波浪打分（简单版）",
    "wave_faithful_boost": "波浪打分（进阶版）",
    "wave_ordinary_control": "随便凑数对照（防自欺欺人）",
    "nq_pure_wave": "纳指纯量价+波浪校准版",
    "nq_macro_wave": "纳指期权宏观+波浪融合版",
}

HORIZON_LABELS_ZH: dict[int, str] = {
    1: "未来 1 天（下一个交易日）",
    5: "未来 1 周（5 个交易日）",
    21: "未来 1 个月（21 个交易日）",
}

PHASE_ZH: dict[str, str] = {
    "in_w2": "第 2 浪（刚开始的第一次回调/反弹）",
    "in_w3": "第 3 浪（走势最猛的主升/主跌段）",
    "in_w4": "第 4 浪（中段休整，消化前面涨跌）",
    "in_w5": "第 5 浪（这轮行情的最后冲刺段）",
    "w5_done": "五浪刚走完（小心拐头）",
    "post_ext_a": "涨/跌过头后的第一波回头（A 浪）",
    "post_ext_b_live": "【高危】假突破再创新高/新低（不规则 B 浪）",
    "post_ext_c": "假突破后正在加速掉头（C 浪）",
    "abc_a": "大调整的第 1 段（A 浪）",
    "abc_b": "大调整中的反抽（B 浪）",
    "abc_c": "大调整的最后 1 段（C 浪）",
    "triangle_d_e": "越走越窄的横盘收口（快选方向了）",
    "combination_range": "来回拉锯的横盘磨人期",
    "unresolved": "走势比较乱，还没看出标准波浪",
}

PATTERN_ZH: dict[str, str] = {
    "impulse": "标准的五浪单边走势",
    "post_extension": "涨/跌过头后的「假突破→反转」陷阱",
    "zigzag": "干脆利落的三段调整（锯齿形）",
    "flat": "横着震荡的三段调整（平台形）",
    "triangle": "越走越窄的收敛横盘（三角形）",
    "combination": "时间较长的来回拉锯横盘",
    "unresolved": "暂时看不清规则形状",
}

DEGREE_ZH: dict[str, str] = {
    "daily_minor": "超短期小波段（管未来 1 天）",
    "daily_intermediate": "短期日线波段（管未来 1 周）",
    "daily_major": "中大波段（衔接 1 周到 1 个月）",
    "weekly_primary": "长期周线大趋势（管未来 1 个月）",
}

EXT_STAGE_ZH: dict[int, str] = {
    0: "安全：目前没发现「涨过头→假突破→急跌」这种见顶/见底陷阱",
    1: "留意：最后这波（第 5 浪）拉得特别长，已经有点走过头",
    2: "警惕：走过头后已经回头走了一波（A 浪），留意后面会不会假拉新高/新低",
    3: "高危警报！刚出现「回落后又假突破」（不规则 B 浪），严防马上掉头大跌/大涨",
    4: "已经拐头！假突破结束，正在往第 5 浪起点方向加速掉头",
}

VOL_STATUS_ZH: dict[str, str] = {
    "shrinking": "成交量变小但价格创新高/新低（人气跟不上，很像假突破陷阱）",
    "expanding": "成交量明显放大突破（真金白银进场，更像真突破，不太像假动作）",
    "neutral": "成交量和平时差不多，没有明显冷热异常",
    "unavailable": "最新一天的成交量交易所还没同步过来，本次先不看成交量，不会误判成缩量",
}

__all__ = [
    "ARMS",
    "ARM_LABELS_ZH",
    "CALIBRATION_SESSIONS",
    "DEGREE_ZH",
    "EXT_STAGE_ZH",
    "HOLDOUT_SESSIONS",
    "HORIZON_LABELS_ZH",
    "PATTERN_ZH",
    "PHASE_ZH",
    "REALITY_CHECK_ARMS",
    "RETRAIN_CADENCE",
    "SEED",
    "TRAINING_SESSIONS",
    "VOL_STATUS_ZH",
    "WAVE_CANDIDATE_ARMS",
    "WAVE_HORIZONS",
]
