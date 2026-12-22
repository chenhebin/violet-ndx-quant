import pandas as pd
import pytest

from experiments.phlx_flow import FLOW, KEY, aggregate, last_files
from experiments.phlx_flow_study import align, screen


def series(kind="P", symbol="QQQ"):
    identifiers = ["20140102", "QQQ", symbol, "20140321", 90, kind]
    return dict(zip(KEY, identifiers), **dict.fromkeys(FLOW, 0))


def test_last_cumulative_report_only():
    def link(day, hour):
        name = f"Intra_Day_Trade_Outline_{day}_{hour}_16_00.csv.gz"
        return name, f'<A HREF="/archive/{name}">{name}</A>'

    latest, close = link("20140102", "16")
    _, earlier = link("20140102", "12")
    next_latest, short_day = link("20140103", "13")
    assert last_files(close + earlier + short_day) == [latest, next_latest]
    with pytest.raises(ValueError):
        last_files(close + close)


def test_open_flow_sign_bins_and_series_scope():
    put, call, adjusted = series(), series("C"), series(symbol="QQQ1")
    put.update(dict(zip(FLOW, [1, 2, 3, 2, 3, 4])))
    call.update(dict(zip(FLOW, [4, 4, 4, 5, 5, 5])))
    adjusted[FLOW[0]] = 100
    result = aggregate(pd.DataFrame([put, call, adjusted]), "20140102")
    assert [result[k] for k in ("PBuy", "PSell", "CBuy", "CSell")] == [6, 9, 12, 15]
    assert result["series"] == 2
    assert result["pressure"] == 0
    call[FLOW[-1]] += 2
    assert aggregate(pd.DataFrame([put, call]), "20140102")["pressure"] == pytest.approx(2 / 44)
    assert aggregate(pd.DataFrame([series()]), "20140102")["pressure"] is None


@pytest.mark.parametrize("invalid", [-1, .5, float("nan")])
def test_invalid_raw_volume(invalid):
    row = series()
    row[FLOW[0]] = invalid
    with pytest.raises(ValueError):
        aggregate(pd.DataFrame([row]), "20140102")


def test_duplicate_and_wrong_trade_date():
    row = pd.DataFrame([series()])
    with pytest.raises(ValueError):
        aggregate(pd.concat([row, row]), "20140102")
    with pytest.raises(ValueError):
        aggregate(row, "20140103")


def test_previous_session_only_with_holiday_and_missing_data():
    dates = ["2014-01-02", "2014-01-03", "2014-01-06", "2014-01-07"]
    ledger = pd.DataFrame(dict(date=dates, trend="rising", price="aligned", wave="unresolved", available_at=dates))
    flow = pd.DataFrame(dict(date=[dates[0], dates[2]], pressure=[.2, -.5]))
    rows = align(ledger, flow)
    assert rows.pressure.isna().tolist() == [True, False, True, False]
    assert rows.pressure.dropna().tolist() == [.2, -.5]
    flow.loc[1, "pressure"] = 1.
    pd.testing.assert_frame_equal(rows.iloc[:3], align(ledger, flow).iloc[:3])


def test_screen_controls_for_price_and_wave_and_excludes_flat():
    states = [("aligned", "support_breakout"), ("pullback", "unresolved")]
    rows = []
    for i in range(80):
        price, wave = states[i % 2]
        pressure = (1 if i % 4 < 2 else -1) * .5 + (1 if i % 2 else -1) * .25
        rows.append(dict(date=i, trend="rising", price=price, wave=wave,
                         pressure=pressure, realized_return=-1 if i % 4 < 2 else 1))
    frame = pd.DataFrame(rows)
    frame.loc[0, "realized_return"] = 0
    frame.loc[1, "price"] = "breach"
    frame.loc[2, "trend"] = "falling"
    frame.loc[3, "pressure"] = float("nan")
    result = screen(frame)
    assert result["selected"] == 76
    assert result["positive_down"] == result["positive_n"] == 38
    assert result["other_down"] == 0
    assert result["slope"] == pytest.approx(1)
