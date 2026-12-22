import numpy as np
import pandas as pd
import pytest

from experiments.downside_severity import ARMS, LARGE, SMALL, UP, class_probabilities, forecast, label_classes, shuffled_classes
from experiments.severity_study import ROOT, REFERENCE, read


def test_training_classes_and_placebo_preserve_directions_and_counts():
    y = np.array([-.03, -.005, .005, -.02, .03, -.01] * 12)
    scale = np.full(len(y), .015)
    labels = label_classes(y, scale)
    assert labels[:6].tolist() == [LARGE, SMALL, UP, LARGE, UP, SMALL]
    assert label_classes([-.015], [-np.log1p(-.015)])[0] == LARGE
    with pytest.raises(ValueError):
        label_classes([0.0], [.01])
    shuffled = shuffled_classes(labels, 1774, 5)
    assert np.array_equal(shuffled == UP, labels == UP)
    assert np.array_equal(np.bincount(shuffled), np.bincount(labels))
    assert not np.array_equal(shuffled, labels)
    assert np.array_equal(shuffled, shuffled_classes(labels, 1774, 5))


def test_absent_tail_class_does_not_remove_an_origin():
    x = np.arange(6).reshape(-1, 1)
    for target in ([SMALL, UP] * 3, [UP] * 6):
        p = class_probabilities(x, np.array(target), x[:2])
        assert p.shape == (2, 3) and np.allclose(p.sum(axis=1), 1)
        assert np.all(p[:, LARGE] == 0)


@pytest.mark.parametrize("horizon", [1, 5])
def test_online_and_replay_match_across_refits(horizon):
    market = pd.read_parquet(ROOT / read(REFERENCE / "protocol.json")["market_path"]).iloc[:1803].copy()
    anchor, target = 1774, 1796
    replay = forecast(market, horizon, anchor, anchor, 1802)
    actual = replay.loc[replay.date.eq(market.date.iat[target])].reset_index(drop=True)
    market.loc[target + 1:, ["index_close", "index_open", "index_high", "index_low", "volume"]] *= 3
    daily = forecast(market, horizon, anchor, target, target)
    pd.testing.assert_frame_equal(actual, daily, atol=1e-13, rtol=1e-13)
    assert set(daily.arm) == set(ARMS)
    assert daily.latest_label_at.eq(market.available_at.iat[1795]).all()
    row = daily.loc[daily.arm.eq("severity")].iloc[0]
    assert np.isclose(row.p_small + row.p_large, row.p_down)
    assert np.isclose(row.p_up + row.p_down, 1)

