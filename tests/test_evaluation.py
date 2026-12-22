import pandas as pd
import pytest

from violet_nas_preview_gen.evaluation import score
from test_causality import synthetic_market


def test_direction_metrics_exclude_flats_and_score_probabilities():
    market = synthetic_market(5)
    market["index_close"] = [100.0, 110.0, 110.0, 99.0, 100.0]
    predictions = pd.DataFrame({"date": market.date.iloc[:3], "p_up": [0.8, 0.9, 0.3]})
    metrics, _ = score(predictions, market, 1)
    assert metrics["n"] == 2
    assert metrics["flat_cases"] == 1
    assert metrics["accuracy"] == 1
    assert metrics["always_up_accuracy"] == 0.5
    assert metrics["brier"] == pytest.approx((0.2 ** 2 + 0.3 ** 2) / 2)


def test_interval_scoring_penalizes_misses_and_preserves_unknown_labels():
    market = synthetic_market(4)
    market["index_close"] = [100.0, 110.0, 99.0, 99.0]
    predictions = pd.DataFrame({"date": market.date, "p_up": [0.5] * 4,
        "q10_return": [-0.05] * 4, "q50_return": [0.0] * 4, "q90_return": [0.05] * 4})
    metrics, evaluated = score(predictions, market, 1)
    assert metrics["immature_cases"] == 1
    assert evaluated.realized_return.isna().sum() == 1
    assert metrics["interval"]["coverage"] == pytest.approx(1 / 3)
    assert metrics["interval"]["interval_score"] == pytest.approx((0.6 + 0.6 + 0.1) / 3)
