"""Check the probability-loss identity and ties in the diagnostic decomposition."""

import numpy as np
import pytest

from scripts.diagnose_probability_resolution import decompose


def test_known_binary_examples_preserve_brier_and_separate_reversed_ranking():
    y = np.array([0, 0, 1, 1])
    ordered = decompose(y, [0.1, 0.1, 0.9, 0.9])
    assert ordered["original_brier"] == pytest.approx(0.01)
    assert ordered["discrimination"] == pytest.approx(0.25)
    assert ordered["miscalibration"] == pytest.approx(0.01)
    reversed_order = decompose(y, [0.9, 0.9, 0.1, 0.1])
    assert reversed_order["discrimination"] == pytest.approx(0.0)
    for result in (ordered, reversed_order):
        assert result["original_brier"] == pytest.approx(
            result["miscalibration"] - result["discrimination"] + result["uncertainty"]
        )
        assert result["miscalibration"] >= -1e-12
        assert result["discrimination"] >= -1e-12


def test_tied_probabilities_are_invariant_to_row_order():
    y = np.array([0, 1, 0, 0, 1, 1])
    p = np.array([0.2, 0.2, 0.5, 0.5, 0.8, 0.8])
    order = [1, 0, 3, 2, 5, 4]
    assert decompose(y, p) == pytest.approx(decompose(y[order], p[order]))
    with pytest.raises(ValueError, match="aligned binary"):
        decompose([0, 1], [0.2, np.nan])
