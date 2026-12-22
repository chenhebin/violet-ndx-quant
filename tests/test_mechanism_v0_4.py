"""Information boundaries, calibration bookkeeping, and real engine controls."""

import copy
import io
from dataclasses import FrozenInstanceError

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from experiments.v0_4.engine import MechanismEngine, RawLedger, fit_fresh
from violet_nas_preview_gen.features import BASIC
from violet_nas_preview_gen.models import ModelConfig, fit_bundle, forecast
from violet_nas_preview_gen.project import content_digest


def synthetic(n=500, signal=True):
    rng = np.random.default_rng(73142)
    x = rng.normal(size=(n, len(BASIC)))
    innovations = (
        np.where(x[:-1, 0] > 0, 1, -1) if signal else rng.choice([-1, 1], n - 1)
    ) * 0.005
    prices = 100 * np.exp(np.r_[0, innovations].cumsum())
    dates = pd.bdate_range("2000-01-03", periods=n)
    market = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "available_at": dates.strftime("%Y-%m-%dT22:10:00+00:00"),
            "index_close": prices,
            "close": prices,
            "complete": True,
            "segment": 0,
        }
    )
    features = pd.DataFrame(x, columns=BASIC)
    features["eligible"] = True
    features["date"] = market.date
    return market, features


def small_config():
    return ModelConfig(
        training_sessions=60, calibration_sessions=20, retrain_sessions=7
    )


@pytest.mark.parametrize("h", [1, 5])
def test_legacy_A_exact_and_fresh_maturity(h):
    market, features = synthetic(180)
    config = small_config()
    engine = MechanismEngine(h, 105, config)
    for i in range(120):
        result = engine.step(market.iloc[i].to_dict(), features.iloc[i].to_dict())
        if i in (105, 112, 119):
            old = fit_bundle(
                market.iloc[: i + 1], features.iloc[: i + 1], h, config, False
            )
            assert (
                result["A"]["p_up"]
                == forecast(old, market.iloc[i], features.iloc[i])["p_up"]
            )
            assert (
                result["B"]["p_up"]
                == result["A"]["raw_p_up"]
                == result["C"]["raw_p_up"]
            )
            assert result["D"]["p_up"] == result["E"]["raw_p_up"]
            assert result["D"]["training_end"] == market.date.iloc[i - h]
    for record in engine.calibration_log:
        for example in record["examples"]:
            assert example["date"] < record["fit_date"]
            assert example["outcome_date"] <= record["fit_date"]
            assert example["training_end"] < example["date"]
            assert example["latest_training_outcome"] <= example["date"]


@pytest.mark.parametrize("h", [1, 5])
def test_daily_restart_replay_parity_and_prefix(h):
    market, features = synthetic(165)
    config = small_config()
    replay = MechanismEngine(h, 105, config)
    daily = MechanismEngine(h, 105, config)
    frozen = None
    for i in range(len(market)):
        bar, feature = market.iloc[i].to_dict(), features.iloc[i].to_dict()
        expected = replay.step(bar, feature)
        actual = daily.step(bar, feature)
        assert expected == actual
        if i in (104, 111, 112, 150):
            stream = io.BytesIO()
            joblib.dump(daily, stream)
            stream.seek(0)
            daily = joblib.load(stream)
        if i == 112:
            frozen = copy.deepcopy(replay.ledgers["fresh"].rows)
    assert replay.ledgers["fresh"].rows[: len(frozen)] == frozen
    changed, changed_features = market.copy(), features.copy()
    changed.loc[113:, "index_close"] *= 2
    changed_features.loc[113:, BASIC] = 0
    prefix = MechanismEngine(h, 105, config)
    for i in range(113):
        prefix.step(changed.iloc[i].to_dict(), changed_features.iloc[i].to_dict())
    assert prefix.ledgers["fresh"].rows == frozen


def test_ledger_unmatured_zero_and_tamper_boundaries():
    market, features = synthetic(100)
    h, config = 5, small_config()
    bundle = fit_fresh(market.iloc[:81], features.iloc[:81], h, config)
    ledger = RawLedger()
    ledger.append(80, market.iloc[80], bundle, 0.4, market.iloc[:81])
    assert ledger.mature(market.iloc[:85], h, 20) == []
    assert len(ledger.mature(market.iloc[:86], h, 20)) == 1
    zero = market.copy()
    zero.loc[85, "index_close"] = zero.loc[80, "index_close"]
    assert ledger.mature(zero.iloc[:86], h, 20) == []
    with pytest.raises(ValueError, match="rewrite"):
        ledger.append(80, market.iloc[80], bundle, 0.8, market.iloc[:81])
    row = ledger.rows[0]
    with pytest.raises(FrozenInstanceError):
        row.probability = 0.9


def test_cold_start_fallback_is_identity_not_dropped():
    m, f = synthetic(100)
    e = MechanismEngine(5, 90, small_config())
    for i in range(91):
        result = e.step(m.iloc[i].to_dict(), f.iloc[i].to_dict())
    assert result["C"]["calibration_fallback"] == "insufficient_mature_ledger"
    assert result["C"]["p_up"] == result["B"]["p_up"]
    assert set(result) == {
        "A",
        "B",
        "C",
        "D",
        "E",
        "frequency",
        "momentum",
        "always_up",
    }


def test_reject_bad_order_incomplete_and_misaligned_features():
    m, f = synthetic(10)
    e = MechanismEngine(1, 0, small_config())
    with pytest.raises(ValueError, match="Incomplete"):
        e.step({**m.iloc[0], "complete": False}, f.iloc[0].to_dict())
    with pytest.raises(ValueError, match="Feature date"):
        e.step(m.iloc[0].to_dict(), f.iloc[1].to_dict())
    e.step(m.iloc[0].to_dict(), f.iloc[0].to_dict())
    with pytest.raises(ValueError, match="increase"):
        e.step(m.iloc[0].to_dict(), f.iloc[0].to_dict())


@pytest.mark.parametrize("signal", [True, False])
def test_positive_and_null_controls(signal):
    m, f = synthetic(1000, signal=signal)
    config = ModelConfig(
        training_sessions=250, calibration_sessions=60, retrain_sessions=21
    )
    e = MechanismEngine(1, 420, config)
    values, truth = [], []
    for i in range(len(m) - 1):
        r = e.step(m.iloc[i].to_dict(), f.iloc[i].to_dict())
        if i >= 420:
            values.append(r["D"]["p_up"])
            truth.append(m.index_close.iloc[i + 1] > m.index_close.iloc[i])
    auc = roc_auc_score(truth, values)
    assert auc > 0.95 if signal else 0.4 < auc < 0.6
    # Hashing the ledger also verifies all values are finite JSON primitives.
    assert content_digest([r.row_hash for r in e.ledgers["fresh"].rows])
