import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.remainder_signal_study import auc, within_fit
from experiments.remainder_signals import forecast, reweight_path


def test_reweight_preserves_flat_tail_and_joint_outcomes():
    initial = np.array([-.1, -.03, .2, .03, .0])
    remainder = np.array([.05, .03, -.08, -.07, .0])
    assert reweight_path(initial,remainder,.5) == pytest.approx(1/3)
    # With no positive tail paths, there is no supported likelihood to transfer.
    assert reweight_path(initial,-np.ones(5),.8) == 0.
    assert reweight_path(initial,remainder,0.) == pytest.approx(1/2)
    assert reweight_path(initial,remainder,1.) == 0.


def test_auc_weights_and_ties_match_explicit_duplicate_rows():
    scores = np.array([.1,.2,.2,.9])
    labels = np.array([False,True,False,True])
    counts = np.array([[1,1,1,1],[1,2,1,3]])
    expected = [roc_auc_score(labels,scores,sample_weight=row) for row in counts]
    np.testing.assert_allclose(auc(scores,labels,counts),expected)
    f = pd.DataFrame(dict(p_up=scores, realized_return=np.where(labels,1,-1),fit_date=[0,0,1,1]))
    assert within_fit(f) == dict(auc=1.,pairs=2)


def test_daily_models_and_reweighting_use_only_available_prefix():
    spec = read(REFERENCE/"protocol.json")
    m = pd.read_parquet(ROOT/spec["market_path"],filters=[("date","<",spec["holdout_start"])])
    anchor = pd.Index(m.date).get_loc(spec["development_start"])
    end = anchor+25
    bulk = forecast(m,anchor,anchor,end+3)
    m.loc[end+1:,["index_open","index_close","index_high","index_low"]] *= 2
    live = forecast(m,anchor,end,end)
    pd.testing.assert_frame_equal(live,bulk[bulk.date.eq(m.date.iat[end])].reset_index(drop=True))
    assert pd.to_datetime(live.latest_label_at,utc=True).le(pd.to_datetime(live.available_at,utc=True)).all()
    assert live[["p_up","endpoint_p_up"]].apply(lambda p:p.between(0,1)).all().all()
