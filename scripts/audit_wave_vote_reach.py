"""Exact conditional bounds on P(up) at the frozen parent and number of analog votes."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import trend_path,wave_vectors
from experiments.daily_structure.model import WINDOW
from experiments.daily_structure.run import PROJECT,ROOT,read,verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal,verify
from scripts.audit_wave_coordinates import STUDY
from violet_nas_preview_gen.features import build_features,matured_labels
from violet_nas_preview_gen.project import content_digest,digest,write_json


def vote_bounds(up_mass, nonflat_mass, vote_count):
    denominator=nonflat_mass+vote_count
    return up_mass/denominator,(up_mass+vote_count)/denominator


def run():
    source=verify_inputs(REFERENCE)
    dev=STUDY/"development"
    verify(dev)
    spec=dict(parent=digest(dev/"completion.json"),source=digest(REFERENCE/"protocol.json"),code=digest(__file__),
              geometry=digest(wave_vectors.__file__),description="Retrospective capacity bound given the "
              "frozen original discrete parent and each origin's k; allow all k votes to choose the "
              "realized endpoint perfectly. Full original nonflat universe; no fitted replacement.")
    dest=PROJECT.artifacts/"diagnostics"/("wave-vote-reach-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-vote-reach"):
        if dest.exists():
            verify(dest)
            return dest
        m=pd.read_parquet(ROOT/source["market_path"],filters=[("date","<=",source["development_end"])])
        vintage=ROOT/read(PARENT/"protocol.json")["options_snapshot"]
        verify(vintage)
        states=trend_path.states(m,pd.read_parquet(vintage/"vintages.parquet"))
        form,_,_=wave_vectors.geometry(m,build_features(m))
        keys=states[["trend","price"]].assign(form=form,a=trend_path.SKIP,b=trend_path.SKIP).to_numpy()
        dates=pd.Index(m.date)
        result={}
        for h in (5,1):
            scored=pd.read_parquet(dev/f"h{h}/shape-scored.parquet")
            lower,upper=[],[]
            for day,group in scored.groupby("fit_date",sort=False):
                fit=dates.get_loc(day)
                y=matured_labels(m.iloc[:fit+1],h).to_numpy()
                train=np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(y))[-WINDOW:]
                scale=states.atr_fraction.to_numpy()[train]*np.sqrt(h)
                book=trend_path.branch_distributions(keys[train],y[train],scale)
                ordered=y[train][np.argsort(np.log1p(y[train])/scale)]
                for row in group.itertuples(index=False):
                    path=(row.trend,row.price,row.form)
                    key=next(path[:d] for d in range(3,-1,-1) if path[:d] in book)
                    w=book[key][3]
                    nonflat=trend_path.POOL*w[ordered!=0].sum()
                    pos=trend_path.POOL*w[ordered>0].sum()
                    prob=(pos+row.analog_up)/(nonflat+row.analog_up+row.analog_down)
                    np.testing.assert_allclose(prob,row.p_up,rtol=0,atol=2e-14)
                    lo,hi=vote_bounds(pos,nonflat,row.neighbors)
                    # For k=0 reuse the scored float to preserve its exact tie convention.
                    lower.append(lo if row.neighbors else row.p_up)
                    upper.append(hi if row.neighbors else row.p_up)
            lower=np.array(lower)
            upper=np.array(upper)
            down=scored.realized_return.lt(0).to_numpy()
            up=scored.realized_return.gt(0).to_numpy()
            # Credit near-boundary floating point cases optimistically to the oracle.
            can_down=lower<=.5+2e-14
            can_up=upper>=.5-2e-14
            n=int((down|up).sum())
            possible=int((down & can_down).sum())
            result[str(h)]=dict(nonflat=n,actual_down=int(down.sum()),possible_correct_down=possible,
                    upper_down_recall=possible/down.sum(),always_up_even_with_all_down_votes=int(((down|up)&~can_down).sum()),
                    missed_down_even_with_all_down_votes=int((down&~can_down).sum()),
                    best_possible_accuracy=((down&can_down).sum()+(up&can_up).sum())/n,
                    median_probability_span=float(np.median(upper-lower)))
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"audit"
            write_json(stage/"summary.json",dict(spec=spec,results=result))
            seal(stage)
            stage.rename(dest)
    return dest


if __name__=="__main__":
    print(run())
