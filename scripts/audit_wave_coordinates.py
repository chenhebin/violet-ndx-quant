"""Compare amplitude-only and duration-only analogs with the registered joint representation."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import trend_path, wave_vectors
from experiments.daily_structure.model import WINDOW
from experiments.daily_structure.run import PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.features import build_features, matured_labels
from violet_nas_preview_gen.optimization import directional_rows,paired_uncertainty
from violet_nas_preview_gen.project import content_digest,digest,now,write_json

STUDY=PROJECT.artifacts/"studies/wave-vectors-afe282b57380c986"


def parts(market, ledger, form, episodes, vectors, h):
    idx = pd.Index(market.date)
    # Reuse the frozen price and trend states from all eligible training dates, including warmup.
    from experiments.failed_high_study import PARENT
    vintage = ROOT/read(PARENT/"protocol.json")["options_snapshot"]
    verify(vintage)
    states = trend_path.states(market,pd.read_parquet(vintage/"vintages.parquet"))
    keyframe = states[["trend","price"]].assign(form=form)
    group = keyframe.agg("/".join,axis=1).to_numpy()
    keys = keyframe.assign(a=trend_path.SKIP,b=trend_path.SKIP).to_numpy()
    scale = states.atr_fraction.to_numpy()*np.sqrt(h)
    output = []
    for fit_date, block in ledger.groupby("fit_date", sort=False):
        fit = idx.get_loc(fit_date)
        y = matured_labels(market.iloc[:fit+1],h).to_numpy()
        train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(y))[-WINDOW:]
        if len(train)!=WINDOW:
            raise ValueError("Missing mature training history")
        book = trend_path.branch_distributions(keys[train],y[train],scale[train])
        order = np.argsort(np.log1p(y[train])/scale[train])
        outcome = y[train][order]
        training_state,ep = group[train], episodes[train]
        for row in block.itertuples(index=False):
            i = idx.get_loc(row.date)
            path = tuple(keys[i,:3])
            parent = next(path[:d] for d in range(3,-1,-1) if path[:d] in book)
            p,_,_,w = book[parent]
            candidates = np.flatnonzero((training_state==group[i]) & (ep>=0) & (ep!=episodes[i]))
            fixed_up = trend_path.POOL*w[outcome>0].sum()
            fixed_nonflat = trend_path.POOL*w[outcome!=0].sum()
            record = dict(date=row.date,fit_date=fit_date,discrete=p)
            for name,coords in (("amplitude",slice(0,6)),("duration",slice(6,12)),("joint",slice(None))):
                selected,_ = wave_vectors.neighbors(vectors[i,coords],vectors[train,coords],ep,candidates)
                targets=y[train[selected]]
                record[name]=float((fixed_up+(targets>0).sum())/(fixed_nonflat+(targets!=0).sum()))
                if name=="joint":
                    if list(idx[train[selected]])!=(row.analog_dates.split(",") if row.analog_dates else []):
                        raise ValueError("Could not reproduce original geometric neighbors")
                    np.testing.assert_allclose(record[name],row.p_up,rtol=0,atol=2e-14)
            output.append(record)
    return pd.DataFrame(output)


def run():
    source=verify_inputs(REFERENCE)
    archive=STUDY/"development"
    verify(STUDY,"registration.json")
    verify(archive)
    if digest(wave_vectors.__file__)!=read(STUDY/"protocol.json")["files"]["wave_vectors.py"]:
        raise ValueError("Wave representation changed")
    spec=dict(parent=digest(archive/"completion.json"),original=digest(STUDY/"protocol.json"),code=digest(__file__),
              rule="Development-only followup. Same discrete parent, candidate episodes, k and shrinkage. "
              "Rank analogs by amplitude alone, duration alone, or both. Reproduce the original joint "
              "neighbor dates and probabilities exactly. Seal endpoint forecasts before paired scoring. "
              "Fixed 20-session block intervals, no new selection or validation.")
    dest=PROJECT.artifacts/"diagnostics"/("wave-coordinates-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-coordinates"):
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"analysis"
            write_json(stage/"protocol.json",dict(spec,registered_at=now()))
            m=pd.read_parquet(ROOT/source["market_path"],filters=[("date","<=",source["development_end"])])
            form,ep,vec=wave_vectors.geometry(m,build_features(m))
            results={}
            for h in (5,1):
                prior=archive/f"h{h}"
                ledger=pd.read_parquet(prior/"predictions.parquet",filters=[("arm","==","shape")])
                pred=parts(m,ledger,form,ep,vec,h)
                path=stage/f"h{h}.parquet"
                pred.to_parquet(path,index=False)
                write_json(stage/f"h{h}-seal.json",dict(at=now(),sha256=digest(path)))
                truth=pd.read_parquet(prior/"shape-scored.parquet",columns=["date","realized_return"])
                pd.testing.assert_series_equal(pred.date,truth.date)
                frames={}
                measures={}
                for arm in ("joint","amplitude","duration","discrete"):
                    f=truth.assign(p_up=pred[arm],p_down=1-pred[arm])
                    frames[arm]=f
                    direction=directional_rows(f)
                    down=direction.realized_return.lt(0)
                    call=direction.p_up.lt(.5)
                    measures[arm]=dict(correct_down=int((call & down).sum()),false_down=int((call & ~down).sum()),
                                      brier=float(((direction.p_down-down)**2).mean()))
                comparisons={}
                for a,b in (("joint","amplitude"),("joint","duration"),("amplitude","discrete"),("duration","discrete")):
                    paired=paired_uncertainty(frames[a],frames[b])
                    comparisons[a+"_vs_"+b]=dict(brier_gain=paired["brier_improvement_vs_frequency"],
                                                 ci95=paired["brier_improvement_ci95"])
                results[str(h)]=dict(metrics=measures,comparisons=comparisons)
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__=="__main__":
    print(run())
