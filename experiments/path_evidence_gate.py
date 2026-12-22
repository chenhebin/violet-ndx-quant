"""Select an auxiliary path prefix using only previously issued and matured forecasts."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.daily_structure.model import WINDOW
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import block_interval, score
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

LAYERS = ("price","wave","volume","options")


def select_layer(probabilities, matured):
    labels = matured.dropna()
    dates = probabilities.index[probabilities.index.isin(labels[labels.ne(0)].index)][-WINDOW:]
    layer = LAYERS[0]
    audit = dict(history=len(dates),last_origin=dates[-1] if len(dates) else None)
    if len(dates)==WINDOW:
        losses = probabilities.loc[dates,list(LAYERS)].sub(labels.loc[dates].gt(0),axis=0)**2
        for child in LAYERS[1:]:
            lo,hi = block_interval(losses[layer]-losses[child])
            audit[child+"_lower"] = lo
            if lo<=0:
                break
            layer = child
    return layer,audit


def replay(forecasts, market, h, through):
    """The ledger supplies only causal forecasts; actual outcomes come from the price prefix."""
    if h not in (1,5) or not market.date.is_unique or not market.date.is_monotonic_increasing:
        raise ValueError("Invalid dates or horizon")
    market = market.loc[market.date.le(through)].reset_index(drop=True)
    ledger = forecasts[forecasts.date.le(through) & forecasts.stage.isin(LAYERS)]
    probs = ledger.pivot(index="date",columns="stage",values="p_up").sort_index()
    if probs[list(LAYERS)].isna().any(axis=None):
        raise ValueError("Incomplete registered layer predictions")
    dates = pd.Index(market.date)
    rows = []
    decisions = []
    for fit, chunk in ledger.groupby("fit_date",sort=True):
        prefix = market.iloc[:dates.get_loc(fit)+1]
        if chunk.date.min()<fit:
            raise ValueError("Future fit in prediction")
        y = pd.Series(matured_labels(prefix,h).to_numpy(),index=prefix.date)
        layer,audit = select_layer(probs.loc[:fit],y)
        decisions.append(dict(fit_date=fit,chosen=layer,**audit))
        rows.append(chunk[chunk.stage.eq(layer)])
    return pd.concat(rows,ignore_index=True),pd.DataFrame(decisions)


def run():
    config = verify_inputs(REFERENCE)
    dev = PARENT/"development"
    verify(dev)
    spec = dict(code=digest(__file__),parent=digest(dev/"completion.json"),reference=digest(REFERENCE/"protocol.json"),
                rule="Mandatory trend and price core. At each original 21-origin refit, use last 1260 nonflat "
                "matured, previously issued forecasts within the registered development ledger. Before 1260 "
                "forecast outcomes, use price. From wave to volume to options require positive lower 95% "
                "paired circular 20-origin bootstrap Brier gain vs immediate parent, stop at first failure. "
                "Choose whole distribution. No threshold or parameter search. Reference development grades plus "
                "positive Brier lower bounds against price and full chain. Diagnostic on reused development. ")
    dest=PROJECT.artifacts/"studies"/("evidence-gate-"+content_digest(spec)[:16])
    with PROJECT.lock("path-evidence-gate"):
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"study"
            write_json(stage/"protocol.json",dict(spec,registered_at=now()))
            market = pd.read_parquet(ROOT/config["market_path"],filters=[("date","<",config["holdout_start"])])
            results={}
            for h in (1,5):
                directory=stage/f"h{h}"
                directory.mkdir()
                old=dev/f"h{h}"
                pred,decisions=replay(pd.read_parquet(old/"predictions.parquet"),market,h,config["development_end"])
                path=directory/"predictions.parquet"
                pred.to_parquet(path,index=False)
                write_json(directory/"prediction-seal.json",dict(at=now(),sha256=digest(path)))
                decisions.to_parquet(directory/"decisions.parquet",index=False)
                metrics,frame=score(pd.read_parquet(path),market,h)
                base=PREVIOUS/"development"/f"h{h}"
                verify(base)
                for name,ref in (("frequency",base/"frequency-scored.parquet"),("price",old/"price-scored.parquet"),
                                 ("options",old/"options-scored.parquet")):
                    comparator=pd.read_parquet(ref)
                    if not frame.date.equals(comparator.date) or not frame.realized_return.equals(comparator.realized_return):
                        raise ValueError("Forecast origins or labels changed")
                    metrics[name]=paired_uncertainty(frame,comparator)
                metrics["coverage"]=1.
                metrics["uncertainty"]=metrics["frequency"]
                metrics["qualified"]=bool(passes_gates(metrics) and metrics["accuracy_gain_ci95"][0]>0 and
                       metrics["frequency"]["accuracy_gain_vs_frequency_ci95"][0]>0 and
                       all(metrics[k]["brier_improvement_ci95"][0]>0 for k in ("price","options")))
                metrics["stage_counts"]={str(k):int(v) for k,v in pred.stage.value_counts().items()}
                metrics["eligible_fits"]=int(decisions.history.eq(WINDOW).sum())
                frame.to_parquet(directory/"scored.parquet",index=False)
                results[str(h)]=metrics
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__=="__main__":
    print(run())
