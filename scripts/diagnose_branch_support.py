"""Attribute bullish calls to mature branch counts and shrinkage without refitting probabilities."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import failure_mask
from experiments.failed_high_study import PARENT, PROJECT, ROOT, REFERENCE, read, verify_inputs, verify, seal
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.project import content_digest, digest, write_json

STUDY = PROJECT.artifacts/"studies/failed-high-d0b507db3539092f"


def leaf_counts(keys, path, returns, flagged, current_warning):
    """Follow the old questions exactly; empty or unresolved children inherit support."""
    remaining = np.ones(len(keys),dtype=bool)
    support = remaining.copy()
    for depth, field in enumerate(path):
        remaining &= keys[:,depth] == field
        if not remaining.any():
            break
        if field != trend_path.SKIP:
            support = remaining.copy()
        if depth == 1 and current_warning and np.any(remaining & flagged):
            remaining &= flagged
            support = remaining.copy()
    y = returns[support]
    return {"support":int(len(y)),"up":int((y>0).sum()),"down":int((y<0).sum())}


def analyze_rows(market, features, phase, h):
    verify(STUDY/phase)
    verify(PARENT/phase)
    rows = pd.read_parquet(STUDY/phase/f"h{h}/scored.parquet")
    original = pd.read_parquet(PARENT/phase/f"h{h}/options-scored.parquet")
    if not original.date.equals(rows.date):
        raise ValueError("Forecast origins differ")
    idx = pd.Index(market.date)
    flags = failure_mask(market,features).to_numpy()
    keys = features[list(trend_path.FIELDS)].to_numpy()
    out = []
    for fit_date, group in rows.groupby("fit_date",sort=False):
        i = idx.get_loc(fit_date)
        past = matured_labels(market.iloc[:i+1],h).to_numpy()
        train = np.flatnonzero(features.eligible.iloc[:i+1].to_numpy() & np.isfinite(past))[-WINDOW:]
        if len(train) != WINDOW:
            raise ValueError("Insufficient mature history")
        cache = {}
        for row in group.itertuples():
            j = idx.get_loc(row.date)
            if not i <= j < i+CADENCE or bool(flags[j]) != row.trigger:
                raise ValueError("Fit schedule or trigger differs from archive")
            path = tuple(keys[j])
            if path != tuple(getattr(row,k) for k in trend_path.FIELDS):
                raise ValueError("State reconstruction differs from archive")
            for flag in {False, row.used}:
                key = (path,flag)
                if key not in cache:
                    cache[key] = leaf_counts(keys[train],path,past[train],flags[train],flag)
            if cache[(path,False)]["support"] != original.support.iat[row.Index]:
                raise ValueError("Raw support differs from archived original")
            counts = cache[(path,row.used)]
            out.append({"date":row.date, "fit_date":fit_date, "used":row.used, **counts,
                        "p_up":row.p_up,"realized_return":row.realized_return})
    ledger = pd.DataFrame(out)
    ledger["nonflat_history"] = ledger.up + ledger.down
    ledger["raw_down_majority"] = ledger.down > ledger.up
    ledger["predicted_down"] = ledger.p_up < .5
    return ledger


def summary(ledger):
    valid = ledger[ledger.realized_return.notna() & ledger.realized_return.ne(0)]
    results = {}
    for name, group in (("full",valid),("warning",valid[valid.used])):
        missed = group[group.realized_return.lt(0) & ~group.predicted_down]
        pulled = group[group.raw_down_majority & ~group.predicted_down]
        no_count = missed.nonflat_history.eq(0)
        results[name] = {
            "n":len(group),"actual_down":int(group.realized_return.lt(0).sum()),"missed_down":len(missed),
            "missed_no_nonflat_history":int(no_count.sum()),
            "missed_no_raw_down_majority":int((~no_count & ~missed.raw_down_majority).sum()),
            "missed_despite_raw_down_majority":int(missed.raw_down_majority.sum()),
            "calls_if_all_pulled_switched":len(pulled),
            "would_correct":int(pulled.realized_return.lt(0).sum()),"would_add_errors":int(pulled.realized_return.gt(0).sum()),
            "pulled_support_quartiles":pulled.nonflat_history.quantile([.25,.5,.75]).tolist() if len(pulled) else [],
        }
        counts = results[name]
        if sum(counts[k] for k in ("missed_no_nonflat_history","missed_no_raw_down_majority",
                                   "missed_despite_raw_down_majority")) != len(missed):
            raise ValueError("Misses did not reconcile")
    return results


def run():
    source = verify_inputs(REFERENCE)
    spec = {"source":digest(Path(__file__)), "experiment":STUDY.name, "purpose":"Post-hoc allocation of misses. "
            "Counterfactual switch counts are diagnostic. No new strategy selected.",
            "inputs":{phase:digest(STUDY/phase/"completion.json") for phase in ("development","comparison")}}
    dest = PROJECT.artifacts/"diagnostics"/("warning-support-"+content_digest(spec)[:16])
    with PROJECT.lock("warning-support"):
        if dest.exists():
            verify(dest)
            return dest
        market = pd.read_parquet(ROOT/source["market_path"])
        archive = ROOT/read(PARENT/"protocol.json")["options_snapshot"]
        verify(archive)
        vintages = pd.read_parquet(archive/"vintages.parquet")
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)
            results = {}
            for phase,key in (("development","development"),("comparison","holdout")):
                prefix = market[market.date.le(source[key+"_end"])].reset_index(drop=True)
                features = trend_path.states(prefix,vintages)
                results[phase] = {}
                for h in (1,5):
                    ledger = analyze_rows(prefix,features,phase,h)
                    ledger.to_parquet(stage/f"{phase}-h{h}.parquet",index=False)
                    results[phase][str(h)] = summary(ledger)
            write_json(stage/"summary.json",results)
            write_json(stage/"inputs.json",spec)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run(),flush=True)

