"""Replay fixed price-feature ablations against the sealed endpoint study."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments import remainder_signals as model
from experiments.daily_structure.run import PROJECT, ROOT, dependencies, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.endpoint_acceptance import passes_full, positive_lower
from experiments.endpoint_study import diagnostics, paired_and_blocks
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.project import code_digest, content_digest, digest, now, write_json

OLD = PROJECT.artifacts/"studies/endpoint-research-72490a3785547891"
CONTRAST = {"compact_logit":"remainder", "daily_logit":"compact_logit",
            "daily_tree":"daily_logit", "daily_wave":"daily_logit"}


def auc(scores, labels, counts):
    """Tie-aware weighted AUC for chronological block resamples."""
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1])+1]
    outcome = labels[order]
    out = []
    for draw in counts:
        weights = draw[order]
        up = np.add.reduceat(weights*outcome,starts)
        down = np.add.reduceat(weights*~outcome,starts)
        out.append((up @ (np.cumsum(down)-.5*down))/(up.sum()*down.sum())
                   if up.sum() and down.sum() else np.nan)
    return np.array(out)


def block_counts(n):
    rng = np.random.default_rng(73142)
    starts = rng.integers(0,n,size=(1000,(n+19)//20))
    sampling = ((starts[:,:,None]+np.arange(20))%n).reshape(1000,-1)[:,:n]
    return np.array([np.bincount(x,minlength=n) for x in sampling],dtype=np.int16)


def within_fit(frame):
    wins = pairs = 0.
    for _, sample in frame.groupby("fit_date",sort=False):
        y = sample.realized_return.gt(0)
        count = int(y.sum()*(~y).sum())
        if count:
            wins += roc_auc_score(y,sample.p_up)*count
            pairs += count
    return dict(auc=float(wins/pairs) if pairs else None,pairs=int(pairs))


def summarize_rank(records):
    arrays, results = {}, {}
    reference = records["remainder"]
    valid = reference.realized_return.notna() & reference.realized_return.ne(0)
    y = reference.loc[valid,"realized_return"].gt(0).to_numpy()
    counts = block_counts(len(y))
    for name, frame in records.items():
        data = frame.loc[valid]
        p = data.p_up.to_numpy()
        arrays[name] = auc(p,y,counts)
        blocks = []
        for ids in np.array_split(np.arange(len(data)),4):
            block = data.iloc[ids]
            blocks.append(dict(start=block.date.iat[0],end=block.date.iat[-1],
                               auc=float(roc_auc_score(y[ids],p[ids]))))
        results[name] = dict(global_ci95=np.nanquantile(arrays[name],[.025,.975]).tolist(),
                             within_fit=within_fit(data),chronological=blocks)
    for name,parent in CONTRAST.items():
        results[name]["auc_gain_ci95"] = np.nanquantile(arrays[name]-arrays[parent],[.025,.975]).tolist()
    return results


def assess(stage, market, anchor, start, end, phase):
    stage.mkdir()
    file = stage/"predictions.parquet"
    predicted = model.forecast(market,anchor,start,end)
    for _, rows in predicted.groupby("arm"):
        if rows.date.tolist() != market.date.iloc[start:end+1].tolist():
            raise ValueError("Changed evaluation dates")
    predicted.to_parquet(file,index=False)
    write_json(stage/"prediction-seal.json",dict(at=now(),sha256=digest(file)))

    previous = pd.read_parquet(OLD/phase/"scored.parquet")
    evaluated = pd.read_parquet(file)
    tail, endpoints, metrics = {}, {}, dict(remainder={},endpoint={})
    for arm in ("remainder_base","remainder","remainder_wave"):
        tail[arm] = previous[previous.horizon.eq(5)&previous.arm.eq(arm)].reset_index(drop=True)
        metrics["remainder"][arm] = diagnostics(tail[arm])
    for arm in ("frequency","always_up","split","wave"):
        data = previous[previous.horizon.eq(5)&previous.arm.eq(arm)].reset_index(drop=True)
        endpoints[arm] = data
        metrics["endpoint"][arm],_ = score(data[["date","p_up"]],market.iloc[:end+6],5)
    for arm, data in evaluated.groupby("arm",sort=False):
        data = data.reset_index(drop=True)
        pd.testing.assert_series_equal(data.date,tail["remainder"].date)
        np.testing.assert_allclose(data.reproduced_remainder,tail["remainder"].p_up,atol=1e-14,rtol=0)
        np.testing.assert_allclose(data.reproduced_split,endpoints["split"].p_up,atol=1e-14,rtol=0)
        for name, parent in (("scheduled_target","split"),("observed_target","split"),("calendar_status","split")):
            data[name] = endpoints[parent][name]
        tail[arm] = data.assign(p_down=1-data.p_up,realized_return=tail["remainder"].realized_return)
        metrics["remainder"][arm] = diagnostics(tail[arm])
        forecasts = data.assign(p_up=data.endpoint_p_up,p_down=1-data.endpoint_p_up)
        stats, scored = score(forecasts,market.iloc[:end+6],5)
        pd.testing.assert_series_equal(scored.realized_return,endpoints["split"].realized_return)
        metrics["endpoint"][arm], endpoints[arm] = stats,scored
        stats["path_ready"] = int(data.path_ready.sum())
        stats["fallback"] = int(data.fallback.ne("").sum())
        stats["wave_applied"] = int(data.wave_shift.ne(0).sum())

    rank = summarize_rank(tail)
    for name, parent in CONTRAST.items():
        tail_metrics = metrics["remainder"][name]
        tail_metrics["contrast"] = paired_and_blocks(tail[name],tail[parent])
        stats = metrics["endpoint"][name]
        stats.update(coverage=len(endpoints[name])/len(endpoints["split"]),
                     uncertainty=paired_and_blocks(endpoints[name],endpoints["frequency"]),
                     vs_split=paired_and_blocks(endpoints[name],endpoints["split"]))
        if name == "daily_wave":
            stats["vs_price_only"] = paired_and_blocks(endpoints[name],endpoints["daily_logit"])
        benchmark = stats.get("vs_price_only",stats["vs_split"])
        stats["eligible"] = bool(
            passes_full(stats,versus_always_up=stats["accuracy_gain_ci95"])
            and positive_lower(benchmark["brier_improvement_ci95"])
            and positive_lower(tail_metrics["contrast"]["brier_improvement_ci95"])
            and positive_lower(rank[name]["auc_gain_ci95"])
        )
    metrics["rank"] = rank
    for name,bundle in (("remainder",tail),("endpoint",endpoints)):
        pd.concat([frame.assign(arm=arm) for arm,frame in bundle.items()],ignore_index=True).to_parquet(
            stage/f"{name}-scored.parquet",index=False
        )
    write_json(stage/"results.json",metrics)
    seal(stage)
    return metrics


def run():
    source = verify_inputs(REFERENCE)
    files = [Path(__file__), Path(model.__file__), ROOT/"experiments/endpoint_model.py",
             ROOT/"experiments/endpoint_study.py", ROOT/"experiments/nested_wave.py",
             ROOT/"experiments/wave_vectors.py", ROOT/"experiments/endpoint_acceptance.py"]
    prior = {phase: digest(OLD/phase/"completion.json") for phase in ("development","comparison")}
    spec = dict(package=code_digest(), dependencies=dependencies(), data=source["market_sha256"],
                reference=digest(REFERENCE/"protocol.json"), prior=prior,
                files={p.name:digest(p) for p in files}, contrasts=CONTRAST,
                rule="Compact sign logit changes target versus old ridge. Expanded same-source OHLC logit "
                     "isolates representation, shallow tree isolates nonlinear capacity. Historical wave "
                     "residuals only adjust daily logit, by matched distinct episode. All fits use the "
                     "same causal schedule, reframed models are compared on identical nonflat labels. "
                     "Preserve old paired return scenarios, reweight only the nonflat remainder marginal. "
                     "No comparison tuning. Full endpoint gates plus positive Brier and AUC contrasts. "
                     "Report global AUC block intervals, same-fit concordance and four time splits.")
    study = PROJECT.artifacts/"studies"/("remainder-signals-"+content_digest(spec)[:16])
    with PROJECT.lock("remainder-signals"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                staged = Path(tmp)/"registration"
                write_json(staged/"protocol.json",dict(spec,registered_at=now()))
                for path in files:
                    (staged/path.name).write_bytes(path.read_bytes())
                seal(staged,"registration.json")
                staged.rename(study)
        verify(study,"registration.json")
        for phase,key in (("development","development"),("comparison","holdout")):
            if phase == "comparison":
                verification = read(study/"development-selection.json")
                if verification["development_sha256"] != digest(study/"development/completion.json"):
                    raise ValueError("Comparison requires frozen development selection")
            verify(OLD/phase)
            dest = study/phase
            if not dest.exists():
                filters = [("date","<",source["holdout_start"])] if phase == "development" else None
                m = pd.read_parquet(ROOT/source["market_path"],filters=filters)
                dates = pd.Index(m.date)
                a,start,end = [dates.get_loc(source[k]) for k in ("development_start",key+"_start",key+"_end")]
                with TemporaryDirectory(dir=study) as tmp:
                    staged = Path(tmp)/"results"
                    assess(staged,m,a,start,end,phase)
                    staged.rename(dest)
            verify(dest)
            selection = study/"development-selection.json"
            if phase == "development" and not selection.exists():
                scores = read(dest/"results.json")["endpoint"]
                matching = [arm for arm in model.ARMS if scores[arm]["eligible"]]
                selected = min(matching,key=lambda arm:scores[arm]["brier"],default=None)
                write_json(selection,dict(at=now(),selected=selected,development_sha256=digest(dest/"completion.json")))
    return study


if __name__ == "__main__":
    print(run())
