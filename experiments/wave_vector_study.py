"""Test the daily endpoint probability from discrete wave form and time/price shape."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import trend_path, wave_vectors
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.shared_close_study import changes
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def evaluate(folder, records, market, parent, h):
    folder.mkdir(parents=True)
    file = folder/"predictions.parquet"
    records.to_parquet(file,index=False)
    write_json(folder/"prediction-seal.json",dict(at=now(),sha256=digest(file)))
    original = pd.read_parquet(file)
    metrics, scored = {}, {}
    for arm, subset in original.groupby("arm"):
        metrics[arm],scored[arm] = score(subset.reset_index(drop=True),market,h)
        scored[arm].to_parquet(folder/f"{arm}-scored.parquet",index=False)
    freq = PREVIOUS/"development"/f"h{h}"
    verify(freq)
    paths = dict(frequency=freq/"frequency-scored.parquet",price=parent/f"h{h}/price-scored.parquet",
                 wave=parent/f"h{h}/wave-scored.parquet",full_path=parent/f"h{h}/options-scored.parquet")
    controls = {arm:pd.read_parquet(p) for arm,p in paths.items()}
    controls.update(discrete=scored["discrete"],recent=scored["recent"])
    candidate = scored["shape"]
    result = metrics["shape"]
    comparisons = {}
    for name,control in controls.items():
        pd.testing.assert_series_equal(candidate.date,control.date)
        pd.testing.assert_series_equal(candidate.realized_return,control.realized_return)
        comparisons[name] = paired_uncertainty(candidate,control)
        comparisons[name]["changes"] = changes(directional_rows(candidate),directional_rows(control))
    np.testing.assert_allclose(candidate.price_p_up,controls["price"].p_up,atol=2e-14,rtol=0)
    support = candidate.neighbors
    active = support.gt(0)
    matched = active & candidate.realized_return.ne(0) & candidate.realized_return.notna()
    y = candidate.loc[matched,"realized_return"].lt(0)
    votes = {}
    for arm in ("shape","recent"):
        counts = scored[arm].loc[matched]
        vote = (counts.analog_down+1)/(counts.analog_up+counts.analog_down+2)
        votes[arm] = dict(n=len(vote),mean_brier=float(((vote-y)**2).mean()))
    result.update(comparisons=comparisons,uncertainty=comparisons["frequency"],
                  coverage=len(candidate)/len(controls["price"]),active=int(active.sum()),
                  median_neighbors=float(support[active].median()),analog_votes=votes)
    result["qualified"] = bool(passes_gates(result) and result["accuracy_gain_ci95"][0]>0
          and comparisons["frequency"]["accuracy_gain_vs_frequency_ci95"][0]>0
          and all(comparisons[k]["brier_improvement_ci95"][0]>0 for k in ("discrete","recent","wave")))
    return metrics


def run():
    source = verify_inputs(REFERENCE)
    parent = PARENT/"development"
    verify(parent)
    old = read(PARENT/"protocol.json")
    archive = ROOT/old["options_snapshot"]
    verify(archive)
    if (digest(PARENT/"protocol.json")!=read(PARENT/"protocol-seal.json")["sha256"]
            or digest(archive/"completion.json")!=old["option_manifest"]
            or digest(trend_path.__file__)!=old["source_files"]["trend_path.py"]):
        raise ValueError("Changed wave or data source")
    files = [Path(__file__),Path(wave_vectors.__file__),ROOT/"experiments/failed_high.py",
             ROOT/"experiments/shared_close_study.py",ROOT/"violet_nas_preview_gen/features.py"]
    spec = dict(files={p.name:digest(p) for p in files}, parent=digest(parent/"completion.json"),
                reference=digest(REFERENCE/"protocol.json"), gates=source["gates"],
                rule="Original 20-session trend then five-session price branch. Use only archived-causal "
                "2-ATR confirmed pivot stream. Six confirmed pivots define five completed legs; append today's "
                "close as the live leg. Discrete state: last completed leg sign and previously defined five-leg "
                "impulse compatibility, not a unique count. Shape vector: unit L2-normalized six signed log "
                "price differences and six session durations; concatenate divided by sqrt(2). In last 1260 "
                "mature origins, under exact same trend, price and discrete state, exclude current episode, "
                "rank other last-confirmation episodes by maximum cosine similarity; tie uses earlier date. "
                "Use one observation per episode, k=floor(sqrt(number of eligible episodes)). Matched-count "
                "control: latest mature day from k most recent other episodes. Each neighbor contributes "
                "one unit to 63 units of discrete parent empirical distribution. Shape, discrete-only "
                "and recency controls on identical dates, refit every 21, same nonflat targets and gates. "
                "One/five sessions; five primary. Report original all-origin metrics and smoothed "
                "unshrunk votes on common supported dates for diagnosis. No search or holdout access.")
    study = PROJECT.artifacts/"studies"/("wave-vectors-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-vectors"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                stage=Path(tmp)/"registration"
                write_json(stage/"protocol.json",dict(spec,registered_at=now()))
                for p in files:
                    (stage/p.name).write_bytes(p.read_bytes())
                seal(stage,"registration.json")
                stage.rename(study)
        verify(study,"registration.json")
        target = study/"development"
        if target.exists():
            verify(target)
            return study
        market = pd.read_parquet(ROOT/source["market_path"],filters=[("date","<",source["holdout_start"])])
        start,end = (pd.Index(market.date).get_loc(source["development_"+k]) for k in ("start","end"))
        vintages = pd.read_parquet(archive/"vintages.parquet")
        with TemporaryDirectory(dir=study) as tmp:
            stage=Path(tmp)/"results"
            results = {}
            for h in (5,1):
                rows = wave_vectors.forecast(market.iloc[:end+1],vintages,h,start,start,end)
                results[str(h)] = evaluate(stage/f"h{h}",rows,market.iloc[:end+h+1],parent,h)
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(target)
    return study


if __name__=="__main__":
    print(run())
