"""Register and replay two-scale wave probabilities on the original development dates."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import nested_wave
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

WAVES = PROJECT.artifacts / "studies/wave-vectors-afe282b57380c986"


def rank_within(scored, same_episode):
    """Tie-aware concordance. Each pair belongs to exactly one chronological refit."""
    fits = scored.fit_date.unique()
    blocks = pd.DataFrame(0., index=fits, columns=["credit", "pairs"])
    valid = scored[scored.realized_return.notna() & scored.realized_return.ne(0)]
    by = ["fit_date", "trend", "price", "form"] + (["episode"] if same_episode else [])
    cells = 0
    for key, subset in valid.groupby(by):
        risk = subset.p_down.round(12)
        down = subset.realized_return.lt(0)
        diff = risk[down].to_numpy()[:, None] - risk[~down].to_numpy()
        if diff.size:
            cells += 1
            blocks.loc[key[0]] += [(diff > 0).sum() + .5*(diff == 0).sum(), diff.size]
    values = blocks.to_numpy()
    def concordance(totals):
        return np.divide(totals[..., 0], totals[..., 1], out=np.full(totals.shape[:-1], np.nan),
                         where=totals[..., 1] > 0)
    rng = np.random.default_rng(73142)
    starts = rng.integers(0, len(fits), size=(1000, (len(fits)+1)//2))
    indices = ((starts[:, :, None] + np.arange(2)) % len(fits)).reshape(1000, -1)[:, :len(fits)]
    lower, upper = np.nanquantile(concordance(values[indices].sum(axis=1)), [.025, .975])
    return dict(cells=cells, pairs=int(values[:, 1].sum()), auc=float(concordance(values.sum(axis=0))),
                ci95=[float(lower), float(upper)],
                quarters=[float(concordance(part.sum(axis=0))) for part in np.array_split(values, 4)])


def run():
    source = verify_inputs(REFERENCE)
    verify(WAVES, "registration.json")
    verify(WAVES/"development")
    archive = ROOT / read(PARENT/"protocol.json")["options_snapshot"]
    verify(archive)
    files = [Path(__file__), Path(nested_wave.__file__), ROOT/"experiments/shared_close.py",
             ROOT/"experiments/wave_vectors.py", ROOT/"experiments/trend_path.py",
             ROOT/"experiments/failed_high.py", ROOT/"violet_nas_preview_gen/features.py"]
    spec = dict(files={p.name: digest(p) for p in files}, parent=digest(WAVES/"development/completion.json"),
                reference=digest(REFERENCE/"protocol.json"), archive=digest(archive/"completion.json"),
                rule="20-day trend, 5-day price state and confirmed 2-ATR form fixed. Within the ongoing "
                "parent measure latest completed 1-ATR leg, aligned/opposed and 1-2 vs >=3 completed legs. "
                "No eligible child falls back to parent. One-hot phases centered by parent state, L2 C=1 "
                "pooled logistic continuation slope and per-state intercepts. Only within-state supported "
                "phases shift parent odds. 1260 mature labels, replay every 21, h5 primary and h1 secondary. "
                "Seal all predictions before scoring. Compare against discrete, shape and frequency. "
                "Prior all-date gates plus positive paired Brier gains vs discrete and shape and positive "
                "accuracy gain intervals vs frequency and always-up. Require lower 95% concordance above "
                "half within refit/state and refit/state/episode. Concordance uses all nonflat pairs in "
                "mixed cells, ties half, circular blocks of two adjacent refits, 1000 resamples. "
                "No parameter selection. Development only.")
    study = PROJECT.artifacts/"studies"/("nested-wave-"+content_digest(spec)[:16])
    with PROJECT.lock("nested-wave"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)/"registration"
                write_json(stage/"protocol.json", dict(spec, registered_at=now()))
                for p in files:
                    (stage/p.name).write_bytes(p.read_bytes())
                seal(stage, "registration.json")
                stage.rename(study)
        verify(study, "registration.json")
        target = study/"development"
        if target.exists():
            verify(target)
            return study
        market = pd.read_parquet(ROOT/source["market_path"], filters=[("date", "<", source["holdout_start"])])
        start, end = [pd.Index(market.date).get_loc(source["development_"+s]) for s in ("start", "end")]
        vintage = pd.read_parquet(archive/"vintages.parquet")
        with TemporaryDirectory(dir=study) as tmp:
            stage = Path(tmp)/"results"
            results = {}
            for h in (5, 1):
                folder = stage/f"h{h}"
                folder.mkdir(parents=True)
                path = folder/"predictions.parquet"
                rows = nested_wave.forecast(market.iloc[:end+1], vintage, h, start, start, end)
                rows.to_parquet(path, index=False)
                write_json(folder/"prediction-seal.json", dict(at=now(), sha256=digest(path)))
            for h in (5, 1):
                folder = stage/f"h{h}"
                metrics, scored = score(pd.read_parquet(folder/"predictions.parquet"), market.iloc[:end+h+1], h)
                scored.to_parquet(folder/"scored.parquet", index=False)
                freq = PREVIOUS/f"development/h{h}"
                verify(freq)
                comparisons = {}
                for name in ("frequency", "discrete", "shape"):
                    ref = freq if name == "frequency" else WAVES/f"development/h{h}"
                    control = pd.read_parquet(ref/f"{name}-scored.parquet")
                    pd.testing.assert_series_equal(scored.date, control.date)
                    pd.testing.assert_series_equal(scored.realized_return, control.realized_return)
                    if name == "discrete":
                        np.testing.assert_allclose(scored.parent_p_up, control.p_up, atol=2e-14, rtol=0)
                    comparisons[name] = paired_uncertainty(scored, control)
                ranking = {k: rank_within(scored, k == "episode") for k in ("state", "episode")}
                metrics.update(comparisons=comparisons, uncertainty=comparisons["frequency"], coverage=1.,
                               supported=int(scored.supported.sum()), ranking=ranking)
                metrics["qualified"] = bool(passes_gates(metrics) and metrics["accuracy_gain_ci95"][0] > 0
                    and comparisons["frequency"]["accuracy_gain_vs_frequency_ci95"][0] > 0
                    and all(v["brier_improvement_ci95"][0] > 0 for v in comparisons.values())
                    and all(v["ci95"][0] > .5 for v in ranking.values()))
                results[str(h)] = metrics
            write_json(stage/"results.json", results)
            seal(stage)
            stage.rename(target)
    return study


if __name__ == "__main__":
    print(run())
