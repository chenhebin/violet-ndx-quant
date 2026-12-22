"""Freeze a layer-by-layer calibration experiment; replay before reading scores."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import wave_reliability
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

NESTED = PROJECT.artifacts/"studies/nested-wave-fed8851d2f6e4712"


def inputs(h):
    columns = ["date", "available_at", "fit_date"]
    nested = pd.read_parquet(NESTED/f"development/h{h}/predictions.parquet",
                             columns=columns+["parent_p_up", "p_up"]).rename(columns={"p_up": "wave"})
    baseline = pd.read_parquet(PREVIOUS/f"development/h{h}/frequency-predictions.parquet",
                               columns=columns+["p_up"])
    pd.testing.assert_frame_equal(nested[columns], baseline[columns])
    return nested.assign(frequency=baseline.p_up)


def assess(candidates, market, h):
    metrics, scored = {}, {}
    for arm in ("frequency", "parent_p_up", "wave", "parent_only", "p_up"):
        forecasts = candidates.assign(p_up=candidates[arm], p_down=1-candidates[arm])
        metrics[arm], scored[arm] = score(forecasts, market, h)
    m, record = metrics["p_up"], scored["p_up"]
    valid = record.realized_return.notna() & record.realized_return.ne(0)
    bearish = valid & record.p_up.lt(.5)
    actual = valid & record.realized_return.lt(0)
    # Numerical ties get the benefit of the doubt in this optimistic upper bound.
    can_call = record.min_p_up.le(.5+1e-14)
    fits = record.drop_duplicates("fit_date")
    fitted = fits[fits.n_calibration.eq(wave_reliability.WINDOW)]
    m.update(coverage=1., trained_refits=len(fitted), refits=len(fits),
             mean_weights=fitted[["parent_weight","child_weight"]].mean().to_dict(),
             zero_weights=fitted[["parent_weight","child_weight"]].eq(0).sum().astype(int).to_dict(),
             max_possible_down_hits=int((actual & can_call).sum()),
             target_down_hits=int(np.ceil(.2*actual.sum())),
             mean_called_risk=float(record.loc[bearish, "p_down"].mean()) if bearish.any() else None,
             comparisons={arm: paired_uncertainty(record, scored[arm]) for arm in scored if arm != "p_up"})
    m["uncertainty"] = m["comparisons"]["frequency"]
    m["qualified"] = bool(passes_gates(m) and m["accuracy_gain_ci95"][0]>0
                          and m["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0]>0)
    return metrics, record


def run():
    source = verify_inputs(REFERENCE)
    verify(NESTED/"development")
    for h in (1, 5):
        verify(PREVIOUS/f"development/h{h}")
    files = [Path(__file__), Path(wave_reliability.__file__)]
    spec = dict(files={p.name:digest(p) for p in files}, nested=digest(NESTED/"development/completion.json"),
                frequency={str(h):digest(PREVIOUS/f"development/h{h}/frequency-predictions.parquet") for h in (1,5)},
                market=source["market_sha256"], gates=source["gates"],
                rule="Direction experiment. Fixed logit frequency offset, parent minus frequency contribution "
                "then nested minus parent. Learn one reliability weight per layer in [0,1] by sequential "
                "minimum log loss from 252 last mature nonflat issued forecasts at original refits. "
                "Before 252 use frequency; never drop dates. Five primary, one secondary. Compare raw "
                "frequency/parent/nested and calibrated parent/full on identical original dates and thresholds. "
                "Report daily mathematical best-case reach across all weights, and original gates. Development only.")
    root = PROJECT.artifacts/"studies"/("wave-reliability-"+content_digest(spec)[:16])
    with PROJECT.lock("wave-reliability"):
        if not root.exists():
            with TemporaryDirectory(dir=root.parent) as tmp:
                stage = Path(tmp)/"registration"
                write_json(stage/"protocol.json", dict(spec, registered_at=now()))
                for file in files:
                    (stage/file.name).write_bytes(file.read_bytes())
                seal(stage, "registration.json")
                stage.rename(root)
        verify(root, "registration.json")
        target = root/"development"
        if target.exists():
            verify(target)
            return root
        market = pd.read_parquet(ROOT/source["market_path"], filters=[("date", "<", source["holdout_start"])])
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)/"results"
            for h in (5, 1):
                ledger = inputs(h)
                if (ledger.date.iat[0], ledger.date.iat[-1]) != (source["development_start"], source["development_end"]):
                    raise ValueError("Inconsistent development window")
                rows = wave_reliability.forecasts(ledger, market, h, 0, len(ledger)-1)
                rows = rows.merge(ledger, on=["date","fit_date","available_at"], validate="one_to_one")
                pd.testing.assert_series_equal(rows.date, ledger.date)
                folder = stage/f"h{h}"
                folder.mkdir(parents=True)
                file = folder/"predictions.parquet"
                rows.to_parquet(file, index=False)
                write_json(folder/"prediction-seal.json", dict(at=now(), sha256=digest(file)))
            results = {}
            for h in (5, 1):
                folder = stage/f"h{h}"
                metrics, scored = assess(pd.read_parquet(folder/"predictions.parquet"), market, h)
                original = pd.read_parquet(NESTED/f"development/h{h}/scored.parquet", columns=["date","realized_return"])
                pd.testing.assert_frame_equal(scored[original.columns], original)
                results[str(h)] = metrics
                scored.to_parquet(folder/"scored.parquet", index=False)
            write_json(stage/"results.json", results)
            seal(stage)
            stage.rename(target)
    return root


if __name__ == "__main__":
    print(run())
