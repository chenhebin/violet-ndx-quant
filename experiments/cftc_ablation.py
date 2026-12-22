"""Evaluate archived weekly positioning against the sealed NQ-only forecasts."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.cftc_positions import COLUMNS, MAX_REPORT_AGE_DAYS, align_positions, load_snapshot
from experiments.daily_structure.model import CADENCE, SEED, WINDOW, fit_at
from experiments.daily_structure.run import PREVIOUS, read, verify_inputs
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import block_interval, score
from violet_nas_preview_gen.features import BASIC, build_features, matured_labels
from violet_nas_preview_gen.optimization import directional_rows, paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json

PROJECT = Project()
ROOT = PROJECT.root
REFERENCE = PROJECT.artifacts / "studies" / "9047167be2a04abab817e3d2a7fcbf7e"


def forecast(market, reports, h, anchor, start, end):
    if h not in (1, 5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid replay dates or horizon")
    market = market.iloc[: end + 1].reset_index(drop=True)
    features = build_features(market)
    positions = align_positions(market.available_at, market.date, features.return_5, reports)
    features = features.join(positions)
    ready = positions.loc[:, COLUMNS].notna().all(axis=1).to_numpy()
    columns = [*BASIC, *COLUMNS]
    rows = []
    first_fit = anchor + (start - anchor) // CADENCE * CADENCE
    with threadpool_limits(limits=1):
        for i in range(first_fit, end + 1, CADENCE):
            past = market.iloc[: i + 1]
            base = fit_at(past, features.iloc[: i + 1], h, "basic-logistic")
            labels = matured_labels(past, h).to_numpy()
            train = np.flatnonzero(features.eligible.iloc[: i + 1].to_numpy() & np.isfinite(labels))[-WINDOW:]
            train = train[labels[train] != 0]
            left, right = max(start, i), min(end + 1, i + CADENCE)
            sample = features.iloc[left:right]
            if not sample.eligible.all():
                raise ValueError("Changed original forecast eligibility")
            nq_only = base.predict(sample)
            cot = nq_only.copy()
            y = labels[train] > 0
            use = ready[left:right] & (np.unique(y[ready[train]]).size == 2)
            if use.any():
                model = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                    LogisticRegression(C=1.0, max_iter=500, random_state=SEED),
                )
                model.fit(features.iloc[train].loc[:, columns].to_numpy(float), y)
                cot[use] = model.predict_proba(sample.loc[use, columns].to_numpy(float))[:, 1]
            rows.append(pd.DataFrame({
                "date": market.date.iloc[left:right],
                "available_at": market.available_at.iloc[left:right],
                "fit_date": base.date,
                "label_available_at": base.outcome_available_at,
                "report": sample.report.where(use),
                "report_usable_from": sample.usable_from.where(use),
                "used": use,
                "nq_only": nq_only,
                "cot": cot,
            }))
    return pd.concat(rows, ignore_index=True)


def phase_replay(study, source, market, reports, phase):
    destination = study / phase
    if destination.exists():
        verify(destination)
        return read(destination / "summary.json")
    key = "development" if phase == "development" else "holdout"
    first, last = [pd.Index(market.date).get_loc(source[f"{key}_{x}"]) for x in ("start", "end")]
    result = {}
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        staged = Path(tmp)
        for h in (1, 5):
            pair = forecast(market, reports, h, first, first, last)
            original = pd.read_parquet(REFERENCE / phase / f"h{h}/basic-logistic-scored.parquet")
            if not pair.date.equals(original.date) or not np.allclose(pair.nq_only, original.p_up, rtol=0, atol=1e-10):
                raise ValueError("Historical control mismatch")
            use = pair.used
            cutoff = pd.to_datetime(pair.available_at, utc=True, format="ISO8601")
            if (pair.report_usable_from.loc[use] > cutoff.loc[use]).any() or not pair.cot.loc[~use].equals(pair.nq_only.loc[~use]):
                raise ValueError("CFTC availability or fallback mismatch")
            directory = staged / f"h{h}"
            directory.mkdir()
            predictions = directory / "predictions.parquet"
            pair.to_parquet(predictions, index=False)
            write_json(directory / "prediction-seal.json", {"sealed_at": now(), "sha256": digest(predictions)})
            metrics, scored = score(pair[["date", "cot"]].rename(columns={"cot": "p_up"}), market, h)
            if not scored.date.equals(original.date) or not scored.realized_return.equals(original.realized_return):
                raise ValueError("Original scoring dates or labels changed")
            scored.to_parquet(directory / "cot-scored.parquet", index=False)
            baseline = PREVIOUS / phase / f"h{h}"
            frequency = pd.read_parquet(baseline / "frequency-scored.parquet")
            always_up = pd.read_parquet(baseline / "always_up-scored.parquet")
            metrics["coverage"] = len(scored) / len(original)
            metrics["uncertainty"] = paired_uncertainty(scored, frequency)
            metrics["accuracy_vs_always_up_ci95"] = paired_uncertainty(scored, always_up)["accuracy_gain_vs_frequency_ci95"]
            metrics["passes_original_gates"] = passes_gates(metrics)
            actual = directional_rows(scored).realized_return > 0
            prior_loss = (directional_rows(original).p_up - actual) ** 2
            gain = prior_loss - (directional_rows(scored).p_up - actual) ** 2
            matched = use.to_numpy()[scored.realized_return.notna() & scored.realized_return.ne(0)]
            result[str(h)] = {
                "score": metrics,
                "source_origins": int(use.sum()),
                "fallback_origins": int((~use).sum()),
                "first_supported": pair.loc[use, "date"].min() if use.any() else None,
                "nq_brier": float(prior_loss.mean()),
                "frequency_brier": float(((directional_rows(frequency).p_up - actual) ** 2).mean()),
                "brier_gain_vs_nq": float(gain.mean()),
                "brier_gain_vs_nq_ci95": block_interval(gain),
                "matched_only_brier_gain_descriptive": float(gain.iloc[matched].mean()) if matched.any() else None,
            }
            print(f"{phase} h{h}: {use.sum()}/{len(pair)} actual CFTC inputs", flush=True)
        write_json(staged / "summary.json", result)
        seal(staged)
        staged.rename(destination)
    return result


def run(snapshot):
    source = verify_inputs(REFERENCE)
    reports = load_snapshot(snapshot)
    files = [Path(__file__), Path(__file__).with_name("cftc_positions.py")]
    protocol = {
        "reference_protocol_sha256": digest(REFERENCE / "protocol.json"),
        "market_sha256": source["market_sha256"],
        "snapshot": str(snapshot.relative_to(ROOT)),
        "snapshot_sha256": digest(snapshot / "manifest.json"),
        "sources": {path.name: digest(path) for path in files},
        "statistical_contract": source["statistical_contract"],
        "bootstrap": source["bootstrap"],
        "gates": source["gates"],
        "features": list(COLUMNS),
        "maximum_report_age_days": MAX_REPORT_AGE_DAYS,
        "timing": "Use current and previous consecutive values only after their later portal update's next New York midnight. Older reports use no inferred release dates.",
        "training": "Identical NQ-only model plus fixed three-feature L2 arm. Missing or untrainable CFTC yields exact NQ-only fallback.",
        "selection": "Existing development gates; historical comparison already seen and descriptive.",
    }
    study = PROJECT.artifacts / "studies" / ("cftc-e-mini-" + content_digest(protocol)[:16])
    with PROJECT.lock("cftc-e-mini-study"):
        if not study.exists():
            with tempfile.TemporaryDirectory(dir=study.parent) as temp:
                staged = Path(temp)
                write_json(staged / "protocol.json", {**protocol, "registered_at": now()})
                write_json(staged / "protocol-seal.json", {"sha256": digest(staged / "protocol.json")})
                for path in files:
                    shutil.copyfile(path, staged / path.name)
                staged.rename(study)
        if read(study / "protocol-seal.json")["sha256"] != digest(study / "protocol.json"):
            raise ValueError("CFTC experiment registration changed")
        for phase in ("development", "comparison"):
            verify(REFERENCE / phase)
            for h in (1, 5):
                verify(PREVIOUS / phase / f"h{h}")
        market = pd.read_parquet(ROOT / source["market_path"])
        development = phase_replay(study, source, market, reports, "development")
        access = study / "comparison-access.json"
        frozen = digest(study / "development/completion.json")
        if access.exists():
            if read(access)["development_sha256"] != frozen:
                raise ValueError("CFTC development changed after comparison access")
        else:
            write_json(access, {
                "at": now(),
                "development_sha256": frozen,
                "qualified_horizons": [h for h, row in development.items() if row["score"]["passes_original_gates"]],
            })
        phase_replay(study, source, market, reports, "comparison")
        verify(study / "development")
        verify(study / "comparison")
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    print(run(parser.parse_args().snapshot.resolve()), flush=True)
