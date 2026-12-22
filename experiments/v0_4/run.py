"""Register, run, seal, and compare the fixed A–E mechanism experiment.

Run from project root: python -m experiments.v0_4.run
Resume: python -m experiments.v0_4.run --study artifacts/studies/<id>
No legacy source, data, result, selection, or live forecast state is modified.
"""

import argparse
import gzip
import io
import json
import shutil
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.v0_4.engine import MechanismEngine
from violet_nas_preview_gen.evaluation import block_interval, reality_check, score
from violet_nas_preview_gen.features import build_features
from violet_nas_preview_gen.models import ModelConfig
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import (
    Project,
    code_digest,
    digest,
    now,
    write_json,
)

ROOT = Project().root
OLD = ROOT / "artifacts/studies/4a48775dac954dabbac4fc7d3dac0acd"
ARMS = ("A", "B", "C", "D", "E", "frequency", "always_up", "momentum")


def source_hashes():
    paths = sorted((ROOT / "experiments/v0_4").glob("*.py"))
    paths += [ROOT / "tests/test_mechanism_v0_4.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def seal(directory, filename="completion.json"):
    files = {
        str(p.relative_to(directory)): digest(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != filename
    }
    write_json(directory / filename, {"sealed_at": now(), "files": files})


def verify(directory, filename="completion.json"):
    manifest = json.loads((directory / filename).read_text())
    for name, expected in manifest["files"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Sealed artifact changed: {directory / name}")
    return len(manifest["files"])


def audit_data(market):
    times = pd.to_datetime(market.available_at, utc=True)
    ends = pd.to_datetime(market.session_end, utc=True)
    local = times.dt.tz_convert("America/Chicago")
    indices = set(np.linspace(0, len(market) - 1, 12, dtype=int).tolist())
    reasons = {}
    rules = {
        "ordinary_spaced": indices,
        "roll": set(np.flatnonzero(market.roll)[::10].tolist()),
        "nonpositive_volume": set(np.flatnonzero(market.volume <= 0).tolist()),
        "largest_absolute_moves": set(
            market["return"].abs().nlargest(10).index.tolist()
        ),
        "long_calendar_gaps": set(
            np.flatnonzero(pd.to_datetime(market.date).diff().dt.days >= 4)[
                :10
            ].tolist()
        ),
    }
    for reason, rows in rules.items():
        for i in rows:
            reasons.setdefault(i, []).append(reason)
    samples = []
    for i in sorted(reasons):
        samples.append(
            {
                **market.iloc[i][
                    ["date", "contract", "open", "high", "low", "close", "volume"]
                ].to_dict(),
                "reasons": reasons[i],
                "independent_verification": "pending_source_access",
            }
        )
    checks = {
        "rows": len(market),
        "unique_dates": bool(market.date.is_unique),
        "ordered_availability": bool(times.is_monotonic_increasing and times.is_unique),
        "complete": bool(market.complete.all()),
        "valid_contracts": bool(market.valid_contract.all()),
        "availability_after_session_end": bool((times > ends).all()),
        "estimated_delay_minutes": sorted(
            ((times - ends).dt.total_seconds() / 60).unique().tolist()
        ),
        "assumed_available_local_hours": sorted(
            local.dt.strftime("%H:%M").unique().tolist()
        ),
        "missing_volume": int(market.volume.isna().sum()),
        "nonpositive_volume": int((market.volume <= 0).sum()),
        "close_outside_range": int(
            ((market.close < market.low) | (market.close > market.high)).sum()
        ),
    }
    if not all(
        checks[k]
        for k in (
            "unique_dates",
            "ordered_availability",
            "complete",
            "valid_contracts",
            "availability_after_session_end",
        )
    ):
        raise ValueError("Internal data time gate failed")
    return {
        "internal_checks": checks,
        "independent_price_verification": "not_established",
        "availability_provenance": "session_end_plus_10_minutes_estimate_not_historical_receipt_log",
        "scope": "Retrospective provider snapshot; causal under original estimated cutoffs, not verified point-in-time vintages",
        "fields": {
            "date": "provider trading session date",
            "OHLC_volume": "full daily bar, available by original estimated cutoff is an assumption",
            "close": "unadjusted settlement, not last trade",
            "retrieved_at": "actual 2026 download timestamp; not historical publication time",
            "available_at": "estimated session end 16:00 Chicago +10min with DST; unchanged",
            "revisions": "historical vintage/publication revisions unknown",
        },
        "sample_selection": "predefined uniform/roll/zero-volume/extreme/gap rules; no prediction outcomes used",
        "samples": samples,
        "intraday": {
            "local_validated_30min_dataset": False,
            "coverage_proven": False,
            "decision": "P/C/W combined phase gated: do not invent intraday paths or shorten evaluation history",
        },
        "primary_sources_checked": [
            {
                "url": "https://www.cmegroup.com/notices/ser/2020/09/SER-8591.pdf",
                "finding": "2020-10-26 settlement time change; historical clocks must be versioned",
            },
            {
                "url": "https://www.tradingview.com/support/solutions/43000480679-historical-intraday-data-bars-and-limits-explained/",
                "finding": "chart intraday depth depends on plan; full history cannot be assumed",
            },
            {
                "url": "https://www.tradingview.com/support/solutions/43000692816-how-much-data-is-available-for-bar-replay/",
                "finding": "Replay depth differs from chart access; replay availability does not establish bulk export coverage",
            },
        ],
        "checked_at": now(),
    }


def register():
    old = json.loads((OLD / "protocol.json").read_text())
    if code_digest() != old["code_sha256"]:
        raise ValueError("Legacy package changed")
    path = ROOT / old["market_path"]
    if digest(path) != old["market_sha256"]:
        raise ValueError("Market changed")
    directory = ROOT / "artifacts/studies" / uuid.uuid4().hex
    directory.mkdir()
    protected = json.loads(
        (ROOT / ".cache/optimization/original-artifacts.json").read_text()
    )
    protected.update(
        {str(p.relative_to(ROOT)): digest(p) for p in OLD.rglob("*") if p.is_file()}
    )
    write_json(directory / "protected-artifacts.json", protected)
    protocol = {
        k: old[k]
        for k in (
            "market_path",
            "market_sha256",
            "development_start",
            "development_end",
            "holdout_start",
            "holdout_end",
            "bootstrap",
        )
    }
    protocol.update(
        id=directory.name,
        registered_at=now(),
        kind="v0.4_mechanism_attribution",
        legacy_code_sha256=code_digest(),
        source_hashes=source_hashes(),
        config=asdict(ModelConfig()),
        arms=list(ARMS),
        horizons=[1, 5],
        statistical_contract=old["research_context"]["contract"],
        gates=old["research_context"]["development_gates"],
        source_plan_sha256=digest(ROOT / "docs/optimization-plan-v0.4.md"),
        exposed_history=True,
        selection="No winner selection. E is the preregistered proposed mechanism; all A-E are explanatory controls. No automatic deployment.",
        comparisons=["A_to_C", "B_to_D", "D_to_E", "C_to_E", "A_to_B", "A_to_E"],
        calendar="Each phase preserves original first-origin grid; extend grid backwards for burn-in. Refit every 21 observed sessions.",
        cold_start="Identity until 252 nonzero mature OOS pairs and both classes; do not drop any scored origin. Calibrator refresh only on refit dates.",
        label_usage="Latest matured labels; h=5 predictions cannot mature early. No hyperparameter/model selection or random CV.",
        primary_outputs="Probability/direction mechanism only; return interval models and live defaults unchanged, not evaluated as new models.",
        trial_count={
            "mechanisms_per_horizon": 5,
            "baseline_per_horizon": 3,
            "horizons": 2,
            "periods": ["development", "exposed_comparison"],
            "parameter_search": 0,
        },
        phase2_gate="No new P/C/W experiments without verified intraday coverage and a separately frozen phase-2 protocol; no opportunistic substitute configuration",
    )
    write_json(directory / "protocol.json", protocol)
    write_json(
        directory / "protocol-seal.json",
        {"sha256": digest(directory / "protocol.json")},
    )
    shutil.copytree(
        ROOT / "experiments/v0_4",
        directory / "source",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy2(
        ROOT / "tests/test_mechanism_v0_4.py", directory / "test_mechanism_v0_4.py"
    )
    shutil.copy2(ROOT / "requirements-lock.txt", directory / "requirements-lock.txt")
    write_json(directory / "data-audit.json", audit_data(pd.read_parquet(path)))
    write_json(
        ROOT / ".cache/mechanism-v0.4-location.json",
        {"study": str(directory.relative_to(ROOT))},
    )
    return directory


def open_protocol(directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    if (
        digest(directory / "protocol.json")
        != json.loads((directory / "protocol-seal.json").read_text())["sha256"]
    ):
        raise ValueError("Protocol seal failed")
    if (
        protocol["source_hashes"] != source_hashes()
        or protocol["legacy_code_sha256"] != code_digest()
    ):
        raise ValueError("Experiment or legacy code changed after registration")
    if digest(ROOT / protocol["market_path"]) != protocol["market_sha256"]:
        raise ValueError("Frozen market changed")
    return protocol


def run_horizon(directory, phase, h):
    directory = Path(directory)
    protocol = open_protocol(directory)
    target = directory / phase / f"h{h}"
    if (target / "completion.json").exists():
        verify(target)
        return json.loads((target / "summary.json").read_text())
    if target.exists():
        raise ValueError(
            f"Incomplete run preserved at {target}; register a new study instead of overwriting"
        )
    target.mkdir(parents=True)
    market = pd.read_parquet(ROOT / protocol["market_path"])
    prefix = "development" if phase == "development" else "holdout"
    first, last = (
        int(market.index[market.date == protocol[f"{prefix}_{part}"]][0])
        for part in ("start", "end")
    )
    # Future rows are used exclusively by the scoring stage below.
    features = build_features(market.iloc[: last + 1])
    engine = MechanismEngine(h, first)
    outputs = {arm: [] for arm in ARMS}
    parity, clone = [], None
    with (target / "issued.jsonl").open("x") as journal:
        for i in range(last + 1):
            bar, feature = market.iloc[i].to_dict(), features.iloc[i].to_dict()
            result = engine.step(bar, feature)
            if clone is not None:
                restored = clone.step(bar, feature)
                if restored != result:
                    raise AssertionError("Daily persistence / replay mismatch")
                parity.append({"date": bar["date"], "all_arms_equal": True})
                if len(parity) >= 23:
                    clone = None
            if i == first + 20:
                stream = io.BytesIO()
                joblib.dump(engine, stream)
                stream.seek(0)
                clone = joblib.load(stream)
            if i >= first:
                if set(result) != set(ARMS):
                    raise AssertionError("Missing origin; denominator may not change")
                for arm in ARMS:
                    outputs[arm].append(result[arm])
                journal.write(json.dumps(result, allow_nan=False) + "\n")
                journal.flush()
            if i >= first and (i - first) % 500 == 0:
                print(
                    json.dumps(
                        {
                            "phase": phase,
                            "horizon": h,
                            "origin": bar["date"],
                            "issued": i - first + 1,
                        }
                    ),
                    flush=True,
                )
    # Raw ledgers have no realized outcomes; calibration joins are separate.
    for base, ledger in engine.ledgers.items():
        pd.DataFrame([asdict(row) for row in ledger.rows]).to_parquet(
            target / f"{base}-raw-ledger.parquet", index=False
        )
    with gzip.open(target / "calibration-audit.json.gz", "wt") as handle:
        json.dump(
            engine.calibration_log, handle, allow_nan=False, separators=(",", ":")
        )
    joblib.dump(engine, target / "daily-engine.joblib", compress=3)
    write_json(target / "daily-replay-parity.json", parity)
    for arm, records in outputs.items():
        pd.DataFrame(records).to_parquet(
            target / f"{arm}-predictions.parquet", index=False
        )
    write_json(
        target / "prediction-seal.json",
        {
            "sealed_at": now(),
            "files": {p.name: digest(p) for p in target.iterdir() if p.is_file()},
        },
    )
    # Only after seal: join the actual future returns for evaluation.
    summary, frames = {}, {}
    for arm, records in outputs.items():
        metrics, evaluated = score(pd.DataFrame(records), market, h)
        metrics.update(
            coverage=len(records) / (last - first + 1),
            requested_origins=last - first + 1,
        )
        metrics["fallback_origins"] = sum(
            bool(r["calibration_fallback"]) for r in records
        )
        metrics["mean_probability"] = float(np.mean([r["p_up"] for r in records]))
        frames[arm] = evaluated
        summary[arm] = metrics
        evaluated.to_parquet(target / f"{arm}-scored.parquet", index=False)
    contrasts = {}
    for pair in protocol["comparisons"]:
        before, after = pair.split("_to_")
        u = paired_uncertainty(frames[after], frames[before])
        contrasts[pair] = {
            "brier_improvement": u["brier_improvement_vs_frequency"],
            "brier_improvement_ci95": u["brier_improvement_ci95"],
        }
        # Paired accuracy, recall and BA contrasts keep the very same rows.
        f, b = frames[after], frames[before]
        valid = f.realized_return.notna() & f.realized_return.ne(0)
        y = f.loc[valid, "realized_return"].to_numpy() > 0
        pa, pb = f.loc[valid, "p_up"].to_numpy(), b.loc[valid, "p_up"].to_numpy()
        gains = ((pa >= 0.5) == y).astype(float) - ((pb >= 0.5) == y)
        contrasts[pair]["accuracy_improvement"] = float(gains.mean())
        contrasts[pair]["accuracy_improvement_ci95"] = block_interval(gains)
        rng = np.random.default_rng(73142)
        idx = (
            (
                rng.integers(0, len(y), (1000, int(np.ceil(len(y) / 20))))[:, :, None]
                + np.arange(20)
            )
            % len(y)
        ).reshape(1000, -1)[:, : len(y)]
        changes = []
        for yy, aa, bb in zip(y[idx], pa[idx], pb[idx]):
            if yy.all() or not yy.any():
                continue
            changes.append(
                (
                    ((aa[yy] >= 0.5).mean() + (aa[~yy] < 0.5).mean())
                    - ((bb[yy] >= 0.5).mean() + (bb[~yy] < 0.5).mean())
                )
                / 2
            )
        contrasts[pair]["balanced_accuracy_improvement_ci95"] = np.quantile(
            changes, [0.025, 0.975]
        ).tolist()
    for arm in ARMS:
        summary[arm]["uncertainty"] = paired_uncertainty(
            frames[arm], frames["frequency"]
        )
        summary[arm]["passes_gates"] = passes_gates(summary[arm])
        frame = frames[arm]
        fits = frame.drop_duplicates("model_id")
        indices = {d: i for i, d in enumerate(market.date)}
        summary[arm]["training_origin_age_at_fit"] = sorted(
            {indices[r.fit_date] - indices[r.training_end] for r in fits.itertuples()}
        )
        slopes = fits.calibration_slope.dropna()
        summary[arm]["negative_slope_fits"] = int((slopes < 0).sum())
        summary[arm]["total_fits"] = len(fits)
        within = []
        for model_id, group in frame.groupby("model_id", sort=False):
            g = group.loc[group.realized_return.notna() & group.realized_return.ne(0)]
            if g.realized_return.gt(0).nunique() == 2:
                within.append(
                    {
                        "fit_date": g.fit_date.iloc[0],
                        "n": len(g),
                        "raw_auc": float(
                            roc_auc_score(g.realized_return > 0, g.raw_p_up)
                        ),
                        "calibrated_auc": float(
                            roc_auc_score(g.realized_return > 0, g.p_up)
                        ),
                    }
                )
        write_json(target / f"{arm}-within-fit-ranking.json", within)
    truth = frames["frequency"].realized_return
    valid = truth.notna() & truth.ne(0)
    y = (truth[valid] > 0).to_numpy()
    baseline_loss = (frames["frequency"].loc[valid, "p_up"].to_numpy() - y) ** 2
    advantage = np.column_stack(
        [
            baseline_loss - (frames[a].loc[valid, "p_up"].to_numpy() - y) ** 2
            for a in "ABCDE"
        ]
    )
    write_json(target / "reality-check.json", reality_check(advantage))
    write_json(target / "contrasts.json", contrasts)
    write_json(target / "summary.json", summary)
    seal(target)
    return summary


def verify_originals(directory):
    protected = json.loads((directory / "protected-artifacts.json").read_text())
    for path, expected in protected.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Original artifact changed: {path}")
    return len(protected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    directory = args.study.resolve() if args.study else register()
    print(json.dumps({"study": str(directory), "registered": True}), flush=True)
    open_protocol(directory)
    for phase in ("development", "comparison"):
        if phase == "comparison":
            for h in (1, 5):
                verify(directory / "development" / f"h{h}")
            if not (directory / "comparison-access.json").exists():
                write_json(
                    directory / "comparison-access.json",
                    {
                        "opened_at": now(),
                        "decision": "All five arms fixed at registration, no selection or tuning from comparison",
                        "development_seals": {
                            str(h): digest(
                                directory / "development" / f"h{h}" / "completion.json"
                            )
                            for h in (1, 5)
                        },
                    },
                )
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(run_horizon, str(directory), phase, h) for h in (1, 5)
            ]
            for h, future in zip((1, 5), futures):
                result = future.result()
                print(
                    json.dumps(
                        {
                            "phase_complete": phase,
                            "horizon": h,
                            "E": result["E"]["direction_diagnostics"],
                        }
                    ),
                    flush=True,
                )
    verified = verify_originals(directory)
    if not (directory / "verification.json").exists():
        write_json(
            directory / "verification.json",
            {
                "verified_at": now(),
                "protected_original_files_unchanged": verified,
                "legacy_code_sha256": code_digest(),
                "source_hashes": source_hashes(),
                "sealed_horizon_runs": [
                    verify(directory / phase / f"h{h}")
                    for phase in ("development", "comparison")
                    for h in (1, 5)
                ],
                "deployment": "unchanged_v0.3_frequency_baseline",
                "new_independent_holdout": "not_yet_observed",
            },
        )
    print(
        json.dumps({"complete": str(directory), "protected_files_unchanged": verified}),
        flush=True,
    )


if __name__ == "__main__":
    main()
