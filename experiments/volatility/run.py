"""Register and evaluate one external signal with an unchanged denominator."""

import argparse
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.daily_structure.run import (
    PROJECT,
    ROOT,
    dependencies,
    read,
    verify_inputs,
)
from experiments.v0_4.run import seal, verify
from experiments.volatility.model import (
    CADENCE,
    METHODOLOGY_START,
    SEED,
    VIX_COLUMNS,
    WINDOW,
    forecast_pair,
    prediction_frame,
    read_vix,
)
from violet_nas_preview_gen.evaluation import block_interval, score
from violet_nas_preview_gen.optimization import (
    directional_rows,
    paired_uncertainty,
    passes_gates,
)
from violet_nas_preview_gen.project import code_digest, digest, now, write_json

DAILY = PROJECT.artifacts / "studies/9047167be2a04abab817e3d2a7fcbf7e"
MECHANISM = PROJECT.artifacts / "studies/6b3e1519fde443318bc7e60f7ef46711"
VIX_AUDIT = ROOT / "data/external/cboe/availability-audit.json"


def source_hashes():
    files = sorted(Path(__file__).parent.glob("*.py"))
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def register():
    prior = verify_inputs(DAILY)
    protected = read(DAILY / "protected-artifacts.json")
    protected.update(
        {str(p.relative_to(ROOT)): digest(p) for p in DAILY.rglob("*") if p.is_file()}
    )
    info = read(VIX_AUDIT)["files"]["VIX"]
    directory = PROJECT.artifacts / "studies" / uuid.uuid4().hex
    directory.mkdir()
    protocol = {
        "kind": "one_external_signal_ablation",
        "id": directory.name,
        "registered_at": now(),
        "market_path": prior["market_path"],
        "market_sha256": prior["market_sha256"],
        "periods": {
            "development": [prior["development_start"], prior["development_end"]],
            "comparison": [prior["holdout_start"], prior["holdout_end"]],
        },
        "statistical_contract": prior["statistical_contract"],
        "bootstrap": prior["bootstrap"],
        "gates": prior["gates"],
        "horizons": [1, 5],
        "arms": ["nq_only", "vix"],
        "additional_columns": list(VIX_COLUMNS),
        "feature_definition": "Natural log of prior NQ session Cboe close, change from five Cboe observations before that close, log level times current NQ five-session return. Exact prior NQ session match.",
        "vix": info,
        "vix_cutoff": METHODOLOGY_START,
        "fallback": "Use NQ-only if the source vector is missing or the paired fit has no complete rows for one class. Keep all evaluation origins. Otherwise training imputes with its own medians.",
        "training": {
            "window": WINDOW,
            "cadence": CADENCE,
            "seed": SEED,
            "classifier": "L2 logistic C=1",
            "post_calibration": False,
        },
        "selection": "One prespecified external arm. Only development gates can qualify a candidate. Comparison already exposed, for same-denominator diagnosis.",
        "time_limit": "Cboe historical values lack original vintages/receipt logs. Prior-day alignment avoids same-session close ambiguity but cannot rule out historical revisions.",
        "dependencies": dependencies(),
        "legacy_code_sha256": code_digest(),
        "source_sha256": source_hashes(),
        "daily_protocol_sha256": digest(DAILY / "protocol.json"),
        "protected_sha256": None,
    }
    write_json(directory / "protected.json", protected)
    protocol["protected_sha256"] = digest(directory / "protected.json")
    write_json(directory / "protocol.json", protocol)
    write_json(
        directory / "protocol-seal.json",
        {"sha256": digest(directory / "protocol.json")},
    )
    shutil.copytree(
        Path(__file__).parent,
        directory / "source",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    write_json(
        ROOT / ".cache/volatility-location.json",
        {"study": str(directory.relative_to(ROOT))},
    )
    return directory


def check(directory):
    protocol = read(directory / "protocol.json")
    fingerprints = {
        "protocol.json": read(directory / "protocol-seal.json")["sha256"],
        "protected.json": protocol["protected_sha256"],
    }
    for name, expected in fingerprints.items():
        if digest(directory / name) != expected:
            raise ValueError(f"Changed {name}")
    verify_inputs(DAILY)
    if (
        code_digest() != protocol["legacy_code_sha256"]
        or source_hashes() != protocol["source_sha256"]
        or dependencies() != protocol["dependencies"]
        or digest(DAILY / "protocol.json") != protocol["daily_protocol_sha256"]
        or digest(ROOT / protocol["market_path"]) != protocol["market_sha256"]
        or digest(ROOT / protocol["vix"]["file"]) != protocol["vix"]["sha256"]
    ):
        raise ValueError("Study inputs changed")
    return protocol


def evaluate(directory, protocol, phase):
    target = directory / phase
    if target.exists():
        verify(target)
        return read(target / "summary.json")
    stage = directory / f".{phase}-{uuid.uuid4().hex}"
    stage.mkdir()
    market = pd.read_parquet(ROOT / protocol["market_path"])
    dates = pd.Index(market.date)
    first, last = [dates.get_loc(date) for date in protocol["periods"][phase]]
    market = market.iloc[: last + 6]
    close = read_vix(ROOT / protocol["vix"]["file"])
    summary = {}
    for horizon in protocol["horizons"]:
        output = stage / f"h{horizon}"
        output.mkdir()
        paired = forecast_pair(market, close, horizon, first, first, last)
        if paired.date.tolist() != market.date.iloc[first : last + 1].tolist():
            raise ValueError("Prediction origin mismatch")
        used = paired.vix_used
        if not (paired.loc[used, "vix_source_date"] < paired.loc[used, "date"]).all():
            raise ValueError("VIX time boundary failed")
        if not paired.loc[~used, "p_up_nq_only"].equals(
            paired.loc[~used, "p_up_vix"].rename("p_up_nq_only")
        ):
            raise ValueError("Fallback differs from the paired NQ control")
        predicted = output / "predictions.parquet"
        paired.to_parquet(predicted, index=False)
        write_json(
            output / "prediction-seal.json",
            {"sealed_at": now(), "sha256": digest(predicted)},
        )
        print(
            f"{phase} h{horizon} predictions={len(paired)} VIX={int(used.sum())}",
            flush=True,
        )

        verify(DAILY / phase)
        reference_horizon = MECHANISM / phase / f"h{horizon}"
        verify(reference_horizon)
        baseline = pd.read_parquet(reference_horizon / "frequency-scored.parquet")
        always_up = pd.read_parquet(reference_horizon / "always_up-scored.parquet")
        previous_nq = pd.read_parquet(
            DAILY / phase / f"h{horizon}/basic-logistic-scored.parquet"
        )
        if not paired.date.equals(previous_nq.date) or not np.allclose(
            paired.p_up_nq_only, previous_nq.p_up, rtol=0, atol=1e-10
        ):
            raise ValueError("NQ control failed to reproduce prior experiment")
        control_error = float(np.abs(paired.p_up_nq_only - previous_nq.p_up).max())
        metrics, scored = {}, {}
        for arm in ("nq_only", "vix"):
            report, frame = score(prediction_frame(paired, arm), market, horizon)
            if not (
                frame.date.equals(previous_nq.date)
                and frame.realized_return.equals(previous_nq.realized_return)
            ):
                raise ValueError("Target parity failed")
            report["coverage"] = len(frame) / (last - first + 1)
            report["uncertainty"] = paired_uncertainty(frame, baseline)
            report["accuracy_gain_vs_always_up_ci95"] = paired_uncertainty(
                frame, always_up
            )["accuracy_gain_vs_frequency_ci95"]
            report["passes_original_gates"] = passes_gates(report)
            frame.to_parquet(output / f"{arm}-scored.parquet", index=False)
            metrics[arm], scored[arm] = report, directional_rows(frame)
        actual = scored["vix"].realized_return.gt(0)
        delta = (scored["nq_only"].p_up - actual) ** 2 - (
            scored["vix"].p_up - actual
        ) ** 2
        periods = []
        for indices in np.array_split(np.arange(len(delta)), 4):
            block = delta.iloc[indices]
            periods.append(
                {
                    "first": block.index[0],
                    "last": block.index[-1],
                    "gain": float(block.mean()),
                }
            )
        summary[str(horizon)] = {
            "scores": metrics,
            "vix_used": int(used.sum()),
            "fallback_dates": paired.loc[~used, "date"].tolist(),
            "frequency_brier": float(
                ((directional_rows(baseline).p_up - actual) ** 2).mean()
            ),
            "vix_brier_gain_vs_nq": float(delta.mean()),
            "vix_brier_gain_vs_nq_ci95": block_interval(delta),
            "chronological_quarters": periods,
            "prior_control_max_difference": control_error,
        }
    write_json(stage / "summary.json", summary)
    seal(stage)
    stage.rename(target)
    return summary


def run(directory):
    protocol = check(directory)
    for path, expected in read(directory / "protected.json").items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Earlier artifact changed: {path}")
    development = evaluate(directory, protocol, "development")
    development_seal = digest(directory / "development/completion.json")
    access_path = directory / "comparison-access.json"
    if not access_path.exists():
        write_json(
            access_path,
            {
                "opened_at": now(),
                "development_seal_sha256": development_seal,
                "qualified_horizons": [
                    int(h)
                    for h, v in development.items()
                    if v["scores"]["vix"]["passes_original_gates"]
                ],
                "scope": "Exposed diagnostic history",
            },
        )
    if read(access_path)["development_seal_sha256"] != development_seal:
        raise ValueError("Development changed after comparison access")
    evaluate(directory, protocol, "comparison")
    print(directory, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    with PROJECT.lock("volatility-study"):
        directory = args.study.resolve() if args.study else register()
        print(f"Study {directory}", flush=True)
        run(directory)


if __name__ == "__main__":
    main()
