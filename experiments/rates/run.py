"""Freeze and run a single paired historical test of vintage Treasury rates."""

import argparse
import shutil
import tempfile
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
from experiments.rates.model import CADENCE, RATE_COLUMNS, SEED, WINDOW, forecast_pair
from experiments.rates.vintages import DATE_LIMIT_DAYS, month_ends, read_vintage
from experiments.v0_4.run import seal, verify
from experiments.volatility.model import prediction_frame
from violet_nas_preview_gen.evaluation import block_interval, score
from violet_nas_preview_gen.optimization import (
    directional_rows,
    paired_uncertainty,
    passes_gates,
)
from violet_nas_preview_gen.project import (
    code_digest,
    content_digest,
    digest,
    now,
    write_json,
)

DAILY = ROOT / "artifacts/studies/9047167be2a04abab817e3d2a7fcbf7e"
MECHANISM = ROOT / "artifacts/studies/6b3e1519fde443318bc7e60f7ef46711"
VIX_STUDY = ROOT / "artifacts/studies/cb8136ca5af446af97865e88907e3bbc"
VINTAGE_MANIFEST = ROOT / "data/external/alfred/dgs2-month-end/manifest.json"


def checked_rates(path):
    manifest = read(path)
    rows = manifest["rows"]
    expected = [d.date().isoformat() for d in month_ends()]
    if manifest["series"] != "DGS2" or [r["vintage"] for r in rows] != expected:
        raise ValueError("Incomplete vintage sequence")
    for row in rows:
        source = path.parent / row["path"]
        if row["path"] != f"{row['vintage']}.csv" or digest(source) != row["sha256"]:
            raise ValueError("ALFRED snapshot changed")
        timestamp, rate = read_vintage(source, row["vintage"])
        if (
            timestamp.date().isoformat() != row["latest_observation"]
            or rate != row["rate_percent"]
        ):
            raise ValueError("ALFRED archive disagrees with manifest")
    return pd.DataFrame(rows)


def registration():
    p = verify_inputs(DAILY)
    manifest_sha = digest(VINTAGE_MANIFEST)
    software = {
        str(f.relative_to(ROOT)): digest(f)
        for f in sorted(Path(__file__).parent.glob("*.py"))
    }
    protocol = {
        "kind": "single_group_monthly_rates_ablation",
        "market": p["market_path"],
        "market_sha256": p["market_sha256"],
        "periods": {
            "development": [p["development_start"], p["development_end"]],
            "comparison": [p["holdout_start"], p["holdout_end"]],
        },
        "horizons": [1, 5],
        "arms": ["nq_only", "rates"],
        "training_window": WINDOW,
        "cadence": CADENCE,
        "seed": SEED,
        "classifier": "L2 logistic C=1 without post-fit calibration",
        "statistical_contract": p["statistical_contract"],
        "gates": p["gates"],
        "bootstrap": p["bootstrap"],
        "features": list(RATE_COLUMNS),
        "feature_rule": "Latest month-end ALFRED DGS2 snapshot, usable only from the next New York calendar day. Difference from the previous exact month-end snapshot and interaction with the NQ 5-session return. Over-age or unsupported rows use NQ-only.",
        "maximum_age_days": DATE_LIMIT_DAYS,
        "manifest_sha256": manifest_sha,
        "code_sha256": code_digest(),
        "software": software,
        "dependencies": dependencies(),
        "reference_protocol_sha256": digest(DAILY / "protocol.json"),
        "comparison_scope": "Already exposed dates. Report diagnostics; no model or setting changes.",
        "selection": "Existing development gates only. No new deployment on the historical evidence.",
    }
    study = ROOT / "artifacts/studies" / f"rates-{content_digest(protocol)[:16]}"
    study.mkdir(parents=True, exist_ok=True)
    path = study / "protocol.json"
    if path.exists():
        if (
            read(path) != protocol
            or digest(path) != read(study / "protocol-seal.json")["sha256"]
        ):
            raise ValueError("Historical rate protocol changed")
    else:
        write_json(path, protocol)
        write_json(
            study / "protocol-seal.json",
            {"sha256": digest(path), "registered_at": now()},
        )
        shutil.copytree(
            Path(__file__).parent,
            study / "source",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    return study, protocol


def evaluate(study, protocol, rates, phase):
    target = study / phase
    if target.exists():
        verify(target)
        return read(target / "summary.json")
    stage = Path(tempfile.mkdtemp(prefix=f".{phase}-", dir=study))
    market = pd.read_parquet(ROOT / protocol["market"])
    first, last = (pd.Index(market.date).get_loc(d) for d in protocol["periods"][phase])
    market = market.iloc[: last + 6]
    verify(DAILY / phase)
    summary = {}
    for horizon in protocol["horizons"]:
        pair = forecast_pair(market, rates, horizon, first, first, last)
        used = pair.rates_used
        if not pair.date.equals(
            market.date.iloc[first : last + 1].reset_index(drop=True)
        ):
            raise ValueError("Missing or changed forecast origins")
        if (
            pair.loc[used, "rate_usable_from"]
            > pd.to_datetime(pair.loc[used, "available_at"], utc=True)
        ).any():
            raise ValueError("Used a vintage before the conservative cutoff")
        if (pair.loc[~used, "p_up_rates"] != pair.loc[~used, "p_up_nq_only"]).any():
            raise ValueError("Fallback differs from NQ control")
        output = stage / f"h{horizon}"
        output.mkdir()
        predictions = output / "predictions.parquet"
        pair.to_parquet(predictions, index=False)
        write_json(
            output / "prediction-seal.json",
            {"sealed_at": now(), "sha256": digest(predictions)},
        )
        reference = MECHANISM / phase / f"h{horizon}"
        verify(reference)
        frequency = pd.read_parquet(reference / "frequency-scored.parquet")
        always = pd.read_parquet(reference / "always_up-scored.parquet")
        previous = pd.read_parquet(
            DAILY / phase / f"h{horizon}/basic-logistic-scored.parquet"
        )
        if not pair.date.equals(previous.date) or not np.allclose(
            pair.p_up_nq_only, previous.p_up, rtol=0, atol=1e-10
        ):
            raise ValueError("NQ-only control failed to reproduce")
        scores, frames = {}, {}
        for arm in protocol["arms"]:
            report, scored = score(prediction_frame(pair, arm), market, horizon)
            if not scored.realized_return.equals(
                previous.realized_return
            ) or not scored.date.equals(previous.date):
                raise ValueError("Original target changed")
            report["coverage"] = len(scored) / (last - first + 1)
            report["uncertainty"] = paired_uncertainty(scored, frequency)
            report["paired_accuracy_vs_always_up_ci95"] = paired_uncertainty(
                scored, always
            )["accuracy_gain_vs_frequency_ci95"]
            report["passes_original_gates"] = passes_gates(report)
            scored.to_parquet(output / f"{arm}-scored.parquet", index=False)
            scores[arm], frames[arm] = report, directional_rows(scored)
        y = frames["rates"].realized_return.gt(0)
        gain = (frames["nq_only"].p_up - y) ** 2 - (frames["rates"].p_up - y) ** 2
        summary[str(horizon)] = {
            "scores": scores,
            "origins_with_rates": int(used.sum()),
            "fallback_origins": int((~used).sum()),
            "brier_gain_vs_nq": float(gain.mean()),
            "brier_gain_ci95": block_interval(gain),
            "frequency_brier": float(
                ((directional_rows(frequency).p_up - y) ** 2).mean()
            ),
            "chronological_quarter_gains": [
                float(gain.iloc[i].mean())
                for i in np.array_split(np.arange(len(gain)), 4)
            ],
        }
        print(
            f"{phase} {horizon}d: {int(used.sum())}/{len(pair)} origins with rates",
            flush=True,
        )
    write_json(stage / "summary.json", summary)
    seal(stage)
    stage.rename(target)
    return summary


def run():
    with PROJECT.lock("rates-study"):
        rates = checked_rates(VINTAGE_MANIFEST)
        study, protocol = registration()
        print(f"Study: {study}", flush=True)
        protection = read(VIX_STUDY / "protected.json")
        protection.update(
            {
                str(f.relative_to(ROOT)): digest(f)
                for f in VIX_STUDY.rglob("*")
                if f.is_file()
            }
        )
        development = evaluate(study, protocol, rates, "development")
        seal_sha = digest(study / "development/completion.json")
        access = study / "comparison-access.json"
        if not access.exists():
            qualified = [
                int(h)
                for h, row in development.items()
                if row["scores"]["rates"]["passes_original_gates"]
            ]
            write_json(
                access,
                {
                    "opened_at": now(),
                    "development_seal_sha256": seal_sha,
                    "qualified_horizons": qualified,
                },
            )
        if read(access)["development_seal_sha256"] != seal_sha:
            raise ValueError("Previous development seal changed")
        evaluate(study, protocol, rates, "comparison")
        if any(digest(ROOT / f) != value for f, value in protection.items()):
            raise ValueError("Prior study results changed during the new run")
        result = {
            "previous_files_verified": len(protection),
            "phase_artifacts_verified": {
                phase: verify(study / phase) for phase in ("development", "comparison")
            },
        }
        if not (study / "verification.json").exists():
            write_json(study / "verification.json", result)
        return study


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(run(), flush=True)
