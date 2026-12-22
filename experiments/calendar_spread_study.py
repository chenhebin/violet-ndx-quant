"""Test a within-pair NQ spread change at the original frozen prediction dates."""
from pathlib import Path
import tempfile
import shutil

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from experiments.calendar_spread_audit import run as audit
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.daily_structure.run import PROJECT, PREVIOUS, ROOT, read, verify_inputs
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

REFERENCE = PROJECT.artifacts / "studies/9047167be2a04abab817e3d2a7fcbf7e"


def spread_changes(pair):
    # All six consecutive sessions must refer to the same liquid, available pair.
    same = pair.contract.eq(pair.contract.shift())
    good = pair.both_traded.rolling(6).sum().eq(6) & same.rolling(5).sum().eq(5)
    return pair.log_spread.diff(5).where(good)


def forecast(market, pair, horizon, anchor, start, end):
    if horizon not in (1, 5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid forecast dates or horizon")
    market = market.iloc[:end+1].reset_index(drop=True)
    pair = pair.iloc[:end+1].reset_index(drop=True)
    if not market[["date", "available_at", "contract"]].equals(pair[["date", "available_at", "contract"]]):
        raise ValueError("Archived contract pairs do not match the forecast market")
    x = spread_changes(pair).to_numpy()
    # This is the frozen package's per-segment warm-up and contract validity rule.
    eligible = (market.groupby("segment").cumcount().ge(252) & market.valid_contract).to_numpy()
    if not eligible[start:end+1].all():
        raise ValueError("Ineligible forecast origin")
    first_fit = anchor + (start-anchor)//CADENCE*CADENCE
    rows = []
    for i in range(first_fit, end+1, CADENCE):
        labels = matured_labels(market.iloc[:i+1], horizon).to_numpy()
        train = np.flatnonzero(eligible[:i+1] & np.isfinite(labels))[-WINDOW:]
        if len(train) != WINDOW:
            raise ValueError("Insufficient mature history")
        train = train[labels[train] != 0]
        y = labels[train] > 0
        prior = float(y.mean())
        if not 0 < prior < 1:
            raise ValueError("Insufficient direction classes")
        offset = logit(prior)
        usable = np.isfinite(x[train])
        coef = 0.0
        center = width = np.nan
        if usable.any():
            observed = x[train][usable]
            center = np.median(observed)
            width = np.quantile(observed, .75)-np.quantile(observed, .25)
            if width > 0:
                standardized = np.clip((observed-center)/width, -3, 3)
                def mean_loss(slope):
                    eta = offset + slope*standardized
                    return np.mean(np.logaddexp(0, eta)-y[usable]*eta) + .05*slope*slope
                solution = minimize_scalar(mean_loss, method="brent")
                if not solution.success:
                    raise ValueError("Conditional probability fit did not converge")
                coef = float(solution.x)
        for j in range(max(i,start), min(i+CADENCE,end+1)):
            used = np.isfinite(x[j]) and width > 0
            signal = float(np.clip((x[j]-center)/width, -3, 3)) if used else 0.0
            prob = float(expit(offset+coef*signal)) if used else prior
            rows.append(dict(date=market.date.iat[j], available_at=market.available_at.iat[j],
                             fit_date=market.date.iat[i], latest_label_at=market.available_at.iat[train[-1]+horizon],
                             near=pair.contract.iat[j], far=pair.next_contract.iat[j],
                             spread_change=x[j], standardized_change=signal, slope=coef, used=bool(used),
                             prior=prior, p_up=prob, p_down=1-prob))
    return pd.DataFrame(rows)


def run_phase(study, source, market, pair, phase):
    target = study / phase
    if target.exists():
        verify(target)
        return read(target / "summary.json")
    prefix = "development" if phase == "development" else "holdout"
    first,last = (pd.Index(market.date).get_loc(source[f"{prefix}_{suffix}"]) for suffix in ("start","end"))
    with tempfile.TemporaryDirectory(dir=study) as tmp:
        staged = Path(tmp)
        results = {}
        for h in (1,5):
            old = PREVIOUS / phase / f"h{h}"
            verify(old)
            directory = staged / f"h{h}"
            directory.mkdir()
            data = forecast(market, pair, h, first, first, last)
            file = directory / "predictions.parquet"
            data.to_parquet(file, index=False)
            write_json(directory/"prediction-seal.json", {"sha256":digest(file),"at":now()})
            frequency = pd.read_parquet(old / "frequency-scored.parquet")
            metrics, scored = score(pd.read_parquet(file), market.iloc[:last+h+1], h)
            if not scored.date.equals(frequency.date) or not scored.realized_return.equals(frequency.realized_return):
                raise ValueError("Original coverage or labels changed")
            prior = scored.assign(p_up=scored.prior)
            metrics["coverage"] = len(scored)/len(frequency)
            metrics["uncertainty"] = paired_uncertainty(scored, frequency)
            metrics["against_matched_prior"] = paired_uncertainty(scored, prior)
            metrics["uses_spread"] = int(data.used.sum())
            metrics["passes_original_gates"] = passes_gates(metrics)
            metrics["qualified"] = (metrics["passes_original_gates"] and metrics["accuracy_gain_ci95"][0] > 0
                                    and metrics["uncertainty"]["accuracy_gain_vs_frequency_ci95"][0] > 0)
            scored.to_parquet(directory/"scored.parquet",index=False)
            results[str(h)] = metrics
        write_json(staged/"summary.json", results)
        seal(staged)
        staged.rename(target)
    return results


def run():
    source = verify_inputs(REFERENCE)
    archived = audit()
    verify(archived)
    files = [Path(__file__), Path(__file__).with_name("calendar_spread_audit.py")]
    spec = {"input_protocol": digest(REFERENCE/"protocol.json"), "market": source["market_sha256"],
            "pair_archive": str(archived.relative_to(ROOT)), "pair_seal": digest(archived/"completion.json"),
            "sources": {p.name:digest(p) for p in files},
            "gates": source["gates"], "bootstrap": source["bootstrap"], "contract":source["statistical_contract"],
            "hypothesis": "One fixed conditional odds adjustment to 1260-origin mature frequency from five-session "
                          "change in log deferred/active close. Same pair, all six bars traded and on time. "
                          "Median/IQR from mature training, clipped at 3. Fixed mean log-loss plus 0.05*slope^2. "
                          "Missing observations receive the exact prior. Refit every 21 origins. "
                          "Compare to the matched prior and registered frequency; all original dates and labels. "
                          "Development fixes qualification. Exposed comparison descriptive only."}
    study = PROJECT.artifacts/"studies"/("calendar-spread-"+content_digest(spec)[:16])
    with PROJECT.lock("calendar-spread-study"):
        if not study.exists():
            with tempfile.TemporaryDirectory(dir=study.parent) as tmp:
                stage = Path(tmp)
                for path in files:
                    shutil.copyfile(path, stage/path.name)
                write_json(stage/"protocol.json", {**spec,"at":now()})
                write_json(stage/"protocol-seal.json", {"sha256":digest(stage/"protocol.json")})
                stage.rename(study)
        if read(study/"protocol-seal.json")["sha256"] != digest(study/"protocol.json"):
            raise ValueError("Changed spread registration")
        if any(digest(study/path.name) != digest(path) for path in files):
            raise ValueError("Changed archived source")
        pair = pd.read_parquet(archived/"pairs.parquet")
        market = pd.read_parquet(ROOT/source["market_path"])
        dev = run_phase(study, source, market, pair, "development")
        access = study/"comparison-access.json"
        frozen = digest(study/"development/completion.json")
        if not access.exists():
            write_json(access, {"development_sha256":frozen,"at":now(),"qualified":[h for h,m in dev.items() if m["qualified"]]})
        if read(access)["development_sha256"] != frozen:
            raise ValueError("Development changed after comparison")
        run_phase(study, source, market, pair, "comparison")
        verify(study/"development")
        verify(study/"comparison")
    return study


if __name__ == "__main__":
    print(run())

