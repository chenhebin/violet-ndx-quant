"""Development-only replay of a joint empirical NQ support and endpoint forecast."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import support_distance, support_timing, trend_path
from experiments.daily_structure.run import PROJECT, ROOT, PREVIOUS, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.evaluation import score
from violet_nas_preview_gen.optimization import paired_uncertainty, passes_gates
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def run():
    source = verify_inputs(REFERENCE)
    parent = PARENT/"development"
    verify(parent)
    archive_spec = read(PARENT/"protocol.json")
    archive = ROOT/archive_spec["options_snapshot"]
    verify(archive)
    if (digest(archive/"completion.json")!=archive_spec["option_manifest"]
            or digest(trend_path.__file__)!=archive_spec["source_files"]["trend_path.py"]):
        raise ValueError("Changed parent inputs")
    code = [Path(__file__),Path(support_distance.__file__),Path(support_timing.__file__),
            ROOT/"experiments/failed_high.py"]
    spec = dict(code={p.name:digest(p) for p in code}, parent=digest(parent/"completion.json"),
                source=digest(REFERENCE/"protocol.json"), archive=archive_spec["option_manifest"],
                rule="After support timing attribution, test one candidate in development only. For "
                "each original wave distribution take same broken/intact status, kernel weight paths "
                "by origin log(close/prior five-session low)/ATR fraction. Gaussian bandwidth from "
                "weighted training SD and effective sample size only, 1.06*s*n_eff^(-1/5). Original "
                "1260 mature observations/21 origins. One joint weighted outcome distribution yields "
                "full endpoint sign, interval and probabilities of crossing by h conditional on nonflat. "
                "For unsupported dates fall back to wave. No abstention or threshold tuning. Report "
                "paired loss, unchanged gates, calibration of break/no-break on initially intact dates "
                "against their observed unconditional rate (descriptive), all original dates.")
    dest = PROJECT.artifacts/"studies"/("support-distance-"+content_digest(spec)[:16])
    with PROJECT.lock("support-distance-study"):
        if not dest.exists():
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)/"registration"
                write_json(stage/"protocol.json",dict(spec,at=now()))
                for p in code:
                    (stage/p.name).write_bytes(p.read_bytes())
                seal(stage,"registration.json")
                stage.rename(dest)
        verify(dest,"registration.json")
        target = dest/"development"
        if target.exists():
            verify(target)
            return dest
        market = pd.read_parquet(ROOT/source["market_path"],filters=[("date","<",source["holdout_start"])])
        vintages = pd.read_parquet(archive/"vintages.parquet")
        start,end = (pd.Index(market.date).get_loc(source["development_"+k]) for k in ("start","end"))
        asof = support_timing.observable(market)
        with TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp)/"evaluation"
            results = {}
            for h in (5,1):
                folder = stage/f"h{h}"
                folder.mkdir(parents=True)
                records = support_distance.forecast(market.iloc[:end+1],vintages,h,start,start,end)
                path = folder/"predictions.parquet"
                records.to_parquet(path,index=False)
                write_json(folder/"prediction-seal.json",dict(at=now(),sha256=digest(path)))
                metrics,scored = score(pd.read_parquet(path),market.iloc[:end+h+1],h)
                freq = PREVIOUS/"development"/f"h{h}"
                verify(freq)
                for arm,control in (("frequency",freq/"frequency-scored.parquet"),
                                    ("wave",parent/f"h{h}/wave-scored.parquet"),
                                    ("full_path",parent/f"h{h}/options-scored.parquet")):
                    other = pd.read_parquet(control)
                    pd.testing.assert_series_equal(scored.date,other.date)
                    pd.testing.assert_series_equal(scored.realized_return,other.realized_return)
                    metrics[arm] = paired_uncertainty(scored,other)
                    if arm=="wave":
                        np.testing.assert_allclose(scored.parent_p_up,other.p_up,rtol=0,atol=2e-14)
                event = support_timing.first_break(market,asof,h).iloc[start:end+1].reset_index(drop=True)
                if event.isna().any():
                    raise ValueError("Incomplete evaluation path")
                scored = scored.assign(realized_first_break=event)
                valid = scored[scored.distance_atr.ge(0) & scored.realized_return.ne(0) & scored.realized_return.notna()]
                b = valid.realized_first_break.ge(0)
                obs = valid.p_break_nonflat
                if obs.isna().any():
                    raise ValueError("No probability on intact support")
                implied = (obs*valid.p_down_if_new_break.fillna(0)+(1-obs)*valid.p_down_if_holds.fillna(0))
                np.testing.assert_allclose(implied,valid.p_down,rtol=0,atol=2e-14)
                metrics["event_on_intact_nonflat"] = dict(n=len(valid),crossed=int(b.sum()),
                    predicted=float(obs.mean()),observed=float(b.mean()),brier=float(((b-obs)**2).mean()),
                    retrospective_constant_brier=float(b.mean()*(1-b.mean())))
                metrics["coverage"] = len(records)/(end-start+1)
                metrics["uncertainty"] = metrics["frequency"]
                metrics["qualified"] = bool(passes_gates(metrics) and metrics["accuracy_gain_ci95"][0]>0
                    and metrics["frequency"]["accuracy_gain_vs_frequency_ci95"][0]>0
                    and metrics["wave"]["brier_improvement_ci95"][0]>0)
                scored.to_parquet(folder/"scored.parquet",index=False)
                results[str(h)] = metrics
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(target)
    return dest


if __name__ == "__main__":
    print(run())
