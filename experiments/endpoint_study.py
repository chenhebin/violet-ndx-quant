"""Register, replay and seal the price, path and conditional-wave experiments."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import endpoint_model as model
from experiments.daily_structure.run import PREVIOUS, PROJECT, ROOT, dependencies, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.endpoint_acceptance import passes_full, positive_lower
from experiments.v0_4.run import seal, verify
from scripts.audit_endpoint_dates import compare
from violet_nas_preview_gen.evaluation import direction_diagnostics, score
from violet_nas_preview_gen.features import matured_labels
from violet_nas_preview_gen.optimization import paired_uncertainty
from violet_nas_preview_gen.pit.archive import ArchivedMarket, utc_timestamp
from violet_nas_preview_gen.pit.targets import calendar_for_archive
from violet_nas_preview_gen.project import code_digest, content_digest, digest, now, write_json
from violet_nas_preview_gen.tradingview import session_calendar

PERIODS = {"development": "development", "comparison": "holdout"}
MODEL_FILES = ("endpoint_model.py", "nested_wave.py", "wave_vectors.py", "daily_structure/model.py")


def date_audit(market, schedule, start, end, horizon):
    pairs = compare(market.date, schedule, start, end, horizon).rename(columns={"origin":"date"})
    index = market.set_index("date")
    origin_price = index.index_close.reindex(pairs.date).to_numpy()
    target_price = index.index_close.reindex(pairs.calendar_target).to_numpy()
    origin_segment = index.segment.reindex(pairs.date).to_numpy()
    target_segment = index.segment.reindex(pairs.calendar_target).to_numpy()
    valid = (np.isfinite(target_price) & (origin_segment == target_segment)
             & index.valid_contract.reindex(pairs.date).eq(True).to_numpy()
             & index.valid_contract.reindex(pairs.calendar_target).eq(True).to_numpy())
    pairs["calendar_return"] = np.where(valid,target_price/origin_price-1,np.nan)
    pairs["calendar_status"] = np.select(
        [pairs.calendar_target.isna(), ~np.isfinite(target_price), ~valid, pairs.calendar_target.ne(pairs.observed_target)],
        ["unresolved_calendar", "missing_target_bar", "unverified_contract_chain", "different_observed_date"],
        default="verified",
    )
    return pairs


def diagnostics(rows, truth="realized_return"):
    valid = rows[truth].notna() & rows[truth].ne(0)
    sample = rows.loc[valid]
    if sample.empty:
        return dict(n=0)
    diag = direction_diagnostics(sample[truth].gt(0), sample.p_up)
    diag["actual_down_rate"] = diag["actual_down"]/diag["n"]
    diag["mean_forecast_down"] = float(1-sample.p_up.mean())
    return diag


def paired_and_blocks(candidate, control):
    paired = paired_uncertainty(candidate,control)
    chronological = []
    for block in np.array_split(np.arange(len(candidate)),4):
        a, b = candidate.iloc[block], control.iloc[block]
        cross = paired_uncertainty(a,b)
        chronological.append(dict(start=a.date.iloc[0], end=a.date.iloc[-1],
                                  brier_gain=cross["brier_improvement_vs_frequency"]))
    paired["chronological"] = chronological
    return paired


def reference_rows(period, h, arm):
    folder = PREVIOUS/f"{period}/h{h}"
    verify(folder)
    raw = pd.read_parquet(folder/f"{arm}-predictions.parquet")
    keep = ["date","available_at","horizon","fit_date","latest_label_date","p_up","p_down",
            "q10_return","q50_return","q90_return"]
    # Preserve archived probabilities and add the same metadata keys used by model arms.
    return raw.reindex(columns=keep).assign(arm=arm,fallback="",wave_episodes=0,wave_log_return_shift=0.)


def save_period(stage, market, source, schedule, period):
    key = PERIODS[period]
    dates = pd.Index(market.date)
    anchor, start, end = [dates.get_loc(d) for d in
                         (source["development_start"], source[key+"_start"], source[key+"_end"])]
    horizon_market = market.iloc[:end+6]
    candidates = model.forecast(market,anchor,start,end)
    references = [reference_rows(period,h,arm) for h in (1,5) for arm in ("frequency","always_up")]
    candidates = pd.concat([candidates,*references],ignore_index=True)
    # Targets in predictions come from the archived session schedule, independently of truth.
    calendar = pd.Index(schedule)
    for h in (1,5):
        selected = candidates.horizon.eq(h)
        positions = calendar.get_indexer(candidates.loc[selected,"date"])
        candidates.loc[selected,"scheduled_target"] = [
            schedule[i+h] if 0 <= i < len(schedule)-h else None for i in positions
        ]
    if candidates.duplicated(["date","horizon","arm"]).any():
        raise ValueError("Duplicate forecast row")
    stage.mkdir()
    prediction = stage/"predictions.parquet"
    candidates.to_parquet(prediction,index=False)
    write_json(stage/"prediction-seal.json",dict(at=now(),sha256=digest(prediction)))
    result = {}
    ledgers = []
    for h in (1,5):
        audit = date_audit(horizon_market,schedule,source[key+"_start"],source[key+"_end"],h)
        metrics, records = {}, {}
        for name, rows in pd.read_parquet(prediction).query("horizon == @h").groupby("arm",sort=False):
            rows = rows.reset_index(drop=True)
            pd.testing.assert_series_equal(rows.date,audit.date)
            if name.startswith("remainder"):
                tail = matured_labels(horizon_market,4).shift(-1)
                scored = rows.assign(realized_return=tail.iloc[start:end+1].to_numpy(),
                                     matured_date=audit.observed_target)
                metrics[name] = diagnostics(scored)
            else:
                if rows.q10_return.isna().all():
                    rows = rows.drop(columns=["q10_return", "q50_return", "q90_return"])
                metrics[name], scored = score(rows,horizon_market,h)
                scored = scored.merge(audit,on=["date","horizon"],validate="one_to_one")
                if name in ("always_up", "frequency"):
                    expected = pd.read_parquet(PREVIOUS/f"{period}/h{h}/{name}-scored.parquet")
                    cols = ["date","realized_return","p_up"]
                    pd.testing.assert_frame_equal(scored[cols], expected[cols])
                metrics[name]["fallback_count"] = int(rows.fallback.ne("").sum())
                metrics[name]["calendar_sensitivity"] = diagnostics(scored,"calendar_return")
                metrics[name]["calendar_status_counts"] = scored.calendar_status.value_counts().to_dict()
                metrics[name]["roll_direction"] = {
                    str(roll): diagnostics(part) for roll,part in scored.groupby("roll")
                }
            records[name] = scored
            ledgers.append(scored)
        for name in model.ARMS[h]:
            tail = name.startswith("remainder")
            ref = ("remainder_base" if tail else "frequency")
            if name == "remainder_base":
                continue
            pair = paired_and_blocks(records[name],records[ref])
            metrics[name]["uncertainty"] = pair
            if tail:
                if name == "remainder_wave":
                    metrics[name]["increment"] = paired_and_blocks(records[name],records["remainder"])
                continue
            metrics[name]["coverage"] = len(records[name])/len(audit)
            if name in ("split","wave"):
                parent = "direct" if name == "split" else "split"
                metrics[name]["increment"] = paired_and_blocks(records[name],records[parent])
            if name == "frequency_long":
                continue
            eligible = passes_full(metrics[name],versus_always_up=metrics[name]["accuracy_gain_ci95"])
            if name in ("split","wave"):
                increment = metrics[name]["increment"]
                eligible = eligible and positive_lower(increment["brier_improvement_ci95"])
                if name == "wave":
                    eligible = eligible and sum(x["brier_gain"] > 0 for x in increment["chronological"]) >= 3
            metrics[name]["eligible"] = eligible
        result[str(h)] = metrics
    pd.concat(ledgers,ignore_index=True).to_parquet(stage/"scored.parquet",index=False)
    write_json(stage/"results.json",result)
    seal(stage)
    return result


def choose(results):
    selected = {}
    for h in (1,5):
        eligible = [arm for arm in ("direct","split","wave") if results[str(h)].get(arm,{}).get("eligible")]
        selected[str(h)] = min(eligible,key=lambda a:results[str(h)][a]["brier"],default=None)
    return selected


def run():
    source = verify_inputs(REFERENCE)
    path = ROOT/source["market_path"]
    manifest = path.with_name("manifest.json")
    archive = ArchivedMarket(manifest,path,utc_timestamp(read(manifest)["created_at"]),source["market_sha256"])
    metadata, calendar = calendar_for_archive(PROJECT,archive)
    sources = {f:ROOT/"experiments"/f for f in (*MODEL_FILES,"endpoint_acceptance.py","endpoint_study.py")}
    sources["audit_endpoint_dates.py"] = ROOT/"scripts/audit_endpoint_dates.py"
    spec = dict(package=code_digest(),dependencies=dependencies(),reference=digest(REFERENCE/"protocol.json"),market=source["market_sha256"],calendar=calendar,
                reference_seals={f"{p}/h{h}": digest(PREVIOUS/f"{p}/h{h}/completion.json")
                                 for p in PERIODS for h in (1,5)},
                files={k:digest(v) for k,v in sources.items()},
                anchor=source["development_start"],
                method=dict(training=1260,retrain=21,residuals=252,alpha=126,volatility_floor=1e-4,
                            wave_minimum_distinct_episodes=10,wave_shrink=63),
                rule="Seal predictions first; select only on original development origins. Separate 1, 5 and "
                     "remainder labels. No replacement of exact flats. Frozen legacy scores plus scheduled-target "
                     "sensitivity. Require positive paired accuracy bounds versus both baselines. "
                     "Split and wave require positive incremental Brier lower bound, wave also three of four "
                     "positive historical blocks. Pick lowest Brier within qualified horizon. "
                     "Previously exposed comparison is for audit only. New prospective cohort requires both horizons.")
    study = PROJECT.artifacts/"studies"/("endpoint-research-"+content_digest(spec)[:16])
    with PROJECT.lock("endpoint-research"):
        if not study.exists():
            with TemporaryDirectory(dir=study.parent) as tmp:
                root = Path(tmp)/"registration"
                write_json(root/"protocol.json",dict(spec,registered_at=now()))
                for name, file in sources.items():
                    (root/"source"/name).parent.mkdir(parents=True,exist_ok=True)
                    (root/"source"/name).write_bytes(file.read_bytes())
                seal(root,"registration.json")
                root.rename(study)
        reg = read(study/"registration.json")
        # The final manifest also contains phase outputs, which are sealed separately.
        for name, checksum in reg["files"].items():
            if digest(study/name) != checksum:
                raise ValueError(f"Research registration changed: {name}")
        for period in PERIODS:
            dest = study/period
            if dest.exists():
                verify(dest)
            if period == "comparison" and not (study/"selection.json").exists():
                raise ValueError("Development selection must be sealed before reading comparison outcomes")
            if not dest.exists():
                filters = [("date","<",source["holdout_start"])] if period == "development" else None
                market = pd.read_parquet(path,filters=filters)
                schedule = sorted(d.isoformat() for d,_ in session_calendar(
                    metadata,date.fromisoformat(market.date.iat[0]),date.fromisoformat(market.date.iat[-1])
                ).values())
                with TemporaryDirectory(dir=study) as tmp:
                    stage = Path(tmp)/"results"
                    save_period(stage,market,source,schedule,period)
                    stage.rename(dest)
            if period == "development" and not (study/"selection.json").exists():
                selected = choose(read(dest/"results.json"))
                write_json(study/"selection.json",dict(at=now(),development=digest(dest/"completion.json"),
                           selected=selected,shadow_ready=all(selected.values())))
            selection_path = study/"selection.json"
            selection_seal = study/"selection-seal.json"
            selection = read(selection_path)
            expected = choose(read(study/"development/results.json"))
            if (selection["development"] != digest(study/"development/completion.json")
                    or selection["selected"] != expected or selection["shadow_ready"] != all(expected.values())):
                raise ValueError("Selection does not match sealed development")
            if not selection_seal.exists() and period == "development":
                write_json(selection_seal, dict(sha256=digest(selection_path)))
            if read(selection_seal)["sha256"] != digest(selection_path):
                raise ValueError("Selection checksum mismatch")
    return study


if __name__ == "__main__":
    print(run())
