"""Compare ordered settlement horizons with dates resolved from their source calendar."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.pit.archive import ArchivedMarket, utc_timestamp
from violet_nas_preview_gen.pit.targets import calendar_for_archive
from violet_nas_preview_gen.project import content_digest, digest, write_json
from violet_nas_preview_gen.tradingview import session_calendar


def compare(dates, scheduled, start, end, h):
    observed = pd.Index(dates)
    planned = pd.Index(scheduled)
    if not all(idx.is_unique and idx.is_monotonic_increasing for idx in (observed, planned)):
        raise ValueError("Unordered dates")
    origins = observed[(observed>=start) & (observed<=end)]
    calendar_index = planned.get_indexer(origins)
    positions = observed.get_indexer(origins)+h
    if (positions>=len(observed)).any():
        raise ValueError("Outcomes not yet mature")
    projected = [planned[i+h] if i>=0 and i+h<len(planned) else None for i in calendar_index]
    return pd.DataFrame(dict(origin=origins, observed_target=observed[positions],
                             calendar_target=projected, horizon=h))


def recall_ceiling(scored, pairs):
    if scored.date.to_list() != pairs.origin.to_list():
        raise ValueError("预测评分和日历对照起点不一致")
    matched = pairs.calendar_target.eq(pairs.observed_target).to_numpy()
    fixed_down = scored.realized_return.lt(0) & matched
    predicted_down = scored.p_up.lt(.5)
    flexible_calls = int((predicted_down & ~matched).sum())
    correct = int((predicted_down & fixed_down).sum())
    denom = int(fixed_down.sum())+flexible_calls
    return dict(fixed_down=int(fixed_down.sum()), fixed_correct_down=correct, flexible_calls=flexible_calls,
                maximum_recall=(correct+flexible_calls)/denom if denom else None)


def run():
    protocol = verify_inputs(REFERENCE)
    path = ROOT/protocol["market_path"]
    manifest = path.with_name("manifest.json")
    src = read(manifest)
    archived = ArchivedMarket(manifest,path,utc_timestamp(src["created_at"]),src["sha256"])
    metadata, calendar = calendar_for_archive(PROJECT,archived)
    parent = PARENT/"development"
    verify(parent)
    spec = dict(parent=digest(parent/"completion.json"),market=digest(path),calendar=calendar,code=digest(__file__),
                protocol=digest(REFERENCE/"protocol.json"),reader=digest(ROOT/"violet_nas_preview_gen/pit/targets.py"),
                scope="Retrospective source calendar paired to frozen market archive. Compare dates only in holdout. On development full-path predictions, assume every ambiguous origin takes its predicted sign for a best-possible recall bound. Original labels and scoring stay frozen.")
    dest = PROJECT.artifacts/"diagnostics"/("endpoint-dates-"+content_digest(spec)[:16])
    with PROJECT.lock("endpoint-dates"):
        if dest.exists():
            verify(dest)
            return dest
        dates = pd.read_parquet(path,columns=["date"]).date
        sched = sorted(day.isoformat() for day,_ in session_calendar(metadata,date.fromisoformat(dates.iat[0]),
                                                                     date.fromisoformat(dates.iat[-1])).values())
        results, issues = {}, []
        for period in ("development","holdout"):
            for h in (1,5):
                joined = compare(dates,sched,protocol[f"{period}_start"],protocol[f"{period}_end"],h)
                mismatched = joined[joined.calendar_target.ne(joined.observed_target)]
                results[f"{period}_{h}"] = dict(origins=len(joined),mismatches=len(mismatched),
                                                missing_calendar_target=int(joined.calendar_target.isna().sum()))
                if period=="development":
                    scored = pd.read_parquet(parent/f"h{h}/options-scored.parquet",
                                             columns=["date","p_up","realized_return"])
                    results[f"{period}_{h}"]["full_path_bound"] = recall_ceiling(scored,joined)
                issues.append(mismatched.assign(period=period))
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage=Path(tmp)/"result"
            write_json(stage/"summary.json",dict(spec=spec,results=results))
            pd.concat(issues,ignore_index=True).to_parquet(stage/"mismatches.parquet",index=False)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__=="__main__":
    print(run())
