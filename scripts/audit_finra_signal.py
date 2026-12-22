"""Describe the FINRA signal on the frozen development rows that have date-eligible inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.daily_structure.run import PROJECT
from experiments.overnight_sessions import association
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, write_json

STUDY = PROJECT.artifacts/"studies/finra-short-d33a445fdabb6472/development"


def run():
    verify(STUDY)
    spec = dict(study=digest(STUDY/"completion.json"), script=digest(__file__),
                association=digest(PROJECT.root/"experiments/overnight_sessions.py"),
                projection=digest(PROJECT.root/"scripts/audit_shared_pressure.py"),
                scope="Post-study descriptions within the observed calendar span. No candidate selection or new validation.")
    target = PROJECT.artifacts/"diagnostics"/("finra-sign-"+content_digest(spec)[:16])
    with PROJECT.lock("finra-sign"):
        if target.exists():
            verify(target)
            return target
        results = {}
        for h in (1,5):
            frame = pd.read_parquet(STUDY/f"h{h}/scored.parquet").rename(columns={"signal":"pressure"})
            observed = frame[frame.pressure.notna()]
            span = frame[frame.date.between(observed.date.min(), observed.date.max())]
            stats = association(span)
            fits = observed[observed.applied].drop_duplicates("fit_date")
            nonflat = observed[observed.realized_return.notna() & observed.realized_return.ne(0)]
            results[str(h)] = dict(first=span.date.min(),last=span.date.max(),span=len(span),
                matched=len(observed),nonflat=len(nonflat),within_state_slope=stats["slope"],
                ci95=stats["descriptive_ci95"],sequential_segment_slopes=stats["period_slopes"],
                positive_fits=int(fits.slope.gt(0).sum()),applied_fits=len(fits),
                by_deviation=[dict(above_average=bool(flag),n=len(rows),down=int(rows.realized_return.lt(0).sum()))
                              for flag,rows in nonflat.groupby(nonflat.pressure.gt(0))])
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage=Path(tmp)/"audit"
            write_json(stage/"summary.json",dict(spec=spec,results=results))
            seal(stage)
            stage.rename(target)
    return target


if __name__ == "__main__":
    print(run())
