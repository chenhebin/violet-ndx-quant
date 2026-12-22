"""Measure the reach of the failed-high branch and inspect available minute traces."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.intraday.run import REFERENCE, read_firstrate, read_portara
from experiments.intraday_path import observe, prior_barriers
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.optimization import directional_rows
from violet_nas_preview_gen.project import Project, content_digest, digest, write_json


def reach(frame):
    rows = directional_rows(frame)
    down = rows.realized_return.lt(0)
    missed = down & rows.p_up.ge(.5)
    triggered = rows.trigger
    # An oracle may switch only the existing calls inside this one branch.
    hits = int((down & ~missed).sum())
    return dict(origins=len(frame), nonflat=len(rows), actual_down=int(down.sum()), hits=hits,
                missed_inside=int((missed & triggered).sum()), missed_elsewhere=int((missed & ~triggered).sum()),
                max_hits_if_trigger_perfect=hits + int((missed & triggered).sum()),
                by_path=[
                    dict(trend=t, price=p, origins=len(g), actual_down=int(down.loc[g.index].sum()),
                         missed=int(missed.loc[g.index].sum()), triggered=int(g.trigger.sum()))
                    for (t, p), g in rows.groupby(["trend", "price"])
                ])


def run(project):
    study = project.artifacts / "studies/failed-high-d0b507db3539092f"
    ref = project.artifacts / "studies" / REFERENCE / "protocol.json"
    protocol = json.loads(ref.read_text())
    market_file = project.root / protocol["market_path"]
    if digest(market_file) != protocol["market_sha256"]:
        raise ValueError("Frozen market mismatch")
    market = pd.read_parquet(market_file)
    barriers = prior_barriers(market)
    samples = project.data / "external/intraday-samples"
    first = samples / "firstrate-nq-sample.zip"
    port = samples / "portara-enq2026m-sample.txt"
    paths = [ref, market_file, first, port, Path(__file__), project.root/"experiments/intraday_path.py",
             project.root/"experiments/intraday/run.py", project.root/"experiments/intraday/audit.py"]
    metrics = {}
    for phase in ("development", "comparison"):
        verify(study / phase)
        metrics[phase] = {}
        for h in (1, 5):
            file = study / phase / f"h{h}/scored.parquet"
            paths.append(file)
            metrics[phase][str(h)] = reach(pd.read_parquet(file))
    traces = []
    for provider, minutes in (("FirstRate", read_firstrate(first)[0]), ("Portara", read_portara(port))):
        first_start, last_start = minutes.start.min(), minutes.start.max()
        overlap = (pd.to_datetime(market.session_end, utc=True).gt(first_start)
                   & pd.to_datetime(market.timestamp, unit="s", utc=True).le(last_start))
        for i in market.index[overlap]:
            bar = market.loc[i]
            trace = observe(bar, barriers.loc[i], minutes)
            traces.append(dict(provider=provider, contract=bar.contract, **trace))
    inputs = {str(p.resolve().relative_to(project.root)): digest(p) for p in paths}
    target = project.artifacts/"diagnostics"/("path-reach-"+content_digest(inputs)[:16])
    with project.lock("path-reach"):
        if target.exists():
            verify(target)
        else:
            with TemporaryDirectory(dir=target.parent) as tmp:
                stage = Path(tmp)/"report"
                write_json(stage/"summary.json", dict(inputs=inputs, reach=metrics, minute_sessions=traces))
                seal(stage)
                stage.rename(target)
    return target


if __name__ == "__main__":
    print(run(Project()))
