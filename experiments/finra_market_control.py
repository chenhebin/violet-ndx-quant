"""Matched-market control for the previously observed QQQ short-mark association."""
import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments import finra_qqq, short_sale_study
from experiments.daily_structure.run import PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.optimization import paired_uncertainty
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

ORIGINAL = PROJECT.artifacts / "studies/finra-short-d33a445fdabb6472"


def spy_record(raw, day):
    lines = raw.strip().splitlines()
    if (len(lines) < 2 or lines[0] != finra_qqq.HEADER or not lines[-1].isdigit()
            or int(lines[-1]) != len(lines)-2):
        raise ValueError(f"Invalid daily file for {day}")
    rows = [line.split(b"|") for line in lines[1:-1] if b"|SPY|" in line]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one SPY observation on {day}")
    date, symbol, short, exempt, total, venues = rows[0]
    if (date.decode() != day.replace("-", "") or symbol != b"SPY" or not venues
            or not all(x.isdigit() for x in (short, exempt, total))):
        raise ValueError(f"Invalid SPY observation on {day}")
    short, exempt, total = map(int, (short, exempt, total))
    if not 0 <= exempt <= short <= total or total == 0:
        raise ValueError(f"Invalid SPY counts on {day}")
    return dict(date=day, short=short, exempt=exempt, total=total,
                facilities=venues.decode(), short_fraction=short/total)


def read_spy(snapshot):
    rows = []
    for item in read(snapshot/"sources.json")["files"]:
        day = item["date"]
        path = snapshot.parent/"raw"/day/"file.gz"
        if digest(path) != item["gzip_sha256"]:
            raise ValueError(f"Changed compressed file on {day}")
        raw = gzip.decompress(path.read_bytes())
        if hashlib.sha256(raw).hexdigest() != item["raw_sha256"]:
            raise ValueError(f"Changed FINRA source on {day}")
        rows.append(dict(**spy_record(raw, day), last_modified=item["last_modified"]))
    daily = pd.DataFrame(rows)
    original = pd.read_parquet(snapshot/"daily.parquet", columns=["date", "last_modified"])
    pd.testing.assert_frame_equal(daily[original.columns], original)
    return daily


def partial_slopes(rows):
    # Center both inputs and the outcome within each state in the current draw.
    n, q, s, y, qq, ss, qs, qy, sy = rows[rows[:, 0] > 0].T
    cross = (qs-q*s/n).sum()
    gram = np.array([[(qq-q*q/n).sum(), cross], [cross, (ss-s*s/n).sum()]])
    if np.linalg.matrix_rank(gram) < 2:
        return None
    slopes = np.linalg.solve(gram, [(qy-q*y/n).sum(), (sy-s*y/n).sum()])
    return [*slopes, slopes[0]-slopes[1], cross/np.sqrt(gram[0,0]*gram[1,1])]


def association(qqq, spy):
    for col in ("date", "available_at", "source_date", "trend", "price", "wave", "realized_return"):
        pd.testing.assert_series_equal(qqq[col], spy[col])
    pd.testing.assert_series_equal(qqq.signal.notna(), spy.signal.notna())
    paired = qqq.assign(q=qqq.signal, s=spy.signal)
    matched = paired[paired.q.notna()]
    span = paired[paired.date.between(matched.date.min(), matched.date.max())].reset_index(drop=True)
    used = span[span.q.notna() & span.realized_return.notna() & span.realized_return.ne(0)]
    groups = used.groupby(["trend", "price", "wave"])
    cells = np.zeros((len(span), groups.ngroups, 9))
    for k, (_, group) in enumerate(groups):
        q, s = group.q.to_numpy(), group.s.to_numpy()
        y = group.realized_return.lt(0).to_numpy(dtype=float)
        cells[group.index, k] = np.column_stack([np.ones(len(q)), q, s, y, q*q, s*s, q*s, q*y, s*y])
    cumulative = np.concatenate([np.zeros_like(cells[:1]), cells.cumsum(axis=0)])
    rng = np.random.default_rng(73142)
    blocks, tail = divmod(len(span), 20)
    draws = []
    for _ in range(1000):
        starts = rng.integers(0, len(span)-19, size=blocks)
        draw = (cumulative[starts+20]-cumulative[starts]).sum(axis=0)
        if tail:
            start = rng.integers(0, len(span)-tail+1)
            draw += cumulative[start+tail]-cumulative[start]
        estimate = partial_slopes(draw)
        if estimate is not None:
            draws.append(estimate)
    return dict(matched=len(matched), nonflat=len(used), span=len(span), first=span.date.min(),
                last=span.date.max(), names=["qqq_given_spy", "spy_given_qqq", "difference", "correlation"],
                estimates=partial_slopes(cells.sum(axis=0)), valid_draws=len(draws),
                ci95=np.quantile(draws, [.025,.975], axis=0).T.tolist() if len(draws)==1000 else None,
                segments=[partial_slopes(period.sum(axis=0)) for period in np.array_split(cells, 4)])


def run():
    verify(ORIGINAL, "registration.json")
    verify(ORIGINAL/"development")
    parent = read(ORIGINAL/"protocol.json")
    snapshot = ROOT/parent["snapshot"]
    verify(snapshot)
    if digest(snapshot/"completion.json") != parent["snapshot_seal"]:
        raise ValueError("Changed FINRA snapshot")
    for name, checksum in parent["sources"].items():
        if digest(ROOT/"experiments"/name) != checksum:
            raise ValueError(f"Changed original research code: {name}")
    source = verify_inputs(REFERENCE)
    archive = ROOT/read(PARENT/"protocol.json")["options_snapshot"]
    verify(archive)
    if (digest(archive/"completion.json") != read(PARENT/"protocol.json")["option_manifest"]
            or digest(PARENT/"protocol.json") != parent["parent"]
            or digest(ROOT/"experiments/trend_path.py") != read(PARENT/"protocol.json")["source_files"]["trend_path.py"]):
        raise ValueError("Changed parent model or inputs")
    spec = dict(original=digest(ORIGINAL/"development/completion.json"), snapshot=parent["snapshot_seal"],
                original_protocol=digest(ORIGINAL/"protocol.json"), code=digest(__file__),
                rule="A single specificity control: same-source SPY, same dates, lag, trailing mean, "
                "model, fallback, outcomes, cutoffs and original development gates. Five-day primary. "
                "Repeat original forward-chaining development replay and compare QQQ to SPY on every "
                "original date. On matched dates regress down indicator jointly on QQQ and SPY within "
                "trend/price/wave. Fixed 1000 noncircular 20-origin calendar block draws; report paired "
                "slope difference and four time segments. This attribution reuses development outcomes. "
                "Only consider further QQQ-specific work if primary partial QQQ and QQQ-minus-SPY "
                "slope intervals both lie below zero; this is a research screen, never a promotion gate.")
    dest = PROJECT.artifacts/"studies"/("finra-market-control-"+content_digest(spec)[:16])
    with PROJECT.lock("finra-market-control"):
        if not dest.exists():
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)/"protocol"
                write_json(stage/"protocol.json", dict(spec, registered_at=now()))
                (stage/"analysis.py").write_bytes(Path(__file__).read_bytes())
                seal(stage, "registration.json")
                stage.rename(dest)
        verify(dest,"registration.json")
        if not (dest/"source").exists():
            with TemporaryDirectory(dir=dest) as tmp:
                stage = Path(tmp)/"source"
                stage.mkdir()
                read_spy(snapshot).to_parquet(stage/"spy.parquet", index=False)
                seal(stage)
                stage.rename(dest/"source")
        verify(dest/"source")
        short_sale_study.evaluate(dest, source, pd.read_parquet(dest/"source/spy.parquet"),
                                  pd.read_parquet(archive/"vintages.parquet"))
        target = dest/"attribution"
        if target.exists():
            verify(target)
            return dest
        summary = {}
        for h in (5,1):
            file = Path(f"h{h}/scored.parquet")
            q = pd.read_parquet(ORIGINAL/"development"/file)
            s = pd.read_parquet(dest/"development"/file)
            summary[str(h)] = dict(association=association(q,s), qqq_vs_spy=paired_uncertainty(q,s))
        with TemporaryDirectory(dir=dest) as tmp:
            stage = Path(tmp)/"analysis"
            write_json(stage/"summary.json", summary)
            seal(stage)
            stage.rename(target)
    return dest


if __name__ == "__main__":
    print(run())
