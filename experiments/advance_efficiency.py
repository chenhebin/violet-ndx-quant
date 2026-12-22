"""Development-only test of waning upside progress within the existing price path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.failed_high_study import PARENT
from experiments.intraday.run import REFERENCE
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import Project, content_digest, digest, now, write_json


def weakening(market):
    """Compare two disjoint, completed five-session advances, net of backtracking."""
    log_level = np.log(market.index_close.where(market.valid_contract))
    day = log_level.groupby(market.segment).diff()
    group = day.groupby(market.segment)
    total = group.transform(lambda x: x.rolling(5).sum())
    traveled = day.abs().groupby(market.segment).transform(lambda x: x.rolling(5).sum())
    efficiency = total.div(traveled.where(traveled.gt(0)))
    previous = efficiency.groupby(market.segment).shift(5)
    return pd.DataFrame(
        {"efficiency": efficiency, "previous": previous,
         "slowing": efficiency.lt(previous - 1e-12).where(efficiency.notna() & previous.notna()).astype("boolean"),
         "date": market.date}
    ).set_index("date")


def compare(rows, slow, sample):
    down = rows.realized_return.lt(0).to_numpy()
    valid = rows.realized_return.notna() & rows.realized_return.ne(0) & sample & slow.notna()
    a = (valid & slow.fillna(False)).to_numpy(bool)
    b = (valid & ~slow.fillna(False)).to_numpy(bool)
    # Full chronological blocks preserve both horizon overlap and sparse event spacing.
    length, width = len(rows), 20
    rng = np.random.default_rng(73142)
    draws = []
    def rates(left, right, outcome):
        return float(outcome[left].mean() - outcome[right].mean())
    for _ in range(1000):
        starts = rng.integers(0, length-width+1, size=(length+width-1)//width)
        idx = (starts[:,None]+np.arange(width)).ravel()[:length]
        if a[idx].any() and b[idx].any():
            draws.append(rates(a[idx], b[idx], down[idx]))
    blocks = []
    for idx in np.array_split(np.arange(length),4):
        blocks.append(rates(a[idx],b[idx],down[idx]) if a[idx].any() and b[idx].any() else None)
    return dict(slow_n=int(a.sum()), slow_down=int((a & down).sum()), other_n=int(b.sum()),
                other_down=int((b & down).sum()), difference=rates(a,b,down) if a.any() and b.any() else None,
                ci95=np.quantile(draws,[.025,.975]).tolist() if len(draws)==1000 else None,
                chronological_quarters=blocks)


def run(project):
    reference = project.artifacts/"studies"/REFERENCE/"protocol.json"
    protocol = json.loads(reference.read_text())
    path = project.root/protocol["market_path"]
    if digest(path) != protocol["market_sha256"]:
        raise ValueError("Frozen market mismatch")
    dev = PARENT/"development"
    verify(dev)
    spec = dict(code=digest(__file__), market=digest(path), reference=digest(reference),
                parent_development=digest(dev/"completion.json"), registered_test=
                "Only rising/aligned origins. Compare next-horizon down frequency in lower vs equal/higher "
                "signed 5-day net log progress / gross absolute daily log changes relative to previous disjoint 5 days. "
                "Primary h5 pooled across wave states; h1 and already-confirmed counter-wave subsets descriptive. "
                "Before fitting any candidate require lower bound above zero and positive differences in each "
                "of four consecutive development quarters. Fixed 20-origin moving blocks, 1000 draws. "
                "No new comparison evaluation or threshold search.")
    target = project.artifacts/"diagnostics"/("advance-efficiency-"+content_digest(spec)[:16])
    with project.lock("advance-efficiency"):
        if target.exists():
            verify(target)
            return target
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp)/"study"
            write_json(stage/"protocol.json", dict(spec,registered_at=now()))
            market = pd.read_parquet(path,filters=[("date","<=",protocol["development_end"])])
            signal = weakening(market)
            out = {}
            for h in (1,5):
                rows = pd.read_parquet(dev/f"h{h}/options-scored.parquet").set_index("date")
                slow = signal.loc[rows.index,"slowing"]
                parent = rows.trend.eq("rising") & rows.price.eq("aligned")
                scopes = {"all_rising_aligned":parent, "confirmed_counter_wave":parent & rows.wave.eq("counter_structure")}
                out[str(h)] = {name:compare(rows,slow,mask) for name,mask in scopes.items()}
            primary = out["5"]["all_rising_aligned"]
            supported = bool(primary["ci95"] and primary["ci95"][0]>0 and
                             all(x is not None and x>0 for x in primary["chronological_quarters"]))
            write_json(stage/"summary.json",dict(results=out,primary_supported=supported))
            seal(stage)
            stage.rename(target)
    return target


if __name__ == "__main__":
    print(run(Project()))
