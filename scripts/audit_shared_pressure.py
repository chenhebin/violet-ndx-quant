"""Audit the price effect and the maximum down probability attainable at each fixed fit."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from experiments.daily_structure.run import PROJECT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, write_json

STUDY=PROJECT.artifacts/"studies/shared-close-35f99dafe1891508"


def ceiling(frame):
    p=1-frame.parent_p_up
    # Maximize beta*(x-mean) over the registered range [-1,1], keeping the background fixed.
    max_shift=(frame.slope.abs()-frame.slope*frame.training_center).where(
        frame.training_center.notna() & frame.pressure.notna(),0.)
    return expit(logit(p)+max_shift)


def within_price(cells):
    n,sx,sy,sxx,sxy = cells.T
    keep=n>0
    denom=(sxx[keep]-sx[keep]**2/n[keep]).sum()
    if denom<=0:
        return None
    return float((sxy[keep]-sx[keep]*sy[keep]/n[keep]).sum()/denom)


def audit(frame):
    results={}
    down=frame.realized_return.lt(0)
    finite=frame.realized_return.notna() & frame.realized_return.ne(0)
    locked=ceiling(frame).le(.5)
    for trend in ("rising","falling"):
        selected=finite & frame.trend.eq(trend)
        groups=sorted(frame.loc[selected,"price"].unique())
        cells=np.zeros((len(frame),len(groups),5))
        for i,price in enumerate(groups):
            use=selected & frame.price.eq(price) & frame.pressure.notna()
            x=frame.loc[use,"pressure"].to_numpy()
            y=down.loc[use].to_numpy(float)
            cells[use,i]=np.column_stack([np.ones(len(x)),x,y,x*x,x*y])
        stats=np.concatenate([np.zeros_like(cells[:1]),cells.cumsum(axis=0)])
        rng=np.random.default_rng(73142)
        draws=[]
        q,r=divmod(len(frame),20)
        for _ in range(1000):
            starts=rng.integers(0,len(frame)-19,size=q)
            draw=(stats[starts+20]-stats[starts]).sum(axis=0)
            if r:
                last=rng.integers(0,len(frame)-r+1)
                draw+=stats[last+r]-stats[last]
            slope=within_price(draw)
            if slope is not None:
                draws.append(slope)
        miss=selected & down & frame.p_up.ge(.5)
        results[trend]=dict(origins=int(selected.sum()),actual_down=int((selected & down).sum()),
            missed=int(miss.sum()),missed_beyond_signal_range=int((miss & locked).sum()),
            originally_bullish=int((selected & frame.parent_p_up.ge(.5)).sum()),
            always_bullish_for_this_fit=int((selected & locked).sum()),
            linear_down_rate_change_per_unit=within_price(cells.sum(axis=0)),
            descriptive_ci95=np.quantile(draws,[.025,.975]).tolist(),
            quarter_slopes=[within_price(q.sum(axis=0)) for q in np.array_split(cells,4)])
    return results


def run():
    verify(STUDY/"development")
    spec=dict(development=digest(STUDY/"development/completion.json"),script=digest(__file__),
              interpretation="Post-study attribution. Within-price-state descriptive linear projection in each "
              "trend. Slopes concern association. Fixed-fit ceiling is a mathematical bound, not a forecast.")
    dest=PROJECT.artifacts/"diagnostics"/("shared-pressure-"+content_digest(spec)[:16])
    with PROJECT.lock("audit-shared-pressure"):
        if dest.exists():
            verify(dest)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                stage=Path(tmp)/"summary"
                results={str(h):audit(pd.read_parquet(STUDY/"development"/f"h{h}/scored.parquet")) for h in (1,5)}
                write_json(stage/"summary.json",dict(spec=spec,results=results))
                seal(stage)
                stage.rename(dest)
    return dest


if __name__=="__main__":
    print(run())
