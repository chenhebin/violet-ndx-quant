"""When did the NQ settlement first break support that was already knowable at issuance?"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, now, write_json


def observable(market):
    if not market.date.is_unique or not market.date.is_monotonic_increasing:
        raise ValueError("Invalid market dates")
    lows = market.index_low.where(market.valid_contract)
    support = lows.groupby(market.segment).transform(lambda s:s.shift().rolling(5).min())
    close = market.index_close.where(market.valid_contract)
    return pd.DataFrame(dict(date=market.date, support_level=support,
                       distance=(close/support).where(support.gt(0)).map(np.log),
                       visible=close.lt(support).where(close.notna() & support.notna()).astype("boolean")))


def first_break(market, origins, horizon):
    """For retrospective scoring only. Keep an incomplete future path unclassified."""
    if horizon not in (1,5):
        raise ValueError("Invalid horizon")
    if not market.date.equals(origins.date):
        raise ValueError("Support and market calendars differ")
    level = origins.support_level.to_numpy()
    close = market.index_close.where(market.valid_contract)
    days = pd.concat([close.shift(-i) for i in range(horizon+1)],axis=1).to_numpy()
    full = (market.segment.eq(market.segment.shift(-horizon)).to_numpy()
            & np.isfinite(level) & np.isfinite(days).all(axis=1))
    crossed = days < level[:,None]
    return pd.Series(np.where(full,np.where(crossed.any(axis=1),crossed.argmax(axis=1),-1),np.nan),
                     index=market.index, name="first_break")


def counts(rows):
    y = rows.realized_return
    down, up = y.lt(0), y.gt(0)
    call = rows.p_up.lt(.5)
    return dict(origins=len(rows), actual_down=int(down.sum()), actual_up=int(up.sum()),
                hit_down=int((down & call).sum()), missed_down=int((down & ~call).sum()),
                false_down=int((up & call).sum()), correct_up=int((up & ~call).sum()),
                mean_p_down=float(rows.p_down.mean()) if len(rows) else None)


def run():
    source = verify_inputs(REFERENCE)
    parent = PARENT/"development"
    verify(parent)
    spec = dict(source=source["market_sha256"], parent=digest(parent/"completion.json"), code=digest(__file__),
                rule="Five-day primary, one-day secondary. Freeze support at the minimum adjusted low of "
                "the five completed sessions before the origin, within segment. Strict closing breach of "
                "this fixed level, date 0 or first future session 1..h, never, or unavailable; count all "
                "original origins and original endpoint labels. Audit full trend path and wave control. "
                "Future event times are retrospective outcomes and never prediction inputs. Compare all "
                "nonflat results on dates with already-visible breaks, across trends, and against all others.")
    dest = PROJECT.artifacts/"diagnostics"/("support-timing-"+content_digest(spec)[:16])
    with PROJECT.lock("support-timing"):
        if dest.exists():
            verify(dest)
            return dest
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"audit"
            write_json(stage/"protocol.json",dict(spec,registered_at=now()))
            market = pd.read_parquet(ROOT/source["market_path"], filters=[("date","<",source["holdout_start"])])
            asof = observable(market)
            asof[asof.date.between(source["development_start"],source["development_end"])].to_parquet(
                stage/"asof.parquet",index=False)
            write_json(stage/"input-seal.json",dict(sha256=digest(stage/"asof.parquet"),at=now()))
            results = {}
            for h in (5,1):
                path = asof.assign(first_break=first_break(market,asof,h))
                results[str(h)] = {}
                for arm in ("options","wave"):
                    scored = pd.read_parquet(parent/f"h{h}"/f"{arm}-scored.parquet")
                    joined = scored.merge(path,on="date",how="left",validate="one_to_one")
                    if not joined.date.equals(scored.date) or joined.first_break.isna().any():
                        raise ValueError("Incomplete development path observation")
                    np.testing.assert_array_equal(joined.visible.to_numpy(bool), joined.first_break.eq(0))
                    rising = joined[joined.trend.eq("rising")]
                    np.testing.assert_array_equal(rising.visible.to_numpy(bool),rising.price.eq("breach"))
                    results[str(h)][arm] = dict(all=counts(joined),
                        timing={str(i):counts(joined[joined.first_break.eq(i)]) for i in range(-1,h+1)},
                        visible_by_trend={t:counts(g) for t,g in joined[joined.visible].groupby("trend")})
                    if arm=="options":
                        joined[["date","trend","price","wave","support_level","distance","visible","first_break",
                                "p_up","realized_return"]].to_parquet(stage/f"h{h}-audit.parquet",index=False)
            write_json(stage/"results.json",results)
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run())
