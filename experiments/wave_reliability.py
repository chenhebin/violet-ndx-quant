"""Calibrate each wave contribution against forecasts resolved before the refit."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from violet_nas_preview_gen.features import matured_labels

WINDOW = 252


def reliability(offset, contribution, up):
    """Minimize binary log loss on a closed segment, preferring zero in a tie."""
    def derivative(weight):
        return float(contribution @ (expit(offset + weight * contribution) - up))

    if derivative(0.) >= 0:
        return 0.
    if derivative(1.) <= 0:
        return 1.
    return brentq(derivative, 0., 1.)


def forecasts(ledger, market, horizon, start, end):
    """The ledger contains issued probabilities, never realized labels."""
    if horizon not in (1, 5) or not 0 <= start <= end < len(ledger):
        raise ValueError("Invalid forecast range")
    rows = ledger.iloc[:end+1].reset_index(drop=True)
    if not rows.date.is_unique or not rows.date.is_monotonic_increasing:
        raise ValueError("Unordered forecast dates")
    last = pd.Index(market.date).get_loc(rows.date.iat[-1])
    market = market.iloc[:last+1].reset_index(drop=True)
    positions = pd.Index(market.date).get_indexer(rows.date)
    if (positions < 0).any() or not np.array_equal(market.available_at.to_numpy()[positions], rows.available_at):
        raise ValueError("Unaligned prediction origins")
    values = rows[["frequency", "parent_p_up", "wave"]].to_numpy()
    if not np.all((values > 0) & (values < 1)):
        raise ValueError("Nonfinite or boundary input")
    freq, parent, wave = logit(values).T
    large, small = parent-freq, wave-parent
    result = []
    for fit, block in rows.groupby("fit_date", sort=False):
        first, last = block.index[0], block.index[-1]
        if rows.date.iat[first] != fit or last-first+1 != len(block):
            raise ValueError("Incomplete refit block")
        if last < start:
            continue
        idx = positions[first]
        past = matured_labels(market.iloc[:idx+1], horizon).to_numpy()[positions[:first]]
        mature = np.flatnonzero(np.isfinite(past) & (past != 0))[-WINDOW:]
        a = b = 0.
        if len(mature) == WINDOW:
            up = past[mature] > 0
            a = reliability(freq[mature], large[mature], up)
            b = reliability(freq[mature]+a*large[mature], small[mature], up)
        for i in range(max(first, start), last+1):
            base = freq[i] + a*large[i]
            result.append(dict(date=rows.date.iat[i], available_at=rows.available_at.iat[i],
                               fit_date=fit, n_calibration=len(mature),
                               last_maturity=market.date.iat[positions[mature[-1]]+horizon] if len(mature) else None,
                               parent_weight=a, child_weight=b, parent_only=expit(base),
                               p_up=expit(base+b*small[i]), p_down=expit(-base-b*small[i]),
                               min_p_up=expit(freq[i]+min(0.,large[i])+min(0.,small[i]))))
    return pd.DataFrame(result)
