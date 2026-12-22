"""A confirmed child swing can modify direction within a fixed parent wave."""
from collections import deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from experiments import trend_path
from experiments.daily_structure.model import CADENCE, WINDOW
from experiments.failed_high import describe
from experiments.shared_close import tilt
from experiments.wave_vectors import geometry
from violet_nas_preview_gen.features import build_features, matured_labels


def child_phases(market, diagnostics, forms):
    """Only legs with both endpoints inside the current parent count."""
    dates = market.date.tolist()
    positions = {day: i for i, day in enumerate(dates)}
    close = market.index_close.to_numpy()
    children = deque()
    phases = np.full(len(dates), -1)
    counts = np.zeros(len(dates), dtype=int)
    signs = np.zeros(len(dates), dtype=int)
    parent = None
    for i, day in enumerate(dates):
        if i == 0 or market.segment.iat[i] != market.segment.iat[i-1] or not market.valid_contract.iat[i]:
            children.clear()
            parent = None
        if not market.valid_contract.iat[i]:
            continue
        if diagnostics.diag_s0_confirmed_date.iat[i] == day:
            children.append(positions[diagnostics.diag_s0_pivot_date.iat[i]])
        if diagnostics.diag_s1_confirmed_date.iat[i] == day:
            parent = positions[diagnostics.diag_s1_pivot_date.iat[i]]
            while children and children[0] < parent:
                children.popleft()
        if parent is None or forms[i] == trend_path.SKIP:
            continue
        while children and children[0] < parent:
            children.popleft()
        signs[i] = -1 if forms[i].startswith("up_") else 1
        counts[i] = max(0, len(children)-1)
        if counts[i]:
            movement = np.sign(close[children[-1]]-close[children[-2]])
            if movement:
                aligned = movement == signs[i]
                phases[i] = 2 * int(counts[i] >= 3) + int(aligned)
    return phases, counts, signs


def fit_shifts(groups, phases, signs, outcomes):
    """Fit continuation across parent backgrounds, with within-group contrasts."""
    keep = (phases >= 0) & np.isfinite(outcomes) & (outcomes != 0)
    continuation = outcomes[keep] * signs[keep] > 0
    if np.unique(continuation).size < 2:
        return {}
    names, idx = np.unique(groups[keep], return_inverse=True)
    counts = np.zeros((len(names), 4))
    np.add.at(counts, (idx, phases[keep]), 1)
    centers = counts / counts.sum(axis=1, keepdims=True)
    centered = np.eye(4)[phases[keep]] - centers[idx]
    design = np.column_stack((np.eye(len(names))[idx], centered))
    model = LogisticRegression(fit_intercept=False, C=1, tol=1e-9, max_iter=300)
    model.fit(design, continuation)
    slopes = model.coef_[0, -4:]
    return {(name, phase): float(slopes[phase] - centers[g] @ slopes)
            for g, name in enumerate(names) if (counts[g] > 0).sum() > 1
            for phase in np.flatnonzero(counts[g])}


def forecast(market, vintages, h, anchor, start, end):
    if h not in (1, 5) or not 0 <= anchor <= start <= end < len(market):
        raise ValueError("Invalid forecast window")
    m = market.iloc[:end+1].reset_index(drop=True)
    times = pd.to_datetime(m.available_at, utc=True)
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Invalid origin chronology")
    states = trend_path.states(m, vintages)
    if not states.eligible.iloc[start:].all():
        raise ValueError("Ineligible origin")
    diag = build_features(m)
    forms, episodes, _ = geometry(m, diag)
    phase, counts, signs = child_phases(m, diag, forms)
    frame = states[["trend", "price"]].assign(form=forms)
    groups = frame.agg("/".join, axis=1).to_numpy()
    keys = frame.assign(volume=trend_path.SKIP, options=trend_path.SKIP).to_numpy()
    scale = states.atr_fraction.to_numpy() * np.sqrt(h)
    rows = []
    for fit in range(anchor + (start-anchor)//CADENCE*CADENCE, end+1, CADENCE):
        labels = matured_labels(m.iloc[:fit+1], h).to_numpy()
        train = np.flatnonzero(states.eligible.iloc[:fit+1] & np.isfinite(labels))[-WINDOW:]
        if len(train) != WINDOW or not np.isfinite(scale[train]).all():
            raise ValueError("Insufficient mature history")
        outcomes = labels[train]
        shifts = fit_shifts(groups[train], phase[train], signs[train], outcomes)
        book = trend_path.branch_distributions(keys[train], outcomes, scale[train])
        z = np.sort(np.log1p(outcomes)/scale[train])
        for i in range(max(start, fit), min(end+1, fit+CADENCE)):
            path = tuple(keys[i, :3])
            branch = next(path[:d] for d in range(3, -1, -1) if path[:d] in book)
            base, _, _, weights = book[branch]
            key = groups[i], phase[i]
            delta = -signs[i] * shifts.get(key, 0.)
            prob, _, quantiles = describe(z, tilt(z, weights, delta), scale[i])
            rows.append(dict(date=m.date.iat[i], available_at=m.available_at.iat[i],
                             fit_date=m.date.iat[fit], latest_label_at=m.available_at.iat[train[-1]+h],
                             trend=path[0], price=path[1], form=forms[i], episode=episodes[i],
                             child_phase=phase[i], completed_children=counts[i], parent_sign=signs[i],
                             supported=key in shifts, down_log_odds_shift=delta, parent_p_up=base,
                             p_up=prob, p_down=1-prob, q10_return=quantiles[0],
                             q50_return=quantiles[1], q90_return=quantiles[2]))
    return pd.DataFrame(rows)
