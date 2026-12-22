"""Describe loss severity and preceding trend in sealed distribution forecasts."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from experiments.distribution_study import PROJECT, read, verify, seal
from violet_nas_preview_gen.project import content_digest, digest, write_json

STUDY = PROJECT.artifacts / "studies/return-distribution-3060442787ff81d5"


def counts(frame):
    if frame.empty:
        return {"actual_down": 0, "correct_down": 0, "missed_down": 0, "recall": None}
    correct = int(frame.p_up.lt(.5).sum())
    return {"actual_down": len(frame), "correct_down": correct, "missed_down": len(frame)-correct,
            "recall": correct/len(frame)}


def summarize(frame):
    down = frame[frame.realized_return.lt(0)].copy()
    severity = -np.log1p(down.realized_return)/down.return_scale
    if not np.isfinite(severity).all() or not severity.gt(0).all():
        raise ValueError("Invalid loss magnitude or scale")
    groups = {"under_half":severity.lt(.5), "half_to_one":severity.ge(.5)&severity.lt(1),
              "one_or_more":severity.ge(1)}
    rows = {}
    for name, mask in groups.items():
        rows[name] = {"total":counts(down[mask]),
                      "past_20d_rising":counts(down[mask & down.trend_state.eq("rising")]),
                      "past_20d_falling":counts(down[mask & down.trend_state.eq("falling")])}
        if rows[name]["past_20d_rising"]["actual_down"]+rows[name]["past_20d_falling"]["actual_down"] != int(mask.sum()):
            raise ValueError("Unclassified prior trend")
    totals = counts(down)
    if any(sum(g["total"][key] for g in rows.values()) != totals[key]
           for key in ("actual_down","correct_down","missed_down")):
        raise ValueError("Severity groups do not reconcile")
    return {"all": totals, "groups": rows}


def run():
    phases = ("development", "comparison")
    spec = {"source": STUDY.name, "inputs": {}, "script": digest(Path(__file__)),
            "purpose":"Post-hoc attribution for signed_location only, no fitting or selection. "
                      "Original denominators and direction threshold. Observed magnitude is outcome data."}
    result = {}
    for phase in phases:
        verify(STUDY/phase)
        spec["inputs"][phase] = digest(STUDY/phase/"completion.json")
        result[phase] = {}
        for h in (1,5):
            frame = pd.read_parquet(STUDY/phase/f"h{h}/signed_location-scored.parquet")
            summary = summarize(frame)
            old = read(STUDY/phase/"summary.json")[str(h)]["signed_location"]["direction_diagnostics"]
            if any(old[k] != summary["all"][k] for k in ("correct_down","missed_down","actual_down")):
                raise ValueError("Published downside totals changed")
            result[phase][str(h)] = summary
    dest = PROJECT.artifacts/"diagnostics"/("distribution-misses-"+content_digest(spec)[:16])
    with PROJECT.lock("distribution-misses"):
        if dest.exists():
            verify(dest)
        else:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp)
                write_json(stage/"summary.json",result)
                write_json(stage/"inputs.json",spec)
                seal(stage)
                stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run())

