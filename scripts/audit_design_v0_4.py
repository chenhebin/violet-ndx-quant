"""Read-only evidence for the next design; no model fitting or experiment mutation."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from violet_nas_preview_gen.project import Project, digest, write_json

project = Project()
study = project.artifacts / "studies/4a48775dac954dabbac4fc7d3dac0acd"
protocol = json.loads((study / "protocol.json").read_text())
market_path = project.root / protocol["market_path"]
assert digest(market_path) == protocol["market_sha256"]
market = pd.read_parquet(market_path)
summary = json.loads((study / "comparison-summary.json").read_text())
index = {day: i for i, day in enumerate(market.date)}
result = {
    "scope": "read_only_existing_evidence_not_new_validation",
    "market_sha256": digest(market_path),
    "rows": len(market),
    "dates_unique": bool(market.date.is_unique),
    "valid_contracts": int(market.valid_contract.sum()),
    "segments": int(market.segment.nunique()),
    "close_outside_high_low": int(
        ((market.close < market.low) | (market.close > market.high)).sum()
    ),
    "missing_volume": int(market.volume.isna().sum()),
    "nonpositive_volume": int((market.volume <= 0).sum()),
    "horizons": {},
}
for h, entry in summary.items():
    m = entry["roles"]["after"]
    frame = pd.read_parquet(study / "comparison" / m["artifact"] / "scored.parquet")
    fits = frame.drop_duplicates("model_id")
    age = [index[r.fit_date] - index[r.training_end] for r in fits.itertuples()]
    usable = frame.realized_return.notna() & frame.realized_return.ne(0)
    y = frame.loc[usable, "realized_return"] > 0
    p = frame.loc[usable, "p_up"]
    score_diagnostics = []
    for model_id, group in frame.loc[usable].groupby("model_id", sort=False):
        if group.realized_return.gt(0).nunique() < 2:
            continue
        from sklearn.metrics import roc_auc_score

        score_diagnostics.append(
            {
                "fit_date": group.fit_date.iloc[0],
                "n": len(group),
                "raw_auc": float(
                    roc_auc_score(group.realized_return > 0, group.raw_p_up)
                ),
                "cal_auc": float(roc_auc_score(group.realized_return > 0, group.p_up)),
                "slope": float(group.calibration_slope.iloc[0]),
            }
        )
    pivots = frame.drop_duplicates(["diag_s1_pivot_date", "diag_s1_confirmed_date"])
    result["horizons"][h] = {
        "training_end_age_sessions_at_fit_quantiles": np.quantile(
            age, [0, 0.5, 1]
        ).tolist(),
        "fits": len(fits),
        "negative_calibration_slope_fits": int((fits.calibration_slope < 0).sum()),
        "calibration_slope_quantiles": fits.calibration_slope.quantile(
            [0, 0.5, 1]
        ).tolist(),
        "mean_predicted_up": float(p.mean()),
        "actual_up_frequency": float(y.mean()),
        "mean_recent_up_prior": float(frame.recent_up_frequency.mean()),
        "last_observed_pivot_lag_median": float(
            pivots.diag_s1_confirmation_lag.median()
        ),
        "within_fit_aucs_descriptive_small_samples": score_diagnostics,
    }
output = project.artifacts / "diagnostics/design-audit-v0.4.json"
if output.exists():
    assert json.loads(output.read_text()) == result
else:
    write_json(output, result)
print(
    json.dumps({k: v for k, v in result.items() if k != "horizons"}, ensure_ascii=False)
)
for h, v in result["horizons"].items():
    print(
        h,
        json.dumps(
            {
                k: w
                for k, w in v.items()
                if k != "within_fit_aucs_descriptive_small_samples"
            },
            ensure_ascii=False,
        ),
    )
