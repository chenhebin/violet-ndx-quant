"""Rebuild a sealed swing-low research forecast at one historical input cutoff."""
import argparse
import json
from pathlib import Path

import pandas as pd

from experiments import low_phase
from experiments.daily_structure.run import ROOT, read
from experiments.distribution_study import REFERENCE
from experiments.failed_high_study import PARENT
from experiments.v0_4.run import verify
from violet_nas_preview_gen.project import digest


def explain(study, when):
    stamp = pd.Timestamp(when)
    if stamp.tzinfo is None:
        raise ValueError("Supply a cutoff with an explicit time zone")
    verify(study,"registration.json")
    verify(study/"development")
    spec = read(study/"protocol.json")
    reference = REFERENCE/"protocol.json"
    parent = PARENT/"protocol.json"
    if (digest(reference) != spec["reference"] or digest(parent) != spec["parent"]
            or digest(low_phase.__file__) != spec["sources"]["low_phase.py"]):
        raise ValueError("Input or model differs from the registered study")
    source = read(reference)
    market_file = ROOT/source["market_path"]
    if digest(market_file) != source["market_sha256"]:
        raise ValueError("Changed daily market")
    market = pd.read_parquet(market_file)
    market = market.loc[pd.to_datetime(market.available_at,utc=True).le(stamp)].reset_index(drop=True)
    if market.empty or not source["development_start"] <= market.date.iat[-1] <= source["development_end"]:
        raise ValueError("The latest available session lies outside the registered development replay")
    idx = len(market)-1
    first = pd.Index(market.date).get_loc(source["development_start"])
    archive = ROOT/read(parent)["options_snapshot"]
    verify(archive)
    if digest(archive/"completion.json") != read(parent)["option_manifest"]:
        raise ValueError("Changed option vintages")
    vintages = pd.read_parquet(archive/"vintages.parquet")
    report = {}
    for h in (1,5):
        forecast = low_phase.forecast(market,vintages,h,first,idx,idx).iloc[0]
        saved = pd.read_parquet(study/"development"/f"h{h}/predictions.parquet",
                                filters=[("date","==",market.date.iat[-1])])
        if len(saved) != 1:
            raise ValueError("Missing archived forecast")
        pd.testing.assert_series_equal(forecast,saved.iloc[0],check_names=False,rtol=0,atol=2e-14)
        row = forecast.to_dict()
        report[str(h)] = {key:None if pd.isna(value) else value for key,value in row.items()}
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study",type=Path,required=True)
    cli.add_argument("--as-of",required=True)
    args = cli.parse_args()
    print(json.dumps(explain(args.study,args.as_of),indent=2,allow_nan=False))
