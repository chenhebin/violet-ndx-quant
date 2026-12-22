"""Audit simultaneous NQ nearby and next-quarter bars from the frozen contract snapshot."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, read, verify_inputs
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, write_json

REFERENCE = PROJECT.artifacts / "studies/9047167be2a04abab817e3d2a7fcbf7e"


def next_symbol(near):
    prefix, code, year = near[:-5], near[-5], int(near[-4:])
    codes = "HMUZ"
    return f"{prefix}{codes[(codes.index(code)+1)%4]}{year+int(code=='Z')}"


def align(market, bars):
    fields = ["date", "symbol", "available_at", "complete", "close", "volume"]
    pair = market[["date", "contract", "close", "available_at", "valid_contract", "roll"]].copy()
    pair["next_contract"] = pair.contract.map(next_symbol, na_action="ignore")
    for name, symbol in (("near", "contract"), ("far", "next_contract")):
        quotes = bars[fields].rename(columns={col: name+"_"+col for col in fields if col not in ("date", "symbol")})
        quotes = quotes.rename(columns={"symbol": symbol})
        pair = pair.merge(quotes, how="left", on=["date", symbol], validate="one_to_one")
    cutoff = pd.to_datetime(pair.available_at, utc=True)
    usable = pair.valid_contract & pair.close.eq(pair.near_close)
    for leg in ("near", "far"):
        usable &= (pair[leg+"_complete"].eq(True) & pair[leg+"_close"].gt(0)
                   & pd.to_datetime(pair[leg+"_available_at"], utc=True).le(cutoff))
    pair["complete_on_time"] = usable
    pair["both_traded"] = usable & pair.near_volume.gt(0) & pair.far_volume.gt(0)
    pair["log_spread"] = np.log(pair.far_close/pair.near_close).where(pair.both_traded)
    return pair


def run():
    source = verify_inputs(REFERENCE)
    market_file = ROOT / source["market_path"]
    manifest = market_file.parent / "manifest.json"
    inputs = read(manifest)["inputs"]["contracts"]
    spec = {"market_sha256": source["market_sha256"], "contracts_manifest_sha256": digest(manifest),
            "script_sha256": digest(Path(__file__)), "purpose": "Availability audit only, original retrospective vintages."}
    dest = PROJECT.artifacts / "diagnostics" / ("calendar-spread-" + content_digest(spec)[:16])
    with PROJECT.lock("calendar-spread-audit"):
        if dest.exists():
            verify(dest)
            return dest
        frames = []
        for item in inputs:
            path = ROOT / item["path"]
            if digest(path) != item["sha256"]:
                raise ValueError("Dated contract changed")
            frames.append(pd.read_parquet(path))
        pair = align(pd.read_parquet(market_file), pd.concat(frames, ignore_index=True))
        result = {}
        for phase in ("development", "holdout"):
            rows = pair[pair.date.between(source[phase+"_start"], source[phase+"_end"])]
            result[phase] = {"origins": len(rows), "complete_on_time": int(rows.complete_on_time.sum()),
                             "both_traded": int(rows.both_traded.sum()), "rolls": int(rows.roll.sum()),
                             "traded_on_roll": int((rows.both_traded & rows.roll).sum()),
                             "far_zero_volume": int(rows.far_volume.eq(0).sum()),
                             "missing_far_bar": int(rows.far_close.isna().sum())}
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)
            pair.to_parquet(stage/"pairs.parquet", index=False)
            write_json(stage/"summary.json", {**spec, "contracts":len(inputs), "coverage":result})
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run())

