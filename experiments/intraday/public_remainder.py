"""Audit public NQ sample coverage and run a paired, cutoff-aware intraday comparison."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from experiments.daily_structure.run import PROJECT, ROOT, read, verify_inputs
from experiments.distribution_study import REFERENCE
from experiments.intraday import matched_remainder as model
from experiments.intraday.trade_flow import SAMPLE_SHA
from experiments.remainder_signal_study import OLD as ENDPOINT_OLD
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import content_digest, digest, now, write_json

BASELINE = PROJECT.artifacts/"studies/remainder-signals-9c2a82a1ff0c2338"
PUBLIC = PROJECT.data/"external/nq-intraday-public"
HF = PUBLIC/"hugging-face-sample"
PARQUET = HF/"data/minute/part-00000.parquet"
FREE_TICKS = PROJECT.data/"external/nq-trade-samples/2026-11-09.zip"
PHASES = {"development":"development","comparison":"holdout"}


def public_audit(requests):
    manifest = read(HF/"metadata.json")
    reported = manifest["frequencies"]["minute"]["parquetShards"][0]["sha256"]
    if digest(PARQUET) != reported or digest(FREE_TICKS) != SAMPLE_SHA:
        raise ValueError("Public sample checksum mismatch")
    bars = pd.read_parquet(PARQUET,filters=[("contract_name","==","E-mini Nasdaq-100 Futures")])
    counts = bars.groupby("contract_code").size().astype(int).to_dict()
    # Milliseconds interpreted as UTC only to enumerate possible overlaps.
    bars["hypothetical_utc"] = pd.to_datetime(bars.timestamp,unit="ms",utc=True)
    indexed = bars.sort_values("hypothetical_utc").set_index("hypothetical_utc")
    rows = []
    for row in requests.itertuples(index=False):
        left,right = indexed.index.searchsorted([row.start,row.end])
        view = indexed.iloc[left:right]
        same = view[view.contract_code.isin(model.symbol_aliases(row.contract))]
        rows.append(dict(date=row.date,phase=row.phase,source="huggingface_minutes",contract=row.contract,
                         matching_minutes=same.index.nunique(),timestamp_admitted=False,
                         rejection="timezone_and_historical_receipt_undocumented"))
    with ZipFile(FREE_TICKS) as zipped:
        base = "es-nq-tick-sample-2026-11-09/"
        sample = json.loads(zipped.read(base+"manifest.json"))
        item = next(x for x in sample["files"] if x.get("symbol") == "NQ" and x["kind"] == "ticks")
        data = zipped.read(base+item["name"])
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("NQ tick member checksum mismatch")
        ticks = pd.read_parquet(BytesIO(data),columns=["ts","price","symbol"])
    chosen = requests.loc[requests.date.eq("2026-11-09")].iloc[0]
    actual = ticks[ticks.ts.ge(chosen.start) & ticks.ts.lt(chosen.end)
                   & ticks.symbol.isin(model.symbol_aliases(chosen.contract))]
    published = pd.Timestamp(sample["published_utc"])
    rows.append(dict(date=chosen.date,phase=chosen.phase,source="historical_futures_data_ticks",
                     contract=chosen.contract,matching_minutes=actual.ts.dt.floor("min").nunique(),
                     timestamp_admitted=False,rejection="public_archive_published_after_cutoff",
                     latest_vendor_capture=actual.ts.max(), archive_published=published))
    rows.append(dict(date="2026-08-24",phase="comparison",source="ticksstart_mbo_excerpt",
                     contract="CME_MINI:NQU2026",matching_minutes=0,timestamp_admitted=False,
                     rejection="preview_is_from_open_outside_registered_hour"))
    rows = pd.DataFrame(rows)
    counts_by_phase = {
        phase: dict(possible_utc_overlap=int((g.matching_minutes>0).sum()),
                    possible_utc_complete_hours=int(g.matching_minutes.eq(60).sum()))
        for phase,g in rows[rows.source.eq("huggingface_minutes")].groupby("phase")
    }
    return rows,dict(minute_rows=len(bars),by_contract=counts,possible_overlaps=counts_by_phase,
                     public_sample_rows=len(ticks),raw_sample_features_rows=len(actual),
                     raw_complete_hour_minutes=int(actual.ts.dt.floor("min").nunique()),
                     latest_vendor_capture=actual.ts.max().isoformat(), raw_archive_published=published.isoformat(),
                     raw_cutoff=chosen.cutoff.isoformat(),
                     public_request_results=read(PUBLIC/"provider-samples/download.json"))


def baseline_inputs(market, source, target):
    """Use the archived probabilities and independently verify the original labels."""
    labels = market[["date","available_at"]].copy()
    labels["label_available_at"] = market.available_at.shift(-5)
    labels["verified_target"] = market.date.shift(-5)
    horizon = 5 if target == "endpoint" else 4
    future = market.index_close.shift(-horizon)
    result = (future/market.index_close-1).where(market.segment.eq(market.segment.shift(-horizon)))
    labels["expected_return"] = result if target == "endpoint" else result.shift(-1)
    arms = []
    for phase,key in PHASES.items():
        prior = pd.read_parquet(BASELINE/phase/f"{target}-scored.parquet")
        prior = prior.loc[prior.arm.eq("compact_logit")]
        columns = ["date","available_at","p_up","realized_return","observed_target"]
        joined = prior[columns].merge(labels,on=["date","available_at"],validate="one_to_one")
        dates = market.loc[market.date.between(source[key+"_start"],source[key+"_end"]),"date"]
        if joined.date.tolist()!=dates.tolist() or not joined.observed_target.eq(joined.verified_target).all():
            raise ValueError("Baseline date or maturity changed")
        pd.testing.assert_series_equal(joined.expected_return,joined.realized_return,check_names=False)
        arms.append(joined.drop(columns="expected_return").assign(phase=phase))
    return pd.concat(arms,ignore_index=True)


def run(trade_file=None):
    source = verify_inputs(REFERENCE)
    files = [ROOT/source["market_path"], Path(__file__), Path(model.__file__), PARQUET, HF/"metadata.json",
             FREE_TICKS, PUBLIC/"provider-samples/download.json", PUBLIC/"provider-samples/ticksstart.html",
             *(BASELINE/p/"completion.json" for p in PHASES), ENDPOINT_OLD/"development/completion.json"]
    if trade_file is not None:
        trade_file = trade_file.resolve()
        if not trade_file.is_relative_to(PROJECT.data.resolve()):
            raise ValueError("Trades export must be stored in the project's data directory")
        files.append(trade_file)
    for phase in PHASES:
        verify(BASELINE/phase)
    spec = dict(files={str(p.relative_to(ROOT)):digest(p) for p in files}, arm="compact_logit",
                source_mode="public_samples" if trade_file is None else "databento_glbx_mdp3_vendor_capture",
                evaluated_at_cutoff=True,
                rule="NY 15:00–16:00, frozen contract and cutoff, 60 complete traded minutes. "
                     "Public archival evidence and independent vendor capture have distinct admission rules. "
                     "Strict chronological offset logit uses only mature admitted histories, separately for "
                     "the original four-session remainder and five-session endpoint. Preserve dates, labels, "
                     "coverage, and direction threshold. Require a fitted overlay to report an after score.")
    output = PROJECT.artifacts/"studies"/("intraday-remainder-"+content_digest(spec)[:16])
    with PROJECT.lock("intraday-remainder"):
        if output.exists():
            verify(output)
            return output
        market = pd.read_parquet(ROOT/source["market_path"])
        windows = model.session_requests(market)
        all_dates = pd.concat([
            market.loc[market.date.between(source[key+"_start"],source[key+"_end"]),["date","contract"]]
                  .assign(phase=phase)
            for phase,key in PHASES.items()
        ],ignore_index=True)
        requests = all_dates.merge(windows,on=["date","contract"],how="inner",validate="one_to_one")
        evidence, coverage = public_audit(requests)
        audit = None
        start = pd.DataFrame({"date":pd.Series(dtype="str"), **{key:pd.Series(dtype=float) for key in model.FEATURES}})
        if trade_file is not None:
            raw = pd.read_parquet(trade_file) if trade_file.suffix == ".parquet" else pd.read_csv(trade_file)
            audit = model.audit_trades(requests,market,model.normalize_trades(raw))
            start = audit.loc[audit.admitted].reindex(columns=["date", *model.FEATURES])
        scores, frames = {}, {}
        for target in ("remainder","endpoint"):
            replay = model.replay(baseline_inputs(market,source,target),start)
            frames[target] = replay
            scores[target] = {phase:model.compare_replay(data.reset_index(drop=True))
                              for phase,data in replay.groupby("phase")}
        by_phase = {phase:int(g.receive_capture_supported.sum()) for phase,g in requests.groupby("phase")}
        info = dict(at=now(),source=coverage,post_capture_requestable=by_phase,
                    market_origins=all_dates.groupby("phase").size().to_dict(),
                    before_after=scores)
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp)/"results"
            write_json(stage/"protocol.json",spec)
            write_json(stage/"results.json",info)
            requests.to_csv(stage/"request-windows.csv",index=False)
            evidence.to_parquet(stage/"public-sample-audit.parquet",index=False)
            if audit is not None:
                audit.to_parquet(stage/"trade-audit.parquet",index=False)
            for target,frame in frames.items():
                frame.to_parquet(stage/f"{target}-paired.parquet",index=False)
            seal(stage)
            stage.rename(output)
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades",type=Path,help="Project-local Databento GLBX.MDP3 outright trades CSV or Parquet")
    print(run(parser.parse_args().trades))
