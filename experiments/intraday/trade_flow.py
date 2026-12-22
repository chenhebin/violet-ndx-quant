"""Measure classified trade volume and audit its availability at the frozen NQ origins."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.intraday.run import PRICES, REFERENCE, read_firstrate
from experiments.v0_4.run import seal, verify
from violet_nas_preview_gen.project import Project, content_digest, digest, write_json

SAMPLE_SHA = "0393ec579d453d016b5a838392349a0e6f21f3ddd211f3e7c24bb5c8cb63fc72"
COLUMNS = [*PRICES, "volume", "trade_count"]


def minute_flow(ticks, contract):
    if ticks.empty or not ticks.symbol.eq(contract).all() or not ticks.exchange.eq("CME").all():
        raise ValueError("Expected a single CME outright contract")
    stamps = ticks.ts
    if stamps.dt.tz is None or stamps.isna().any() or not stamps.is_monotonic_increasing:
        raise ValueError("Trade times must be ordered and timezone aware")
    if not np.isfinite(ticks.price).all() or ticks.price.le(0).any():
        raise ValueError("Invalid trade price")
    counts = ticks[["volume", "bid_sz", "ask_sz", "trade_count"]]
    if counts.isna().any(axis=None) or not all(pd.api.types.is_integer_dtype(t) for t in counts.dtypes):
        raise ValueError("Expected integer contract and trade counts")
    # Signed arithmetic prevents unsigned underflow when checking bad input.
    counts = counts.astype("int64")
    if counts.lt(0).any(axis=None) or counts.volume.lt(counts.bid_sz + counts.ask_sz).any():
        raise ValueError("Inconsistent classified volume")
    if counts.trade_count.le(0).any() or counts.volume.lt(counts.trade_count).any():
        raise ValueError("Invalid trade count")
    values = counts.assign(price=ticks.price, minute=stamps.dt.tz_convert("UTC").dt.floor("min"))
    groups = values.groupby("minute", sort=False)
    totals = groups[counts.columns].sum()
    totals["unknown"] = totals.volume - totals.bid_sz - totals.ask_sz
    return groups.price.ohlc().join(totals)


def reconcile(measured, reference, columns):
    if not measured.index.is_unique or not reference.index.is_unique:
        raise ValueError("Duplicate bar starts")
    reference = reference.sort_index()
    selected = reference.loc[measured.index.min():measured.index.max()]
    common = measured.index.intersection(selected.index)
    equal = measured.loc[common, columns].eq(selected.loc[common, columns])
    return dict(measured=len(measured), reference=len(selected), common=len(common),
                all_fields_match=int(equal.all(axis=1).sum()), match_per_field=equal.sum().to_dict())


def session_rows(minutes, market, start, end, published, contract):
    rows = []
    for bar in market.itertuples(index=False):
        opened = pd.Timestamp(bar.timestamp, unit="s", tz="UTC")
        closed = pd.Timestamp(bar.session_end)
        if opened >= end or closed <= start:
            continue
        selected = minutes[(minutes.index >= opened) & (minutes.index < closed)]
        totals = selected[["volume", "bid_sz", "ask_sz", "unknown"]].sum().astype(int)
        reasons = []
        if not bar.valid_contract or bar.contract != contract:
            reasons.append("contract_mismatch")
        if start > opened or end < closed:
            reasons.append("partial_session_window")
        if selected.empty:
            reasons.append("no_trades")
        if totals.volume != bar.volume:
            reasons.append("daily_volume_not_reconciled")
        if published > pd.Timestamp(bar.available_at):
            reasons.append("archive_published_after_cutoff")
        # This feed documents bid/ask-classified executions, not an exchange aggressor flag.
        reasons.append("exchange_aggressor_unverified")
        rows.append(dict(date=bar.date, contract=bar.contract, session_start=opened.isoformat(),
                         session_end=closed.isoformat(), forecast_cutoff=bar.available_at,
                         minutes=len(selected), **totals.to_dict(), frozen_volume=int(bar.volume),
                         bid_minus_ask_fraction=(totals.bid_sz-totals.ask_sz)/totals.volume
                         if totals.volume else None, rejected=reasons))
    return rows


def volume_proxy(reference, minutes):
    """Compare a same-window price-based proxy to classified executions, without future outcomes."""
    bars = reference.loc[(reference.index >= minutes.index.min()) &
                         (reference.index < minutes.index.max() + pd.Timedelta(minutes=1))]
    proxy = np.sign(bars.open - bars.close) * bars.volume
    measured = minutes.assign(classified=minutes.bid_sz-minutes.ask_sz)
    bucket = "30min"
    observed = measured.resample(bucket).agg(volume=("volume", "sum"), classified=("classified", "sum"),
                                              minutes=("volume", "size"))
    agg = bars.assign(proxy=proxy).resample(bucket).agg(volume=("volume", "sum"), proxy=("proxy", "sum"))
    joined = observed.join(agg.rename(columns={"volume": "volume_bars"}))
    # Include a block only if every one-minute OHLCV bar can be reconstructed from these 10s bars.
    grouped = bars.resample("min")
    minute_bars = pd.DataFrame({"open":grouped.open.first(), "high":grouped.high.max(),
                                "low":grouped.low.min(), "close":grouped.close.last(), "volume":grouped.volume.sum()})
    matches = measured[[*PRICES, "volume"]].eq(minute_bars.reindex(measured.index)[[*PRICES, "volume"]]).all(axis=1)
    usable = joined.minutes.eq(30) & matches.resample(bucket).sum().eq(30) & joined.volume.eq(joined.volume_bars)
    blocks = joined[usable].copy()
    blocks["observed_fraction"] = blocks.classified / blocks.volume
    blocks["proxy_fraction"] = blocks.proxy / blocks.volume
    return blocks


def run(project):
    source = project.data / "external/nq-trade-samples"
    sample = source / "2026-11-09.zip"
    short_bars = source / "2026-11-10s.parquet"
    independent = project.data / "external/intraday-samples/firstrate-nq-sample.zip"
    protocol = project.artifacts / "studies" / REFERENCE / "protocol.json"
    frozen = json.loads(protocol.read_text())
    market = project.root / frozen["market_path"]
    if digest(sample) != SAMPLE_SHA or digest(market) != frozen["market_sha256"]:
        raise ValueError("Changed reference or source archive")
    inputs = {str(p.relative_to(project.root)): digest(p)
              for p in (sample, short_bars, independent, market, protocol, Path(__file__).resolve(),
                        Path(__file__).with_name("run.py"), Path(__file__).with_name("audit.py"))}
    dest = project.artifacts / "diagnostics" / ("nq-trade-flow-" + content_digest(inputs)[:16])
    with project.lock("nq-trade-flow"):
        if dest.exists():
            verify(dest)
            return dest
        with ZipFile(sample) as bundle:
            prefix = "es-nq-tick-sample-2026-11-09/"
            manifest = json.loads(bundle.read(prefix + "manifest.json"))
            frames = {}
            for item in manifest["files"]:
                if item.get("symbol") == "NQ" and item["kind"] in {"ticks", "bars"}:
                    raw = bundle.read(prefix + item["name"])
                    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                        raise ValueError("Member checksum mismatch")
                    frames[item["kind"]] = pd.read_parquet(BytesIO(raw))
            contract = next(i["contract"] for i in manifest["files"] if i.get("symbol")=="NQ" and i["kind"]=="ticks")
        ticks = frames["ticks"]
        start, end, published = [pd.Timestamp(manifest[k]) for k in ("start_utc", "end_utc", "published_utc")]
        if (ticks.ts < start).any() or (ticks.ts >= end).any():
            raise ValueError("Records outside the documented archive window")
        minutes = minute_flow(ticks, contract)
        vendor = reconcile(minutes, frames["bars"].set_index("ts"), COLUMNS)
        if vendor["all_fields_match"] != len(minutes) or vendor["reference"] != len(minutes):
            raise ValueError("Cumulative tick and minute feed mismatch")
        first_rate, _, _ = read_firstrate(independent)
        other = reconcile(minutes, first_rate.set_index("start"), [*PRICES,"volume"])
        if contract != "NQZ6":
            raise ValueError("Unexpected reference contract")
        sessions = session_rows(minutes, pd.read_parquet(market), start, end, published, "CME_MINI:NQZ2026")
        proxy = volume_proxy(pd.read_parquet(short_bars).set_index("ts"), minutes)
        differences = proxy.proxy_fraction-proxy.observed_fraction
        result = dict(inputs=inputs, tick_rows=len(ticks), utc_window=[start.isoformat(),end.isoformat()],
                      published=published.isoformat(), totals=minutes[["volume","bid_sz","ask_sz","unknown"]].sum().to_dict(),
                      vendor_minutes=vendor, independent_minutes=other, sessions=sessions,
                      proxy=dict(blocks=len(proxy), same_sign=int((np.sign(proxy.proxy_fraction)==np.sign(proxy.observed_fraction)).sum()),
                                 absolute_mean_error=float(differences.abs().mean()) if len(proxy) else None,
                                 absolute_mean_observed=float(proxy.observed_fraction.abs().mean()) if len(proxy) else None))
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp)/"audit"
            write_json(stage/"summary.json",result)
            proxy.to_csv(stage/"proxy-30min.csv",index_label="start_utc")
            seal(stage)
            stage.rename(dest)
    return dest


if __name__ == "__main__":
    print(run(Project()))
