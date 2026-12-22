"""Audit two public NQ samples against the original frozen dates and contracts."""

import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from experiments.intraday.audit import (
    PRICES,
    aggregate_half_hours,
    normalize_minutes,
    session_audit,
)
from violet_nas_preview_gen.project import (
    Project,
    content_digest,
    digest,
    now,
    write_json,
)

REFERENCE = "9047167be2a04abab817e3d2a7fcbf7e"
PORTARA = (
    "https://portaradownloadersampledata.s3.amazonaws.com/1%20Minute/ENQ/ENQ2026M.txt"
)
FIRST_RATE = "https://frd001.s3.us-east-2.amazonaws.com/frd_sample_futures_NQ.zip"
PORTARA_CONTRACT = "CME_MINI:NQM2026"


def read_portara(path):
    df = pd.read_csv(path, dtype={"Date": str, "Time": str}).rename(columns=str.lower)
    local = pd.to_datetime(df.date + df.time.str.zfill(4), format="%Y%m%d%H%M")
    return normalize_minutes(
        df.assign(timestamp=local).drop(columns=["date", "time"]),
        "America/Chicago",
        PORTARA_CONTRACT,
    )


def read_firstrate(path):
    with ZipFile(path) as z:
        minute = pd.read_csv(z.open("NQ_1min_sample.csv"))
        daily = pd.read_csv(
            z.open("NQ_1day_sample.csv"), dtype={"timestamp": str}
        ).rename(columns={"timestamp": "date"})
        half_hours = pd.read_csv(z.open("NQ_30min_sample.csv"))
    minute = normalize_minutes(minute, "America/New_York")
    half_hours["start"] = (
        pd.to_datetime(half_hours.pop("timestamp"))
        .dt.tz_localize("America/New_York")
        .dt.tz_convert("UTC")
    )
    expected = half_hours.set_index("start").sort_index()[[*PRICES, "volume"]]
    recomputed = aggregate_half_hours(minute)[[*PRICES, "volume"]]
    same_times = expected.index.equals(recomputed.index)
    exact = same_times and (expected == recomputed).all(axis=None)
    return (
        minute,
        daily,
        {
            "recomputed": len(recomputed),
            "published": len(expected),
            "same_timestamps": bool(same_times),
            "all_ohlcv_equal": bool(exact),
        },
    )


def match_daily(daily, frozen):
    joined = daily.merge(
        frozen[["date", "contract", *PRICES, "volume"]],
        on="date",
        suffixes=("_sample", "_frozen"),
        validate="one_to_one",
    )
    return {
        "matched_dates": len(joined),
        "all_four_prices_match": int(
            pd.concat(
                [joined[f"{c}_sample"].eq(joined[f"{c}_frozen"]) for c in PRICES],
                axis=1,
            )
            .all(axis=1)
            .sum()
        ),
        "volume_matches": int(joined.volume_sample.eq(joined.volume_frozen).sum()),
        "scope": "Cross-provider aggregate comparison. The sample does not expose its underlying contract ID.",
    }, joined


def counts(audit, start, end):
    part = audit.loc[audit.date.between(start, end)]
    return {
        "origins": len(part),
        "with_any_minutes": int(part.minutes.gt(0).sum()),
        "matched_contract": int(part.same_contract_minutes.gt(0).sum()),
        "with_all_half_hours": int(
            (part.half_hours.eq(part.expected_half_hours) & part.minutes.gt(0)).sum()
        ),
        "eligible": int(part.status.eq("eligible").sum()),
    }


def run(project):
    reference = project.artifacts / "studies" / REFERENCE / "protocol.json"
    protocol = pd.read_json(reference, typ="series")
    market_file = project.root / protocol["market_path"]
    if digest(market_file) != protocol["market_sha256"]:
        raise ValueError("The frozen daily market changed")
    market = pd.read_parquet(market_file)
    sample_dir = project.data / "external" / "intraday-samples"
    inputs = {
        "portara": sample_dir / "portara-enq2026m-sample.txt",
        "firstrate": sample_dir / "firstrate-nq-sample.zip",
        "frozen_market": market_file,
        "reference_protocol": reference,
        "portara_reference_contract": project.data
        / "contracts/NQM2026/5c9f2e2c9ea14f318d37ae8308de2554/bars.parquet",
    }
    sources = {
        str(p.relative_to(project.root)): digest(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    fingerprints = {
        str(p.relative_to(project.root)): digest(p) for p in inputs.values()
    }
    identity = content_digest({"sources": sources, "inputs": fingerprints})
    target = project.artifacts / "diagnostics" / f"intraday-{identity[:16]}"
    with project.lock("intraday-samples"):
        if (target / "seal.json").exists():
            for filename, checksum in json.loads(
                (target / "seal.json").read_text()
            ).items():
                if digest(target / filename) != checksum:
                    raise ValueError("Sealed intraday audit changed")
            return target
        first_minute, first_daily, recomputed = read_firstrate(inputs["firstrate"])
        portara_minute = read_portara(inputs["portara"])
        analyses = {
            "portara": session_audit(market, portara_minute),
            "firstrate": session_audit(market, first_minute),
        }
        daily_check, daily_joined = match_daily(first_daily, market)
        contract_market = pd.read_parquet(inputs["portara_reference_contract"]).assign(
            contract=PORTARA_CONTRACT, valid_contract=True
        )
        same_contract_check = session_audit(contract_market, portara_minute)
        same_contract_check = same_contract_check.loc[same_contract_check.minutes.gt(0)]
        joined = same_contract_check.merge(
            contract_market[["date", "high", "low", "close"]], on="date"
        )
        joined["traded_extremes_within_daily"] = joined.traded_high.le(
            joined.high
        ) & joined.traded_low.ge(joined.low)
        periods = {
            "development": [protocol["development_start"], protocol["development_end"]],
            "comparison": [protocol["holdout_start"], protocol["holdout_end"]],
            "whole_snapshot": [market.date.iloc[0], market.date.iloc[-1]],
        }
        advertised = {
            "portara": "1999-06-21",
            "firstrate_continuous_not_individual_contracts": "2008-01-02",
            "databento": "2010-06-06",
        }
        date_eligible_counts = {
            name: {
                period: int((market.date.between(*days) & market.date.ge(start)).sum())
                for period, days in periods.items()
            }
            for name, start in advertised.items()
        }
        results = {
            "created_at": now(),
            "inputs": fingerprints,
            "sources": sources,
            "provider_dates": advertised,
            "date_overlap_only_not_verified_coverage": date_eligible_counts,
            "scope": "Instrument identity, chronology and source coverage. No outcomes or model fitting.",
            "eligible_for_prediction": False,
            "reason": "Neither public sample supplies both matching instrument identity and timely publication for complete historical sessions.",
            "portara": {
                "download": PORTARA,
                "minutes": len(portara_minute),
                "contract": PORTARA_CONTRACT,
                "frozen_sessions": {
                    period: counts(analyses["portara"], *days)
                    for period, days in periods.items()
                },
                "matched_daily_contract_sample_sessions": len(joined),
                "traded_extremes_within_daily_same_contract": int(
                    joined.traded_extremes_within_daily.sum()
                ),
            },
            "firstrate": {
                "download": FIRST_RATE,
                "minutes": len(first_minute),
                "reaggregation": recomputed,
                "frozen_sessions": {
                    period: counts(analyses["firstrate"], *days)
                    for period, days in periods.items()
                },
                "daily_price_crosscheck": daily_check,
            },
        }
        target.mkdir(parents=True, exist_ok=True)
        for name, table in analyses.items():
            table.to_parquet(target / f"{name}-sessions.parquet", index=False)
        joined.to_parquet(target / "portara-dated-crosscheck.parquet", index=False)
        daily_joined.to_parquet(
            target / "firstrate-daily-crosscheck.parquet", index=False
        )
        write_json(target / "summary.json", results)
        write_json(
            target / "seal.json", {p.name: digest(p) for p in sorted(target.iterdir())}
        )
        return target


if __name__ == "__main__":
    print(run(Project()))
