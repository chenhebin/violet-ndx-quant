"""Audit CME trade capture times and fit an intraday update of frozen daily odds."""
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from experiments.endpoint_model import ALPHA
from experiments.daily_structure.model import WINDOW
from experiments.endpoint_study import diagnostics
from violet_nas_preview_gen.optimization import paired_uncertainty

FEATURES = ("hour_return", "last_half_change", "path_efficiency")
RAW_SYMBOL = re.compile(r"NQ[HMUZ]\d{1,4}")
DATED_CONTRACT = re.compile(r"CME_MINI:(NQ[HMUZ])(\d{4})")
FIRST_CAPTURE = "2017-05-22"


def symbol_aliases(contract):
    match = DATED_CONTRACT.fullmatch(str(contract))
    if not match:
        return ()
    code, year = match.groups()
    return code+year[-1], code+year[-2:], code+year


def window_for(date):
    """Hold the same local hour across daylight-saving transitions."""
    end = pd.Timestamp(date+" 16:00", tz="America/New_York").tz_convert("UTC")
    return end-pd.Timedelta(hours=1), end


def session_requests(market):
    rows = []
    for bar in market.itertuples(index=False):
        if not bar.valid_contract:
            continue
        aliases = symbol_aliases(bar.contract)
        if not aliases:
            continue
        left, right = window_for(bar.date)
        open_time = pd.Timestamp(bar.timestamp, unit="s", tz="UTC")
        close = pd.Timestamp(bar.session_end)
        cutoff = pd.Timestamp(bar.available_at)
        if open_time <= left < right <= close <= cutoff:
            rows.append(dict(date=bar.date,contract=bar.contract,raw_symbol=aliases[0],
                             start=left,end=right,cutoff=cutoff,receive_request_end=cutoff,
                             receive_capture_supported=bar.date >= FIRST_CAPTURE))
    return pd.DataFrame(rows)


def utc_records(values):
    if isinstance(values.dtype,pd.DatetimeTZDtype):
        return values.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    if pd.api.types.is_integer_dtype(values):
        return pd.to_datetime(values,unit="ns",utc=True)
    text = values.astype("string")
    return pd.to_datetime(text.where(text.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$",na=False)),
                          format="ISO8601",utc=True,errors="coerce").astype("datetime64[ns, UTC]")


def normalize_trades(raw):
    """Read a Databento GLBX.MDP3 trades export with native symbology and display prices."""
    required = {"ts_event","ts_recv","price","size","symbol","instrument_id","publisher_id","flags","rtype"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing trade fields {sorted(required-set(raw.columns))}")
    trades = raw.loc[raw.symbol.astype("string").str.fullmatch(RAW_SYMBOL,na=False)].copy()
    trades["ts_event"] = utc_records(trades.ts_event)
    trades["ts_recv"] = utc_records(trades.ts_recv)
    if trades.ts_event.isna().any():
        raise ValueError("Every NQ trade must have a UTC event timestamp")
    for col in ("price","size","flags","rtype","publisher_id","instrument_id"):
        trades[col] = pd.to_numeric(trades[col],errors="raise")
        if not np.isfinite(trades[col]).all():
            raise ValueError(f"Missing or invalid {col}")
    if (trades.price.le(0).any() or trades["size"].le(0).any()
            or not np.equal(trades.price*4,np.rint(trades.price*4)).all()
            or not np.equal(trades["size"],np.rint(trades["size"])).all()
            or not trades["flags"].between(0,255).all()
            or not np.equal(trades["flags"],np.rint(trades["flags"])).all()
            or not trades.rtype.eq(0).all() or not trades.publisher_id.eq(1).all()):
        raise ValueError("Expected CME outright trades, native size and display price")
    return trades.sort_values("ts_event",kind="stable").reset_index(drop=True)


def summarize_hour(ticks):
    prices = ticks.set_index("ts_event").price.resample("min").agg(["first","last"])
    prices = prices.dropna()
    if len(prices) != 60:
        return dict(minutes=len(prices))
    origin = np.log(prices["first"].iat[0])
    middle = np.log(prices["last"].iat[29])
    end = np.log(prices["last"].iat[-1])
    path = np.abs(np.diff(np.r_[origin, np.log(prices["last"])])).sum()
    return dict(minutes=60,hour_return=end-origin,last_half_change=(end-middle)-(middle-origin),
                path_efficiency=(end-origin)/path if path else 0.)


def audit_trades(requests, market, trades):
    prices = market.set_index("date")[["low","high"]]
    indexed = pd.DatetimeIndex(trades.ts_event)
    output = []
    for bar in requests.itertuples(index=False):
        a,b = indexed.searchsorted([bar.start,bar.end])
        candidates = trades.iloc[a:b]
        matched = candidates[candidates.symbol.isin(symbol_aliases(bar.contract))]
        row = dict(date=bar.date,contract=bar.contract,cutoff=bar.cutoff,
                   trade_rows=len(matched),admitted=False,status="no_same_contract_trades")
        if not matched.empty:
            flags = matched["flags"].to_numpy(dtype=np.int64)
            timely = (matched.ts_recv.notna() & matched.ts_recv.le(bar.cutoff)
                      & ((flags & 8) == 0) & matched.ts_recv.ge(matched.ts_event))
            bounds = prices.loc[bar.date]
            if not bar.receive_capture_supported or not timely.all():
                row["status"] = "unverified_or_late_receipt"
            elif matched.instrument_id.nunique() != 1 or matched.symbol.nunique() != 1:
                row["status"] = "ambiguous_instrument"
            elif not matched.price.between(bounds.low,bounds.high).all():
                row["status"] = "outside_frozen_contract_range"
            else:
                row.update(summarize_hour(matched))
                row["admitted"] = row["minutes"] == 60
                row["status"] = "admitted_vendor_capture" if row["admitted"] else "incomplete_hour"
                row["latest_capture"] = matched.ts_recv.max()
        output.append(row)
    return pd.DataFrame(output)


def correction(train_x, train_p, is_up, query_x, query_p):
    """Leave the old log odds in place and estimate only an intraday increment."""
    mean, scale = train_x.mean(0), train_x.std(0)
    scale = np.where(scale>0,scale,1.)
    x = (train_x-mean)/scale
    z = logit(np.clip(train_p,1e-9,1-1e-9))

    def loss(beta):
        linear = z+x@beta
        delta = expit(linear)-is_up
        return (np.sum(np.logaddexp(0,linear)-is_up*linear)+.5*ALPHA*(beta@beta),
                x.T@delta+ALPHA*beta)

    fit = minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Intraday odds fit failed: {fit.message}")
    query = logit(np.clip(query_p,1e-9,1-1e-9))
    return expit(query+((query_x-mean)/scale)@fit.x)


def replay(ledger, features):
    # Use only the sessions admitted by the source audit, never the research outcomes of a query.
    data = ledger.merge(features[["date", *FEATURES]],on="date",how="left",validate="one_to_one")
    x = data.loc[:,FEATURES].to_numpy(float)
    keep = np.isfinite(x).all(axis=1)
    mature = pd.to_datetime(data.label_available_at,utc=True)
    cutoff = pd.to_datetime(data.available_at,utc=True)
    if (not data.date.is_monotonic_increasing or not cutoff.is_unique or not cutoff.is_monotonic_increasing
            or not mature.gt(cutoff).all()):
        raise ValueError("Unordered origins or invalid label availability")
    truth = data.realized_return.to_numpy(float)
    p = data.p_up.to_numpy(float)
    result = p.copy()
    trained = np.zeros(len(data),dtype=int)
    applied = np.zeros(len(data),dtype=bool)
    for i in np.flatnonzero(keep):
        history = np.flatnonzero(keep & (mature <= cutoff.iat[i]) & (np.arange(len(data)) < i)
                                 & np.isfinite(truth) & (truth != 0))[-WINDOW:]
        y = truth[history]>0
        trained[i] = len(y)
        if len(y) <= len(FEATURES) or np.unique(y).size < 2:
            continue
        result[i] = correction(x[history],p[history],y,x[i:i+1],p[i:i+1])[0]
        applied[i] = True
    return data.assign(p_before=p,p_up=result,p_down=1-result,has_intraday=keep,
                       intraday_train_rows=trained,applied=applied)


def compare_replay(records):
    baseline = records.assign(p_up=records.p_before)
    matched = records.applied
    summary = dict(origins=len(records),admitted=int(records.has_intraday.sum()),applied=int(matched.sum()),
                   before_full=diagnostics(baseline))
    if matched.any():
        summary.update(status="scored",before_matched=diagnostics(baseline[matched]),after_matched=diagnostics(records[matched]),
                       after_full=diagnostics(records), paired_full=paired_uncertainty(records,baseline))
    else:
        summary.update(status="insufficient_intraday_evidence",before_matched=None,after_matched=None,
                       after_full=None,paired_full=None)
    return summary
