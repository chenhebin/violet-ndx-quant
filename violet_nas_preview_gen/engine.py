"""Shared causal model lifecycle for replay and daily prediction."""

from dataclasses import asdict
import json
import uuid

import joblib
import pandas as pd

from .calibration import AdaptiveConformalInterval, parse_avail_ns
from .features import matured_labels
from .models import fit_bundle, forecast
from .project import code_digest, content_digest, digest, frame_digest, now, write_json


class ForecastEngine:
    def __init__(self, config, horizon, intervals=True):
        self.config, self.horizon, self.intervals = config, horizon, intervals
        self.market_rows, self.feature_rows = [], []
        self.bundle, self.next_fit = None, 0
        self.aci = (
            AdaptiveConformalInterval.for_horizon(horizon, alpha=0.20, mode="symmetric")
            if (intervals and config.estimator == "nq_calibrated")
            else None
        )
        self.last_response = None

    def warmup(self, market_rows, feature_rows):
        if len(market_rows) != len(feature_rows):
            raise ValueError("Warmup market and features must align")
        if self.market_rows or self.bundle is not None:
            raise ValueError("Engine has already started")
        self.market_rows, self.feature_rows = list(market_rows), list(feature_rows)

    def step(self, bar, feature):
        if self.market_rows and bar["date"] <= self.market_rows[-1]["date"]:
            raise ValueError("Engine observations must have strictly increasing dates")
        self.market_rows.append(bar)
        self.feature_rows.append(feature)
        if not feature.get("eligible", False):
            return {"status": "ineligible", "date": bar["date"]}
        market_df = None
        if self.bundle is None or len(self.market_rows) >= self.next_fit:
            market_df = pd.DataFrame(self.market_rows)
            try:
                self.bundle = fit_bundle(market_df, pd.DataFrame(self.feature_rows),
                                         self.horizon, self.config, self.intervals)
            except ValueError as error:
                if "Insufficient" not in str(error) and "Too few" not in str(error):
                    raise
                return {"status": "insufficient_history", "date": bar["date"]}
            self.next_fit = len(self.market_rows) + self.config.retrain_sessions
        if self.aci is not None:
            if market_df is None:
                market_df = pd.DataFrame(self.market_rows)
            cur_idx = len(self.market_rows) - 1
            avail_ns = parse_avail_ns(market_df["available_at"]) if "available_at" in market_df.columns else None
            realized = matured_labels(market_df, self.horizon).to_numpy(dtype=float)
            self.aci.update_matured(cur_idx, realized, self.horizon, avail_ns=avail_ns)
        prediction = forecast(self.bundle, bar, feature, aci=self.aci)
        if self.aci is not None and "q10_return" in prediction and "q90_return" in prediction:
            self.aci.record_prediction(len(self.market_rows) - 1, prediction["q10_return"], prediction["q90_return"])
        self.last_response = {"status": "predicted", "prediction": prediction}
        return self.last_response


def default_start(config):
    # Same warmup and maximum label boundary used by study registration.
    return 252 + config.training_sessions + config.calibration_sessions + 10


def scheduled_forecast(project, market, features, config, horizon, start, selection_sha256=None):
    """Restore a verified past state or rebuild from the fixed schedule origin.

    The caller holds the project forecast lock. Cache failure raises rather than
    silently trusting a changed model. Older as-of requests rebuild past-only.
    """
    if len(market) != len(features) or not market.index.equals(features.index):
        raise ValueError("Market and feature dates/order must align")
    if not 0 <= start < len(market):
        raise ValueError("Insufficient history for the forecast schedule")
    request = {"config": asdict(config), "horizon": horizon, "intervals": True,
               "schedule_start": market.date.iloc[start], "code_sha256": code_digest(),
               "selection_sha256": selection_sha256}
    key = content_digest(request)
    directory = project.artifacts / "forecast-states" / key
    pointer = directory / "latest.json"
    engine = None
    if pointer.exists():
        manifest = json.loads(pointer.read_text())
        if manifest["request"] != request:
            raise ValueError("Forecast state request changed")
        model_path = directory / manifest["file"]
        if digest(model_path) != manifest["sha256"]:
            raise ValueError("Forecast state checksum mismatch")
        count = manifest["rows"]
        if count <= len(market) and manifest["market_sha256"] == frame_digest(market.iloc[:count]) \
                and manifest["features_sha256"] == frame_digest(features.iloc[:count]):
            engine = joblib.load(model_path)
    restored = engine is not None
    if engine is None:
        engine = ForecastEngine(config, horizon, True)
        engine.warmup(market.iloc[:start].to_dict("records"), features.iloc[:start].to_dict("records"))
    response = None
    for index in range(len(engine.market_rows), len(market)):
        response = engine.step(market.iloc[index].to_dict(), features.iloc[index].to_dict())
    if response is None and engine.bundle is not None and bool(features.eligible.iloc[-1]):
        if getattr(engine, "last_response", None) is not None and len(engine.market_rows) == len(market):
            response = engine.last_response
        else:
            response = {"status": "predicted", "prediction": forecast(
                engine.bundle, market.iloc[-1].to_dict(), features.iloc[-1].to_dict(),
                aci=getattr(engine, "aci", None),
            )}
    if response is None or response["status"] != "predicted":
        raise ValueError("Insufficient eligible history at requested forecast date")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{uuid.uuid4().hex}.joblib"
    joblib.dump(engine, destination, compress=3)
    manifest = {"created_at": now(), "request": request, "file": destination.name,
                "sha256": digest(destination), "rows": len(market), "restored": restored,
                "market_sha256": frame_digest(market), "features_sha256": frame_digest(features),
                "fit_date": engine.bundle.fit_date, "next_fit_index": engine.next_fit - 1}
    write_json(destination.with_suffix(".json"), manifest)
    write_json(pointer, manifest)
    return engine.bundle, response["prediction"], manifest
