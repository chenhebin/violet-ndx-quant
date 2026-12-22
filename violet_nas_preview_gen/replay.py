"""A separate prediction process receives one past-only observation at a time."""

from dataclasses import asdict
import multiprocessing as mp
import traceback

import pandas as pd

from .models import ModelConfig
from .engine import ForecastEngine


def prediction_worker(connection, config_dict, horizon, intervals):
    config = ModelConfig(**config_dict)
    engine = ForecastEngine(config, horizon, intervals)
    try:
        while True:
            message = connection.recv()
            if message[0] == "stop":
                return
            if message[0] == "warmup":
                engine.warmup(message[1], message[2])
                connection.send({"status": "ready"})
                continue
            _, bar, feature = message
            connection.send(engine.step(bar, feature))
    except EOFError:
        return
    except Exception:
        connection.send({"status": "error", "traceback": traceback.format_exc()})
    finally:
        connection.close()


def replay(market, features, config, horizon, start, end, intervals=True, on_prediction=None):
    if not 0 <= start <= end < len(market):
        raise ValueError("Invalid replay boundaries")
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=prediction_worker, args=(child, asdict(config), horizon, intervals))
    process.start()
    child.close()
    predictions, skipped = [], []

    def receive():
        if not parent.poll(300):
            raise TimeoutError("Prediction worker did not respond")
        response = parent.recv()
        if response.get("status") == "error":
            raise RuntimeError(response["traceback"])
        return response

    try:
        parent.send(("warmup", market.iloc[:start].to_dict("records"), features.iloc[:start].to_dict("records")))
        receive()
        for index in range(start, end + 1):
            parent.send(("step", market.iloc[index].to_dict(), features.iloc[index].to_dict()))
            response = receive()
            if response["status"] == "predicted":
                record = response["prediction"]
                predictions.append(record)
                if on_prediction is not None:
                    on_prediction(record)
            else:
                skipped.append(response)
        parent.send(("stop",))
    finally:
        parent.close()
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join()
    return pd.DataFrame(predictions), skipped
