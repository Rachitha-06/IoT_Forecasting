"""
Phase 2 -- simulated real-time stream: producer -> broker -> consumer.

Producer: replays the historical series one reading at a time, at a
controlled pace (SPEED_MULTIPLIER decides how fast "real time" runs).
Broker:   MQTT when paho-mqtt is installed and a broker is reachable,
          otherwise an in-process queue with the same publish/subscribe
          shape. The consumer code is identical either way.
Consumer: buffers the last WINDOW_SIZE readings in a sliding window and,
          for every new reading, asks each fitted model for one-step-ahead
          prediction, timing that call individually.

Latency here is measured for prediction only (predict_one_* calls), not
for data arrival or the MQTT hop -- the question Phase 4 asks is "how long
does one model take to produce one forecast?", which is what a real IoT
device has to budget for.
"""

import os
import queue
import threading
import time
from collections import deque

import numpy as np
import pandas as pd

TOPIC = "iot/forecast/sensor"
SPEED_MULTIPLIER = 0  # 0 = as fast as possible (benchmark mode); e.g. 60 = 1 min of data per sec
from config import WINDOW_SIZE, SAMPLE_MINUTES

STEP = pd.Timedelta(minutes=SAMPLE_MINUTES)
FREQ = f"{SAMPLE_MINUTES}min"


# ---------- Broker: MQTT if available, in-process queue otherwise ----------

class InProcessBroker:
    """Minimal publish/subscribe stand-in for MQTT. Used when paho-mqtt
    or a broker isn't available. Same publish()/subscribe() shape as the
    MQTT path, so Producer and Consumer never know which one they got."""

    def __init__(self):
        self._q = queue.Queue()

    def publish(self, topic, payload):
        self._q.put((topic, payload))

    def get(self, timeout=5):
        return self._q.get(timeout=timeout)

    def close(self):
        pass


class MqttBroker:
    """Real MQTT via paho-mqtt (1.x API). Raises if no broker answers on
    localhost:1883. QoS 1 makes the broker confirm delivery, and we wait for
    the subscription to be confirmed before the producer starts, so no early
    readings are lost."""

    def __init__(self, host="localhost", port=1883):
        import paho.mqtt.client as mqtt
        self._q = queue.Queue()
        self._subscribed = threading.Event()
        self.client = mqtt.Client()
        self.client.on_message = lambda c, u, msg: self._q.put(
            (msg.topic, msg.payload.decode()))
        self.client.on_subscribe = lambda c, u, mid, granted_qos: self._subscribed.set()
        self.client.connect(host, port, keepalive=30)
        self.client.loop_start()
        self.client.subscribe(TOPIC, qos=1)
        if not self._subscribed.wait(timeout=5):
            raise ConnectionError("broker did not confirm the subscription within 5 s")

    def publish(self, topic, payload):
        self.client.publish(topic, payload, qos=1)

    def get(self, timeout=5):
        return self._q.get(timeout=timeout)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def make_broker():
    try:
        broker = MqttBroker()
        print("Transport: MQTT broker at localhost:1883 (paho-mqtt, QoS 1)")
        return broker
    except Exception as e:
        print(f"MQTT broker unavailable ({type(e).__name__}: {e}); "
              f"using in-process queue -- NOT MQTT.")
        return InProcessBroker()


# ---------- Producer ----------

def run_producer(series, broker, speed=SPEED_MULTIPLIER):
    """Publish every reading in order. speed=0 means no sleeping (fastest,
    what benchmarking uses); speed=N sleeps so one minute of data takes
    60/N seconds of wall-clock time."""
    prev_ts = None
    for ts, value in series.items():
        if speed and prev_ts is not None:
            gap_s = (ts - prev_ts).total_seconds()
            time.sleep(gap_s / speed)
        broker.publish(TOPIC, f"{ts.isoformat()},{value}")
        prev_ts = ts
    broker.publish(TOPIC, "END")


# ---------- Consumer ----------

def _open_log(log_path):
    if log_path is None:
        return None
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    f = open(log_path, "w", encoding="utf-8")
    f.write("timestamp,model,actual,prediction,latency_ms\n")
    return f


def run_consumer(broker, fitted_models, warmup=None, log_path=None, timeout=5):
    """Consume readings in order. For EACH incoming reading r_t:

      1. Score: the forecast made before r_t arrived is compared with r_t.
         If log_path is given, one row per model is appended and flushed
         immediately, so the dashboard can follow the run live.
      2. Append r_t to the sliding window.
      3. Predict: every model forecasts r_{t+1} from the window, BEFORE it
         arrives. The forecast is held as `pending` until the next message.

    fitted_models: list of (name, family, state, predict_one_fn)
    Returns: dict name -> {"preds", "actuals", "timestamps", "latencies_ms"}
    """
    window = deque(maxlen=WINDOW_SIZE)
    if warmup is not None:
        warm_idx = warmup.index[-WINDOW_SIZE:]
        for v in warmup.values[-WINDOW_SIZE:]:
            window.append(float(v))

    results = {name: {"preds": [], "actuals": [], "timestamps": [], "latencies_ms": []}
               for name, *_ in fitted_models}
    log = _open_log(log_path)
    try:
        if warmup is not None:
            first_target_ts = warm_idx[-1] + STEP
            pending = _predict_all(fitted_models, window, first_target_ts, results)
        else:
            pending = {}

        while True:
            _, payload = broker.get(timeout=timeout)
            if payload == "END":
                break
            ts_str, val_str = payload.split(",")
            ts = pd.Timestamp(ts_str)
            actual = float(val_str)

            for name, *_ in fitted_models:
                if name in pending:
                    pred, lat = pending[name]
                    results[name]["preds"].append(pred)
                    results[name]["actuals"].append(actual)
                    results[name]["timestamps"].append(ts)
                    if log is not None:
                        log.write(f"{ts.isoformat()},{name},{actual!r},{pred!r},{lat:.4f}\n")
            if log is not None:
                log.flush()

            window.append(actual)
            pending = _predict_all(fitted_models, window, ts + STEP, results)
    finally:
        if log is not None:
            log.close()
    return results


def _predict_all(fitted_models, window, target_ts, results):
    """Ask every model for a forecast of target_ts, timing each call.
    Returns {name: (prediction, latency_ms)}."""
    window_series = pd.Series(list(window))
    window_series.index = pd.date_range(
        end=target_ts - STEP, periods=len(window), freq=FREQ
    )
    out = {}
    for name, _family, state, predict_one in fitted_models:
        t0 = time.perf_counter()
        pred = predict_one(state, window_series, target_ts)
        lat = (time.perf_counter() - t0) * 1000
        results[name]["latencies_ms"].append(lat)
        out[name] = (pred, lat)
    return out


# ---------- Throughput / latency summary ----------

def summarize(results):
    """Turn raw per-prediction timings into the numbers Phase 4 reports:
    mean, p95, p99 latency (milliseconds) and throughput (predictions per
    second of wall-clock time spent inside predict_one)."""
    rows = []
    for name, r in results.items():
        lat = np.array(r["latencies_ms"])
        if len(lat) == 0:
            continue
        total_s = lat.sum() / 1000
        rows.append({
            "Model": name,
            "Predictions": len(lat),
            "Mean latency (ms)": round(lat.mean(), 4),
            "p95 latency (ms)": round(np.percentile(lat, 95), 4),
            "p99 latency (ms)": round(np.percentile(lat, 99), 4),
            "Throughput (pred/s)": round(len(lat) / total_s, 1) if total_s > 0 else float("inf"),
        })
    return pd.DataFrame(rows)
