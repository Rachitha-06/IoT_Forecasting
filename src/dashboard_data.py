"""
Data helpers for the dashboard. No Streamlit import here, so these can be
tested without a browser.

The streaming benchmark writes outputs\\stream_log_<time>.csv, one row per
scored reading per model, and keeps appending to it during the run.
IncrementalLog reads only the lines added since the last refresh, so each
refresh costs time proportional to the new rows, not the whole file.
"""

import glob
import io
import os

import numpy as np
import pandas as pd

import config

LOG_COLUMNS = ["timestamp", "model", "actual", "prediction", "latency_ms"]
NUMERIC = ["actual", "prediction", "latency_ms", "error", "abs_error"]


def _empty():
    """An empty table with real numeric column types. Without them, appended
    rows stay as Python objects and NumPy maths on them fails."""
    cols = {"timestamp": pd.Series(dtype="datetime64[ns]"),
            "model": pd.Series(dtype=object)}
    cols.update({c: pd.Series(dtype=float) for c in NUMERIC})
    return pd.DataFrame(cols)


def list_runs():
    return sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "stream_log_*.csv")))


def newest(pattern):
    files = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, pattern)))
    return files[-1] if files else None


def _clean(df):
    for col in ["actual", "prediction", "latency_ms"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=LOG_COLUMNS).copy()
    df["error"] = df["actual"] - df["prediction"]
    df["abs_error"] = df["error"].abs()
    return df


class IncrementalLog:
    """Follows a log file that is still being written."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.rows = _empty()

    def refresh(self):
        if not os.path.exists(self.path):
            return self.rows
        size = os.path.getsize(self.path)
        if size < self.offset:                 # file was replaced: start again
            self.offset, self.rows = 0, _empty()
        if size == self.offset:
            return self.rows
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            chunk = f.read(size - self.offset)
        end = chunk.rfind(b"\n")
        if end < 0:                            # no complete line yet
            return self.rows
        self.offset += end + 1
        text = chunk[: end + 1].decode("utf-8", errors="replace")
        lines = [ln for ln in text.splitlines() if ln and not ln.startswith("timestamp,")]
        if lines:
            new = pd.read_csv(io.StringIO("\n".join(lines)), names=LOG_COLUMNS,
                              header=None, on_bad_lines="skip")
            new = _clean(new)
            if not new.empty:
                self.rows = pd.concat([self.rows, new], ignore_index=True)
                self.rows[NUMERIC] = self.rows[NUMERIC].astype(float)
        return self.rows


def running_rmse(df):
    """Per model, RMSE over all readings seen so far."""
    parts = []
    for name, sub in df.groupby("model"):
        cum_sq = (sub["error"] ** 2).cumsum().values
        n = np.arange(1, len(sub) + 1)
        parts.append(pd.DataFrame({
            "timestamp": sub["timestamp"].values,
            "model": name,
            "running_rmse": np.sqrt(cum_sq / n),
        }))
    if not parts:
        return pd.DataFrame(columns=["timestamp", "model", "running_rmse"])
    return pd.concat(parts, ignore_index=True)


def live_summary(df):
    """Accuracy and latency per model over the readings seen so far."""
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("model")
    out = pd.DataFrame({
        "Readings": g.size(),
        "RMSE": g["error"].apply(lambda e: float(np.sqrt((e ** 2).mean()))),
        "MAE": g["abs_error"].mean(),
        "Mean latency (ms)": g["latency_ms"].mean(),
        "p99 latency (ms)": g["latency_ms"].quantile(0.99),
    })
    return out.sort_values("RMSE").round(4)


def downsample(data, max_points=1500):
    """Keep at most about max_points rows so charts stay fast to draw."""
    if len(data) <= max_points:
        return data
    step = int(np.ceil(len(data) / max_points))
    return data.iloc[::step]
