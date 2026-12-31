"""
Phase 0 -- EDA script for the IoT Real-Time Forecasting project.

load_data() tries three sources in order:
    1. data/raw.csv, if present
    2. Live fetch of UCI dataset 235 via ucimlrepo (needs internet + the
       package installed; unverified in restricted-network sandboxes)
    3. Synthetic sensor data, so this always runs end to end regardless

See README.md for how to point this at your real dataset.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH = "data/raw.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    if os.path.exists(DATA_PATH):
        print(f"Loading local dataset from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        if "timestamp" not in df.columns:
            df = _recover_timestamp_column(df)
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.sort_values("timestamp").reset_index(drop=True)

    df = try_fetch_uci()
    if df is not None:
        return df

    print("Falling back to synthetic sensor data so the pipeline still "
          "runs end to end. See README.md for getting the real dataset.")
    return generate_synthetic_stream()


def _recover_timestamp_column(df):
    """data/raw.csv has no 'timestamp' column. Two common real-world
    causes, both handled automatically here -- no separate conversion
    script needed, just drop the raw UCI file in as data/raw.csv:
      1. It's the raw UCI .txt content (semicolon-separated) saved under
         a .csv name -- pandas then reads the whole row as one oddly
         named column. Re-read with the correct separator and fall
         through to case 2.
      2. The raw UCI columns (Date, Time, Global_active_power, ...) are
         present but comma-separated, not yet converted to 'timestamp'.
    Trims to the same ~90-day window try_fetch_uci() uses, so this
    behaves identically regardless of how the data arrived -- without
    it, dropping in the full ~4-year, 2-million-row file here would make
    every run (and especially ARIMA's order search) far slower than
    intended.
    """
    if len(df.columns) == 1 and ";" in df.columns[0]:
        print("data/raw.csv is semicolon-separated (the raw UCI .txt "
              "format saved under a .csv name) -- re-reading with the "
              "correct separator and converting automatically.")
        df = pd.read_csv(DATA_PATH, sep=";", low_memory=False, na_values="?")

    if {"Date", "Time", "Global_active_power"}.issubset(df.columns):
        print("Raw UCI columns (Date, Time, Global_active_power) found "
              "instead of 'timestamp' -- converting automatically.")
        df["timestamp"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            dayfirst=True, errors="coerce",
        )
        df["sensor_value"] = pd.to_numeric(
            df["Global_active_power"], errors="coerce"
        )
        df = df[["timestamp", "sensor_value"]].dropna(subset=["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        if len(df) > 90 * 24 * 60:
            df = df.head(90 * 24 * 60)
            print(f"Trimmed to the first 90 days ({len(df)} rows), "
                  f"matching the rest of this project.")
        return df

    raise ValueError(
        f"data/raw.csv exists but has no 'timestamp' column, and doesn't "
        f"match the raw UCI format either. Columns found: "
        f"{list(df.columns)}. Expected either ['timestamp', <value column>] "
        f"directly, or the raw UCI columns (Date, Time, "
        f"Global_active_power, ...) to convert automatically."
    )


def try_fetch_uci():
    try:
        from ucimlrepo import fetch_ucirepo
        print("Attempting live fetch: UCI Individual Household Electric "
              "Power Consumption (id=235)...")
        dataset = fetch_ucirepo(id=235)
        df = dataset.data.features.copy()

        df["timestamp"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            dayfirst=True, errors="coerce",
        )
        df["sensor_value"] = pd.to_numeric(
            df["Global_active_power"], errors="coerce"
        )
        df = df[["timestamp", "sensor_value"]].dropna(subset=["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        df = df.head(90 * 24 * 60)

        print(f"Fetched {len(df)} real rows from UCI.")
        return df
    except Exception as e:
        print(f"Live fetch unavailable here ({type(e).__name__}: {e}).")
        return None


def generate_synthetic_stream(days=90, freq_minutes=5, seed=42):
    rng = np.random.default_rng(seed)
    n = int(days * 24 * 60 / freq_minutes)
    timestamps = pd.date_range("2026-01-01", periods=n, freq=f"{freq_minutes}min")

    t = np.arange(n)
    daily_cycle = 5 * np.sin(2 * np.pi * t / (24 * 60 / freq_minutes))
    weekly_cycle = 2 * np.sin(2 * np.pi * t / (7 * 24 * 60 / freq_minutes))
    trend = 0.0005 * t
    noise = rng.normal(0, 1, n)
    value = 20 + daily_cycle + weekly_cycle + trend + noise

    dropout_idx = rng.choice(n, size=int(n * 0.02), replace=False)
    value[dropout_idx] = np.nan

    return pd.DataFrame({"timestamp": timestamps, "sensor_value": value})


def run_eda(df):
    value_col = [c for c in df.columns if c != "timestamp"][0]

    print("\n--- Basic info ---")
    print(df[value_col].describe())
    print(f"\nMissing values: {df[value_col].isna().sum()} "
          f"({100 * df[value_col].isna().mean():.2f}%)")
    print(f"Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Rows: {len(df)}")

    q1, q3 = df[value_col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df[(df[value_col] < lower) | (df[value_col] > upper)]
    print(f"Potential outliers (IQR method): {len(outliers)} "
          f"({100 * len(outliers) / len(df):.2f}%)")

    plt.figure(figsize=(12, 4))
    plt.plot(df["timestamp"], df[value_col], linewidth=0.6)
    plt.title("Raw sensor stream")
    plt.xlabel("Time")
    plt.ylabel(value_col)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_raw_series.png", dpi=120)
    plt.close()

    median_delta = df["timestamp"].diff().median()
    if pd.notna(median_delta) and median_delta > pd.Timedelta(0):
        points_per_day = max(1, int(pd.Timedelta("1D") / median_delta))
    else:
        points_per_day = 1
    rolling = df[value_col].rolling(window=points_per_day, min_periods=1).mean()
    plt.figure(figsize=(12, 4))
    plt.plot(df["timestamp"], df[value_col], linewidth=0.4, alpha=0.4, label="raw")
    plt.plot(df["timestamp"], rolling, linewidth=1.5, label="~24h rolling mean")
    plt.title("Trend check")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_trend.png", dpi=120)
    plt.close()

    df["hour"] = df["timestamp"].dt.hour
    hourly_avg = df.groupby("hour")[value_col].mean()
    plt.figure(figsize=(8, 4))
    hourly_avg.plot(kind="bar")
    plt.title("Seasonality check -- mean value by hour of day")
    plt.xlabel("Hour of day")
    plt.ylabel(f"Mean {value_col}")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_seasonality_by_hour.png", dpi=120)
    plt.close()

    print(f"\nPlots saved to {OUTPUT_DIR}/")
    print("Next: write your one-paragraph problem statement "
          "(Phase 0 checklist, last item).")


if __name__ == "__main__":
    data = load_data()
    run_eda(data)
