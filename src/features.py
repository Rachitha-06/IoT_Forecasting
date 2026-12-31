"""
Phase 1 -- shared data prep for all models.
"""

import numpy as np
import pandas as pd


def clean_series(df: pd.DataFrame, value_col: str = "sensor_value",
                  train_frac: float = 0.7) -> pd.Series:
    df = df.copy()

    n_before = len(df)
    df = df.drop_duplicates(subset="timestamp", keep="first")
    n_dupes = n_before - len(df)

    s = df.set_index("timestamp")[value_col].sort_index().copy()

    train_end = int(len(s) * train_frac)
    train_only = s.iloc[:train_end]
    q1, q3 = train_only.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_outliers = int(((s < lower) | (s > upper)).sum())
    s = s.clip(lower=lower, upper=upper)

    n_missing = int(s.isna().sum())
    s = s.interpolate(method="linear").ffill().bfill()

    print(f"clean_series: dropped {n_dupes} duplicate timestamps, "
          f"capped {n_outliers} outliers to [{lower:.3f}, {upper:.3f}] "
          f"(bounds learned from train portion only), "
          f"filled {n_missing} missing values")

    return s


def chronological_split(series: pd.Series, train_frac=0.7, val_frac=0.15):
    n = len(series)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return series.iloc[:train_end], series.iloc[train_end:val_end], series.iloc[val_end:]


def make_tabular_features(series: pd.Series, n_lags=10, roll_windows=(5, 15, 60)):
    df = pd.DataFrame({"y": series})

    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = series.shift(lag)

    for w in roll_windows:
        df[f"roll_mean_{w}"] = series.shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = series.shift(1).rolling(w).std()

    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek

    df = df.dropna()
    X = df.drop(columns="y")
    y = df["y"]
    return X, y


def make_sequences(series: pd.Series, window_size=30):
    values = series.values.astype("float32")
    index = series.index
    X, y, idx = [], [], []
    for i in range(window_size, len(values)):
        X.append(values[i - window_size:i])
        y.append(values[i])
        idx.append(index[i])
    return np.array(X), np.array(y), pd.DatetimeIndex(idx)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    nonzero = y_true != 0
    mape = float(np.mean(np.abs(err[nonzero] / y_true[nonzero]))) * 100 if nonzero.any() else float("nan")
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "MAPE_%": round(mape, 2)}
