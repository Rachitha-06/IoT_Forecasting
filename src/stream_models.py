"""
The eight models for the streaming benchmark (Phases 2-4).

Each model has two functions:
  fit_<name>(history)                      once, on everything before the test period
  predict_one_<name>(state, window, ts)    once per incoming reading (this is what gets timed)

`state` is what artifacts.py saves. Holt-Winters is the only model whose state
changes during the stream. It advances only when a genuinely new reading arrives
(detected from the window's timestamp), so repeated calls never double-count.

statsmodels, torch, xgboost and sklearn are imported inside functions, so a
missing package skips only that model.
"""

import numpy as np
import pandas as pd

import config
from features import make_tabular_features, make_sequences

TOL = 1e-6


def _close(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(b))


# ---------- Baselines ----------

def fit_naive_persistence(history):
    return {}


def predict_one_naive_persistence(state, window, target_ts):
    return float(window.values[-1])


def fit_moving_average(history):
    return {"k": config.MA_K}


def predict_one_moving_average(state, window, target_ts):
    return float(window.values[-state["k"]:].mean())


# ---------- ARIMA ----------

def fit_arima(history):
    from statsmodels.tsa.arima.model import ARIMA
    from models import _select_arima_order

    values = history.values.astype(float)
    order = _select_arima_order(values[-config.ARIMA_ORDER_POINTS:])
    fit = ARIMA(values, order=order).fit()
    params = np.asarray(fit.params, dtype=float)

    # Self-check: a fixed-parameter filter over the full history must reproduce
    # statsmodels' own forecast. If it doesn't, the streamed ARIMA would be wrong.
    replay = ARIMA(values, order=order).filter(params)
    a = float(replay.forecast(steps=1)[0])
    b = float(fit.forecast(steps=1)[0])
    if not _close(a, b):
        raise RuntimeError(
            f"ARIMA self-check failed: replay forecast {a:.6f} != fit forecast {b:.6f}")
    return {"order": order, "params": params}


def predict_one_arima(state, window, target_ts):
    from statsmodels.tsa.arima.model import ARIMA
    recent = window.values[-config.ARIMA_WINDOW:].astype(float)
    res = ARIMA(recent, order=state["order"]).filter(state["params"])
    return float(res.forecast(steps=1)[0])


# ---------- Holt-Winters (additive trend, additive seasonality) ----------

def _check_hw(fit, m, y):
    """Confirm our hand-written update reproduces statsmodels' own numbers for
    the last training point. If statsmodels stores its states differently, this
    raises instead of letting streamed Holt-Winters be silently wrong."""
    a = float(fit.params["smoothing_level"])
    predicted = float(fit.level[-2] + fit.trend[-2] + fit.season[-(m + 1)])
    if not _close(predicted, float(fit.fittedvalues[-1])):
        raise RuntimeError(
            f"Holt-Winters self-check failed (forecast): "
            f"{predicted:.6f} vs statsmodels {float(fit.fittedvalues[-1]):.6f}")
    level = float(a * (y[-1] - fit.season[-(m + 1)]) + (1 - a) * (fit.level[-2] + fit.trend[-2]))
    if not _close(level, float(fit.level[-1])):
        raise RuntimeError(
            f"Holt-Winters self-check failed (level): "
            f"{level:.6f} vs statsmodels {float(fit.level[-1]):.6f}")


def _hw_state_from_fit(fit, m, last_ts):
    p = fit.params
    return {
        "m": int(m),
        "alpha": float(p["smoothing_level"]),
        "beta": float(p["smoothing_trend"]),
        "gamma": float(p["smoothing_seasonal"]),
        "level": float(fit.level[-1]),
        "trend": float(fit.trend[-1]),
        "season": np.asarray(fit.season[-m:], dtype=float).copy(),  # slots t-m+1 .. t
        "ts": last_ts,
    }


def _hw_step(state, y):
    """Absorb one new reading into the additive Holt-Winters state."""
    a, b, g = state["alpha"], state["beta"], state["gamma"]
    s_old = state["season"][0]          # seasonal term for this reading's slot
    L0, T0 = state["level"], state["trend"]
    L1 = a * (y - s_old) + (1 - a) * (L0 + T0)
    T1 = b * (L1 - L0) + (1 - b) * T0
    s_new = g * (y - L0 - T0) + (1 - g) * s_old
    state["level"], state["trend"] = L1, T1
    state["season"] = np.append(state["season"][1:], s_new)


def _hw_next_forecast(state):
    return state["level"] + state["trend"] + state["season"][0]


def fit_holt_winters(history):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from models import _infer_seasonal_period

    values = history.values.astype(float)
    m = _infer_seasonal_period(history)
    fit = ExponentialSmoothing(values, trend="add", seasonal="add", seasonal_periods=m).fit()
    _check_hw(fit, m, values)
    return _hw_state_from_fit(fit, m, history.index[-1])


def predict_one_holt_winters(state, window, target_ts):
    last_ts = window.index[-1]
    if last_ts > state["ts"]:           # a genuinely new reading has arrived
        _hw_step(state, float(window.values[-1]))
        state["ts"] = last_ts
    return float(_hw_next_forecast(state))


# ---------- Tree models (Random Forest, XGBoost) ----------

def _single_row_features(window, target_ts):
    """One feature row, built exactly like features.make_tabular_features does
    for a single target time (verified to match batch to ~1e-13)."""
    vals = window.values.astype(float)
    row = {}
    for lag in range(1, config.TREE_LAGS + 1):
        row[f"lag_{lag}"] = vals[-lag]
    for w in config.TREE_ROLL_WINDOWS:
        recent = vals[-w:]
        row[f"roll_mean_{w}"] = recent.mean()
        row[f"roll_std_{w}"] = recent.std(ddof=1) if len(recent) > 1 else 0.0
    row["hour"] = target_ts.hour
    row["dayofweek"] = target_ts.dayofweek
    return pd.DataFrame([row])


def _fit_tree(history, make_model):
    X, y = make_tabular_features(history, n_lags=config.TREE_LAGS,
                                 roll_windows=config.TREE_ROLL_WINDOWS)
    model = make_model().fit(X, y)
    return {"model": model, "cols": list(X.columns)}


def _predict_tree(state, window, target_ts):
    row = _single_row_features(window, target_ts)[state["cols"]]
    return float(state["model"].predict(row)[0])


def fit_random_forest(history):
    from sklearn.ensemble import RandomForestRegressor
    return _fit_tree(history, lambda: RandomForestRegressor(**config.RF))


def predict_one_random_forest(state, window, target_ts):
    return _predict_tree(state, window, target_ts)


def fit_xgboost(history):
    from xgboost import XGBRegressor
    return _fit_tree(history, lambda: XGBRegressor(**config.XGB))


def predict_one_xgboost(state, window, target_ts):
    return _predict_tree(state, window, target_ts)


# ---------- Deep learning (LSTM, 1D-CNN) ----------

def _fit_dl(history, build, cfg, arch, channel_first):
    import nets
    X, y, _ = make_sequences(history, window_size=config.DL_WINDOW)
    scaler = nets.fit_scaler(history.values)
    net = nets.train_net(build(), nets.scale(X, scaler), nets.scale(y, scaler),
                         epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                         lr=cfg["lr"], channel_first=channel_first)
    return {"arch": arch, "hidden_size": cfg.get("hidden_size", 0),
            "window": config.DL_WINDOW, "scaler": scaler, "net": net}


def _predict_dl(state, window, channel_first):
    import nets
    x = nets.scale(window.values[-state["window"]:], state["scaler"]).reshape(1, -1)
    y = nets.predict_net(state["net"], x, channel_first)
    return float(nets.unscale(y, state["scaler"])[0])


def fit_lstm(history):
    import nets
    return _fit_dl(history, lambda: nets.make_lstm(config.LSTM["hidden_size"]),
                   config.LSTM, "lstm", channel_first=False)


def predict_one_lstm(state, window, target_ts):
    return _predict_dl(state, window, channel_first=False)


def fit_1dcnn(history):
    import nets
    return _fit_dl(history, nets.make_cnn, config.CNN, "cnn", channel_first=True)


def predict_one_1dcnn(state, window, target_ts):
    return _predict_dl(state, window, channel_first=True)


# Every model, in report order: (name, family, fit_fn, predict_one_fn)
STREAM_MODEL_REGISTRY = [
    ("Naive Persistence", "Baseline", fit_naive_persistence, predict_one_naive_persistence),
    ("Moving Average", "Baseline", fit_moving_average, predict_one_moving_average),
    ("ARIMA", "Statistical", fit_arima, predict_one_arima),
    ("Holt-Winters", "Statistical", fit_holt_winters, predict_one_holt_winters),
    ("XGBoost", "Machine Learning", fit_xgboost, predict_one_xgboost),
    ("Random Forest", "Machine Learning", fit_random_forest, predict_one_random_forest),
    ("LSTM", "Deep Learning", fit_lstm, predict_one_lstm),
    ("1D-CNN", "Deep Learning", fit_1dcnn, predict_one_1dcnn),
]
