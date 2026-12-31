"""
Batch models (Phase 1). Every setting comes from config.py.

Every run_* returns (y_true, y_pred) for the whole test period, and every
model is one-step ahead: each test forecast uses the real readings before it.

TIMING: each run_* records two times in LAST_TIMING:
    "fit"      seconds spent learning (training, order search, scaler)
    "predict"  seconds spent producing the test-period forecasts
train.py resets LAST_TIMING before each model and reads it afterwards.
The long-horizon functions at the bottom are reference only and are not timed.
"""

import itertools
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

import config

LAST_TIMING = {}


@contextmanager
def _stage(name):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        LAST_TIMING[name] = LAST_TIMING.get(name, 0.0) + (time.perf_counter() - t0)


def _history(bundle):
    full = bundle["full_series"]
    return full.iloc[: len(full) - len(bundle["test_raw"])]


def run_naive_persistence(bundle):
    with _stage("predict"):
        full = bundle["full_series"]
        test_idx = bundle["test_raw"].index
        y_pred = full.shift(1).loc[test_idx].bfill().values
        y_true = full.loc[test_idx].values
    return y_true, y_pred


def run_moving_average(bundle):
    with _stage("predict"):
        full = bundle["full_series"]
        test_idx = bundle["test_raw"].index
        y_pred = full.shift(1).rolling(config.MA_K).mean().loc[test_idx].bfill().values
        y_true = full.loc[test_idx].values
    return y_true, y_pred


def _infer_seasonal_period(series):
    freq = series.index.to_series().diff().median()
    per_day = pd.Timedelta("1D") / freq
    return max(2, int(round(per_day)))


def _select_arima_order(values):
    from statsmodels.tsa.arima.model import ARIMA
    best_aic, best_order = np.inf, (1, 1, 1)
    for p, d, q in itertools.product([0, 1, 2], [0, 1], [0, 1, 2]):
        try:
            fit = ARIMA(values, order=(p, d, q)).fit()
            if fit.aic < best_aic:
                best_aic, best_order = fit.aic, (p, d, q)
        except Exception:
            continue
    return best_order


def run_arima(bundle):
    """One-step ARIMA. The order and parameters come from the history only.
    The model is then run over the full series with those parameters fixed,
    so each test forecast uses the real readings before it."""
    from statsmodels.tsa.arima.model import ARIMA
    history = _history(bundle).values.astype(float)
    full = bundle["full_series"].values.astype(float)
    n_hist = len(history)
    with _stage("fit"):
        order = _select_arima_order(history[-config.ARIMA_ORDER_POINTS:])
        params = np.asarray(ARIMA(history, order=order).fit().params, dtype=float)
    with _stage("predict"):
        res = ARIMA(full, order=order).filter(params)
        pred = np.asarray(res.predict(start=n_hist, end=len(full) - 1))
    return bundle["test_raw"].values, pred


def run_holt_winters(bundle):
    """One-step Holt-Winters: the same recursion the streaming version uses."""
    from stream_models import fit_holt_winters, _hw_next_forecast, _hw_step
    test = bundle["test_raw"].values
    with _stage("fit"):
        state = fit_holt_winters(_history(bundle))
    with _stage("predict"):
        pred = np.empty(len(test))
        for i, actual in enumerate(test):
            pred[i] = _hw_next_forecast(state)
            _hw_step(state, float(actual))
    return test, pred


def run_arima_long_horizon(bundle):
    """Reference only (not in MODEL_REGISTRY): forecasts the whole test period
    from one starting point, feeding its own predictions forward."""
    from statsmodels.tsa.arima.model import ARIMA
    history = _history(bundle).values.astype(float)
    test = bundle["test_raw"]
    order = _select_arima_order(history[-config.ARIMA_ORDER_POINTS:])
    fit = ARIMA(history, order=order).fit()
    return test.values, np.asarray(fit.forecast(steps=len(test)))


def run_holt_winters_long_horizon(bundle):
    """Reference only (not in MODEL_REGISTRY): long-horizon Holt-Winters."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    history = _history(bundle)
    test = bundle["test_raw"]
    m = _infer_seasonal_period(history)
    fit = ExponentialSmoothing(history.values, trend="add", seasonal="add",
                               seasonal_periods=m).fit()
    return test.values, np.asarray(fit.forecast(len(test)))


def run_random_forest(bundle):
    from sklearn.ensemble import RandomForestRegressor
    with _stage("fit"):
        model = RandomForestRegressor(**config.RF).fit(bundle["X_tab_train"], bundle["y_tab_train"])
    with _stage("predict"):
        y_pred = model.predict(bundle["X_tab_test"])
    return bundle["y_tab_test"].values, y_pred


def run_xgboost(bundle):
    from xgboost import XGBRegressor
    with _stage("fit"):
        model = XGBRegressor(**config.XGB).fit(bundle["X_tab_train"], bundle["y_tab_train"])
    with _stage("predict"):
        y_pred = model.predict(bundle["X_tab_test"])
    return bundle["y_tab_test"].values, y_pred


def _run_dl(bundle, build, cfg, channel_first):
    import nets
    with _stage("fit"):
        scaler = nets.fit_scaler(_history(bundle).values)
        net = nets.train_net(
            build(),
            nets.scale(bundle["X_seq_train"], scaler),
            nets.scale(bundle["y_seq_train"], scaler),
            epochs=cfg["epochs"], batch_size=cfg["batch_size"], lr=cfg["lr"],
            channel_first=channel_first,
        )
    with _stage("predict"):
        y_pred = nets.unscale(
            nets.predict_net(net, nets.scale(bundle["X_seq_test"], scaler), channel_first),
            scaler,
        )
    return bundle["y_seq_test"], y_pred


def run_lstm(bundle):
    import nets
    return _run_dl(bundle, lambda: nets.make_lstm(config.LSTM["hidden_size"]),
                   config.LSTM, channel_first=False)


def run_1dcnn(bundle):
    import nets
    return _run_dl(bundle, nets.make_cnn, config.CNN, channel_first=True)


MODEL_REGISTRY = [
    ("Naive Persistence", "Baseline", run_naive_persistence),
    ("Moving Average", "Baseline", run_moving_average),
    ("ARIMA", "Statistical", run_arima),
    ("Holt-Winters", "Statistical", run_holt_winters),
    ("XGBoost", "Machine Learning", run_xgboost),
    ("Random Forest", "Machine Learning", run_random_forest),
    ("LSTM", "Deep Learning", run_lstm),
    ("1D-CNN", "Deep Learning", run_1dcnn),
]
