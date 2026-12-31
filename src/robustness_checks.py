"""
Robustness checks. Every check that judges or compares models uses the
VALIDATION period, and every model is refitted on the training part only.
The test period is used only for the final reported score (run by train.py
and the epoch study's last step).

Sections (run all, or name the ones you want):
  validation   Validation ranking, block-bootstrap 95% intervals for RMSE, and
               all-pairs Diebold-Mariano tests with Holm correction.
  seeds        Seed spread on validation; each model against Naive Persistence,
               Holm-corrected across models.
  rolling      Ranks across consecutive blocks of the validation period.
  capping      Ranking with capped vs uncapped validation actuals, and a full
               retrain on uncapped data.
  walk         Weekly refitting during validation vs one fit at the start.
  stress       Missing readings (1, 5, 10%) and added sensor noise (1, 5% of the
               signal's spread), applied to training and validation inputs.
  statistical  ARIMA order sensitivity and convergence; Holt-Winters seasonal
               alternatives (daily, none, damped trend).
  hyper        One-at-a-time sensitivity on validation: tree count, tree lags,
               LSTM hidden size.
  latency      Per-reading latency of the saved streaming models, when idle and
               under CPU load (needs benchmark_stream.py to have run first).
  epochs       LSTM and 1D-CNN validation error by epoch; best epoch chosen on
               validation, then one test score for it.

Run:  python src\\robustness_checks.py                 all sections
      python src\\robustness_checks.py --stress --walk  chosen sections
"""

import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from math import erfc, sqrt

import numpy as np
import pandas as pd

import config
from eda import load_data
from features import clean_series, make_sequences, make_tabular_features, metrics
from models import (MODEL_REGISTRY, _history, _select_arima_order, run_holt_winters,
                    run_lstm, run_1dcnn)
from train import build_bundle, _index_for

SEEDS = [42, 1, 2, 3, 4]
NEWEY_WEST_LAG = 60
ROLLING_BLOCKS = 4
ARIMA_ALT_POINTS = 20000
DETERMINISTIC = {"Naive Persistence", "Moving Average", "ARIMA", "Holt-Winters"}
BASELINE = "Naive Persistence"
EPOCH_MAX = 20
MISSING_LEVELS = [0.01, 0.05, 0.10]     # fraction of readings lost
NOISE_LEVELS = [0.01, 0.05]             # noise std as a fraction of the signal's std
BOOT_BLOCK = 60                         # minutes per bootstrap block
BOOT_N = 1000
WEEK = int(7 * 24 * 60 / config.SAMPLE_MINUTES)
LATENCY_READINGS = 500
LATENCY_REPEATS = 3
HYPER_RF_TREES = [100, 200, 400]
HYPER_XGB_TREES = [150, 300, 600]
HYPER_TREE_LAGS = [5, 10, 20]
HYPER_LSTM_HIDDEN = [16, 32, 64]


# ---------- data and bundles ----------

def make_bundle(series, start, end, lags=None):
    """History = series[:start]; test (or validation) = series[start:end].
    Nothing after `end` is ever used, so the period being judged stays unseen."""
    lags = config.TREE_LAGS if lags is None else lags
    trunc = series.iloc[:end]
    t0 = series.index[start]
    X_tab, y_tab = make_tabular_features(trunc, n_lags=lags, roll_windows=config.TREE_ROLL_WINDOWS)
    tab_train = X_tab.index < t0
    X_seq, y_seq, seq_idx = make_sequences(trunc, window_size=config.DL_WINDOW)
    seq_train = seq_idx < t0
    return {"full_series": trunc,
            "train_raw": trunc.iloc[:start], "test_raw": trunc.iloc[start:end],
            "X_tab_train": X_tab[tab_train], "y_tab_train": y_tab[tab_train],
            "X_tab_test": X_tab[~tab_train], "y_tab_test": y_tab[~tab_train],
            "X_seq_train": X_seq[seq_train], "y_seq_train": y_seq[seq_train],
            "X_seq_test": X_seq[~seq_train], "y_seq_test": y_seq[~seq_train],
            "seq_test_idx": seq_idx[~seq_train]}


def validation_span(series):
    n = len(series)
    return int(n * config.TRAIN_FRAC), int(n * (config.TRAIN_FRAC + config.VAL_FRAC))


def val_bundle(series):
    start, end = validation_span(series)
    return make_bundle(series, start, end)


def uncapped_series(df):
    """Same cleaning as clean_series(), with no outlier cap."""
    df = df.drop_duplicates(subset="timestamp", keep="first")
    s = df.set_index("timestamp")["sensor_value"].sort_index().copy()
    return s.interpolate(method="linear").ffill().bfill()


def run_models(bundle, only=None):
    """{name: (y_true, y_pred, family)} for the models that run here."""
    out = {}
    for name, family, fn in MODEL_REGISTRY:
        if only is not None and name not in only:
            continue
        try:
            y_true, y_pred = fn(bundle)
        except ImportError as e:
            print(f"  [SKIP] {name}: {e}")
            continue
        out[name] = (np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float), family)
    return out


def score_against(preds, bundle, actual_series):
    """RMSE of each model against the given actual series, at the model's own timestamps."""
    rows = {}
    for name, (_, yp, family) in preds.items():
        idx = _index_for(family, bundle)
        yt = actual_series.loc[idx].values
        rows[name] = metrics(yt, yp)["RMSE"]
    return rows


# ---------- statistics ----------

def dm_test(e1, e2, lag=NEWEY_WEST_LAG):
    """Diebold-Mariano on squared errors, Newey-West variance. Positive stat: model 1 is worse.
    Returns (statistic, two-sided p). NaN if the errors are identical."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    s = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    if s <= 0:
        return float("nan"), float("nan")
    stat = dbar / sqrt(s / n)
    return stat, erfc(abs(stat) / sqrt(2))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the original order. NaN stays NaN."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.where(~np.isnan(p))[0]
    m = len(valid)
    if m == 0:
        return out
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def bootstrap_rmse_ci(y_true, y_pred, block=BOOT_BLOCK, n_boot=BOOT_N, seed=config.RANDOM_SEED):
    """Moving-block bootstrap 95% interval for RMSE. Blocks keep the time order inside each
    resample, so the errors' short-range dependence is respected."""
    err2 = (np.asarray(y_true) - np.asarray(y_pred)) ** 2
    n = len(err2)
    rng = np.random.default_rng(seed)
    starts_max = n - block
    stats = np.empty(n_boot)
    n_blocks = int(np.ceil(n / block))
    for b in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        sample = np.concatenate([err2[s:s + block] for s in starts])[:n]
        stats[b] = np.sqrt(sample.mean())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def mase(y_true, y_pred, history_values):
    scale = np.mean(np.abs(np.diff(history_values)))
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))) / scale)


# ---------- section 1: validation ranking, intervals, all-pairs tests ----------

def validation_check(series, stamp):
    print("\n=== Validation: ranking, 95% intervals, all-pairs tests (Holm-corrected) ===")
    vb = val_bundle(series)
    history_values = _history(vb).values.astype(float)
    preds = run_models(vb)
    rows = []
    for name, (yt, yp, family) in preds.items():
        lo, hi = bootstrap_rmse_ci(yt, yp)
        rows.append({"Model": name, "Family": family,
                     "Validation RMSE": round(metrics(yt, yp)["RMSE"], 4),
                     "RMSE 95% low": round(lo, 4), "RMSE 95% high": round(hi, 4),
                     "Validation MAE": round(metrics(yt, yp)["MAE"], 4),
                     "Validation MASE": round(mase(yt, yp, history_values), 4)})
    res = pd.DataFrame(rows).sort_values("Validation RMSE")
    print(res.to_string(index=False))
    print("\nRanking on validation: " + " < ".join(res["Model"]))
    res.to_csv(os.path.join(config.OUTPUT_DIR, f"validation_rmse_{stamp}.csv"), index=False)

    names = list(preds)
    pairs, raw_p, stats = [], [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            st, p = dm_test(preds[a][0] - preds[a][1], preds[b][0] - preds[b][1])
            pairs.append((a, b)); raw_p.append(p); stats.append(st)
    adj = holm(raw_p)
    dm_df = pd.DataFrame({"Model 1": [p[0] for p in pairs], "Model 2": [p[1] for p in pairs],
                          "DM stat (positive: model 1 worse)": np.round(stats, 3),
                          "p-value": np.round(raw_p, 4), "p-value (Holm)": np.round(adj, 4),
                          "Significant after Holm": np.where(adj < 0.05, "yes", "no")})
    print("\n--- All pairs, Holm-corrected ---")
    print(dm_df.to_string(index=False))
    dm_df.to_csv(os.path.join(config.OUTPUT_DIR, f"dm_allpairs_{stamp}.csv"), index=False)
    return preds


# ---------- section 2: seeds (on validation) ----------

def seed_check(series, stamp):
    print("\n=== Seeds on validation: spread, and each model against Naive Persistence ===")
    vb = val_bundle(series)
    originals = (config.RANDOM_SEED, config.RF, config.XGB)
    rows, per_seed = [], {}
    try:
        for seed in SEEDS:
            config.RANDOM_SEED = seed
            config.RF = {**originals[1], "random_state": seed}
            config.XGB = {**originals[2], "random_state": seed}
            if seed == SEEDS[0]:
                preds = run_models(vb)
            else:
                preds = {n: v for n, v in per_seed[SEEDS[0]].items() if n in DETERMINISTIC}
                preds.update(run_models(vb, only={n for n, _, _ in MODEL_REGISTRY if n not in DETERMINISTIC}))
            per_seed[seed] = preds
            for name, (yt, yp, family) in preds.items():
                rows.append({"seed": seed, "Model": name, "Family": family, "RMSE": metrics(yt, yp)["RMSE"]})
    finally:
        config.RANDOM_SEED, config.RF, config.XGB = originals
    res = pd.DataFrame(rows)
    spread = res.groupby(["Family", "Model"])["RMSE"].agg(["mean", "std", "min", "max"]).reset_index()
    spread["std"] = spread["std"].fillna(0.0)
    print(spread.sort_values("mean").round(4).to_string(index=False))
    spread.to_csv(os.path.join(config.OUTPUT_DIR, f"seed_summary_{stamp}.csv"), index=False)

    rows_dm, first_p = [], []
    for name in [n for n in res["Model"].unique() if n != BASELINE]:
        stats, pvals = [], []
        for s in SEEDS:
            if name in per_seed[s] and BASELINE in per_seed[s]:
                ya, pa, _ = per_seed[s][name]
                yb, pb, _ = per_seed[s][BASELINE]
                st, p = dm_test(ya - pa, yb - pb)
                if not np.isnan(st):
                    stats.append(st); pvals.append(p)
        if not pvals:
            continue
        rows_dm.append({"Model": name, "Mean DM stat vs Naive": round(float(np.mean(stats)), 3),
                        "Seeds with p < 0.05": f"{sum(p < 0.05 for p in pvals)} of {len(pvals)}",
                        "p (first seed)": pvals[0]})
        first_p.append(pvals[0])
    if rows_dm:
        adj = holm(first_p)
        for r, a in zip(rows_dm, adj):
            r["p (Holm across models)"] = round(float(a), 4)
            r["p (first seed)"] = round(r["p (first seed)"], 4)
        dm_df = pd.DataFrame(rows_dm)
        print("\n--- Against Naive Persistence (positive stat = worse than Naive) ---")
        print(dm_df.to_string(index=False))
        dm_df.to_csv(os.path.join(config.OUTPUT_DIR, f"seed_vs_naive_{stamp}.csv"), index=False)


# ---------- section 3: rolling blocks on validation ----------

def rolling_check(series, stamp):
    print("\n=== Rolling blocks across the validation period ===")
    vb = val_bundle(series)
    preds = run_models(vb)
    idx_test = vb["test_raw"].index
    edges = np.linspace(0, len(idx_test), ROLLING_BLOCKS + 1).astype(int)
    blocks = [(idx_test[edges[i]], idx_test[edges[i + 1] - 1]) for i in range(ROLLING_BLOCKS)]
    rows = []
    for name, (yt, yp, family) in preds.items():
        idx = _index_for(family, vb)
        row = {"Model": name}
        for b, (s, e) in enumerate(blocks, 1):
            m = (idx >= s) & (idx <= e)
            row[f"Block {b} RMSE"] = round(metrics(yt[m], yp[m])["RMSE"], 4)
        rows.append(row)
    block_df = pd.DataFrame(rows)
    rank_cols = [c for c in block_df.columns if c.startswith("Block")]
    ranks = block_df.set_index("Model")[rank_cols].rank(axis=0, method="min").astype(int)
    print(block_df.to_string(index=False))
    print("\nRank in each block (1 = lowest RMSE):")
    print(ranks.to_string())
    block_df["Rank spread (std)"] = ranks.std(axis=1, ddof=0).round(3).values
    print("\nBest model in each block: " + " | ".join(block_df.set_index("Model")[c].idxmin() for c in rank_cols))
    block_df.to_csv(os.path.join(config.OUTPUT_DIR, f"rolling_blocks_{stamp}.csv"), index=False)


# ---------- section 4: capping ----------

def capping_check(df, series, stamp):
    print("\n=== Capping: scored on capped vs uncapped actuals, and a full retrain on uncapped data ===")
    raw = uncapped_series(df)
    vb = val_bundle(series)
    capped_preds = run_models(vb)
    capped_vs_capped = score_against(capped_preds, vb, series)
    capped_vs_raw = score_against(capped_preds, vb, raw)

    raw_bundle = val_bundle(raw)
    raw_preds = run_models(raw_bundle)
    retrained_vs_raw = score_against(raw_preds, raw_bundle, raw)

    rows = []
    for name in capped_preds:
        rows.append({"Model": name,
                     "RMSE capped model, capped actuals": round(capped_vs_capped[name], 4),
                     "RMSE capped model, uncapped actuals": round(capped_vs_raw[name], 4),
                     "RMSE retrained uncapped, uncapped actuals": round(retrained_vs_raw.get(name, np.nan), 4)})
    res = pd.DataFrame(rows)
    print(res.sort_values("RMSE capped model, capped actuals").to_string(index=False))

    def order(col):
        return res.dropna(subset=[col]).sort_values(col)["Model"].tolist()
    o1 = order("RMSE capped model, capped actuals")
    o2 = order("RMSE capped model, uncapped actuals")
    o3 = order("RMSE retrained uncapped, uncapped actuals")
    print("\nRanking, capped model and capped actuals:      " + " < ".join(o1))
    print("Ranking, capped model and uncapped actuals:    " + " < ".join(o2))
    print("Ranking, retrained on uncapped, uncapped:      " + " < ".join(o3))
    print("RANKING UNCHANGED by the actuals" if o1 == o2 else "RANKING CHANGED by the actuals")
    print("RANKING UNCHANGED by retraining" if o1 == o3 else "RANKING CHANGED by retraining")
    res.to_csv(os.path.join(config.OUTPUT_DIR, f"capping_check_{stamp}.csv"), index=False)


# ---------- section 5: walk-forward refitting on validation ----------

def walk_check(series, stamp):
    print("\n=== Weekly refitting during validation vs a single fit ===")
    start, end = validation_span(series)
    fixed = run_models(make_bundle(series, start, end))
    pieces = {}
    s = start
    while s < end:
        e = min(s + WEEK, end)
        for name, (yt, yp, _) in run_models(make_bundle(series, s, e)).items():
            pieces.setdefault(name, []).append((yt, yp))
        s = e
    rows = []
    for name, (yt, yp, _) in fixed.items():
        if name not in pieces:
            continue
        yt_w = np.concatenate([a for a, _ in pieces[name]])
        yp_w = np.concatenate([b for _, b in pieces[name]])
        r_fixed = metrics(yt, yp)["RMSE"]
        r_walk = metrics(yt_w, yp_w)["RMSE"]
        rows.append({"Model": name, "RMSE single fit": round(r_fixed, 4),
                     "RMSE weekly refit": round(r_walk, 4),
                     "Change (%)": round(100 * (r_walk - r_fixed) / r_fixed, 2)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    print("Refitting helps for models with a negative change, hurts for positive.")
    res.to_csv(os.path.join(config.OUTPUT_DIR, f"walk_forward_{stamp}.csv"), index=False)


# ---------- section 6: stress tests ----------

def stress_check(df, series, stamp):
    print("\n=== Stress: missing readings and added sensor noise (training and validation) ===")
    start, end = validation_span(series)
    clean_preds = run_models(make_bundle(series, start, end))
    clean_rmse = score_against(clean_preds, make_bundle(series, start, end), series)
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows = []
    for name, rmse in clean_rmse.items():
        rows.append({"Model": name, "Clean RMSE": round(rmse, 4)})
    result = pd.DataFrame(rows).set_index("Model")

    for lvl in MISSING_LEVELS:
        bad = df.copy()
        mask = rng.random(len(bad)) < lvl
        bad.loc[mask, "sensor_value"] = np.nan
        s2 = clean_series(bad)
        b = make_bundle(s2, start, end)
        r = score_against(run_models(b), b, series)
        result[f"Missing {int(lvl * 100)}%"] = pd.Series(r).round(4)
    for lvl in NOISE_LEVELS:
        noisy = series + rng.normal(0, lvl * series.std(), len(series))
        b = make_bundle(noisy, start, end)
        r = score_against(run_models(b), b, series)
        result[f"Noise {int(lvl * 100)}%"] = pd.Series(r).round(4)
    result = result.reset_index()
    for col in result.columns[2:]:
        result[f"{col} change (%)"] = (100 * (result[col] - result["Clean RMSE"]) / result["Clean RMSE"]).round(2)
    print(result.to_string(index=False))
    result.to_csv(os.path.join(config.OUTPUT_DIR, f"stress_{stamp}.csv"), index=False)


# ---------- section 7: ARIMA and Holt-Winters ----------

def _holt_one_step(history, test, damped):
    """One-step Holt (trend, no season), optionally damped. Self-checked against statsmodels."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    fit = ExponentialSmoothing(history, trend="add", seasonal=None, damped_trend=damped).fit()
    a = float(fit.params["smoothing_level"])
    b = float(fit.params["smoothing_trend"])
    phi = float(fit.params["damping_trend"]) if damped else 1.0
    predicted = float(fit.level[-2] + phi * fit.trend[-2])
    if abs(predicted - float(fit.fittedvalues[-1])) > 1e-6 * max(1, abs(predicted)):
        raise RuntimeError("Holt self-check failed")
    L, T = float(fit.level[-1]), float(fit.trend[-1])
    pred = np.empty(len(test))
    for i, y in enumerate(test):
        pred[i] = L + phi * T
        L1 = a * y + (1 - a) * (L + phi * T)
        T = b * (L1 - L) + (1 - b) * phi * T
        L = L1
    return pred


def _arima_one_step(full, n_hist, order, history):
    from statsmodels.tsa.arima.model import ARIMA
    fit = ARIMA(history, order=order).fit()
    params = np.asarray(fit.params, dtype=float)
    pred = np.asarray(ARIMA(full, order=order).filter(params).predict(start=n_hist, end=len(full) - 1))
    return pred, fit


def statistical_check(series, stamp):
    print("\n=== ARIMA and Holt-Winters, on validation ===")
    vb = val_bundle(series)
    history = _history(vb).values.astype(float)
    full = vb["full_series"].values.astype(float)
    n_hist = len(history)
    test = vb["test_raw"].values
    rows = []
    for label, pts in [("ARIMA order search: last 5,000 training readings", config.ARIMA_ORDER_POINTS),
                       ("ARIMA order search: last 20,000 training readings", ARIMA_ALT_POINTS)]:
        order = _select_arima_order(history[-pts:])
        pred, fit = _arima_one_step(full, n_hist, order, history)
        conv = fit.mle_retvals.get("converged", False) if getattr(fit, "mle_retvals", None) else "unknown"
        rows.append({"Setting": label, "Order (p,d,q)": str(order),
                     "Validation RMSE": round(metrics(test, pred)["RMSE"], 4), "Converged": bool(conv)})
    print(pd.DataFrame(rows).to_string(index=False))

    hw_rows = [
        {"Holt-Winters setting": "daily additive season", "Validation RMSE":
         round(metrics(test, run_holt_winters(vb)[1])["RMSE"], 4)},
        {"Holt-Winters setting": "trend only", "Validation RMSE":
         round(metrics(test, _holt_one_step(history, test, damped=False))["RMSE"], 4)},
        {"Holt-Winters setting": "damped trend only", "Validation RMSE":
         round(metrics(test, _holt_one_step(history, test, damped=True))["RMSE"], 4)},
    ]
    hw = pd.DataFrame(hw_rows)
    print("\n" + hw.to_string(index=False))
    print("Weekly seasonality is not tested: it needs about two weeks of history per fit, "
          "which is too slow for one-step checks at this size.")
    pd.DataFrame(rows).to_csv(os.path.join(config.OUTPUT_DIR, f"arima_sensitivity_{stamp}.csv"), index=False)
    hw.to_csv(os.path.join(config.OUTPUT_DIR, f"holt_winters_season_{stamp}.csv"), index=False)


# ---------- section 8: hyperparameter sensitivity on validation ----------

def hyper_check(series, stamp):
    print("\n=== Hyperparameter sensitivity on validation (one setting at a time) ===")
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    start, end = validation_span(series)
    rows = []

    vb = make_bundle(series, start, end)
    for n in HYPER_RF_TREES:
        m = RandomForestRegressor(**{**config.RF, "n_estimators": n}).fit(vb["X_tab_train"], vb["y_tab_train"])
        rows.append({"Model": "Random Forest", "Setting": f"trees = {n}",
                     "Validation RMSE": round(metrics(vb["y_tab_test"].values, m.predict(vb["X_tab_test"]))["RMSE"], 4)})
    for n in HYPER_XGB_TREES:
        m = XGBRegressor(**{**config.XGB, "n_estimators": n}).fit(vb["X_tab_train"], vb["y_tab_train"])
        rows.append({"Model": "XGBoost", "Setting": f"trees = {n}",
                     "Validation RMSE": round(metrics(vb["y_tab_test"].values, m.predict(vb["X_tab_test"]))["RMSE"], 4)})
    for lags in HYPER_TREE_LAGS:
        lb = make_bundle(series, start, end, lags=lags)
        m = RandomForestRegressor(**config.RF).fit(lb["X_tab_train"], lb["y_tab_train"])
        rows.append({"Model": "Random Forest", "Setting": f"lags = {lags}",
                     "Validation RMSE": round(metrics(lb["y_tab_test"].values, m.predict(lb["X_tab_test"]))["RMSE"], 4)})
    original = dict(config.LSTM)
    try:
        for h in HYPER_LSTM_HIDDEN:
            config.LSTM = {**original, "hidden_size": h}
            try:
                yt, yp = run_lstm(vb)
                rows.append({"Model": "LSTM", "Setting": f"hidden units = {h}",
                             "Validation RMSE": round(metrics(yt, yp)["RMSE"], 4)})
            except ImportError as e:
                print(f"  [SKIP] LSTM: {e}")
                break
    finally:
        config.LSTM = original
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(os.path.join(config.OUTPUT_DIR, f"hyper_sensitivity_{stamp}.csv"), index=False)


# ---------- section 9: latency, idle and under load ----------

def _burn(seconds):
    end = time.time() + seconds
    while time.time() < end:
        pass


def latency_check(series, stamp):
    print("\n=== Per-reading latency of saved streaming models: idle vs under CPU load ===")
    from benchmark_stream import config_fingerprint
    import artifacts
    from stream_models import STREAM_MODEL_REGISTRY
    fp = config_fingerprint()
    start, _ = validation_span(series)
    readings = range(max(start, config.WINDOW_SIZE), max(start, config.WINDOW_SIZE) + LATENCY_READINGS)

    def measure(name, predict_one):
        st = artifacts.load_state(name, fp)
        if st is None:
            return None
        lat = []
        for k in readings:
            window = series.iloc[k - config.WINDOW_SIZE:k]
            t0 = time.perf_counter()
            predict_one(st, window, series.index[k])
            lat.append((time.perf_counter() - t0) * 1000)
        return float(np.percentile(lat, 99))

    def run_all():
        out = {}
        for name, _, _, predict_one in STREAM_MODEL_REGISTRY:
            out[name] = [measure(name, predict_one) for _ in range(LATENCY_REPEATS)]
        return out

    idle = run_all()
    workers = min(3, max(1, (mp.cpu_count() or 2) - 1))
    procs = [mp.Process(target=_burn, args=(600,), daemon=True) for _ in range(workers)]
    for p in procs:
        p.start()
    try:
        loaded = run_all()
    finally:
        for p in procs:
            p.terminate()

    rows = []
    for name in idle:
        i = [x for x in idle[name] if x is not None]
        l = [x for x in loaded[name] if x is not None]
        if not i:
            print(f"  [SKIP] {name}: no saved streaming model (run benchmark_stream.py first)")
            continue
        rows.append({"Model": name,
                     "p99 idle median (ms)": round(float(np.median(i)), 4),
                     "p99 idle range (ms)": f"{min(i):.4f} to {max(i):.4f}",
                     "p99 loaded median (ms)": round(float(np.median(l)), 4) if l else np.nan,
                     "p99 loaded range (ms)": f"{min(l):.4f} to {max(l):.4f}" if l else "n/a"})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    print(f"Load: {workers} busy CPU process(es) during the loaded runs.")
    res.to_csv(os.path.join(config.OUTPUT_DIR, f"latency_repeat_{stamp}.csv"), index=False)


# ---------- section 10: epochs (validation curve, then one test score) ----------

def _train_curve(vb, kind, epochs_max):
    import torch
    import nets
    cfg = config.LSTM if kind == "lstm" else config.CNN
    channel_first = kind == "cnn"
    scaler = nets.fit_scaler(_history(vb).values)
    model = nets.make_lstm(cfg["hidden_size"]) if kind == "lstm" else nets.make_cnn()
    Xt = torch.tensor(nets.scale(vb["X_seq_train"], scaler)).unsqueeze(1 if channel_first else -1)
    yt = torch.tensor(nets.scale(vb["y_seq_train"], scaler)).unsqueeze(-1)
    Xv = nets.scale(vb["X_seq_test"], scaler)
    yv = vb["y_seq_test"]
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = torch.nn.MSELoss()
    rng = np.random.default_rng(config.RANDOM_SEED)
    curve = []
    for _ in range(epochs_max):
        model.train()
        order = torch.as_tensor(rng.permutation(len(Xt)))
        for start in range(0, len(Xt), cfg["batch_size"]):
            idx = order[start:start + cfg["batch_size"]]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        pred = nets.unscale(nets.predict_net(model, Xv, channel_first), scaler)
        curve.append(metrics(yv, pred)["RMSE"])
    return curve


def epoch_check(bundle, series, stamp):
    print("\n=== Epochs for LSTM and 1D-CNN (chosen on validation, scored once on test) ===")
    vb = val_bundle(series)
    curves = {}
    for kind, label in [("lstm", "LSTM"), ("cnn", "1D-CNN")]:
        try:
            curves[label] = _train_curve(vb, kind, EPOCH_MAX)
        except ImportError as e:
            print(f"  [SKIP] {label}: {e}")
        except Exception as e:
            print(f"  [ERROR] {label}: {type(e).__name__}: {e}")
    if not curves:
        return
    curve_df = pd.DataFrame({"Epoch": range(1, EPOCH_MAX + 1), **curves})
    print(curve_df.round(4).to_string(index=False))
    best = {label: int(np.argmin(v)) + 1 for label, v in curves.items()}
    print("\nBest epoch count on validation: " + ", ".join(f"{k} = {v}" for k, v in best.items()))
    rows = []
    for label, fn, key in [("LSTM", run_lstm, "LSTM"), ("1D-CNN", run_1dcnn, "CNN")]:
        if label not in best:
            continue
        original = dict(config.LSTM if key == "LSTM" else config.CNN)
        try:
            test_now = metrics(*fn(bundle))["RMSE"]
            setattr(config, key, {**original, "epochs": best[label]})
            try:
                test_chosen = metrics(*fn(bundle))["RMSE"]
            finally:
                setattr(config, key, original)
        except Exception as e:
            print(f"  [ERROR] {label}: {type(e).__name__}: {e}")
            continue
        rows.append({"Model": label, "Epochs now": original["epochs"], "Test RMSE now": round(test_now, 4),
                     "Epochs chosen on validation": best[label],
                     "Test RMSE with chosen epochs": round(test_chosen, 4)})
    if rows:
        result = pd.DataFrame(rows)
        print("\n--- Test score, reported once ---")
        print(result.to_string(index=False))
        result.to_csv(os.path.join(config.OUTPUT_DIR, f"epoch_choice_{stamp}.csv"), index=False)
    curve_df.to_csv(os.path.join(config.OUTPUT_DIR, f"epoch_curve_{stamp}.csv"), index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label in curves:
        ax.plot(curve_df["Epoch"], curve_df[label], marker="o", label=label)
        ax.axvline(best[label], linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training epochs")
    ax.set_ylabel("Validation RMSE (kW)")
    ax.set_title("Validation error by epoch (dashed line = chosen on validation)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(config.OUTPUT_DIR, f"epoch_curve_{stamp}.png"), dpi=130)
    plt.close(fig)



# ---------- entry point ----------

SECTIONS = ["validation", "seeds", "rolling", "capping", "walk", "stress",
            "statistical", "hyper", "latency", "epochs"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    chosen = [s for s in SECTIONS if f"--{s}" in argv] or SECTIONS
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    df = load_data()
    series = clean_series(df)
    bundle = build_bundle(df)   # full test-period bundle, used only for the final epoch score
    if "validation" in chosen:
        validation_check(series, stamp)
    if "seeds" in chosen:
        seed_check(series, stamp)
    if "rolling" in chosen:
        rolling_check(series, stamp)
    if "capping" in chosen:
        capping_check(df, series, stamp)
    if "walk" in chosen:
        walk_check(series, stamp)
    if "stress" in chosen:
        stress_check(df, series, stamp)
    if "statistical" in chosen:
        statistical_check(series, stamp)
    if "hyper" in chosen:
        hyper_check(series, stamp)
    if "latency" in chosen:
        latency_check(series, stamp)
    if "epochs" in chosen:
        epoch_check(bundle, series, stamp)
    print(f"\nFiles saved to {config.OUTPUT_DIR}\\ with timestamp {stamp}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
