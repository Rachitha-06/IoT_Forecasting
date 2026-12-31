"""
Phases 3 and 4 in one run.

Phase 3 (training):
  * a validation-only depth study for the tree models (the test set is never used),
  * fits each of the eight models once on all history before the test period,
    or loads a saved copy from outputs/artifacts/ if config.py has not changed,
  * saves every fitted model to outputs/artifacts/.

Phase 4 (benchmarking):
  * streams the test period through the broker one reading at a time,
  * reports one-step accuracy, latency (mean, p95, p99), throughput,
    model size on disk, in-memory size, and the share of the real-time budget used,
  * writes outputs/phase4_summary_<timestamp>.csv (plot_tradeoff.py reads it).

Commands (Windows cmd):
  python src/benchmark_stream.py               reuse saved models when config matches
  python src/benchmark_stream.py --refit       refit every model
  set IOT_SMOKE=1                              quick 3-day test run (then: set IOT_SMOKE=)
"""

import gc
import hashlib
import os
import sys
import threading
import time
from datetime import datetime

import pandas as pd

import config
from eda import load_data
from features import clean_series, chronological_split, make_tabular_features, metrics
from stream import make_broker, run_producer, run_consumer, summarize
from stream_models import STREAM_MODEL_REGISTRY
from artifacts import save_state, load_state, artifact_bytes

try:
    import psutil
except ImportError:
    psutil = None


def config_fingerprint():
    keys = sorted(k for k in vars(config)
                  if k.isupper() and k not in ("DATA_PATH", "OUTPUT_DIR", "ARTIFACT_DIR"))
    blob = repr([(k, getattr(config, k)) for k in keys])
    return hashlib.md5(blob.encode()).hexdigest()


def prepare_series():
    series = clean_series(load_data())
    if config.SMOKE:
        series = series.iloc[: 3 * 24 * 60 // config.SAMPLE_MINUTES]
    _train, _val, test = chronological_split(series, config.TRAIN_FRAC, config.VAL_FRAC)
    history = series.iloc[: len(series) - len(test)]
    return series, history, test


def validation_depth_study(series, stamp):
    """Phase 3: compare tree depths on the VALIDATION slice only. The results
    are written to a CSV. config.py is never changed automatically; you read
    the CSV and decide."""
    from sklearn.ensemble import RandomForestRegressor

    X, y = make_tabular_features(series, n_lags=config.TREE_LAGS,
                                 roll_windows=config.TREE_ROLL_WINDOWS)
    n = len(series)
    val_start = series.index[int(n * config.TRAIN_FRAC)]
    test_start = series.index[int(n * (config.TRAIN_FRAC + config.VAL_FRAC))]
    tr = X.index < val_start
    va = (X.index >= val_start) & (X.index < test_start)

    rows = []
    print("Validation depth study (Random Forest):")
    for depth in config.RF_DEPTH_GRID:
        model = RandomForestRegressor(**{**config.RF, "max_depth": depth})
        model.fit(X[tr], y[tr])
        mt = metrics(y[va].values, model.predict(X[va]))
        rows.append({"model": "Random Forest", "max_depth": depth,
                     "val_RMSE": mt["RMSE"], "val_MAE": mt["MAE"], "val_MAPE_%": mt["MAPE_%"]})
        print(f"  depth={depth:<3d} validation RMSE={mt['RMSE']:.4f}")

    try:
        from xgboost import XGBRegressor
        print("Validation depth study (XGBoost):")
        for depth in config.XGB_DEPTH_GRID:
            model = XGBRegressor(**{**config.XGB, "max_depth": depth})
            model.fit(X[tr], y[tr])
            mt = metrics(y[va].values, model.predict(X[va]))
            rows.append({"model": "XGBoost", "max_depth": depth,
                         "val_RMSE": mt["RMSE"], "val_MAE": mt["MAE"], "val_MAPE_%": mt["MAPE_%"]})
            print(f"  depth={depth:<3d} validation RMSE={mt['RMSE']:.4f}")
    except ImportError as e:
        print(f"  XGBoost study skipped ({e})")

    df = pd.DataFrame(rows)
    path = os.path.join(config.OUTPUT_DIR, f"phase3_validation_{stamp}.csv")
    df.to_csv(path, index=False)
    best = df.loc[df.groupby("model")["val_RMSE"].idxmin(), ["model", "max_depth", "val_RMSE"]]
    print("Best depth on validation:")
    print(best.to_string(index=False))
    print(f"Currently used in config.py: RF max_depth={config.RF['max_depth']}, "
          f"XGB max_depth={config.XGB['max_depth']}\n")
    return path


def measure_memory(names, fp):
    """Approximate in-memory size of each loaded model: how much this process's
    resident memory grows when the saved model is loaded. One warm-up load is
    discarded first, so one-time imports (torch, statsmodels) are not charged
    to whichever model happens to load first."""
    if psutil is None:
        return {}
    for name in names:
        try:
            load_state(name, fp)
        except Exception:
            pass
    proc = psutil.Process()
    out = {}
    for name in names:
        gc.collect()
        before = proc.memory_info().rss
        try:
            st = load_state(name, fp)
        except Exception:
            out[name] = float("nan")
            continue
        after = proc.memory_info().rss
        out[name] = round((after - before) / 1e6, 2)
        del st
        gc.collect()
    return out


def artifact_kb(name):
    b = artifact_bytes(name)
    return round(b / 1024, 1) if b == b else float("nan")


def main():
    refit = "--refit" in sys.argv
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    fp = config_fingerprint()

    mode = "SMOKE TEST (3 days)" if config.SMOKE else "full run"
    print(f"Mode: {mode} | refit: {refit} | config fingerprint: {fp[:10]}")

    series, history, test = prepare_series()
    print(f"Series: {len(series)} | history before test: {len(history)} | test: {len(test)}")
    print(f"Test period: {test.index[0]} to {test.index[-1]}\n")

    # ---- Phase 3a: validation study
    if config.SMOKE:
        print("Validation depth study skipped in smoke mode.\n")
    else:
        validation_depth_study(series, stamp)

    # ---- Phase 3b: fit or load every model
    print("--- Phase 3: fit or load every model ---")
    ready, skipped = [], []
    for name, family, fit_fn, predict_fn in STREAM_MODEL_REGISTRY:
        state, source, fit_s = None, "", float("nan")
        if not refit:
            try:
                state = load_state(name, fp)
            except Exception as e:
                print(f"  [RELOAD] {name}: saved model could not be loaded "
                      f"({type(e).__name__}: {e}); refitting")
                state = None
            if state is not None:
                source = "loaded"
                print(f"  [LOAD] {name:18s} saved model reused")
        if state is None:
            t0 = time.perf_counter()
            try:
                state = fit_fn(history)
            except ImportError as e:
                print(f"  [SKIP] {name:18s} package missing: {e}")
                skipped.append(name)
                continue
            except Exception as e:
                print(f"  [ERROR] {name:18s} fit failed: {type(e).__name__}: {e}")
                skipped.append(name)
                continue
            fit_s = time.perf_counter() - t0
            save_state(name, state, fp)
            source = "fitted"
            print(f"  [FIT]  {name:18s} {fit_s:8.2f}s  saved to outputs/artifacts/")
        ready.append((name, family, state, predict_fn, fit_s, source))

    if not ready:
        print("\nNo models available. Nothing to stream.")
        return

    # ---- Phase 4: stream the test period through the broker
    print(f"\n--- Phase 4: streaming {len(test)} readings through the broker ---")
    fitted = [(n, f, s, p) for n, f, s, p, _, _ in ready]
    broker = make_broker()
    holder, errors = {}, {}
    log_path = os.path.join(config.OUTPUT_DIR, f"stream_log_{stamp}.csv")

    def consume():
        try:
            holder["results"] = run_consumer(broker, fitted, warmup=history,
                                               log_path=log_path)
        except Exception as e:
            errors["e"] = e

    consumer = threading.Thread(target=consume)
    consumer.start()
    run_producer(test, broker)
    consumer.join()
    broker.close()
    if "e" in errors:
        raise errors["e"]
    results = holder["results"]

    # ---- Phase 4: accuracy, latency, memory, budget
    acc_rows = []
    for name, family, _s, _p, _f, _src in ready:
        r = results[name]
        acc_rows.append({"Model": name, "Family": family, "Scored": len(r["preds"]),
                         **metrics(r["actuals"], r["preds"])})
    summary = pd.DataFrame(acc_rows).merge(summarize(results), on="Model", how="left")

    print("\n--- Measuring memory of each saved model ---")
    mem = measure_memory([n for n, *_ in ready], fp)

    summary["Source"] = summary["Model"].map({n: src for n, _, _, _, _, src in ready})
    summary["Fit time (s)"] = summary["Model"].map({n: f for n, _, _, _, f, _ in ready}).round(2)
    summary["Artifact (KB)"] = summary["Model"].map(artifact_kb)
    summary["In-memory (MB)"] = summary["Model"].map(mem)
    summary["Budget used (%)"] = (summary["p99 latency (ms)"] / config.BUDGET_MS * 100).round(6)

    cols = ["Model", "Family", "Scored", "RMSE", "MAE", "MAPE_%",
            "Mean latency (ms)", "p95 latency (ms)", "p99 latency (ms)",
            "Throughput (pred/s)", "Budget used (%)",
            "Artifact (KB)", "In-memory (MB)", "Fit time (s)", "Source"]
    summary = summary[cols].sort_values("RMSE")

    print(f"\nReal-time budget: {config.BUDGET_MS} ms per reading "
          f"(one reading every {config.SAMPLE_MINUTES} minute(s))")
    print(summary.to_string(index=False))
    if skipped:
        print(f"\nNOT RUN (see messages above): {', '.join(skipped)}")

    path = os.path.join(config.OUTPUT_DIR, f"phase4_summary_{stamp}.csv")
    summary.to_csv(path, index=False)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
