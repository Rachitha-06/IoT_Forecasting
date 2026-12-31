"""
Phase 1 -- batch run: fit each model once and forecast the whole test period
(about 19,440 steps ahead). Every setting comes from config.py.

Run: python src\\train.py
"""

import os
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from eda import load_data
from features import (clean_series, chronological_split, make_tabular_features,
                      make_sequences, metrics)
from models import MODEL_REGISTRY, LAST_TIMING

WINDOW_SIZE = config.DL_WINDOW  # sequence length for LSTM and 1D-CNN

FAMILY_COLORS = {
    "Baseline": "#808080",
    "Statistical": "#2C5F8A",
    "Machine Learning": "#2E8B57",
    "Deep Learning": "#B5651D",
}


def build_bundle(df):
    series = clean_series(df, train_frac=config.TRAIN_FRAC)
    train_raw, val_raw, test_raw = chronological_split(series, config.TRAIN_FRAC, config.VAL_FRAC)
    test_start = test_raw.index[0]

    print(f"Series: {len(series)} points | train: {len(train_raw)} | "
          f"val: {len(val_raw)} | test: {len(test_raw)}")
    print(f"Test period starts at {test_start}")

    X_tab, y_tab = make_tabular_features(series, n_lags=config.TREE_LAGS,
                                         roll_windows=config.TREE_ROLL_WINDOWS)
    tab_train = X_tab.index < test_start
    X_seq, y_seq, seq_idx = make_sequences(series, window_size=WINDOW_SIZE)
    seq_train = seq_idx < test_start

    return {
        "full_series": series,
        "train_raw": train_raw, "val_raw": val_raw, "test_raw": test_raw,
        "X_tab_train": X_tab[tab_train], "y_tab_train": y_tab[tab_train],
        "X_tab_test": X_tab[~tab_train], "y_tab_test": y_tab[~tab_train],
        "X_seq_train": X_seq[seq_train], "y_seq_train": y_seq[seq_train],
        "X_seq_test": X_seq[~seq_train], "y_seq_test": y_seq[~seq_train],
        "seq_test_idx": seq_idx[~seq_train],
    }


def run_all_models(bundle):
    results, predictions = [], {}
    for name, family, fn in MODEL_REGISTRY:
        LAST_TIMING.clear()
        try:
            y_true, y_pred = fn(bundle)
        except ImportError as e:
            print(f"  [SKIP] {name:20s} package missing: {e}")
            continue
        except Exception as e:
            print(f"  [ERROR] {name:20s} {type(e).__name__}: {e}")
            continue
        fit_s = LAST_TIMING.get("fit", 0.0)
        predict_s = LAST_TIMING.get("predict", 0.0)
        m = metrics(y_true, y_pred)
        m.update({"Model": name, "Family": family,
                  "Fit time (s)": round(fit_s, 3),
                  "Predict time (s)": round(predict_s, 3),
                  "Predict per reading (ms)": round(1000 * predict_s / len(y_true), 4)})
        results.append(m)
        predictions[name] = (y_true, y_pred)
        print(f"  [OK]   {name:20s} RMSE={m['RMSE']:>8.4f}  MAE={m['MAE']:>8.4f}  "
              f"MAPE={m['MAPE_%']:>7.2f}%  fit {fit_s:7.2f}s  predict {predict_s:7.2f}s")
    return pd.DataFrame(results), predictions


def _index_for(family, bundle):
    if family in ("Baseline", "Statistical"):
        return bundle["test_raw"].index
    if family == "Machine Learning":
        return bundle["X_tab_test"].index
    return bundle["seq_test_idx"]


def plot_predictions(bundle, predictions, n_points=400, out_path=None):
    """One panel per model, laid out as 4 family rows x 2 columns."""
    window_idx = bundle["test_raw"].index[:n_points]
    actual = bundle["full_series"].loc[window_idx]
    fig, axes = plt.subplots(4, 2, figsize=(13, 14))

    for row, family in enumerate(["Baseline", "Statistical", "Machine Learning", "Deep Learning"]):
        models = [n for n, fam, _ in MODEL_REGISTRY if fam == family]
        for col, name in enumerate(models):
            ax = axes[row, col]
            ax.plot(actual.index, actual.values, color="black", linewidth=1.2, label="Actual")
            if name in predictions:
                _, y_pred = predictions[name]
                s = pd.Series(y_pred, index=_index_for(family, bundle))
                s = s[s.index.isin(window_idx)]
                ax.plot(s.index, s.values, color=FAMILY_COLORS[family], linewidth=1.2,
                        alpha=0.9, label=name)
            else:
                ax.text(0.5, 0.5, "Skipped here\n(package unavailable)",
                        transform=ax.transAxes, ha="center", va="center", color="gray")
            ax.set_title(f"{family}: {name}", fontsize=10)
            ax.legend(fontsize=7, loc="upper right")
            ax.tick_params(axis="x", rotation=25, labelsize=6)

    fig.suptitle(f"Actual vs. predicted, first {n_points} test points (batch)", fontsize=13)
    plt.tight_layout()
    if out_path is None:
        out_path = os.path.join(config.OUTPUT_DIR, "phase1_predictions.png")
    plt.savefig(out_path, dpi=130)
    plt.close()
    print(f"Saved prediction plot to {out_path}")


def save_predictions(bundle, predictions, path):
    """One row per model per test reading, so the historical dashboard can plot them."""
    family_of = {name: family for name, family, _ in MODEL_REGISTRY}
    parts = []
    for name, (y_true, y_pred) in predictions.items():
        idx = _index_for(family_of[name], bundle)
        parts.append(pd.DataFrame({"timestamp": idx, "model": name,
                                   "actual": y_true, "prediction": y_pred}))
    pd.concat(parts, ignore_index=True).to_csv(path, index=False)
    print(f"Saved predictions to {path}")


def check_baselines_beaten(results_df):
    if results_df.empty:
        return
    base = results_df[results_df["Family"] == "Baseline"]["RMSE"]
    if base.empty:
        return
    best = base.min()
    real = results_df[results_df["Family"] != "Baseline"]
    print(f"\nBest baseline RMSE: {best:.4f}")
    if real.empty:
        return
    beat = real[real["RMSE"] < best]
    lost = real[real["RMSE"] >= best]
    if not beat.empty:
        print(f"Models beating the best baseline: {', '.join(beat['Model'])}")
    if not lost.empty:
        print(f"Models NOT beating the best baseline: {', '.join(lost['Model'])}")


if __name__ == "__main__":
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    df = load_data()
    bundle = build_bundle(df)

    print("\nRunning all 8 models on the identical test period...\n")
    results_df, predictions = run_all_models(bundle)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not results_df.empty:
        print("\n--- Results (sorted by RMSE) ---")
        cols = ["Model", "Family", "RMSE", "MAE", "MAPE_%", "Fit time (s)", "Predict time (s)", "Predict per reading (ms)"]
        print(results_df[cols].sort_values("RMSE").to_string(index=False))
        path = os.path.join(config.OUTPUT_DIR, f"phase1_results_{stamp}.csv")
        results_df[cols].to_csv(path, index=False)
        print(f"\nSaved to {path}")

    if predictions:
        save_predictions(bundle, predictions,
                         os.path.join(config.OUTPUT_DIR, f"phase1_predictions_{stamp}.csv"))
        plot_predictions(bundle, predictions,
                         out_path=os.path.join(config.OUTPUT_DIR, f"phase1_predictions_{stamp}.png"))
    check_baselines_beaten(results_df)
