r"""
Historical dashboard: the dataset, its patterns, and the batch (Phase 1) results.

Run from the project folder:
    python -m streamlit run src\dashboard_historical.py

The batch results tab shows, for each model, its error values (RMSE, MAE,
MAPE), its fit time, its predict time, and the size of its saved file.
The live streaming view is a separate file: dashboard_streaming.py.
"""

import os

import numpy as np
import pandas as pd
import streamlit as st

import artifacts
import config
import dashboard_data as dd
from eda import load_data
from features import clean_series, chronological_split

MAX_POINTS = 1500
DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}

st.set_page_config(page_title="IoT forecasting: historical", layout="wide")
st.title("IoT forecasting: historical data and batch results")

if not os.path.exists(config.DATA_PATH):
    st.warning("No data\\raw.csv found, so this page shows fake synthetic data. "
               "Do not use these numbers.")


@st.cache_data
def load_series():
    raw = load_data()
    series = clean_series(raw)
    val_part, test_part = chronological_split(series, config.TRAIN_FRAC, config.VAL_FRAC)[1:]
    return raw, series, val_part.index[0], test_part.index[0]


@st.cache_data
def load_predictions(path, modified):
    return pd.read_csv(path, parse_dates=["timestamp"])


@st.cache_data
def load_table(path, modified):
    return pd.read_csv(path)


def quality_counts(raw, series):
    base = raw.drop_duplicates("timestamp").set_index("timestamp")["sensor_value"].sort_index()
    missing = int(base.isna().sum())
    base = base.interpolate().ffill().bfill()
    train = base.iloc[: int(len(base) * config.TRAIN_FRAC)]
    q1, q3 = train.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "Rows in file": f"{len(raw):,}",
        "Duplicate timestamps removed": f"{int(raw.duplicated('timestamp').sum()):,}",
        "Missing readings filled": f"{missing:,}",
        "Readings capped as outliers": f"{int(((base < lo) | (base > hi)).sum()):,}",
        "Cap limits (kW)": f"{lo:.3f} to {hi:.3f}",
    }


def saved_kb(name):
    """Size of the model's saved file in KB, or None if it hasn't been saved yet."""
    b = artifacts.artifact_bytes(name)
    return round(b / 1024, 1) if b == b else None


def saved_total_mb():
    total = 0
    if os.path.isdir(config.ARTIFACT_DIR):
        for root, _, files in os.walk(config.ARTIFACT_DIR):
            total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return total / 1e6


raw, series, val_start, test_start = load_series()

tab_data, tab_pattern, tab_batch, tab_pred, tab_select = st.tabs(
    ["The data", "Daily and weekly pattern", "Batch results", "Predictions", "Model selection"])

with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Readings", f"{len(series):,}")
    c2.metric("First reading", str(series.index[0]))
    c3.metric("Last reading", str(series.index[-1]))
    c4.metric("Test period starts", str(test_start))

    wide = pd.DataFrame(index=series.index)
    wide["Train"] = series.where(series.index < val_start)
    wide["Validation"] = series.where((series.index >= val_start) & (series.index < test_start))
    wide["Test"] = series.where(series.index >= test_start)
    st.line_chart(dd.downsample(wide, MAX_POINTS))
    st.caption("Cleaned readings in kilowatts. The three colours are the time periods. "
               "Models are trained only on the first two, and scored on the last.")

    st.subheader("Data quality")
    st.table(pd.Series(quality_counts(raw, series), name="Value").to_frame())
    st.caption("Cleaning removes duplicate timestamps, fills gaps, and caps extreme readings "
               "to limits learned from the training period only.")

with tab_pattern:
    st.subheader("Average reading by hour of day")
    st.bar_chart(series.groupby(series.index.hour).mean().rename("Mean reading (kW)"))
    st.caption("Usage peaks at certain hours. Models that look at the hour of day can use this.")
    st.subheader("Average reading by day of week")
    by_day = series.groupby(series.index.dayofweek).mean()
    st.bar_chart(by_day.rename(index=DAY_NAMES).rename("Mean reading (kW)"))

with tab_batch:
    results = dd.newest("phase1_results_*.csv")
    if results is None:
        st.info("No batch results yet. Run train.py (or run_all.py) first.")
    else:
        table = load_table(results, os.path.getmtime(results)).copy()
        table["Saved file (KB)"] = table["Model"].map(saved_kb)
        columns = ["Model", "Family", "RMSE", "MAE", "MAPE_%",
                   "Fit time (s)", "Predict time (s)", "Predict per reading (ms)",
                   "Fit+Predict Time (s)", "Saved file (KB)"]
        shown = table[[c for c in columns if c in table.columns]]
        st.subheader("Batch results: errors, timing and storage")
        st.dataframe(shown)
        st.caption(f"Total saved models on disk: {saved_total_mb():.1f} MB. "
                   "Fit time: learning. Predict time: forecasting the whole test period. "
                   "Predict per reading: predict time divided by the number of test readings. "
                   "Saved file: the size of each model's file on disk; blank means the model "
                   "has not been saved yet (run the streaming benchmark or run_all.py).")
        st.subheader("RMSE by model")
        st.bar_chart(table.set_index("Model")["RMSE"].sort_values())
        st.caption("Batch RMSE. Each model is one-step ahead, so the errors are comparable. "
                   "For the streamed comparison, use the streaming dashboard.")
    validation = dd.newest("phase3_validation_*.csv")
    if validation is not None:
        st.subheader("Tree depth study (validation data only)")
        st.dataframe(load_table(validation, os.path.getmtime(validation)))

with tab_pred:
    pred_path = dd.newest("phase1_predictions_*.csv")
    if pred_path is None:
        st.info("No batch predictions yet. Run train.py (or run_all.py) first.")
    else:
        preds = load_predictions(pred_path, os.path.getmtime(pred_path))
        models = sorted(preds["model"].unique())
        model = st.selectbox("Model", models)
        n_points = st.select_slider("Test points shown", options=[400, 1000, 3000, 0], value=400,
                                    format_func=lambda v: "all (sampled)" if v == 0 else str(v))
        sub = preds[preds["model"] == model].set_index("timestamp")[["actual", "prediction"]]
        rmse = float(np.sqrt(((sub["actual"] - sub["prediction"]) ** 2).mean()))
        st.metric(f"{model}: RMSE over the whole test period", f"{rmse:.4f} kW")
        view = sub.iloc[:n_points] if n_points else dd.downsample(sub, MAX_POINTS)
        st.line_chart(view)
        st.caption("Actual readings against this model's batch forecast.")


with tab_select:
    st.subheader("Parameters used to rank the models")
    st.caption("Device limits are default assumptions until the target device is known.")
    limits = pd.DataFrame([
        ("Gate 1: usefulness", f"Validation RMSE below Naive Persistence by at least {config.GATE_MARGIN} kW"),
        ("Gate 2: p99 latency", f"at most {config.DEVICE_P99_MS:,} ms per reading"),
        ("Gate 2: saved file", f"at most {config.DEVICE_STORAGE_KB:,} KB"),
        ("Gate 2: in-memory size", f"at most {config.DEVICE_MEMORY_MB} MB"),
    ], columns=["Parameter", "Setting"])
    st.table(limits)

    what = {
        "accuracy": "Validation RMSE and MAE (50/50), scaled among models that pass both gates",
        "latency": "p99 latency per reading, streaming run, log scale",
        "size": "Saved file size, streaming run, log scale",
        "training": "Fit time (shown; weight 0 by default)",
        "scalability": "Rubric below, rescaled from 1-5 to 0-100",
        "robustness": "Seed spread, rank spread across rolling blocks, rank change under capping",
    }
    weights = pd.DataFrame([(k, v, what[k]) for k, v in config.SCORECARD_WEIGHTS.items()],
                           columns=["Criterion", "Weight (%)", "What it measures"])
    st.subheader("Weights")
    st.table(weights)

    st.subheader("Scalability rubric (1 = worst, 5 = best; judgement scores)")
    rubric = pd.DataFrame.from_dict(config.SCALABILITY, orient="index")
    st.dataframe(rubric)

    ranking = dd.newest("ranking_[0-9]*.csv")
    gates = dd.newest("ranking_gates_*.csv")
    sens = dd.newest("ranking_sensitivity_*.csv")
    if ranking is None:
        st.info("No ranking yet. Run scorecard.py (or run_all.py) first.")
    else:
        st.subheader("Gates")
        if gates is not None:
            st.dataframe(load_table(gates, os.path.getmtime(gates)))
        table = load_table(ranking, os.path.getmtime(ranking))
        st.subheader("Scores (0 to 100, higher is better)")
        keep = [c for c in ["Rank", "Model", "Validation RMSE", "accuracy", "latency", "size",
                            "training", "scalability", "robustness", "total",
                            "Test RMSE (reported once)"] if c in table.columns]
        st.dataframe(table[keep])
        st.bar_chart(table.set_index("Model")["total"].sort_values())
        winner = table.sort_values("total", ascending=False)["Model"].iloc[0]
        st.metric("Winner under the default weights", winner)
        st.caption("Test RMSE is shown only for the winner, and only once, as the reported number.")
        if sens is not None:
            st.subheader("Sensitivity to the weights")
            st.dataframe(load_table(sens, os.path.getmtime(sens)))
            st.caption("If the winner changes between scenarios, the report should say so.")
