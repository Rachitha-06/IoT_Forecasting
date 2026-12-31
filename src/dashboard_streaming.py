r"""
Streaming dashboard: live view of the streaming benchmark.

Two cmd windows:
    window 1:  python src\benchmark_stream.py
    window 2:  python -m streamlit run src\dashboard.py

It follows the newest outputs\stream_log_*.csv while the benchmark runs, and
shows the final results once outputs\phase4_summary_*.csv exists.
Needs streamlit 1.37 or newer.
"""

import os

import pandas as pd
import streamlit as st

import dashboard_data as dd

REFRESH_SECONDS = 5      # how often the live panel re-reads the log
MAX_CHART_POINTS = 1500  # charts never send more points than this

st.set_page_config(page_title="IoT forecasting dashboard", layout="wide")
st.title("IoT forecasting: streaming dashboard")

runs = dd.list_runs()
if not runs:
    st.info("No stream run found yet. In a cmd window run:  python src\\benchmark_stream.py")
    st.stop()

run = st.sidebar.selectbox("Stream run", list(reversed(runs)), format_func=os.path.basename)
live = st.sidebar.toggle(f"Follow live (refresh every {REFRESH_SECONDS} s)", value=True)
window_n = st.sidebar.select_slider(
    "Points in live chart", options=[100, 300, 1000, 3000, 0], value=300,
    format_func=lambda v: "all (sampled)" if v == 0 else str(v))


@st.cache_resource
def get_log(path):
    """One reader per run. It keeps its place in the file between refreshes."""
    return dd.IncrementalLog(path)


@st.cache_data
def load_table(path, modified):
    return pd.read_csv(path)


def panel():
    df = get_log(run).refresh()
    if df.empty:
        st.info("Waiting for the first scored reading. Models are fitted before streaming "
                "starts, which can take several minutes.")
        return

    models = sorted(df["model"].unique())
    chosen = st.sidebar.multiselect("Models", models, default=models, key="chosen_models")
    shown = df[df["model"].isin(chosen)]

    counts = df.groupby("model").size()
    c1, c2, c3 = st.columns(3)
    c1.metric("Readings scored (most advanced model)", int(counts.max()))
    c2.metric("Models streaming", len(models))
    c3.metric("Latest reading", str(df["timestamp"].max()))

    tab_live, tab_acc, tab_lat, tab_final = st.tabs(
        ["Live forecast", "Accuracy over time", "Latency and cost", "Final results"])

    with tab_live:
        if not chosen:
            st.info("Select at least one model in the sidebar.")
        else:
            inspect = st.selectbox("Model to inspect", chosen, key="inspect_model")
            sub = df[df["model"] == inspect].set_index("timestamp")[["actual", "prediction"]]
            sub = sub.tail(window_n) if window_n else dd.downsample(sub, MAX_CHART_POINTS)
            st.line_chart(sub)
            st.caption("Actual reading against the forecast made one minute earlier.")

    with tab_acc:
        if shown.empty:
            st.info("Select at least one model in the sidebar.")
        else:
            rr = dd.running_rmse(shown)
            wide = rr.pivot(index="timestamp", columns="model", values="running_rmse")
            st.line_chart(dd.downsample(wide, MAX_CHART_POINTS))
            st.caption("RMSE so far for each model. Lower is better. The line settles as "
                       "more readings arrive.")

    with tab_lat:
        summ = dd.live_summary(shown)
        if summ.empty:
            st.info("Select at least one model in the sidebar.")
        else:
            st.dataframe(summ)
            st.bar_chart(summ[["p99 latency (ms)"]])
            st.caption("p99 latency is the time for the slowest 1% of forecasts. The "
                       "real-time budget is one minute per reading.")

    with tab_final:
        summary = dd.newest("phase4_summary_*.csv")
        if summary:
            st.subheader("Phase 4 summary (completed run)")
            st.dataframe(load_table(summary, os.path.getmtime(summary)))
        else:
            st.info("The final summary appears here when the benchmark finishes.")
        validation = dd.newest("phase3_validation_*.csv")
        if validation:
            st.subheader("Phase 3 validation (tree depth study)")
            st.dataframe(load_table(validation, os.path.getmtime(validation)))
        tradeoff = dd.newest("tradeoff_*.png")
        if tradeoff:
            st.subheader("Trade-off chart")
            st.image(tradeoff)


if live:
    st.fragment(run_every=REFRESH_SECONDS)(panel)()
else:
    panel()
