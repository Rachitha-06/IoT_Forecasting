"""
Phase 4, objective 4: the accuracy trade-off.

Reads the newest outputs/phase4_summary_*.csv and draws RMSE against
(a) p99 latency and (b) model size on disk. A model is on the Pareto frontier
if no other model is at least as good on both axes and strictly better on one.
Frontier models are the only defensible "best trade-off" candidates.

Run: python src/plot_tradeoff.py
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

FAMILY_COLORS = {
    "Baseline": "#808080",
    "Statistical": "#2C5F8A",
    "Machine Learning": "#2E8B57",
    "Deep Learning": "#B5651D",
}


def newest_summary():
    files = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "phase4_summary_*.csv")))
    if not files:
        raise SystemExit("No phase4_summary_*.csv in outputs/. Run benchmark_stream.py first.")
    return files[-1]


def frontier(df, xcol, ycol):
    on = []
    for _, r in df.iterrows():
        dominated = ((df[xcol] <= r[xcol]) & (df[ycol] <= r[ycol])
                     & ((df[xcol] < r[xcol]) | (df[ycol] < r[ycol]))).any()
        on.append(not dominated)
    return pd.Series(on, index=df.index)


def draw(ax, df, xcol, ycol, xlabel, title):
    on = frontier(df, xcol, ycol)
    for fam, sub in df.groupby("Family"):
        ax.scatter(sub[xcol], sub[ycol], s=60, color=FAMILY_COLORS.get(fam, "black"), label=fam)
    for _, r in df.iterrows():
        ax.annotate(r["Model"], (r[xcol], r[ycol]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    f = df[on].sort_values(xcol)
    ax.plot(f[xcol], f[ycol], "k--", linewidth=1, label="Pareto frontier")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("RMSE (one-step forecast)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return on


def main():
    path = newest_summary()
    df = pd.read_csv(path)
    df = df.dropna(subset=["RMSE", "p99 latency (ms)"]).copy()
    df["Artifact (KB)"] = df["Artifact (KB)"].fillna(0.1).clip(lower=0.1)
    df["p99 latency (ms)"] = df["p99 latency (ms)"].clip(lower=1e-6)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    on_lat = draw(axes[0], df, "p99 latency (ms)", "RMSE",
                  "p99 latency per reading (ms, log scale)", "Accuracy vs latency")
    on_mem = draw(axes[1], df, "Artifact (KB)", "RMSE",
                  "Model size on disk (KB, log scale)", "Accuracy vs model size")
    fig.suptitle(f"Trade-off from {os.path.basename(path)}")
    plt.tight_layout()

    stamp = os.path.basename(path).replace("phase4_summary_", "").replace(".csv", "")
    out = os.path.join(config.OUTPUT_DIR, f"tradeoff_{stamp}.png")
    plt.savefig(out, dpi=130)
    plt.close()

    table = df[["Model", "Family", "RMSE", "p99 latency (ms)", "Artifact (KB)"]].copy()
    table["Frontier (latency)"] = on_lat.values
    table["Frontier (size)"] = on_mem.values
    print(table.sort_values("RMSE").to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
