"""
Model selection scorecard.

Step 1, gates (a model must pass both to be scored):
  Gate 1, usefulness: validation RMSE is lower than Naive Persistence's, by
          at least config.GATE_MARGIN.
  Gate 2, device:     p99 latency, saved file size and in-memory size are within
          config.DEVICE_* limits (streaming run).

Step 2, weighted score for models that pass both gates. Each criterion is
scored 0 to 100, where 100 is best:
  accuracy     RMSE and MAE on VALIDATION data (50/50), scaled among candidates
  latency      p99 latency per reading (streaming run), log scale
  size         saved file size (streaming run), log scale
  training     fit time (shown; weight 0 by default)
  scalability  rubric in config.SCALABILITY (1 to 5, rescaled)
  robustness   seed spread, rank spread across rolling blocks, rank change
               under capping (robustness checks); missing = worst

Step 3, sensitivity: the winner under several weightings, so the report can
say whether the choice depends on the weights.

Step 4, the test score is shown once, for the winner only.

Inputs (newest file of each kind in outputs\\):
  validation_rmse_*.csv   from robustness_checks.py --validation
  phase4_summary_*.csv    from benchmark_stream.py (run_all.py)
  seed_summary_*.csv, rolling_blocks_*.csv, capping_check_*.csv
                          from robustness_checks.py (optional; missing = worst)

Run:  python src\\scorecard.py
"""

import glob
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import config
from models import MODEL_REGISTRY

BASELINE = "Naive Persistence"
CRITERIA = ["accuracy", "latency", "size", "training", "scalability", "robustness"]


def newest(pattern):
    files = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, pattern)))
    return files[-1] if files else None


def load_inputs():
    val_path = newest("validation_rmse_*.csv")
    sum_path = newest("phase4_summary_*.csv")
    if val_path is None:
        sys.exit("Missing validation results. Run:  python src\\robustness_checks.py --validation")
    if sum_path is None:
        sys.exit("Missing streaming results. Run:  python src\\benchmark_stream.py")
    val = pd.read_csv(val_path)
    summ = pd.read_csv(sum_path)
    seeds = pd.read_csv(newest("seed_summary_*.csv")) if newest("seed_summary_*.csv") else None
    blocks = pd.read_csv(newest("rolling_blocks_*.csv")) if newest("rolling_blocks_*.csv") else None
    capping = pd.read_csv(newest("capping_check_*.csv")) if newest("capping_check_*.csv") else None
    missing = [n for n, d in [("seed", seeds), ("rolling", blocks), ("capping", capping)] if d is None]
    if missing:
        print("NOTE: no " + ", ".join(missing) + " results found; their robustness parts count as worst. "
              "Run robustness_checks.py for the full scorecard.")
    return val, summ, seeds, blocks, capping, val_path, sum_path


def scale01(values):
    """Min-max scale among the candidates. 0 = best (lowest), 1 = worst (highest).
    Missing values count as worst. If all candidates are equal, everyone gets 0."""
    v = pd.Series(values, dtype=float)
    finite = v.dropna()
    out = pd.Series(0.0, index=v.index)
    if finite.empty or finite.max() == finite.min():
        out[v.isna()] = 1.0
        return out
    out = (v - finite.min()) / (finite.max() - finite.min())
    out[v.isna()] = 1.0
    return out


def gates(val, summ):
    np_row = val[val["Model"] == BASELINE]
    if np_row.empty:
        sys.exit("Naive Persistence is missing from the validation results; it is the gate reference.")
    np_rmse = float(np_row["Validation RMSE"].iloc[0])
    rows = []
    ran = set(val["Model"])
    for name, family, _ in MODEL_REGISTRY:
        if name not in ran and name != BASELINE:
            rows.append({"Model": name, "Family": family, "Validation RMSE": np.nan,
                         "Validation MAE": np.nan, "Gate 1 (beats Naive)": "not run",
                         "p99 latency (ms)": np.nan, "Saved file (KB)": np.nan,
                         "In-memory (MB)": np.nan, "Fit time (s)": np.nan,
                         "Gate 2 (device)": "not run", "passed": False})
    for _, r in val.iterrows():
        name = r["Model"]
        if name == BASELINE:
            continue
        g1 = r["Validation RMSE"] < np_rmse - config.GATE_MARGIN
        s = summ[summ["Model"] == name]
        if s.empty:
            g2, why2 = False, "no streaming result"
            p99 = kb = mem = fit = np.nan
        else:
            s = s.iloc[0]
            p99, kb, mem, fit = (float(s["p99 latency (ms)"]), float(s["Artifact (KB)"]),
                                 float(s.get("In-memory (MB)", 0.0)), float(s.get("Fit time (s)", np.nan)))
            fails = []
            if p99 > config.DEVICE_P99_MS:
                fails.append("latency")
            if kb > config.DEVICE_STORAGE_KB:
                fails.append("storage")
            if mem > config.DEVICE_MEMORY_MB:
                fails.append("memory")
            g2 = not fails
            why2 = "" if g2 else "over " + ", ".join(fails) + " limit"
        rows.append({"Model": name, "Family": r["Family"],
                     "Validation RMSE": round(float(r["Validation RMSE"]), 4),
                     "Validation MAE": round(float(r["Validation MAE"]), 4),
                     "Gate 1 (beats Naive)": "pass" if g1 else "fail",
                     "p99 latency (ms)": p99, "Saved file (KB)": kb,
                     "In-memory (MB)": mem, "Fit time (s)": fit,
                     "Gate 2 (device)": "pass" if g2 else f"fail: {why2}",
                     "passed": bool(g1 and g2)})
    return pd.DataFrame(rows)


def robustness_parts(names, seeds, blocks, capping):
    """Three raw robustness measures per model. Lower is better; NaN = missing."""
    out = pd.DataFrame(index=names, dtype=float)
    out["seed_std"] = np.nan
    out["rank_spread"] = np.nan
    out["cap_shift"] = np.nan
    if seeds is not None:
        s = seeds.set_index("Model")["std"]
        out["seed_std"] = s.reindex(names).values
    if blocks is not None:
        b = blocks.set_index("Model")
        cols = [c for c in b.columns if c.startswith("Block")]
        ranks = b[cols].rank(axis=0, method="min")
        out["rank_spread"] = ranks.std(axis=1, ddof=0).reindex(names).values
    if capping is not None:
        c = capping.set_index("Model")
        # current names from robustness_checks.py; older files used the short names
        if "RMSE capped model, capped actuals" in c.columns:
            cap_col, unc_col = "RMSE capped model, capped actuals", "RMSE capped model, uncapped actuals"
        else:
            cap_col, unc_col = "RMSE (capped actuals)", "RMSE (uncapped actuals)"
        r_cap = c[cap_col].rank(method="min")
        r_unc = c[unc_col].rank(method="min")
        out["cap_shift"] = (r_cap - r_unc).abs().reindex(names).values
    return out


def score_candidates(cands, weights, seeds, blocks, capping, scal_map):
    names = cands["Model"].tolist()
    d = cands.set_index("Model")
    acc = 0.5 * scale01(d["Validation RMSE"]).values + 0.5 * scale01(d["Validation MAE"]).values
    lat = scale01(np.log10(np.maximum(d["p99 latency (ms)"].values, 0.001))).values
    size = scale01(np.log10(np.maximum(d["Saved file (KB)"].values, 0.1))).values
    train = scale01(np.log10(np.maximum(d["Fit time (s)"].values, 0.1))).values
    scal_avg = np.array([np.mean(list(scal_map[n].values())) for n in names])
    rob_parts = robustness_parts(names, seeds, blocks, capping)
    rob = np.mean([scale01(rob_parts[c].values).values for c in
                   ["seed_std", "rank_spread", "cap_shift"]], axis=0)

    scores = pd.DataFrame(index=names)
    scores["accuracy"] = 100 * (1 - acc)
    scores["latency"] = 100 * (1 - lat)
    scores["size"] = 100 * (1 - size)
    scores["training"] = 100 * (1 - train)
    scores["scalability"] = 100 * (scal_avg - 1) / 4
    scores["robustness"] = 100 * (1 - rob)
    total_w = sum(weights[c] for c in CRITERIA)
    scores["total"] = sum(weights[c] * scores[c] for c in CRITERIA) / total_w
    return scores.join(rob_parts)


def sensitivity(cands, seeds, blocks, capping, scal_map):
    base = config.SCORECARD_WEIGHTS
    others = [c for c in CRITERIA if c != "accuracy"]

    def with_accuracy(acc_w):
        rest = 100 - acc_w
        base_rest = sum(base[c] for c in others)
        return {"accuracy": acc_w, **{c: (base[c] / base_rest * rest if base_rest else 0) for c in others}}

    scenarios = {
        "Default weights": dict(base),
        "Accuracy 30%": with_accuracy(30),
        "Accuracy 50%": with_accuracy(50),
        "Equal weights": {c: 1 for c in CRITERIA},
        "No scalability": {**base, "scalability": 0},
    }
    rows = []
    for label, w in scenarios.items():
        s = score_candidates(cands, w, seeds, blocks, capping, scal_map)
        order = s["total"].sort_values(ascending=False)
        rows.append({"Scenario": label, "Winner": order.index[0],
                     "Winner score": round(order.iloc[0], 1),
                     "Runner-up": order.index[1] if len(order) > 1 else "",
                     "Runner-up score": round(order.iloc[1], 1) if len(order) > 1 else np.nan})
    return pd.DataFrame(rows)


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    weights = config.SCORECARD_WEIGHTS
    if abs(sum(weights.values()) - 100) > 1e-9:
        sys.exit(f"SCORECARD_WEIGHTS must sum to 100, but sum to {sum(weights.values())}.")

    val, summ, seeds, blocks, capping, val_path, sum_path = load_inputs()
    print(f"Validation results: {os.path.basename(val_path)}")
    print(f"Streaming results:  {os.path.basename(sum_path)}")

    print("\n=== Parameters used ===")
    print(f"Gate 1: validation RMSE below Naive Persistence by at least {config.GATE_MARGIN} kW")
    print(f"Gate 2: p99 latency <= {config.DEVICE_P99_MS} ms, saved file <= {config.DEVICE_STORAGE_KB} KB, "
          f"in-memory <= {config.DEVICE_MEMORY_MB} MB  (default limits, not a real device)")
    print("Weights (%): " + ", ".join(f"{k} {v}" for k, v in weights.items()))

    g = gates(val, summ)
    print("\n=== Gates ===")
    print(g.to_string(index=False))
    cands = g[g["passed"]].copy()
    if cands.empty:
        print("\nNo model passes both gates. Nothing to rank.")
        return
    scal_map = {n: config.SCALABILITY[n] for n in cands["Model"] if n in config.SCALABILITY}
    missing_rubric = [n for n in cands["Model"] if n not in scal_map]
    if missing_rubric:
        sys.exit("No scalability rubric for: " + ", ".join(missing_rubric) + " (add them to config.SCALABILITY)")

    s = score_candidates(cands, weights, seeds, blocks, capping, scal_map)
    table = cands.set_index("Model").join(s, how="left")
    table = table.sort_values("total", ascending=False)
    table["Rank"] = range(1, len(table) + 1)
    winner = table.index[0]
    table["Test RMSE (reported once)"] = np.nan
    summ_row = summ[summ["Model"] == winner]
    if not summ_row.empty:
        table.loc[winner, "Test RMSE (reported once)"] = float(summ_row["RMSE"].iloc[0])

    print("\n=== Scores (0 to 100, higher is better) ===")
    show = ["Rank", "Validation RMSE", "accuracy", "latency", "size", "training",
            "scalability", "robustness", "total", "Test RMSE (reported once)"]
    print(table[show].round({"Validation RMSE": 3, "Test RMSE (reported once)": 4, "total": 1}).round(1).to_string())
    print(f"\nWinner under the default weights: {winner}")

    sens = sensitivity(cands, seeds, blocks, capping, scal_map)
    print("\n=== Sensitivity to the weights ===")
    print(sens.to_string(index=False))
    if sens["Winner"].nunique() == 1:
        print(f"The winner is {winner} under every weighting tested.")
    else:
        print("The winner changes with the weights. Say so in the report.")

    table.reset_index().to_csv(os.path.join(config.OUTPUT_DIR, f"ranking_{stamp}.csv"), index=False)
    g.to_csv(os.path.join(config.OUTPUT_DIR, f"ranking_gates_{stamp}.csv"), index=False)
    sens.to_csv(os.path.join(config.OUTPUT_DIR, f"ranking_sensitivity_{stamp}.csv"), index=False)
    print(f"\nSaved ranking_{stamp}.csv, ranking_gates_{stamp}.csv and ranking_sensitivity_{stamp}.csv")


if __name__ == "__main__":
    main()
