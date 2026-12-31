"""
Runs the whole project with one command.

    python run_all.py                  full pipeline (about 1 to 1.5 hours)
    python run_all.py --smoke          quick check on 3 days (about 5 minutes)

Stages, in order:
    1. Check that the required packages and the data file are present
    2. Phase 0: data plots                       (eda.py)
    3. Phase 1: batch comparison of all models   (train.py)
    4. Phases 3-4: streaming benchmark           (benchmark_stream.py)
       the live dashboard opens as soon as streaming starts
    5. Trade-off chart                           (plot_tradeoff.py)
    6. Robustness checks: seeds, capping, validation, epochs (robustness_checks.py)
    7. Model selection: gates and weighted ranking  (scorecard.py)

Options:
    --smoke            3-day quick run; skips stages 3 and 6
    --refit            refit every model instead of reusing saved ones
    --no-robustness    skip stage 6 (saves about 30 minutes)
    --no-dashboard     do not open the live dashboard
    --allow-synthetic  run without data\\raw.csv, using fake data (testing only)
    --dry-run          show the plan without running anything
"""

import glob
import importlib.util
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, "outputs")
DATA = os.path.join(ROOT, "data", "raw.csv")

REQUIRED = {"pandas": "pandas", "numpy": "numpy", "matplotlib": "matplotlib",
            "sklearn": "scikit-learn", "joblib": "joblib", "psutil": "psutil"}
OPTIONAL = {"paho": "real MQTT (otherwise an in-process queue is used)",
            "statsmodels": "ARIMA and Holt-Winters",
            "xgboost": "XGBoost", "torch": "LSTM and 1D-CNN",
            "streamlit": "the live dashboard", "ucimlrepo": "automatic dataset download"}


def preflight(allow_synthetic):
    print("Checking packages...")
    missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        sys.exit("Missing required packages: " + ", ".join(missing) +
                 "\nInstall them with:  pip install -r requirements.txt")
    for mod, use in OPTIONAL.items():
        if importlib.util.find_spec(mod) is None:
            print(f"  not installed: {mod} -- needed for {use}")
    if not os.path.exists(DATA) and not allow_synthetic:
        sys.exit(f"Dataset not found at {DATA}.\n"
                 "Copy your raw.csv there, or pass --allow-synthetic to test with fake data.")
    if not os.path.exists(DATA):
        print("WARNING: no data file; using fake synthetic data. Do not report these results.")


def run_stage(title, script, args=(), env=None):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)
    start = time.time()
    code = subprocess.call([sys.executable, os.path.join(SRC, script), *args],
                           cwd=ROOT, env=env or os.environ.copy())
    print(f"-- {title}: finished in {(time.time() - start) / 60:.1f} min (exit code {code})")
    if code != 0:
        sys.exit(f"\nStopped: {script} failed (see the error above).\n"
                 "Fix it, then run python run_all.py again.")


def fresh_log(since):
    return any(os.path.getmtime(f) >= since for f in glob.glob(os.path.join(OUT, "stream_log_*.csv")))


def start_dashboard():
    cmd = [sys.executable, "-m", "streamlit", "run", os.path.join(SRC, "dashboard_streaming.py")]
    kwargs = {"cwd": ROOT}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE  # its own window
    print("\nLive dashboard: http://localhost:8501  (opened in its own window)")
    return subprocess.Popen(cmd, **kwargs)


def run_benchmark(args, env, want_dashboard):
    print("\n" + "=" * 72 + "\nPhases 3-4: streaming benchmark\n" + "=" * 72)
    start = time.time()
    proc = subprocess.Popen([sys.executable, os.path.join(SRC, "benchmark_stream.py"), *args],
                            cwd=ROOT, env=env)
    dash = None
    while proc.poll() is None:
        # start the dashboard once the stream log exists, so it has data to follow
        if want_dashboard and dash is None and fresh_log(start):
            dash = start_dashboard()
        time.sleep(2)
    if want_dashboard and dash is None:
        dash = start_dashboard()  # run finished before streaming was seen; show final results
    code = proc.returncode
    print(f"-- Phases 3-4: finished in {(time.time() - start) / 60:.1f} min (exit code {code})")
    if code != 0:
        sys.exit("\nStopped: benchmark_stream.py failed (see the error above).")
    return dash


def main(argv):
    smoke = "--smoke" in argv
    refit = "--refit" in argv
    dry = "--dry-run" in argv
    want_dashboard = "--no-dashboard" not in argv
    robustness = "--no-robustness" not in argv and not smoke
    train = not smoke
    allow_synth = "--allow-synthetic" in argv

    plan = ["Data and package check", "Phase 0: data plots (eda.py)"]
    if train:
        plan.append("Phase 1: batch comparison (train.py)")
    plan.append("Phases 3-4: streaming benchmark (benchmark_stream.py)")
    plan.append("Trade-off chart (plot_tradeoff.py)")
    if robustness:
        plan.append("Robustness checks (robustness_checks.py)")
        plan.append("Model selection: gates and weighted ranking (scorecard.py)")
    print("Plan" + (" (smoke test)" if smoke else "") + ":")
    for i, step in enumerate(plan, 1):
        print(f"  {i}. {step}")
    if dry:
        return

    preflight(allow_synth)
    os.makedirs(OUT, exist_ok=True)
    started = time.time()

    run_stage("Phase 0: data plots", "eda.py")
    if train:
        run_stage("Phase 1: batch comparison", "train.py")

    env = os.environ.copy()
    env["IOT_SMOKE"] = "1" if smoke else "0"
    bench_args = ["--refit"] if refit else []
    dash = run_benchmark(bench_args, env, want_dashboard and importlib.util.find_spec("streamlit"))

    run_stage("Trade-off chart", "plot_tradeoff.py")
    if robustness:
        run_stage("Robustness checks", "robustness_checks.py")
        run_stage("Model selection: gates and weighted ranking", "scorecard.py")

    print("\n" + "=" * 72 + f"\nDONE in {(time.time() - started) / 60:.0f} minutes.\n" + "=" * 72)
    print("Key results in outputs\\:")
    for pattern in ["phase4_summary_*.csv", "tradeoff_*.png", "phase1_results_*.csv",
                    "seed_summary_*.csv", "dm_tests_*.csv", "capping_check_*.csv"]:
        files = sorted(glob.glob(os.path.join(OUT, pattern)))
        if files:
            print(f"  {os.path.basename(files[-1])}")
    print("\nHistorical dashboard (data and batch results, any time):")
    print("  python -m streamlit run src\\dashboard_historical.py")
    if dash is not None:
        print("\nThe streaming dashboard is still running at http://localhost:8501.")
        print("Close its window (or press Ctrl+C there) when you are finished with it.")


if __name__ == "__main__":
    main(sys.argv[1:])
