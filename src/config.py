"""
Every setting the project uses, in one place.

Change values HERE, not inside the model files. The batch run (models.py,
train.py) and the streaming run (stream_models.py, benchmark_stream.py) both
read from this file, so they cannot drift apart.
"""

import os

# ---- Paths ----------------------------------------------------------------
DATA_PATH = "data/raw.csv"
OUTPUT_DIR = "outputs"
ARTIFACT_DIR = os.path.join(OUTPUT_DIR, "artifacts")

# ---- Run mode -------------------------------------------------------------
# Set IOT_SMOKE=1 in cmd before running to do a quick 3-day test run.
SMOKE = os.environ.get("IOT_SMOKE") == "1"

# ---- Data -----------------------------------------------------------------
RANDOM_SEED = 42
DAYS = 90                 # UCI file is trimmed to this many days
SAMPLE_MINUTES = 1        # real UCI data is 1-minute readings
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15           # test = the remaining 0.15

# ---- Feature and window sizes ---------------------------------------------
TREE_LAGS = 10
TREE_ROLL_WINDOWS = (5, 15, 60)
DL_WINDOW = 30            # readings the LSTM and 1D-CNN look at per forecast
ARIMA_WINDOW = 120        # readings re-filtered for each streamed ARIMA forecast
WINDOW_SIZE = 120         # readings the streaming consumer keeps (>= all above)

# ---- Model hyperparameters ------------------------------------------------
MA_K = 10
ARIMA_ORDER_POINTS = 5000  # tail of history used for the ARIMA order search
RF = dict(n_estimators=200, max_depth=10, random_state=RANDOM_SEED, n_jobs=-1)
XGB = dict(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=RANDOM_SEED)
LSTM = dict(epochs=5, batch_size=256, hidden_size=32, lr=1e-3)
CNN = dict(epochs=5, batch_size=256, lr=1e-3)

# ---- Phase 3: validation grid for tree depth (reported, not auto-applied) --
RF_DEPTH_GRID = (4, 6, 8, 10, 14)
XGB_DEPTH_GRID = (3, 4, 5, 6, 8)

# ---- Phase 4: real-time budget --------------------------------------------
# One new reading arrives every SAMPLE_MINUTES. A model must produce its
# forecast well inside that window. This is the budget latency is measured against.
BUDGET_MS = SAMPLE_MINUTES * 60_000

# ---- Model selection (scorecard, see scorecard.py) ----
# Device limits are DEFAULTS until the target device is known. Replace them with
# the real device's limits, and say in the report that they are assumptions.
DEVICE_P99_MS = 1_000        # p99 latency per reading must be at most this (ms)
DEVICE_STORAGE_KB = 25_000   # saved model file must be at most this (KB, about 25 MB)
DEVICE_MEMORY_MB = 100       # in-memory size of the loaded model must be at most this (MB)
GATE_MARGIN = 0.0            # must beat Naive Persistence's validation RMSE by at least this (kW)

# Weights in percent. They must sum to 100. Training time is shown but not scored by default.
SCORECARD_WEIGHTS = {"accuracy": 40, "latency": 20, "size": 10, "training": 0,
                     "scalability": 20, "robustness": 10}

# Scalability rubric, 1 (worst) to 5 (best). These are judgement scores, to be stated as such.
#   pipeline     feature and preprocessing complexity (5 = none)
#   retraining   cost of refitting (5 = cheap)
#   data_needs   history required (5 = little)
#   dependencies libraries needed (5 = standard only)
SCALABILITY = {
    "Naive Persistence": dict(pipeline=5, retraining=5, data_needs=5, dependencies=5),
    "Moving Average":    dict(pipeline=5, retraining=5, data_needs=5, dependencies=5),
    "ARIMA":             dict(pipeline=3, retraining=2, data_needs=3, dependencies=3),
    "Holt-Winters":      dict(pipeline=3, retraining=3, data_needs=2, dependencies=3),
    "XGBoost":           dict(pipeline=3, retraining=4, data_needs=3, dependencies=3),
    "Random Forest":     dict(pipeline=3, retraining=4, data_needs=3, dependencies=4),
    "LSTM":              dict(pipeline=3, retraining=2, data_needs=3, dependencies=2),
    "1D-CNN":            dict(pipeline=3, retraining=3, data_needs=3, dependencies=2),
}
