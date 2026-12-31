# IoT Real-Time Forecasting

Forecasts household electricity use one minute at a time with eight models, and
measures accuracy, speed, and memory. Dataset: UCI Individual Household Electric
Power Consumption.

## Setup (Windows cmd, in this folder)

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

Copy your dataset to `data\raw.csv`.

Optional, for real MQTT: install Mosquitto from mosquitto.org and run
`mosquitto -v` from its install folder. Leave that window open.

## Run everything

    python run_all.py

That's the only command you need. It runs every stage in order and stops
if one fails:

1. Checks the packages and the data file
2. Makes the data plots
3. Compares all eight models on the batch test period
4. Runs the streaming benchmark, and opens the live dashboard in its own window when streaming starts
5. Draws the trade-off chart
6. Runs the robustness checks (random seeds and capping)

Expected time: about 1 to 1.5 hours on a full run.

**Quick check first (about 5 minutes):**

    python run_all.py --smoke

This runs a 3-day version of the streaming part, to confirm everything works
before the full run.

### Options

| Option | Effect |
|---|---|
| `--smoke` | 3-day quick run; skips the batch comparison and the robustness checks |
| `--refit` | Refit every model instead of reusing saved ones |
| `--no-robustness` | Skip the robustness checks (saves about 30 minutes) |
| `--no-dashboard` | Do not open the live dashboard |
| `--dry-run` | Show the plan without running anything |
| `--allow-synthetic` | Run with fake data if `raw.csv` is missing (testing only) |

## Results (in `outputs\`)

| File | Contents |
|---|---|
| `phase4_summary_<time>.csv` | Main table: accuracy, latency, memory, budget use for each model |
| `tradeoff_<time>.png` | Accuracy vs latency and vs size, with the Pareto frontier |
| `phase1_results_<time>.csv` | Batch comparison, all eight models |
| `phase1_predictions_<time>.csv` | Every batch prediction, for the historical dashboard |
| `phase1_predictions_<time>.png` | Actual vs predicted, eight panels |
| `phase3_validation_<time>.csv` | Tree depth study, on validation data |
| `seed_summary_<time>.csv`, `dm_tests_<time>.csv` | Seed spread and significance tests |
| `capping_check_<time>.csv` | Ranking with capped and uncapped actuals |
| `stream_log_<time>.csv` | One row per scored reading (used by the dashboard) |

The newest file of each kind is listed at the end of the run.

## Two dashboards

| Dashboard | Use it for | Command |
|---|---|---|
| Streaming | Watching the live run, and the final streaming results | `python -m streamlit run src\dashboard_streaming.py` |
| Historical | The data, its daily and weekly patterns, data quality, and the batch comparison | `python -m streamlit run src\dashboard_historical.py` |

`run_all.py` opens the streaming dashboard automatically while streaming runs.
Run the historical dashboard in a separate window at any time after `train.py`
has finished. Both open at http://localhost:8501 (the second one will use 8502
if the first is already running).

## Model selection

Models are ranked in two steps. A model must first pass two gates, then it gets a
weighted score:

- **Gate 1:** its validation RMSE must be lower than Naive Persistence's.
- **Gate 2:** its p99 latency, saved file size, and in-memory size must be within
  the device limits in `config.py`. These default limits are assumptions until the
  target device is known.

The weights (accuracy 40%, latency 20%, size 10%, scalability 20%, robustness 10%)
and the scalability rubric are also in `config.py`. Training time is shown but
weighted 0%. The ranking is written to `outputs\ranking_*.csv`, and the historical
dashboard's **Model selection** tab shows the parameters, gates, scores, and a
sensitivity check on the weights.


## Robustness checks

All checks that judge or compare models use the validation period. The test period
is used only for the final reported score.

    python src\robustness_checks.py                  all sections (about 1.5 to 2 hours)
    python src\robustness_checks.py --stress --walk  chosen sections only

| Section | Answers |
|---|---|
| validation | Ranking on validation, 95% block-bootstrap intervals for RMSE, all-pairs tests with Holm correction |
| seeds | Seed spread, and each model against Naive Persistence (Holm-corrected) |
| rolling | Ranks across blocks of the validation period |
| capping | Ranking with capped and uncapped actuals, and a full retrain on uncapped data |
| walk | Weekly refitting during validation vs a single fit |
| stress | Missing readings (1, 5, 10%) and sensor noise (1, 5%) |
| statistical | ARIMA order sensitivity and convergence; Holt-Winters seasonal alternatives |
| hyper | Tree count, tree lags, LSTM hidden size, one at a time |
| latency | Per-reading latency of saved streaming models, idle and under CPU load |
| epochs | LSTM and 1D-CNN epochs, chosen on validation |

Not tested: weekly seasonal Holt-Winters and seasonal ARIMA, which are too slow for
one-step checks at this size. Latency needs `benchmark_stream.py` to have run first.

## Changing settings

Every setting is in `src\config.py`. After any change, run `python run_all.py`
again. Saved models refit automatically when the settings change.

## Notes for the report

- Streamed (one-step) and batch (whole test period) results measure different things. Don't compare their RMSE values directly.
- ARIMA and Holt-Winters had convergence warnings in the batch run.
- The cleaning cap changes 1,869 readings in the training and test data. The capping check reports whether this changes the ranking.
- One household, one dataset. Latency was measured on one laptop.
