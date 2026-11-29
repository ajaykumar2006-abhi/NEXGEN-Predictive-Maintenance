# NEXGEN — Predictive Maintenance & Industrial Analytics

NEXGEN is a local condition-monitoring console for industrial sensor records. It estimates equipment failure risk, calculates an explicit health score, detects unusual operating states, and turns sensor rules into maintenance guidance.

The application is a moderate-level machine-learning product built for CPU-only hardware. It uses the public AI4I 2020 benchmark, and it says so plainly: the dataset is synthetic and is not live factory telemetry.

## Problem statement

Maintenance teams need to decide where to spend limited inspection time. A raw sensor dashboard shows what a machine is doing; it does not show which asset deserves attention next. NEXGEN combines:

1. a supervised failure-risk estimate,
2. an independent anomaly check, and
3. transparent engineering rules

into one inspection priority, while keeping predicted risk separate from an actual failure.

## Main features

### Industrial Control Center
- Fleet summary: assets assessed, mean health, critical/high predicted counts and anomaly reviews.
- Fleet condition map with health, risk band and recorded-failure references kept separate.
- Highest-priority assets and current operating context.
- Threshold and model status visible at all times.

### Equipment Monitor
- Inspect one asset by UDI.
- Edit quality class, air temperature, process temperature, rotational speed, torque and tool wear.
- Immediate recalculation of calibrated failure probability, anomaly score and health score.
- Sensor percentile position against the active fleet.
- Rule-based inspection guidance.
- Clear caveat that predictions on benchmark records used during development are illustrative.

### Sensor Intelligence
- Sensor distributions and correlations from the active dataset.
- Operating envelopes by equipment class.
- Feature importance for the selected model.
- Anomaly profile for the fleet.
- Uploaded sensor data replaces the active dataset for these views.

### Failure Prediction
- Single-asset and batch prediction.
- Upload a compatible sensor CSV (labels optional).
- Failure probability, risk class and health score for every row.
- Batch download with predictions and recommendations.
- Model metrics and confusion matrix from the untouched test partition.

### Maintenance Reports
- Downloadable PDF maintenance report with metrics, priority assets, sensor context and recommendations.
- CSV export of the scored fleet.
- Report content follows the current active dataset and threshold.

## Technology stack

| Layer | Technology |
|---|---|
| Interface | Streamlit 1.54.0 |
| Data | pandas 2.2.3, NumPy 1.26.4, PyArrow 17.0.0 |
| Modelling | scikit-learn 1.5.2 (Random Forest, Isolation Forest), XGBoost 2.1.3 |
| Charts | Plotly 5.24.1 |
| Reports | ReportLab 4.2.5 |
| Tests | pytest 9.0.3, Streamlit AppTest |
| Python | 3.11 or 3.12 (verified with 3.12.3) |

CPU-only. No GPU, API key, cloud service or Node.js runtime is required.

## Dataset

| Item | Detail |
|---|---|
| Name | AI4I 2020 Predictive Maintenance Dataset |
| Source | UCI Machine Learning Repository, dataset 601 |
| URL | https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| DOI | 10.24432/C5HS5C |
| Licence | CC BY 4.0 |
| Records | 10,000 |
| Failures | 339 (3.39%) |
| Nature | **Synthetic benchmark**, generated to reflect industrial predictive-maintenance scenarios |
| Target | `Machine failure` (binary) |

### Feature descriptions
- `Type`: product quality class L, M or H.
- `Air temperature [K]`: ambient temperature.
- `Process temperature [K]`: process temperature.
- `Rotational speed [rpm]`: spindle speed.
- `Torque [Nm]`: torque.
- `Tool wear [min]`: accumulated tool wear.
- Failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are retained for analysis but are **not** used as model inputs, because they would leak the outcome.

No vibration, pressure, flow or acoustic columns are invented. The app uses only the sensors that exist in the selected dataset.

### Preprocessing and feature engineering
- Validate required sensor fields, numeric ranges and equipment identifiers.
- Remove duplicate rows, invalid types and physically impossible values.
- Encode quality class.
- Derive temperature difference, mechanical power, torque–wear index, thermal stress index and torque–speed ratio.
- Rolling-window features are only created when a genuine timestamp column exists. The AI4I benchmark has no timestamp; UDI is an identifier, not time, and is never treated as chronology.
- Median imputation is fitted on training data only.
- Labels are optional for scoring uploads.

### Known dataset limitations
- **The data is synthetic.** It is useful for demonstrating a workflow, not for validating a real plant.
- There are no timestamps, so a chronological split is impossible. A stratified 60/20/20 split is used and the limitation is documented in-app.
- A single binary failure target collapses several failure modes.
- The operating ranges are benchmark-specific; a real asset would need its own history and sensor calibration.
- Tool wear is recorded in minutes, not linked to a maintenance calendar.

## Architecture

```
app.py                          Streamlit pages, uploads, forms, fleet session state
model.py                        Preprocessor, Random Forest/XGBoost training, anomaly model, artifact I/O
utils.py                        Validation, engineering features, health formula, rules, charts, PDF/CSV, CSS
data/ai4i2020.csv               Bundled AI4I 2020 benchmark
data/download_data.py           Reproducible acquisition from UCI
models/maintenance_model.pkl    Model, preprocessor, calibrator, anomaly model, threshold, test UDIs
models/model_metadata.json      Human-readable metrics and comparison table
assets/fonts/                   Bundled Rajdhani and Roboto with OFL licence
assets/screenshots/             Screenshots of the running application
test_app.py                     Automated tests
```

One fitted preprocessor is saved with the model and reused at inference, including for single raw-sensor submissions from the monitor.

## Installation (Windows 11 PowerShell)

```powershell
cd NEXGEN
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # only if activation is blocked
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the bundled data or model is missing:

```powershell
python data/download_data.py
python model.py
```

## Run

```powershell
streamlit run app.py --server.port 8503
```

Open http://localhost:8503.

## Model methodology

- Split: stratified 60/20/20 because AI4I has no real timestamps. Training 6,000, validation 2,000, test 2,000; failures 203 / 68 / 68.
- Candidate 1: Random Forest, 320 trees, balanced subsample weights, max depth 9.
- Candidate 2: XGBoost, 320 estimators, learning rate 0.045, `scale_pos_weight`.
- Selection: validation PR-AUC. Random Forest scored 0.8436 versus XGBoost 0.8394. XGBoost had a higher test PR-AUC (0.8819) but was not selected after seeing the test score; model choice was made on validation only.
- Calibration: Platt scaling fitted on validation.
- Threshold: selected on validation by maximum F1, frozen before the test evaluation.
- Anomaly detection: Isolation Forest fitted on training features. Scores are normalised to 0–1 against training-derived bounds.
- Reproducibility: fixed seed 42.

### Equipment health score

The health score is an explicitly defined planning aid, not a certified standard:

```
health = 100 × (1 − 0.60 × failure_probability
                  − 0.25 × anomaly_score
                  − 0.15 × sensor_penalty)
```

`health` is clipped to 0–100, where 100 is healthiest. The sensor penalty is the mean of four transparent condition penalties:

- thermal gap (process minus air temperature) below the benchmark norm,
- tool wear relative to a 240-minute planning ceiling,
- mechanical power outside the typical band,
- torque–wear overstrain relative to the quality class.

Risk classes use the selected probability threshold and health bands. The health score never replaces the probability; both are shown.

## Actual evaluation results

### Selected model: Random Forest at threshold 0.489922

| Metric | Value |
|---|---:|
| Precision | 0.9273 |
| Recall | 0.7500 |
| F1 | 0.8293 |
| ROC-AUC | 0.9791 |
| PR-AUC | 0.8742 |
| True positives | 51 |
| False positives | 4 |
| True negatives | 1,928 |
| False negatives | 17 |

### Candidate comparison

| Candidate | Validation PR-AUC | Validation F1 | Test PR-AUC |
|---|---:|---:|---:|
| Random Forest | 0.8436 | 0.7797 | 0.8742 |
| XGBoost | 0.8394 | 0.8320 | 0.8819 |

Metrics are computed on the untouched 2,000-row test partition and stored in `models/model_metadata.json`.

## Testing

From the NEXGEN folder:

```powershell
python -m pytest -q
```

The suite covers sensor-schema rejection, duplicates, impossible values, engineered feature correctness, rolling-feature guards, preprocessing shape, single raw-payload scoring, batch alignment, health-formula behaviour, risk bands, rule-based recommendations, anomaly separation, artifact consistency, PDF/CSV reports, and Streamlit page rendering with AppTest. The verified local run passed 35 tests with 0 failures and 0 skips.

## Screenshots

![NEXGEN Industrial Control Center](assets/screenshots/industrial_control_center.png)

![NEXGEN Equipment Monitor](assets/screenshots/equipment_monitor.png)

![NEXGEN equipment health and inspection guidance](assets/screenshots/equipment_condition.png)

## Known limitations

- AI4I is synthetic; real plants need validation on their own asset history.
- Without timestamps, the split is stratified rather than chronological and rolling sensor features cannot be used for the bundled data.
- Binary failure prediction hides the difference between tool, heat, power, overstrain and random failure modes.
- The health score is a weighted rule-based index; its weights are a design choice, not an industry standard.
- Recommendations are deterministic rules on the available sensors. They do not replace a qualified maintenance inspection.
- The Equipment Monitor applies the model to the active dataset, including records used during training; those individual predictions are illustrative, while the reported test metrics come from the held-out partition.
