for cleaning script: in terminal write python .\clean_crashes.py "(traffic_dataset_path)". Output folder called cleaned_crashes

## Temporal & XGBoost Module (Kayshav)

### Setup
Install dependencies (if not already installed):
```bash
pip install pandas matplotlib PyQt6 scikit-learn xgboost
```

### 1. Shared Data Preparation (`preprocessing.py`)
```bash
python preprocessing.py ../data/Traffic_Crashes_-_Crashes_20261205.csv --output-dir cleaned_crashes
```

### 2. Train XGBoost Severity Model (pre-trained artifacts already in `xgb_artifacts/`)
Reads `cleaned_crashes/crashes_cleaned.csv` produced by `preprocessing.py`:
```bash
python train_xgboost.py --input cleaned_crashes/crashes_cleaned.csv
```

### 3. Run Interactive PyQt6 Dashboard
Uses the shared `monthly_counts.csv` and `hourly_counts.csv` (in `.` or `cleaned_crashes/`) plus `xgb_artifacts/`:
```bash
python kayshav_dashboard.py
```

### 4. Standalone Chart Previews & Tests
```bash
python temporal_charts.py --metric "Injury Rate (%)"
python xgboost_charts.py --feature first_crash_type
python test_kayshav_part.py
```

### Embedding into Main Team App
`TemporalTabWidget` and `XGBoostTabWidget` in `kayshav_dashboard.py` are standalone `QWidget` classes (matching `CrashMap` in `geospatial.py` and `CrashStatistics` in `statistical.py`) that can be added directly to any `QTabWidget` or layout.
