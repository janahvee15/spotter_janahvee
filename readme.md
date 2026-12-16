# Freight Rate Prediction Challenge (Spotter)

End-to-end machine learning solution for the Spotter Freight Rate Prediction assessment.

## Project Structure

```text
Spotter/
├── .vscode/                  # VS Code launch & Python settings
├── src/
│   ├── data.py               # Dataset loading, outlier filtering, coordinate & market_index enrichment
│   ├── features.py           # Feature engineering (geography, distance, equipment, cyclical dates)
│   ├── model.py              # ExtraTrees + HistGradientBoosting (L1) RPM ensemble
│   └── evaluate.py           # Temporal validation (Jan–Aug train -> Sep–Oct holdout)
├── run_pipeline.py           # Main entry point (validate, train, predict, score, PDF report)
├── score.py                  # Provided Spotter validation & chart generator
├── requirements.txt          # Python dependencies
├── validation_predictions.csv
├── december-chart-inputs.csv
├── scorer_results/
│   └── candidate_december.png
└── Spotter_ML_Report.pdf     # Generated 2-page assessment report
```

## Setup & Run (CLI)

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

To run the provided scorer standalone:

```bash
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
```

## Using in VS Code

1. Open `c:\Users\hp\Downloads\jaan new projrct` (or `Spotter`) in **VS Code**.
2. Select your Python interpreter (`Ctrl+Shift+P` → `Python: Select Interpreter`).
3. Open the **Run and Debug** panel (`Ctrl+Shift+D`) and run:
   - **Run Full ML Pipeline** (`F5`) — validates, trains, generates predictions, runs `score.py`, and builds `Spotter_ML_Report.pdf`.
   - **Run Spotter Scorer** — runs `score.py` directly on the generated CSVs.

## Key Findings & Modeling Approach

- **Temporal Validation**: `train-test.csv` spans Jan 1 – Oct 31, 2025 (48,000 loads), while `validation.csv` spans Nov 1 – Dec 31, 2025 (12,000 loads). We use a strict temporal holdout (Jan–Aug train → Sep–Oct validation) to mirror future-period generalization.
- **Data Quality Fixes**:
  - **Negative weights**: 292 train and 145 validation rows had sign-flipped negative weights (`-47,500` to `-5,000` lb), corrected with `abs(weight)`.
  - **Missing values**: Imputed missing `weight` with the training median and missing `market_index` with the daily mean.
  - **Corrupted target outliers**: ~1.3% of training rows had extreme RPM (`< 1.2` or `> 4.5` $/mi) and were filtered during training.
  - **Unseen cities**: `validation.csv` contains 8 cities not in `train-test.csv`, handled via geographic coordinates, haversine distance, and circuity rather than city-name encoding.
  - **`quote_signal` trap**: Its correlation with RPM flips sign across months (`+0.99` in Jan/Feb/Jun/Sep, `-0.99` in Apr/May/Jul/Oct, `0.00` in Aug) and is absent from `december-chart-inputs.csv`, so it is excluded.
- **Model**: Weighted ensemble (`0.75 * ExtraTreesRegressor + 0.25 * HistGradientBoostingRegressor(loss="absolute_error")`) predicting Rate-Per-Mile (`RPM = posted_rate / distance`), achieving **MAE = \$61.23**, **RMSE = \$127.31**, **MAPE = 2.56%**, and **R² = 0.9915** on clean Sep–Oct temporal validation.
