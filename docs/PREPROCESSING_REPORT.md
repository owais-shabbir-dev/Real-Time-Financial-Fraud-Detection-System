# Preprocessing Report

Pipeline code: `src/preprocessing.py` (functions), `src/build_dataset.py` (runs everything and
saves the results). Decisions with reasons and alternatives: `docs/DECISION_LOG.md`.
Code versions: `docs/CODE_HISTORY.md`.

## Pipeline (in order)

| Step | What | Where it is fitted |
|---|---|---|
| 1 | Load raw CSV (never modified) | - |
| 2 | Remove exact duplicate rows | all data, before the split |
| 3 | Stratified 80:20 split, random_state=42 | - |
| 4 | RobustScaler on Amount and Time | train only, then applied to test |
| 5 | Imbalance handling | decided: original data and class weights (applied inside model training) |

## Results

| Item | Value |
|---|---|
| Raw rows | 284,807 (492 fraud) |
| Duplicates removed | 1,081 (1,062 legitimate, 19 fraud) |
| Rows after de-duplication | 283,726 (473 fraud, 0.167%) |
| Train | 226,980 rows, 378 fraud (0.167%) |
| Test | 56,746 rows, 95 fraud (0.167%) |
| Features | 30 (Time, V1-V28, Amount); label: Class |
| Scaler | RobustScaler on Amount and Time (train median 0, IQR 1) |

## Saved outputs (all git-ignored, rebuild with `python src\build_dataset.py`)

- `data/processed/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`
- `models/robust_scaler.joblib` (the same scaler must be used later by the API)

## Final verification (all passed)

- Raw file unchanged.
- Overlap rows between train and test: 0.
- Missing values in train and test: 0.
- Train and test have the same columns; features and labels have the same number of rows.
- Train medians of Amount and Time are 0 after scaling; V1 is unchanged.
- Fraud share is the same in train and test (0.167%).

## Leakage prevention

Duplicates removed before the split; split before scaling; scaler fitted on train only;
imbalance strategies compared by cross-validation on train only (the scaler and resampler were
fitted inside each fold); the test set has not been used for any decision.

## Limitations

- Only 473 fraud rows remain, so results will be noisy.
- The imbalance comparison used only Logistic Regression (3 folds); class weights will be
  re-checked with tree models and XGBoost.
- The decision threshold is not chosen yet. It will be chosen on validation data, not on test.
- Time is scaled like Amount, but its usefulness is not proven (it covers only about 2 days).
- Processed data and the scaler are not on GitHub; they are rebuilt with the script.