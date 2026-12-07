# Model Report

Scripts: `src/train_logreg.py`, `src/train_models.py`, `src/tune_xgb.py`,
`src/tune_rf.py`, `src/select_threshold.py`, `src/final_model.py`

## 1. Model comparison (5-fold stratified CV on train only)

| Model | PR-AUC | Best F1 |
|---|---|---|
| Logistic Regression (class_weight=balanced) | 0.737 | 0.810 |
| Decision Tree (max_depth=6) | 0.431 | 0.542 |
| Random Forest (default) | 0.823 | 0.867 |
| XGBoost (default) | 0.834 | 0.854 |
| Random Forest (tuned) | 0.843 | 0.864 |
| XGBoost (tuned) | 0.853 | 0.874 |

## 2. Decisions
- Decision 5: final model = tuned XGBoost (highest PR-AUC, fastest).
  Tuned values: subsample 0.7, scale_pos_weight 1, n_estimators 600,
  min_child_weight 1, max_depth 5, learning_rate 0.05, colsample_bytree 0.85.
  Class weights were not needed.
- Decision 6: threshold = 0.40, chosen from out-of-fold validation
  predictions on train (best-F1 0.394, flat plateau 0.3 to 0.5).
  Test set was not used for any decision.

## 3. Final test result (used once)

| Metric | Value |
|---|---|
| PR-AUC | 0.8282 |
| ROC-AUC | 0.9708 |
| Precision | 0.9595 |
| Recall | 0.7474 |
| F1 | 0.8402 |

Confusion matrix [[TN, FP], [FN, TP]] = [[56648, 3], [24, 71]]

## 4. Limitations
- Test has only 95 fraud rows, so metrics are noisy (recall 0.75 vs 0.81 in CV
  is within this noise).
- Threshold 0.40 favours precision; a bank may prefer higher recall.
- Dataset is anonymised (V1-V28) and covers about 2 days.

## 5. Saved outputs
- `models/xgb_final.joblib` (git-ignored), `models/config.json` (threshold, feature order)