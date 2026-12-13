# Model Report

**Project:** Real-Time Financial Fraud Detection System
**Dataset:** Kaggle Credit Card Fraud (mlg-ulb)
**Date:** 7 December 2026

## 1. Goal

Train and compare four classification models on the preprocessed data, pick the best one, choose a decision threshold without touching the test set, and evaluate the final model once on the test set.

## 2. Data used

- Train: 226,980 rows, Test: 56,746 rows, 30 features
- Exact duplicates removed before the split; stratified 80:20 split (random_state 42)
- Fraud rate: 0.1665% in train, 0.1674% in test
- Amount and Time scaled with RobustScaler (fit on train only)
- No resampling (SMOTE and random over/under-sampling were dropped); original data with class weights where needed
- Leakage check passed (no Class in X, 0 overlapping rows between train and test)

## 3. Why PR-AUC is the main metric

Fraud is extremely rare (about 0.17%). Accuracy would look high even for a model that never detects fraud. PR-AUC (area under the precision-recall curve) focuses on how well fraud cases are found and how clean the alerts are, so it is the main metric. Best F1, precision, recall and ROC-AUC are reported as supporting metrics.

## 4. Model comparison (5-fold CV on train only)

| Model | PR-AUC | Best F1 |
|---|---|---|
| Logistic Regression | 0.737 | 0.810 |
| Decision Tree | 0.431 | 0.542 |
| Random Forest | 0.823 | 0.867 |
| XGBoost | 0.834 | 0.854 |

- Decision Tree was the weakest and is kept only as a simple baseline.
- Random Forest and XGBoost were clearly ahead, so both were tuned.

Scripts: `src/train_logreg.py`, `src/train_models.py`

## 5. Hyperparameter tuning (5-fold CV on train only)

**XGBoost** (`src/tune_xgb.py`, 15 random candidates)
- PR-AUC improved from 0.834 to **0.8529**
- Best parameters: subsample 0.7, scale_pos_weight 1, n_estimators 600, min_child_weight 1, max_depth 5, learning_rate 0.05, colsample_bytree 0.85

**Random Forest** (`src/tune_rf.py`, 6 candidates)
- Best PR-AUC **0.8432**
- Best parameters: n_estimators 200, min_samples_leaf 2, max_features sqrt, max_depth 20, class_weight None

**Result:** tuned XGBoost (0.8529) is ahead of tuned Random Forest (0.8432), so XGBoost was selected.

## 6. Threshold selection

Script: `src/select_threshold.py` (out-of-fold predictions on train only, test set untouched)

| Model | Best-F1 threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| XGBoost | 0.394 | 0.942 | 0.815 | 0.874 |
| Random Forest | 0.406 | - | - | 0.864 |

For XGBoost the F1 curve is flat between thresholds 0.3 and 0.5, so the result is not sensitive to the exact value. The final threshold was set to **0.40**.

## 7. Final model and one-time test evaluation

Script: `src/final_model.py`
The final XGBoost model was trained on the full train set and evaluated once on the test set with threshold 0.40.

| Metric | Value |
|---|---|
| PR-AUC | 0.8282 |
| ROC-AUC | 0.9708 |
| Precision | 0.9595 |
| Recall | 0.7474 |
| F1 | 0.8402 |

**Confusion matrix**

| | Predicted genuine | Predicted fraud |
|---|---|---|
| Actual genuine | 56,648 | 3 |
| Actual fraud | 24 | 71 |

Meaning:
- Only 3 genuine transactions were wrongly flagged as fraud (very few false alarms).
- 71 of 95 fraud cases were caught (74.7% recall); 24 were missed.
- Of 74 transactions flagged as fraud, 71 were truly fraud (95.9% precision).

Saved files (git-ignored): `models/xgb_final.joblib`, `models/config.json`

## 8. Limitations

- The test set has only 95 fraud cases, so metrics can move noticeably with a few cases.
- Test PR-AUC (0.8282) is a little lower than CV PR-AUC (0.8529); a small gap like this is normal on a single split.
- The features V1-V28 are anonymized, so individual predictions cannot be explained in business terms.
- Recall is 74.7%, so about 1 in 4 frauds is still missed. A lower threshold would catch more fraud but create more false alarms.
- Results come from one dataset and one split; real-world performance may differ.

## 9. Conclusion

XGBoost with threshold 0.40 gives very high precision with good recall and the best PR-AUC among the four models. It is the model used for the prediction pipeline and API in the next phase. The test set has now been used, so no further tuning is done.