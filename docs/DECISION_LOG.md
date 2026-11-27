# Decision Log

## Decision 1: Remove exact duplicate rows before the train/test split

**What we did:** Removed rows that are exact copies of an earlier row (first copy kept),
using `remove_duplicates()` in `src/preprocessing.py`. The raw file in `data/raw/` is untouched.

**Why:** If the same row appears in both the training set and the test set, the model has
already seen that row, so the test score looks better than it really is (data leakage).
Duplicates must therefore be removed before the split.

**How it works:** `drop_duplicates(keep="first")` compares every column of a row with the
rows before it and drops the repeats.

**Alternatives:**
- Keep duplicates (Option B): keeps all 492 fraud rows, but the same row can land in both
  train and test and inflate the score.
- Remove duplicates only from the training set: not chosen, because duplicates left in the
  test set would make test results less reliable.

**Results:**

| | Before | Removed | After |
|---|---|---|---|
| All rows | 284,807 | 1,081 | 283,726 |
| Legitimate (0) | 284,315 | 1,062 | 283,253 |
| Fraud (1) | 492 | 19 | 473 |

**Trade-off:** We lose 19 fraud rows (3.9% of all fraud), and fraud is now 0.167% of the data.
Documented as a limitation. Decided by: Owais 
## Decision 2: Stratified 80:20 train/test split

**What we did:** `split_data()` in `src/preprocessing.py` splits the de-duplicated data
into 80% train and 20% test with `stratify=y` and `random_state=42`.

**Why:** Fraud is very rare (0.167%). Stratifying keeps the same fraud share in both sets, so
the test set has enough fraud cases to measure Recall and Precision. A fixed random_state
gives the same split every run, so results can be reproduced.

**Alternatives:** plain random split (fraud share could drift between sets); time-based split
(closer to real use, but the data covers only about 2 days, so it was not chosen).

**Results (verified):**

| | Rows | Fraud | Fraud share |
|---|---|---|---|
| Train | 226,980 | 378 | 0.167% |
| Test | 56,746 | 95 | 0.167% |

## Decision 3: RobustScaler for Amount and Time

**What we did:** `scale_features()` applies `RobustScaler` to `Amount` and `Time`. The scaler
is fitted on the train set only; the same median and IQR are then applied to the test set.
V1-V28 are not rescaled because they are already PCA outputs.

**Why:** RobustScaler uses (value - median) / IQR. Amount is strongly skewed (mean 88,
median 22, max 25,691), so large outliers would distort the mean and standard deviation that
StandardScaler relies on. Median and IQR are not affected by them. Fitting on train only
prevents test-data leakage.

**Alternatives:** StandardScaler (sensitive to outliers); MinMaxScaler (one huge Amount would
squeeze almost all values near 0). Not chosen for these reasons.

**Results (verified):** on the train set the median of both columns is 0.000 and the
IQR is 1.000 (Amount: 25% = -0.227, 75% = 0.773; Time: 25% = -0.359, 75% = 0.641).
V1 is unchanged.

**Limitation:** the same scaler is used for Time, which is only seconds since the first
transaction over about 2 days. Tree models (Random Forest, XGBoost) do not need scaling;
it is applied mainly for Logistic Regression and to keep one pipeline for all models.
Decided by: Owais
## Decision 4: Class imbalance strategy

**What we did:** `src/imbalance_experiment.py` compared 5 strategies with 3-fold stratified
cross-validation on the TRAIN set only (test set untouched). In every fold the scaler and the
resampler were fitted on that fold's training part only. Model: Logistic Regression.

**Results (verified, mean of 3 folds):**

| Strategy | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random oversampling | 0.755 | 0.982 | 0.060 | 0.918 | 0.112 |
| Class weights | 0.755 | 0.982 | 0.060 | 0.921 | 0.112 |
| SMOTE | 0.752 | 0.982 | 0.056 | 0.910 | 0.105 |
| No resampling | 0.749 | 0.977 | 0.863 | 0.601 | 0.707 |
| Random undersampling | 0.671 | 0.981 | 0.046 | 0.913 | 0.087 |

**What the results show:**
- PR-AUC of the first four strategies is almost the same (0.749 to 0.755). With only 473 fraud
  rows and 3 folds, this small gap is not a reliable difference.
- Random undersampling is clearly worse (0.671): it throws away most legitimate data.
- The big precision/recall differences come from the decision threshold (0.5). Class weights
  and resampling push the model toward fraud, so recall rises to about 0.92 but precision drops
  to about 0.06 (most alerts are false alarms). PR-AUC does not depend on the threshold and
  shows that the ranking quality is about the same.

**Decision:** carry two options into model training: the original data (no resampling) and
class weights. Drop SMOTE, random oversampling and random undersampling. The final decision
threshold will be chosen on validation data (cross-validation inside train), never on the test set.

**Why the others were not chosen:**
- SMOTE: PR-AUC 0.752 vs 0.749 for no resampling is no real gain, and it creates synthetic rows.
- Random oversampling: same PR-AUC as class weights, but it copies fraud rows, which can lead to
  overfitting, and it makes the training set larger.
- Random undersampling: clearly lower PR-AUC.

**Limitations:** only Logistic Regression was tested, and only 3 folds were used (mean values,
no spread reported). Tree models and XGBoost may behave differently, so class weights will be
re-checked during model training. Decided by: Owais