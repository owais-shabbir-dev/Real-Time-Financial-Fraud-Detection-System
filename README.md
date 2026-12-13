# Real-Time Financial Fraud Detection System

A Data Sciences project: detecting fraudulent credit card transactions with machine learning, served through a FastAPI backend and a Streamlit dashboard.

> **Status:** Modelling, API, dashboard and tests are complete. See the [Roadmap](#roadmap).

---

## Problem

Credit card fraud is rare but costly. In this dataset only **492 of 284,807** transactions (about 0.17%) are fraud, so accuracy alone is misleading. This project uses **PR-AUC** as the main metric, together with precision, recall, F1 and ROC-AUC, and a leakage-free pipeline.

## Dataset

- **Source:** [Credit Card Fraud Detection (mlg-ulb) on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions, 31 columns: `Time`, `V1`-`V28` (PCA-transformed), `Amount`, `Class`
- `Class`: 0 = normal (284,315), 1 = fraud (492)
- 0 missing values, 1,081 exact duplicate rows (19 of them fraud)

The raw data is **not included** in this repository (large file, git-ignored). Download `creditcard.csv` from Kaggle and place it at:

```
data/raw/creditcard.csv
```

## Architecture

```
creditcard.csv -> preprocessing -> ML models -> FastAPI backend -> Streamlit dashboard
```

Models compared: Logistic Regression, Decision Tree, Random Forest, XGBoost. **XGBoost** is the final model.

## Preprocessing decisions

All decisions are recorded in [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md). Summary:

1. **Duplicates:** exact duplicate rows are removed before the split (283,726 rows remain).
2. **Split:** stratified 80:20 train/test split (`random_state=42`).
3. **Scaling:** `RobustScaler` on `Amount` and `Time`, fitted on the training set only. `V1`-`V28` are already PCA outputs and are not rescaled.
4. **Class imbalance:** SMOTE and random over/under-sampling were compared with CV on the training set and **not adopted**. The original data is kept and class weights are used where needed.
5. **Threshold:** chosen on out-of-fold predictions from the training set, never on the test set.

## Results

Full details: [`docs/MODEL_REPORT.md`](docs/MODEL_REPORT.md).

**5-fold cross-validation on the training set**

| Model | PR-AUC | Best F1 |
|---|---|---|
| Logistic Regression | 0.737 | 0.810 |
| Decision Tree | 0.431 | 0.542 |
| Random Forest | 0.823 | 0.867 |
| XGBoost | 0.834 | 0.854 |

After random-search tuning: XGBoost **0.8529** PR-AUC, Random Forest 0.8432. XGBoost was selected, with decision threshold **0.40**.

**Final XGBoost on the held-out test set (evaluated once)**

| Metric | Value |
|---|---|
| PR-AUC | 0.8282 |
| ROC-AUC | 0.9708 |
| Precision | 0.9595 |
| Recall | 0.7474 |
| F1 | 0.8402 |

Confusion matrix: 56,648 true negatives, 3 false positives, 24 false negatives, 71 true positives.

## Project structure

```
.
|-- data/
|   |-- raw/                  # original dataset (git-ignored)
|   `-- processed/            # train/test CSVs (git-ignored)
|-- docs/
|   |-- figures/              # EDA charts
|   |-- CODE_HISTORY.md       # earlier versions of the code
|   |-- DECISION_LOG.md
|   |-- EDA_REPORT.md
|   |-- MODEL_REPORT.md
|   `-- PREPROCESSING_REPORT.md
|-- models/                   # scaler, final model, config (*.joblib git-ignored)
|-- notebooks/                # EDA
|-- src/
|   |-- preprocessing.py
|   |-- build_dataset.py
|   |-- verify_leakage.py
|   |-- imbalance_experiment.py
|   |-- train_logreg.py
|   |-- train_models.py
|   |-- tune_xgb.py
|   |-- tune_rf.py
|   |-- select_threshold.py
|   |-- final_model.py
|   |-- predict.py            # FraudPredictor (loads model, scores raw transactions)
|   |-- api.py                # FastAPI service
|   `-- dashboard.py          # Streamlit dashboard
|-- tests/
|   |-- test_predict.py
|   `-- test_api.py
|-- requirements.txt
`-- README.md
```

## Setup (Windows, PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/owais-shabbir-dev/Real-Time-Financial-Fraud-Detection-System.git
cd Real-Time-Financial-Fraud-Detection-System

# 2. Create and activate a virtual environment
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

Tested with Python 3.15.2.

## Usage

The dataset and trained models are git-ignored, so after cloning they must be rebuilt. Place `creditcard.csv` in `data/raw/` first, then run from the project root:

```powershell
# 1. Build processed train/test data and save the scaler
python src/build_dataset.py

# 2. Train, tune and select the model, then evaluate once on the test set
python src/train_models.py
python src/tune_xgb.py
python src/tune_rf.py
python src/select_threshold.py
python src/final_model.py
```

`final_model.py` saves `models/xgb_final.joblib` and `models/config.json` (threshold and feature order). Extra checks and experiments: `src/verify_leakage.py`, `src/imbalance_experiment.py`, `src/train_logreg.py`.

### Run the API

```powershell
uvicorn src.api:app --reload
```

Interactive docs (Swagger UI): http://127.0.0.1:8000/docs

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | API status and decision threshold |
| `/predict` | POST | Score one transaction |
| `/predict/batch` | POST | Score 1 to 1,000 transactions (`{"transactions": [...]}`) |

Each transaction is a JSON object with the 30 **raw** features (`Time`, `V1`-`V28`, `Amount`); the API applies the saved scaler itself. `Time` and `Amount` cannot be negative. Response example:

```json
{"fraud_probability": 0.875614, "is_fraud": true, "threshold": 0.4}
```

### Run the dashboard

Start the API first, then in a second terminal:

```powershell
python -m streamlit run src/dashboard.py
```

- **Single transaction:** load a real test-set sample (genuine or fraud), edit values, and check it.
- **Batch CSV:** upload a CSV with the 30 raw columns, get flagged transactions and download the results. A sample CSV can be downloaded from the page.

The dashboard samples come from `data/processed/`, so run the build and training steps above first.

### Run the tests

```powershell
python -m pytest tests -v
```

11 tests cover the predictor (including reproducing the final confusion matrix) and the API (health, predict, batch, input validation).

## Limitations

- The test set has only 95 fraud cases, so metrics can shift noticeably with a few cases.
- Recall is about 75%, so roughly 1 in 4 frauds is still missed; a lower threshold catches more fraud but raises false alarms.
- `V1`-`V28` are anonymized, so individual predictions cannot be explained in business terms.
- Results come from one public dataset and one split; real-world performance may differ.

## Roadmap

- [x] Environment setup, `.gitignore`, `requirements.txt`
- [x] Dataset download and verification
- [x] EDA (report and charts)
- [x] Preprocessing: duplicates, stratified split, scaling, imbalance strategy
- [x] Leakage verification and preprocessing report
- [x] Model training (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- [x] Evaluation and threshold selection
- [x] Prediction pipeline
- [x] FastAPI backend
- [x] Streamlit dashboard
- [x] Testing (pytest)
- [ ] Final report

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Imbalanced-learn, Joblib, FastAPI, Uvicorn, Streamlit, Pytest.

## Author

Owais Shabbir

## Acknowledgements

Dataset by the Machine Learning Group, ULB (Universite Libre de Bruxelles), via Kaggle.