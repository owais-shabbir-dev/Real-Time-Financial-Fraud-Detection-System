# Real-Time Financial Fraud Detection System
Machine Learning Based fraud Detection Project
# Real-Time Financial Fraud Detection System

A Data Sciences project: detecting fraudulent credit card transactions using machine learning (classification), with a FastAPI backend and a Streamlit dashboard.

> **Status:** Work in progress. Data preparation is complete; modelling, API and dashboard are in progress. See the [Roadmap](#roadmap).

---

## Problem

Credit card fraud is rare but costly. In this dataset only **492 of 284,807** transactions (about 0.17%) are fraud, so accuracy alone is misleading. This project focuses on **precision, recall, F1, ROC-AUC and PR-AUC**, and on building a leakage-free pipeline.

## Dataset

- **Source:** [Credit Card Fraud Detection (mlg-ulb) on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions, 31 columns: `Time`, `V1`–`V28` (PCA-transformed), `Amount`, `Class`
- `Class`: 0 = normal (284,315), 1 = fraud (492)
- 0 missing values, 1,081 exact duplicate rows (19 of them fraud)

The raw data is **not included** in this repository (large file, git-ignored). Download `creditcard.csv` from Kaggle and place it at:

```
data/raw/creditcard.csv
```

## Architecture

```
creditcard.csv -> preprocessing pipeline -> ML models -> FastAPI backend -> Streamlit dashboard
```

Models: Logistic Regression, Decision Tree, Random Forest, XGBoost.

## Preprocessing decisions

All decisions are recorded in [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md). Summary:

1. **Duplicates:** exact duplicate rows are removed before the split.
2. **Split:** stratified 80:20 train/test split (`random_state=42`).
3. **Scaling:** `RobustScaler` on `Amount` and `Time`, fitted on the training set only. `V1`–`V28` are already PCA outputs and are not rescaled.
4. **Class imbalance:** SMOTE and random over/under-sampling were compared with 3-fold CV on the training set and **not adopted**. The original data is kept and class weights are used during model training.
5. **Threshold:** the decision threshold will be chosen on a validation set, never on the test set.

## Project structure

```
.
├── data/
│   ├── raw/            # original dataset (git-ignored)
│   └── processed/      # train/test CSVs (git-ignored)
├── docs/
│   ├── figures/        # EDA charts
│   ├── EDA_REPORT.md
│   ├── DECISION_LOG.md
│   └── CODE_HISTORY.md # earlier versions of the code
├── models/             # saved scaler/models (*.joblib, git-ignored)
├── notebooks/          # EDA
├── src/
│   ├── preprocessing.py
│   └── build_dataset.py
├── tests/
├── requirements.txt
└── README.md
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

```powershell
# Build the processed train/test data and save the scaler
python src/build_dataset.py
```

Outputs go to `data/processed/` and `models/robust_scaler.joblib`.

Model training, the API and the dashboard commands will be added as those phases are completed.

## Evaluation plan

Precision, Recall, F1, ROC-AUC and **PR-AUC** (main metric because of the extreme imbalance), plus the confusion matrix at the chosen threshold.

## Roadmap

- [x] Environment setup, `.gitignore`, `requirements.txt`
- [x] Dataset download and verification
- [x] EDA (report and charts)
- [x] Preprocessing: duplicates, stratified split, scaling, imbalance strategy
- [ ] Leakage verification and preprocessing report
- [ ] Model training (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- [ ] Evaluation and threshold selection
- [ ] Simulated real-time prediction
- [ ] FastAPI backend
- [ ] Streamlit dashboard
- [ ] Testing (pytest)
- [ ] Final report

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Imbalanced-learn, Joblib, Streamlit, FastAPI (planned).

## Author

Owais, Data Scienctist.

## Acknowledgements

Dataset by the Machine Learning Group, ULB (Université Libre de Bruxelles), via Kaggle.