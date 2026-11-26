# EDA Report

Dataset: ULB Credit Card Fraud Detection (Kaggle), 284,807 transactions, 31 columns
(Time, V1-V28, Amount, Class). Raw file is unchanged in data/raw/.

## Data quality
- Missing values: 0. All columns numeric (30 float, 1 int).
- Duplicate rows: 1,081 (1,062 legitimate, 19 fraud). Decision pending (see DECISION_LOG.md).
- Amount = 0 in 1,825 transactions. Kept, documented only.

## Findings
1. Class imbalance: 284,315 legitimate (99.827%) vs 492 fraud (0.173%), about 1 fraud in 578.
   Accuracy is misleading; use Precision, Recall, F1, PR-AUC, confusion matrix.
2. Amount (median / mean / max): legitimate 22.00 / 88.29 / 25,691.16; fraud 9.25 / 122.21 / 2,125.87.
   Fraud has a lower median but a higher mean, so it is spread at both ends.
3. Amount chart: fraud shows sharp peaks near Amount 0, 1 and about 100; legitimate is a broad hump.
   Cause is not known and is not claimed.
4. Time chart: legitimate transactions show a daily-style cycle with quiet periods; fraud peaks often
   fall in quieter hours. Only 492 fraud rows, so peaks may be noise. Time is seconds since the first
   transaction, not clock time.
5. Correlation with Class (approximate, from chart): negative V17, V14, V12, V10; positive V11, V4.
   Amount and Time are close to 0. V1-V28 are almost uncorrelated with each other (PCA).

## Limitations
- Correlation is linear only; low correlation does not mean a feature is useless.
- Correlation was computed on the full data for understanding only, not for feature selection.

## Figures
docs/figures/01_class_distribution.png, 02_amount_distribution.png, 03_time_distribution.png,
04_correlation_heatmap.png, 05_class_correlation.png