# 01_EDA.py - Step 1: load data and look at the class distribution
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save charts as image files, no window needed
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw" / "creditcard.csv"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

counts = df["Class"].value_counts().sort_index()
pct = df["Class"].value_counts(normalize=True).sort_index() * 100
print(counts)
print(pct.round(3))

ax = counts.plot(kind="bar", color=["steelblue", "crimson"])
ax.set_xticklabels(["Legitimate (0)", "Fraud (1)"], rotation=0)
ax.set_ylabel("Number of transactions")
ax.set_title("Class distribution (log scale)")
ax.set_yscale("log")
plt.tight_layout()
plt.savefig(FIG / "01_class_distribution.png", dpi=150)
print("Saved:", FIG / "01_class_distribution.png")
# ---- Step 2: Amount and Time, fraud vs legitimate ----
import numpy as np

print(df.groupby("Class")["Amount"].describe().round(2))

legit = df[df["Class"] == 0]
fraud = df[df["Class"] == 1]

# Amount (log1p makes the very skewed values readable)
plt.figure(figsize=(8, 4))
plt.hist(np.log1p(legit["Amount"]), bins=50, alpha=0.6, density=True, label="Legitimate")
plt.hist(np.log1p(fraud["Amount"]), bins=50, alpha=0.6, density=True, label="Fraud")
plt.xlabel("log(1 + Amount)")
plt.ylabel("Density")
plt.title("Transaction amount: fraud vs legitimate")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "02_amount_distribution.png", dpi=150)
plt.close()

# Time (seconds converted to hours since the first transaction)
plt.figure(figsize=(8, 4))
plt.hist(legit["Time"] / 3600, bins=48, alpha=0.6, density=True, label="Legitimate")
plt.hist(fraud["Time"] / 3600, bins=48, alpha=0.6, density=True, label="Fraud")
plt.xlabel("Hours since first transaction")
plt.ylabel("Density")
plt.title("Transaction time: fraud vs legitimate")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "03_time_distribution.png", dpi=150)
plt.close()
print("Saved amount and time charts")
# ---- Step 3: correlation analysis ----
import seaborn as sns

corr = df.corr()
class_corr = corr["Class"].drop("Class").sort_values()
print("Strongest negative correlations with Class:")
print(class_corr.head(5).round(3))
print("Strongest positive correlations with Class:")
print(class_corr.tail(5).round(3))

plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.7})
plt.title("Correlation heatmap (all columns)")
plt.tight_layout()
plt.savefig(FIG / "04_correlation_heatmap.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 8))
class_corr.plot(kind="barh")
plt.xlabel("Correlation with Class")
plt.title("Feature correlation with fraud label")
plt.tight_layout()
plt.savefig(FIG / "05_class_correlation.png", dpi=150)
plt.close()
print("Saved correlation charts")