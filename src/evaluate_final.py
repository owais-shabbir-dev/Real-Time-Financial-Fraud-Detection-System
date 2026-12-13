"""Final evaluation of the selected model (no tuning, no retraining).

Loads the saved XGBoost model and the held-out test set, then reports:
  - all metrics at the FIXED threshold from models/config.json
  - a naive "always genuine" baseline (to show why accuracy alone is misleading)
  - bootstrap 95% confidence intervals
  - a threshold table for information only (the threshold is NOT changed)
Results and figures are saved for the final report.

Run from the project root:  python src/evaluate_final.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures"

N_BOOT = 500
SEED = 42


def compute_metrics(y_true, proba, pred):
    return {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def main():
    config = json.loads((MODELS_DIR / "config.json").read_text())
    threshold = float(config["threshold"])
    features = config["features"]

    model = joblib.load(MODELS_DIR / "xgb_final.joblib")
    X = pd.read_csv(DATA_DIR / "X_test.csv")[features]
    y = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0].to_numpy().astype(int)
    assert len(X) == len(y)

    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    m = compute_metrics(y, proba, pred)

    # Naive baseline: predict "genuine" for everything
    baseline_acc = accuracy_score(y, np.zeros_like(y))

    print(f"Test set: {len(y):,} transactions, {int(y.sum())} fraud")
    print(f"Threshold (fixed): {threshold}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Wrong predictions: {fp + fn} of {len(y):,}")
    print()
    for name, value in m.items():
        print(f"{name:18s} {value:.4f}")
    print()
    print(f"Baseline (always genuine): accuracy {baseline_acc:.4f}, recall 0.0000")

    # ---- bootstrap 95% confidence intervals (no retraining, same predictions) ----
    rng = np.random.default_rng(SEED)
    n = len(y)
    keys = ["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    samples = {k: [] for k in keys}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        bm = compute_metrics(y[idx], proba[idx], pred[idx])
        for k in keys:
            samples[k].append(bm[k])
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
          for k, v in samples.items()}

    print(f"\nBootstrap 95% confidence intervals ({N_BOOT} resamples):")
    for k in keys:
        print(f"{k:12s} {m[k]:.4f}  [{ci[k][0]:.4f}, {ci[k][1]:.4f}]")

    # ---- threshold table (information only, threshold is NOT changed) ----
    print("\nThreshold table (for information only):")
    print("thr    precision  recall   f1      FP   FN")
    table = []
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        p = (proba >= t).astype(int)
        _, fp_t, fn_t, _ = confusion_matrix(y, p).ravel()
        row = {
            "threshold": t,
            "precision": float(precision_score(y, p, zero_division=0)),
            "recall": float(recall_score(y, p, zero_division=0)),
            "f1": float(f1_score(y, p, zero_division=0)),
            "fp": int(fp_t),
            "fn": int(fn_t),
        }
        table.append(row)
        print(f"{t:.1f}    {row['precision']:.4f}     {row['recall']:.4f}   "
              f"{row['f1']:.4f}  {fp_t:4d} {fn_t:4d}")

    # ---- figures ----
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y, pred),
                           display_labels=["Genuine", "Fraud"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Final model, test set (threshold {threshold})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_confusion_matrix.png", dpi=150)
    plt.close(fig)

    prec, rec, _ = precision_recall_curve(y, proba)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(rec, prec, label=f"XGBoost (PR-AUC {m['pr_auc']:.3f})")
    ax.scatter([m["recall"]], [m["precision"]], color="red", zorder=3,
               label=f"Threshold {threshold}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve, test set")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_pr_curve.png", dpi=150)
    plt.close(fig)

    # ---- save results for the report ----
    results = {
        "n_test": int(len(y)),
        "n_fraud": int(y.sum()),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "metrics": {k: float(v) for k, v in m.items()},
        "baseline_always_genuine_accuracy": float(baseline_acc),
        "bootstrap_95ci": {k: list(v) for k, v in ci.items()},
        "bootstrap_resamples": N_BOOT,
        "threshold_table": table,
    }
    (DOCS_DIR / "evaluation_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved: docs/evaluation_results.json, "
          "docs/figures/final_confusion_matrix.png, docs/figures/final_pr_curve.png")


if __name__ == "__main__":
    main()