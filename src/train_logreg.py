import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve)

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

model = LogisticRegression(class_weight="balanced", max_iter=1000,
                           random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# out-of-fold probabilities (validation predictions, test not used)
proba = cross_val_predict(model, X_train, y_train, cv=cv,
                          method="predict_proba")[:, 1]

print("PR-AUC :", round(average_precision_score(y_train, proba), 4))
print("ROC-AUC:", round(roc_auc_score(y_train, proba), 4))

prec, rec, thr = precision_recall_curve(y_train, proba)
f1 = 2 * prec * rec / (prec + rec + 1e-12)
i = f1[:-1].argmax()
print("Best threshold (max F1):", round(thr[i], 4))
print("Precision:", round(prec[i], 4), "Recall:", round(rec[i], 4),
      "F1:", round(f1[i], 4))