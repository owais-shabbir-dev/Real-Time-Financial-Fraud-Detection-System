import json
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix)

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

THRESHOLD = 0.40

model = XGBClassifier(
    subsample=0.7, scale_pos_weight=1, n_estimators=600,
    min_child_weight=1, max_depth=5, learning_rate=0.05,
    colsample_bytree=0.85, eval_metric="aucpr",
    n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "models/xgb_final.joblib")
with open("models/config.json", "w") as f:
    json.dump({"threshold": THRESHOLD,
               "features": list(X_train.columns)}, f, indent=2)

proba = model.predict_proba(X_test)[:, 1]
pred = proba >= THRESHOLD

print("TEST PR-AUC :", round(average_precision_score(y_test, proba), 4))
print("TEST ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
print("Precision:", round(precision_score(y_test, pred), 4))
print("Recall   :", round(recall_score(y_test, pred), 4))
print("F1       :", round(f1_score(y_test, pred), 4))
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, pred))