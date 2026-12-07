import time
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve)

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
spw = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        scale_pos_weight=spw, eval_metric="aucpr",
        n_jobs=-1, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    t = time.time()
    proba = cross_val_predict(model, X_train, y_train, cv=cv,
                              method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = f1[:-1].argmax()
    print(f"\n{name} ({round(time.time() - t)}s)")
    print("PR-AUC :", round(average_precision_score(y_train, proba), 4))
    print("ROC-AUC:", round(roc_auc_score(y_train, proba), 4))
    print("Best F1:", round(f1[i], 4), "| Precision:", round(prec[i], 4),
          "| Recall:", round(rec[i], 4), "| Threshold:", round(thr[i], 4))