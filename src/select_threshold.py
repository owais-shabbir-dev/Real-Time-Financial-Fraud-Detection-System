import pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

models = {
    "XGBoost": XGBClassifier(
        subsample=0.7, scale_pos_weight=1, n_estimators=600,
        min_child_weight=1, max_depth=5, learning_rate=0.05,
        colsample_bytree=0.85, eval_metric="aucpr",
        n_jobs=-1, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, max_features="sqrt",
        max_depth=20, class_weight=None, n_jobs=-1, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    proba = cross_val_predict(model, X_train, y_train, cv=cv,
                              method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = f1[:-1].argmax()
    print(f"\n=== {name} ===")
    print("PR-AUC:", round(average_precision_score(y_train, proba), 4))
    print("Best-F1 threshold:", round(thr[i], 4),
          "| P:", round(prec[i], 4), "| R:", round(rec[i], 4),
          "| F1:", round(f1[i], 4))
    print("thr   precision recall  f1     flagged")
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred = proba >= t
        print(f"{t:.1f}   {precision_score(y_train, pred):.3f}     "
              f"{recall_score(y_train, pred):.3f}   "
              f"{f1_score(y_train, pred):.3f}  {pred.sum()}")