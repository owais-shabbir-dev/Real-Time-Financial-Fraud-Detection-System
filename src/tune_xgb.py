import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
spw = (y_train == 0).sum() / (y_train == 1).sum()

param_dist = {
    "n_estimators": [200, 400, 600],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.1],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "min_child_weight": [1, 3, 5],
    "scale_pos_weight": [spw, spw / 2, 1],
}

search = RandomizedSearchCV(
    XGBClassifier(eval_metric="aucpr", n_jobs=-1, random_state=42),
    param_distributions=param_dist, n_iter=15,
    scoring="average_precision",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    random_state=42, verbose=1)

search.fit(X_train, y_train)
print("Best PR-AUC:", round(search.best_score_, 4))
print("Best params:", search.best_params_)