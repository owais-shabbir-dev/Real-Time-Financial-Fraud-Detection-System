import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

param_dist = {
    "n_estimators": [200, 300],
    "max_depth": [None, 12, 20],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.3],
    "class_weight": ["balanced_subsample", None],
}

search = RandomizedSearchCV(
    RandomForestClassifier(n_jobs=-1, random_state=42),
    param_distributions=param_dist, n_iter=6,
    scoring="average_precision",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    random_state=42, verbose=1)

search.fit(X_train, y_train)
print("Best PR-AUC:", round(search.best_score_, 4))
print("Best params:", search.best_params_)