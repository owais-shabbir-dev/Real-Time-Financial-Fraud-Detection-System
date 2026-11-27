# src/imbalance_experiment.py - compare imbalance strategies on TRAIN data only (cross-validation)
import time
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import RobustScaler
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

from preprocessing import (
    load_raw, remove_duplicates, split_data, SCALE_COLUMNS, RANDOM_STATE,
)


def make_pipeline(sampler=None, class_weight=None):
    """Scaler -> (optional resampler) -> Logistic Regression.
    Inside cross-validation each step is fitted on the fold's training part only."""
    prep = ColumnTransformer(
        [("scale", RobustScaler(), SCALE_COLUMNS)], remainder="passthrough"
    )
    steps = [("prep", prep)]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(
        ("model", LogisticRegression(max_iter=1000, class_weight=class_weight))
    )
    return Pipeline(steps)


STRATEGIES = {
    "No resampling": make_pipeline(),
    "Class weights": make_pipeline(class_weight="balanced"),
    "Random oversampling": make_pipeline(RandomOverSampler(random_state=RANDOM_STATE)),
    "SMOTE": make_pipeline(SMOTE(random_state=RANDOM_STATE)),
    "Random undersampling": make_pipeline(RandomUnderSampler(random_state=RANDOM_STATE)),
}

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}

if __name__ == "__main__":
    raw = load_raw()
    clean, _ = remove_duplicates(raw)
    X_train, X_test, y_train, y_test = split_data(clean)  # X_test / y_test are NOT used here

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, pipe in STRATEGIES.items():
        start = time.time()
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)
        row = {"strategy": name}
        for metric in SCORING:
            row[metric] = res[f"test_{metric}"].mean()
        row["seconds"] = time.time() - start
        rows.append(row)
        print("done:", name, round(row["seconds"], 1), "s")

    table = pd.DataFrame(rows).set_index("strategy").sort_values("pr_auc", ascending=False)
    print(table.round(3))