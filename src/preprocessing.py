# src/preprocessing.py - Steps 1-3: load, remove duplicates, split, scale
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "creditcard.csv"
RANDOM_STATE = 42
SCALE_COLUMNS = ["Amount", "Time"]  # V1-V28 are already PCA outputs, not rescaled


def load_raw(path=RAW_PATH):
    """Read the original CSV. The raw file is never modified."""
    return pd.read_csv(path)


def remove_duplicates(df):
    """Drop rows that are exact copies of an earlier row (keep the first one).
    Must run BEFORE the train/test split so the same row cannot land in both sets."""
    cleaned = df.drop_duplicates(keep="first").reset_index(drop=True)
    return cleaned, len(df) - len(cleaned)


def split_data(df, test_size=0.2, random_state=RANDOM_STATE):
    """Stratified train/test split: fraud and legitimate keep the same proportion
    in both sets. Scaling and resampling happen AFTER this, on train only."""
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def scale_features(X_train, X_test, columns=SCALE_COLUMNS):
    """RobustScaler: (value - median) / IQR. The scaler learns median and IQR from
    the TRAIN set only (fit), then the same numbers are applied to test (transform)."""
    scaler = RobustScaler()
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[columns] = scaler.fit_transform(X_train[columns])
    X_test_s[columns] = scaler.transform(X_test[columns])
    return X_train_s, X_test_s, scaler


if __name__ == "__main__":
    raw = load_raw()
    clean, removed = remove_duplicates(raw)
    print("Rows after removing duplicates:", len(clean), "(removed", removed, ")")

    X_train, X_test, y_train, y_test = split_data(clean)
    for name, y in [("Train", y_train), ("Test", y_test)]:
        print(
            f"{name}: {len(y)} rows, fraud = {int(y.sum())} "
            f"({y.mean() * 100:.3f}%)"
        )

    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    print("Train after scaling (25%, 50%, 75%):")
    print(X_train_s[SCALE_COLUMNS].describe().loc[["25%", "50%", "75%"]].round(3))
    print("V1 unchanged:", X_train["V1"].equals(X_train_s["V1"]))