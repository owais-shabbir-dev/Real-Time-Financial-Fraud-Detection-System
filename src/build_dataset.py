# src/build_dataset.py - run the full preprocessing once and save the results
import joblib
from preprocessing import (
    ROOT, load_raw, remove_duplicates, split_data, scale_features,
)

OUT_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    clean, removed = remove_duplicates(load_raw())
    X_train, X_test, y_train, y_test = split_data(clean)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    X_train_s.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test_s.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUT_DIR / "y_test.csv", index=False)
    joblib.dump(scaler, MODEL_DIR / "robust_scaler.joblib")

    print("X_train:", X_train_s.shape, "X_test:", X_test_s.shape)
    print("y_train fraud:", int(y_train.sum()), "y_test fraud:", int(y_test.sum()))
    print("Saved to:", OUT_DIR)