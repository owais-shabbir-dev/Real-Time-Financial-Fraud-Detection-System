from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.predict import FraudPredictor

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


@pytest.fixture(scope="module")
def predictor():
    return FraudPredictor()


@pytest.fixture(scope="module")
def test_data(predictor):
    X = pd.read_csv(DATA / "X_test.csv")
    y = pd.read_csv(DATA / "y_test.csv").iloc[:, 0]
    assert len(X) == len(y)

    # X_test.csv is already scaled; convert Time/Amount back to raw values
    X_raw = X.copy()
    cols = predictor.scaled_cols
    X_raw[cols] = predictor.scaler.inverse_transform(X[cols])
    return X, X_raw, y


def test_scaler_columns(predictor):
    assert sorted(predictor.scaled_cols) == ["Amount", "Time"]


def test_matches_model_on_processed_data(predictor, test_data):
    X, X_raw, _ = test_data
    expected = predictor.model.predict_proba(X[predictor.features])[:, 1]
    actual = predictor.predict_proba_df(X_raw)
    assert np.allclose(actual, expected, atol=1e-4)


def test_final_confusion_matrix(predictor, test_data):
    _, X_raw, y = test_data
    pred = predictor.predict_proba_df(X_raw) >= predictor.threshold
    actual = y.astype(bool).to_numpy()

    tp = int((pred & actual).sum())
    fp = int((pred & ~actual).sum())
    fn = int((~pred & actual).sum())
    tn = int((~pred & ~actual).sum())
    assert (tn, fp, fn, tp) == (56648, 3, 24, 71)


def test_predict_returns_expected_keys(predictor, test_data):
    _, X_raw, _ = test_data
    rows = X_raw.head(2).to_dict(orient="records")
    result = predictor.predict(rows)
    assert len(result) == 2
    assert set(result[0]) == {"fraud_probability", "is_fraud", "threshold"}


def test_missing_feature_raises(predictor, test_data):
    _, X_raw, _ = test_data
    row = X_raw.head(1).drop(columns=["V1"]).to_dict(orient="records")
    with pytest.raises(ValueError):
        predictor.predict(row)