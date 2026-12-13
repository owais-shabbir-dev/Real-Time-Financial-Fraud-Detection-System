from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.predict import FraudPredictor

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


@pytest.fixture(scope="module")
def client():
    # "with" runs the startup code that loads the model
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def raw_rows():
    predictor = FraudPredictor()
    X = pd.read_csv(DATA / "X_test.csv").head(3)
    cols = predictor.scaled_cols
    X[cols] = predictor.scaler.inverse_transform(X[cols])
    return X.to_dict(orient="records")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "threshold": 0.4}


def test_predict_matches_predictor(client, raw_rows):
    r = client.post("/predict", json=raw_rows[0])
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"fraud_probability", "is_fraud", "threshold"}
    expected = FraudPredictor().predict([raw_rows[0]])[0]
    assert body == expected


def test_predict_batch(client, raw_rows):
    r = client.post("/predict/batch", json={"transactions": raw_rows})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3


def test_missing_field_returns_422(client, raw_rows):
    row = dict(raw_rows[0])
    del row["V1"]
    assert client.post("/predict", json=row).status_code == 422


def test_negative_amount_returns_422(client, raw_rows):
    row = dict(raw_rows[0], Amount=-5)
    assert client.post("/predict", json=row).status_code == 422


def test_empty_batch_returns_422(client):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422