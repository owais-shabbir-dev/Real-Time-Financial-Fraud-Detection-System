"""FastAPI service for the fraud detection model.

Run from the project root:
    uvicorn src.api:app --reload
Docs (Swagger UI): http://127.0.0.1:8000/docs
"""

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, create_model

from src.predict import MODELS_DIR, FraudPredictor

# Feature names and order come from the same config the model was trained with
FEATURES = json.loads((MODELS_DIR / "config.json").read_text())["features"]

# Transaction model with one float field per feature (Time and Amount can't be negative)
Transaction = create_model(
    "Transaction",
    **{
        name: (float, Field(..., ge=0) if name in ("Time", "Amount") else Field(...))
        for name in FEATURES
    },
)


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once at startup, not on every request
    app.state.predictor = FraudPredictor()
    yield


app = FastAPI(title="Real-Time Financial Fraud Detection API", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "threshold": request.app.state.predictor.threshold}


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction, request: Request):
    return request.app.state.predictor.predict([transaction.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    rows = [t.model_dump() for t in batch.transactions]
    return {"predictions": request.app.state.predictor.predict(rows)}