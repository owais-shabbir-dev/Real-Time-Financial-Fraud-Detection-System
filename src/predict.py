"""Score transactions with the final XGBoost fraud model.

Input transactions must contain RAW values (original Time and Amount, not scaled).
The saved RobustScaler is applied here, then features are put in the exact
order stored in models/config.json.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class FraudPredictor:
    def __init__(self, models_dir: Path = MODELS_DIR):
        models_dir = Path(models_dir)
        self.model = joblib.load(models_dir / "xgb_final.joblib")
        self.scaler = joblib.load(models_dir / "robust_scaler.joblib")

        config = json.loads((models_dir / "config.json").read_text())
        self.threshold = float(config["threshold"])
        self.features = list(config["features"])

        # Columns the scaler was fitted on (in the order it expects them)
        self.scaled_cols = list(getattr(self.scaler, "feature_names_in_", []))
        if not self.scaled_cols:
            raise ValueError(
                "robust_scaler.joblib has no feature names; "
                "cannot tell which columns it scales."
            )

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")

        data = df[self.features].astype(float).copy()
        data[self.scaled_cols] = self.scaler.transform(data[self.scaled_cols])
        return data[self.features]

    def predict_proba_df(self, df: pd.DataFrame) -> np.ndarray:
        """Fraud probability for each row of a raw-values DataFrame."""
        return self.model.predict_proba(self._prepare(df))[:, 1]

    def predict(self, transactions: list[dict]) -> list[dict]:
        """Score a list of raw transactions (each a dict with all 30 features)."""
        probs = self.predict_proba_df(pd.DataFrame(transactions))
        return [
            {
                "fraud_probability": round(float(p), 6),
                "is_fraud": bool(p >= self.threshold),
                "threshold": self.threshold,
            }
            for p in probs
        ]