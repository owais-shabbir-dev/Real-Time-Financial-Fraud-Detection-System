"""Streamlit dashboard for the Real-Time Financial Fraud Detection System.

1) Start the API:      uvicorn src.api:app --reload
2) Start the dashboard: python -m streamlit run src/dashboard.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"

FEATURES = json.loads((MODELS_DIR / "config.json").read_text())["features"]
V_COLS = [f for f in FEATURES if f.startswith("V")]
MAX_PER_REQUEST = 1000  # API limit per batch call
MAX_ROWS = 5000  # dashboard limit per upload

st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="🛡️", layout="wide")


@st.cache_data
def load_samples() -> pd.DataFrame:
    """Held-out test transactions with Time/Amount converted back to raw values."""
    scaler = joblib.load(MODELS_DIR / "robust_scaler.joblib")
    X = pd.read_csv(DATA_DIR / "X_test.csv")
    y = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]
    cols = list(scaler.feature_names_in_)
    X[cols] = scaler.inverse_transform(X[cols])
    # tiny float errors can give -0.0000001; Time and Amount can't be negative
    X[["Time", "Amount"]] = X[["Time", "Amount"]].clip(lower=0)
    X["actual_fraud"] = y.astype(int).to_numpy()
    return X


def load_sample(kind: str) -> None:
    samples = load_samples()
    want = 1 if kind == "Fraud" else 0
    row = samples[samples["actual_fraud"] == want].sample(1).iloc[0]
    for name in FEATURES:
        st.session_state[f"in_{name}"] = float(row[name])
    st.session_state["actual"] = want


# ---------- sidebar: API connection ----------
st.sidebar.title("Settings")
api_url = st.sidebar.text_input("API URL", "http://127.0.0.1:8000").rstrip("/")

try:
    health = requests.get(f"{api_url}/health", timeout=3).json()
    online = True
    st.sidebar.success(f"API online (threshold {health['threshold']})")
except (requests.exceptions.RequestException, ValueError):
    online = False
    st.sidebar.error("API offline. Start it with: uvicorn src.api:app --reload")

st.sidebar.caption("Model: XGBoost, trained on the public Kaggle credit card fraud dataset.")


def post(path: str, payload: dict):
    try:
        r = requests.post(f"{api_url}{path}", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.HTTPError as e:
        st.error(f"API rejected the request ({e.response.status_code}): {e.response.text[:300]}")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the API: {e}")
    return None


# ---------- page ----------
st.title("🛡️ Real-Time Financial Fraud Detection")
st.caption("Check a single transaction or score a whole CSV file.")

if "in_Time" not in st.session_state:
    load_sample("Genuine")

tab_single, tab_batch = st.tabs(["Single transaction", "Batch CSV"])

# ---------- single transaction ----------
with tab_single:
    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("Load genuine sample", on_click=load_sample, args=("Genuine",))
    c2.button("Load fraud sample", on_click=load_sample, args=("Fraud",))
    st.caption("Samples are real transactions from the held-out test set.")

    a, b = st.columns(2)
    a.number_input("Time (seconds since first transaction)", key="in_Time",
                   min_value=0.0, step=1.0, format="%.1f")
    b.number_input("Amount", key="in_Amount", min_value=0.0, step=1.0, format="%.2f")

    with st.expander("V1 - V28 (anonymized PCA features)"):
        grid = st.columns(4)
        for i, name in enumerate(V_COLS):
            grid[i % 4].number_input(name, key=f"in_{name}", step=0.01, format="%.6f")

    if st.button("Check transaction", type="primary", disabled=not online):
        payload = {name: float(st.session_state[f"in_{name}"]) for name in FEATURES}
        result = post("/predict", payload)
        if result:
            prob, thr = result["fraud_probability"], result["threshold"]
            if result["is_fraud"]:
                st.error("🚨 FRAUD ALERT: this transaction should be blocked or reviewed.")
            else:
                st.success("✅ Looks genuine.")
            m1, m2 = st.columns(2)
            m1.metric("Fraud probability", f"{prob:.1%}")
            m2.metric("Decision threshold", f"{thr:.0%}")
            st.progress(min(max(prob, 0.0), 1.0))
            if "actual" in st.session_state:
                label = "Fraud" if st.session_state["actual"] else "Genuine"
                st.caption(f"Last loaded sample's true label: {label} "
                           "(only meaningful if you did not edit the values).")

# ---------- batch ----------
with tab_batch:
    st.write("Upload a CSV with these 30 raw columns (original Time and Amount, not scaled):")
    st.code(", ".join(FEATURES), language=None)

    samples = load_samples()
    demo = pd.concat([
        samples[samples["actual_fraud"] == 0].sample(45, random_state=1),
        samples[samples["actual_fraud"] == 1].sample(5, random_state=1),
    ])[FEATURES]
    st.download_button("Download a sample CSV (50 transactions)",
                       demo.to_csv(index=False), "sample_transactions.csv", "text/csv")

    file = st.file_uploader("Upload CSV", type="csv")
    if file is not None:
        df = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        elif df[FEATURES].isna().any().any():
            st.error("The file has empty values in the feature columns.")
        elif len(df) > MAX_ROWS:
            st.error(f"Too many rows ({len(df)}). Maximum is {MAX_ROWS}.")
        elif not online:
            st.warning("API is offline.")
        elif st.button("Score all transactions", type="primary"):
            rows = df[FEATURES].astype(float).to_dict("records")
            preds = []
            with st.spinner("Scoring..."):
                for i in range(0, len(rows), MAX_PER_REQUEST):
                    res = post("/predict/batch", {"transactions": rows[i:i + MAX_PER_REQUEST]})
                    if res is None:
                        preds = None
                        break
                    preds += res["predictions"]
            if preds is not None:
                out = df.copy()
                out["fraud_probability"] = [p["fraud_probability"] for p in preds]
                out["is_fraud"] = [p["is_fraud"] for p in preds]
                st.session_state["batch_out"] = out

    if "batch_out" in st.session_state:
        out = st.session_state["batch_out"]
        flagged = out[out["is_fraud"]].sort_values("fraud_probability", ascending=False)
        m1, m2, m3 = st.columns(3)
        m1.metric("Transactions", f"{len(out):,}")
        m2.metric("Flagged as fraud", f"{len(flagged):,}")
        m3.metric("Flagged share", f"{len(flagged) / len(out):.2%}")

        st.subheader("Flagged transactions")
        if flagged.empty:
            st.info("No transaction was flagged.")
        else:
            st.dataframe(flagged[["Time", "Amount", "fraud_probability"]], width="stretch")
        st.download_button("Download full results (CSV)", out.to_csv(index=False),
                           "fraud_results.csv", "text/csv")