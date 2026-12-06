"""
Flask app: enter a transaction, get Fraud / Legitimate plus a SHAP explanation.

Run:  python main.py   then open http://127.0.0.1:5000
(Train the model first: python generate_data.py && python train_model.py)
"""
import json
from pathlib import Path
import threading
import webbrowser

import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "xgb_fraud.json"
META_PATH = BASE / "model" / "meta.json"

app = Flask(__name__)

# ---------- load model ----------
if not MODEL_PATH.exists() or not META_PATH.exists():
    raise SystemExit("Model not found. Run:  python generate_data.py  and then  python train_model.py")

model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)
meta = json.loads(META_PATH.read_text())
FEATURES = meta["features"]
CATEGORIES = meta["categories"]
THRESHOLD = meta["threshold"]

# SHAP explainer (built once). If it cannot be created, XGBoost's own TreeSHAP is used instead.
try:
    import shap

    explainer = shap.TreeExplainer(model)
except Exception as exc:
    print("shap.TreeExplainer unavailable, using XGBoost native SHAP:", exc)
    explainer = None

LABELS = {
    "amount": "Transaction amount",
    "hour": "Transaction hour",
    "txn_last_hour": "Transactions in the last hour",
    "avg_spending": "Average spending",
    "distance_km": "Distance from usual location",
    "is_international": "International transaction",
    "merchant_category": "Merchant category",
}


# ---------- helpers ----------
def inr(x):
    """Format a number as rupees with Indian digit grouping, e.g. 4500000 -> ₹45,00,000."""
    x = int(round(x))
    s = str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-" if x < 0 else "") + "₹" + s


def display_value(feature, raw):
    if feature in ("amount", "avg_spending"):
        return inr(raw["amount"] if feature == "amount" else raw["avg_spending"])
    if feature == "hour":
        h = int(raw["hour"])
        return f"{h:02d}:00"
    if feature == "txn_last_hour":
        return str(int(raw["txn_last_hour"]))
    if feature == "distance_km":
        return f"{raw['distance_km']:g} km"
    if feature == "is_international":
        return "Yes" if raw["is_international"] else "No"
    return str(raw["merchant_category"])


def parse_input(data):
    """Validate the JSON body. Returns (clean_values, None) or (None, error_message)."""
    try:
        amount = float(data.get("amount"))
        avg_spending = float(data.get("avg_spending"))
        distance_km = float(data.get("distance_km"))
        hour = int(float(data.get("hour")))
        txn_last_hour = int(float(data.get("txn_last_hour")))
    except (TypeError, ValueError):
        return None, "Fill in every number field with a valid number."

    if amount <= 0:
        return None, "Amount must be greater than 0."
    if avg_spending <= 0:
        return None, "Average spending must be greater than 0."
    if not 0 <= hour <= 23:
        return None, "Transaction hour must be between 0 and 23."
    if txn_last_hour < 0:
        return None, "Transactions in the last hour cannot be negative."
    if distance_km < 0:
        return None, "Distance cannot be negative."

    intl = str(data.get("is_international", "0")).strip().lower()
    if intl not in ("0", "1", "true", "false", "yes", "no"):
        return None, "Choose whether the transaction is international."
    is_international = 1 if intl in ("1", "true", "yes") else 0

    category = data.get("merchant_category")
    if category not in CATEGORIES:
        return None, "Choose a merchant category from the list."

    return {
        "amount": amount,
        "hour": hour,
        "txn_last_hour": txn_last_hour,
        "avg_spending": avg_spending,
        "distance_km": distance_km,
        "is_international": is_international,
        "merchant_category": category,
    }, None


def to_frame(raw):
    row = dict(raw)
    row["merchant_category"] = CATEGORIES.index(raw["merchant_category"])
    return pd.DataFrame([row])[FEATURES].astype(float)


def shap_values_for(X):
    """Return (per-feature SHAP values in log-odds, base value in log-odds, source name)."""
    if explainer is not None:
        try:
            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                sv = sv[-1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[..., -1]
            base = float(np.ravel(explainer.expected_value)[-1])
            return sv.reshape(-1)[: len(FEATURES)], base, "shap"
        except Exception as exc:
            print("shap failed, falling back to XGBoost native SHAP:", exc)

    contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
    return contribs[:-1], float(contribs[-1]), "xgboost-native"


def sigmoid(z):
    return float(1.0 / (1.0 + np.exp(-z)))


# ---------- routes ----------
@app.route("/")
def index():
    return render_template("index.html", categories=CATEGORIES)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    raw, error = parse_input(data)
    if error:
        return jsonify({"error": error}), 400

    X = to_frame(raw)
    probability = float(model.predict_proba(X)[0, 1])
    is_fraud = probability >= THRESHOLD

    values, base, source = shap_values_for(X)
    biggest = float(np.max(np.abs(values))) or 1.0
    explanation = [
        {
            "feature": f,
            "label": LABELS[f],
            "value": display_value(f, raw),
            "shap": float(v),
            "share": abs(float(v)) / biggest,  # 0..1, used for bar length
            "direction": "fraud" if v > 0 else "legitimate",
        }
        for f, v in zip(FEATURES, values)
    ]
    explanation.sort(key=lambda item: abs(item["shap"]), reverse=True)

    return jsonify(
        {
            "label": "Fraud" if is_fraud else "Legitimate",
            "is_fraud": bool(is_fraud),
            "probability": probability,
            "threshold": THRESHOLD,
            "base_probability": sigmoid(base),
            "explanation": explanation,
            "explanation_source": source,
        }
    )


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    # Open a new browser tab shortly after the server starts
    threading.Timer(1.0, lambda: webbrowser.open_new_tab(url)).start()
    app.run(debug=False, port=5000)