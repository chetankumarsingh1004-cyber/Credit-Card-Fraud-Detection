"""
Trains the XGBoost fraud model on data/transactions.csv.

Run:  python generate_data.py   (once)
      python train_model.py

Out:  model/xgb_fraud.json   - the trained model
      model/meta.json        - feature order, categories, decision threshold, metrics
      static/shap_summary.png - global SHAP feature-importance plot
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from generate_data import CATEGORIES, FEATURES

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "transactions.csv"
MODEL_DIR = BASE / "model"
MODEL_DIR.mkdir(exist_ok=True)


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the merchant category name into its numeric code (same as main.py)."""
    X = df[FEATURES].copy()
    X["merchant_category"] = X["merchant_category"].map({c: i for i, c in enumerate(CATEGORIES)})
    return X.astype(float)


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = encode(df), df["is_fraud"].values

    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)

    model = xgb.XGBClassifier(
        n_estimators=600,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # Fraud is rare, so 0.5 is a poor cut-off. Pick the one with the best F1 on validation data.
    val_prob = model.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, val_prob)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    threshold = float(thresholds[int(np.argmax(f1[:-1]))])

    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_prob)),
        "pr_auc": float(average_precision_score(y_test, test_prob)),
        "threshold": threshold,
    }
    print(classification_report(y_test, test_pred, target_names=["Legitimate", "Fraud"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, test_pred))
    print(metrics)

    model.save_model(MODEL_DIR / "xgb_fraud.json")
    (MODEL_DIR / "meta.json").write_text(
        json.dumps(
            {
                "features": FEATURES,
                "categories": CATEGORIES,
                "threshold": threshold,
                "base_rate": float(y.mean()),
                "metrics": metrics,
            },
            indent=2,
        )
    )
    print("Saved model/xgb_fraud.json and model/meta.json")

    # Global SHAP plot (which features matter most overall)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        sample = X_test.sample(min(2000, len(X_test)), random_state=0)
        shap_values = shap.TreeExplainer(model).shap_values(sample)
        shap.summary_plot(shap_values, sample, show=False)
        out = BASE / "static" / "shap_summary.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {out}")
    except Exception as exc:  # the app does not depend on this plot
        print("Skipped SHAP summary plot:", exc)


if __name__ == "__main__":
    main()
