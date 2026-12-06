"""
Builds a synthetic transaction dataset with meaningful features.

Run:  python generate_data.py
Out:  data/transactions.csv

The data is synthetic: fraud labels come from a risk formula plus noise, so the
model learns realistic patterns (large amount vs. normal spend, odd hours,
bursts of transactions, far from home, international, risky merchants).
Replace this file's output with a real dataset later if you get one - the
rest of the project only needs the same columns.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "amount",
    "hour",
    "txn_last_hour",
    "avg_spending",
    "distance_km",
    "is_international",
    "merchant_category",
]

CATEGORIES = [
    "Grocery",
    "Food & Dining",
    "Fuel",
    "Utilities",
    "Entertainment",
    "Shopping",
    "Travel",
    "Electronics",
    "Jewellery",
]

# Extra fraud risk (log-odds) added by merchant category
CATEGORY_RISK = {
    "Grocery": -0.4,
    "Food & Dining": -0.2,
    "Fuel": -0.1,
    "Utilities": -0.5,
    "Entertainment": 0.2,
    "Shopping": 0.3,
    "Travel": 0.5,
    "Electronics": 0.9,
    "Jewellery": 1.1,
}

CATEGORY_PROBS = [0.20, 0.17, 0.10, 0.10, 0.08, 0.15, 0.07, 0.08, 0.05]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate(n=60000, fraud_rate=0.05, seed=42):
    rng = np.random.default_rng(seed)

    # Customer's usual spend per transaction (Rs)
    avg_spending = rng.lognormal(mean=np.log(1500), sigma=0.6, size=n).round(0).clip(200, 40000)

    # How big this transaction is compared with the usual spend
    ratio = rng.lognormal(mean=0.0, sigma=0.7, size=n)
    amount = (avg_spending * ratio).round(0).clip(10, 500000)

    # Most transactions happen in the daytime / evening
    hour_weights = np.array([1, 1, 1, 1, 1, 1.5, 3, 5, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 8, 5, 3], dtype=float)
    hour = rng.choice(24, size=n, p=hour_weights / hour_weights.sum())

    txn_last_hour = np.clip(rng.poisson(0.8, size=n), 0, 20)

    # Usually near home; sometimes travelling
    distance_km = rng.exponential(scale=25, size=n)
    travelling = rng.random(n) < 0.08
    distance_km = np.where(travelling, distance_km + rng.uniform(100, 2500, size=n), distance_km).round(0)

    is_international = (rng.random(n) < 0.04).astype(int)
    category = rng.choice(CATEGORIES, size=n, p=CATEGORY_PROBS)

    # ---- fraud risk formula (log-odds) ----
    night = (hour <= 4).astype(float)
    late = (hour == 23).astype(float)
    log_ratio = np.clip(np.log(amount / avg_spending), -1, 3)

    z = (
        1.1 * log_ratio
        + 1.3 * night
        + 0.5 * late
        + 0.45 * np.clip(txn_last_hour - 2, 0, None)
        + 0.9 * np.log1p(distance_km / 50.0)
        + 1.5 * is_international
        + np.array([CATEGORY_RISK[c] for c in category])
        + 0.8 * ((night == 1) & (ratio > 3))
        + rng.normal(0, 0.5, size=n)
    )

    # Pick the intercept so the overall fraud rate matches `fraud_rate`
    lo, hi = -25.0, 5.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if _sigmoid(z + mid).mean() > fraud_rate:
            hi = mid
        else:
            lo = mid
    p_fraud = _sigmoid(z + (lo + hi) / 2)
    is_fraud = (rng.random(n) < p_fraud).astype(int)

    return pd.DataFrame(
        {
            "amount": amount,
            "hour": hour,
            "txn_last_hour": txn_last_hour,
            "avg_spending": avg_spending,
            "distance_km": distance_km,
            "is_international": is_international,
            "merchant_category": category,
            "is_fraud": is_fraud,
        }
    )


if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "transactions.csv"
    out.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    print(f"Fraud rate: {df['is_fraud'].mean():.2%}")
