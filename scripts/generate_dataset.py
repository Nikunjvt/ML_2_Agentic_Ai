"""Generate a reproducible, presentation-friendly synthetic churn dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "customer_churn.csv"
RANDOM_SEED = 42
N_CUSTOMERS = 4_000


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    tenure = rng.integers(1, 73, N_CUSTOMERS)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        N_CUSTOMERS,
        p=[0.56, 0.25, 0.19],
    )
    payment = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        N_CUSTOMERS,
        p=[0.34, 0.25, 0.24, 0.17],
    )
    internet = rng.choice(
        ["Fiber optic", "DSL", "None"], N_CUSTOMERS, p=[0.48, 0.42, 0.10]
    )
    monthly = np.clip(
        rng.normal(62, 24, N_CUSTOMERS)
        + np.where(internet == "Fiber optic", 23, 0)
        - np.where(internet == "None", 32, 0),
        18,
        130,
    ).round(2)
    support_calls = np.clip(rng.poisson(1.4, N_CUSTOMERS), 0, 10)
    late_payments = np.clip(rng.poisson(0.9, N_CUSTOMERS), 0, 8)
    usage_change = np.clip(rng.normal(-4, 21, N_CUSTOMERS), -80, 80).round(1)
    paperless = rng.random(N_CUSTOMERS) < 0.60
    senior = rng.random(N_CUSTOMERS) < 0.17

    log_odds = (
        -1.9
        + 1.15 * (contract == "Month-to-month")
        - 0.80 * (contract == "Two year")
        + 0.62 * (payment == "Electronic check")
        + 0.55 * (internet == "Fiber optic")
        + 0.020 * (monthly - 65)
        - 0.027 * (tenure - 24)
        + 0.35 * support_calls
        + 0.27 * late_payments
        - 0.025 * usage_change
        + 0.25 * senior
        + rng.normal(0, 0.55, N_CUSTOMERS)
    )
    churn_probability = sigmoid(log_odds)
    churn = rng.binomial(1, churn_probability)

    data = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, N_CUSTOMERS + 1)],
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "support_calls_90d": support_calls,
            "late_payments_12m": late_payments,
            "usage_change_pct": usage_change,
            "contract_type": contract,
            "payment_method": payment,
            "internet_service": internet,
            "paperless_billing": paperless,
            "senior_citizen": senior,
            "churn": churn,
        }
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(data):,} rows to {OUTPUT}")
    print(f"Churn rate: {data['churn'].mean():.1%}")


if __name__ == "__main__":
    main()
