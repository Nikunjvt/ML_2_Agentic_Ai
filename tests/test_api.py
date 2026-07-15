from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

HIGH_RISK = {
    "customer_id": "CUST-DEMO-001",
    "customer_name": "Aarav Sharma",
    "customer_email": "presenter@example.com",
    "tenure_months": 2,
    "monthly_charges": 119.0,
    "support_calls_90d": 7,
    "late_payments_12m": 4,
    "usage_change_pct": -55.0,
    "contract_type": "Month-to-month",
    "payment_method": "Electronic check",
    "internet_service": "Fiber optic",
    "paperless_billing": True,
    "senior_citizen": False,
}


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_high_risk_prediction() -> None:
    response = client.post("/predict", json=HIGH_RISK)
    assert response.status_code == 200
    result = response.json()
    assert result["risk_tier"] == "high"
    assert result["churn_probability"] >= 0.65
    assert len(result["top_risk_factors"]) >= 1


def test_invalid_input_is_rejected() -> None:
    invalid = HIGH_RISK | {"tenure_months": -1}
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
