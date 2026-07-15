from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from app.schemas import CustomerFeatures, PredictionResponse, RiskFactor


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "churn_pipeline.joblib"
artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
feature_names = artifact["feature_names"]
model_version = artifact["model_version"]

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
    description="Discriminative ML prediction service used by the n8n agentic workflow.",
)

DISPLAY_NAMES = {
    "tenure_months": "short customer tenure",
    "monthly_charges": "monthly charges",
    "support_calls_90d": "recent support-call volume",
    "late_payments_12m": "late-payment history",
    "usage_change_pct": "declining product usage",
    "contract_type_Month-to-month": "month-to-month contract",
    "payment_method_Electronic check": "electronic-check payment",
    "internet_service_Fiber optic": "fiber-optic service pattern",
    "senior_citizen_True": "senior-citizen segment",
}


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": model_version}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    model_fields = customer.model_dump(
        exclude={"customer_id", "customer_name", "customer_email"}
    )
    frame = pd.DataFrame([model_fields])
    probability = float(pipeline.predict_proba(frame)[0, 1])
    prediction = int(probability >= 0.50)
    risk_tier = (
        "high" if probability >= 0.65 else "medium" if probability >= 0.40 else "low"
    )

    transformed = pipeline.named_steps["preprocessing"].transform(frame)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    coefficients = pipeline.named_steps["classifier"].coef_[0]
    contributions = transformed[0] * coefficients
    ranked = sorted(
        (
            (name, float(value))
            for name, value in zip(feature_names, contributions)
            if value > 0
        ),
        key=lambda item: item[1],
        reverse=True,
    )[:3]
    factors = [
        RiskFactor(
            factor=DISPLAY_NAMES.get(
                name.replace("numeric__", "").replace("categorical__", ""),
                name.replace("numeric__", "")
                .replace("categorical__", "")
                .replace("_", " "),
            ),
            impact=round(value, 3),
        )
        for name, value in ranked
    ]
    action = {
        "high": "Offer proactive retention support and a suitable incentive.",
        "medium": "Send helpful guidance and monitor engagement.",
        "low": "Continue standard customer engagement; no incentive needed.",
    }[risk_tier]

    return PredictionResponse(
        customer_id=customer.customer_id,
        customer_name=customer.customer_name,
        customer_email=customer.customer_email,
        churn_prediction=prediction,
        churn_probability=round(probability, 4),
        risk_tier=risk_tier,
        top_risk_factors=factors,
        recommended_next_step=action,
        model_version=model_version,
    )
