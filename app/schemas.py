from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    customer_id: str = Field(min_length=1, examples=["CUST-DEMO-001"])
    customer_name: str = Field(min_length=1, examples=["Aarav Sharma"])
    customer_email: str = Field(min_length=3)
    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0, le=1000)
    support_calls_90d: int = Field(ge=0, le=50)
    late_payments_12m: int = Field(ge=0, le=12)
    usage_change_pct: float = Field(ge=-100, le=300)
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    payment_method: Literal[
        "Electronic check", "Credit card", "Bank transfer", "Mailed check"
    ]
    internet_service: Literal["Fiber optic", "DSL", "None"]
    paperless_billing: bool
    senior_citizen: bool


class RiskFactor(BaseModel):
    factor: str
    impact: float


class PredictionResponse(BaseModel):
    customer_id: str
    customer_name: str
    customer_email: str
    churn_prediction: int
    churn_probability: float
    risk_tier: Literal["low", "medium", "high"]
    top_risk_factors: list[RiskFactor]
    recommended_next_step: str
    model_version: str

