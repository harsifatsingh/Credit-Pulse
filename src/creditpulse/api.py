from __future__ import annotations

# mypy: disable-error-code=untyped-decorator
import os
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from creditpulse.model import ModelBundle
from creditpulse.registry import load_model_bundle

try:
    from fastapi import FastAPI
except Exception:  # pragma: no cover - optional dependency
    FastAPI = None


class EmploymentStatus(str, Enum):
    salaried = "salaried"
    self_employed = "self_employed"
    student = "student"
    retired = "retired"
    contract = "contract"


class CustomerSegment(str, Enum):
    new_to_bank = "new_to_bank"
    mass_market = "mass_market"
    affluent = "affluent"
    small_business = "small_business"


class CreditApplication(BaseModel):
    annual_income: float = Field(gt=0)
    credit_utilization: float = Field(ge=0, le=1)
    debt_to_income: float = Field(ge=0, le=1.5)
    delinquency_count: int = Field(ge=0)
    relationship_tenure_months: float = Field(ge=0)
    monthly_cash_flow: float
    recent_credit_inquiries: int = Field(ge=0)
    digital_activity_score: float = Field(ge=0, le=1)
    employment_status: EmploymentStatus
    customer_segment: CustomerSegment


class PredictionResponse(BaseModel):
    default_probability: float
    risk_band: str
    decision: str
    model_threshold: float


def create_app(model_path: str | None = None) -> Any:
    if FastAPI is None:
        raise RuntimeError("fastapi is not installed. Install with: pip install -e '.[api]'")

    import pandas as pd

    app = FastAPI(title="CreditPulse MLOps API", version="0.1.0")
    state: dict[str, ModelBundle | None] = {"bundle": None}
    resolved_model_path: str = model_path or (
        os.getenv("CREDITPULSE_MODEL") or "artifacts/creditpulse_model.pkl"
    )

    def get_bundle() -> ModelBundle:
        if state["bundle"] is None:
            state["bundle"] = load_model_bundle(resolved_model_path)
        bundle = state["bundle"]
        if bundle is None:
            raise RuntimeError("model bundle was not loaded")
        return bundle

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(application: CreditApplication) -> PredictionResponse:
        bundle = get_bundle()
        frame = pd.DataFrame([application.model_dump()])
        probability = float(bundle.predict_proba(frame)[0])
        risk_band = "high" if probability >= 0.65 else "medium" if probability >= 0.35 else "low"
        decision = "review" if probability >= bundle.threshold else "standard"
        return PredictionResponse(
            default_probability=probability,
            risk_band=risk_band,
            decision=decision,
            model_threshold=bundle.threshold,
        )

    return app


if FastAPI is not None:  # pragma: no cover - exercised by ASGI server
    app = create_app(os.getenv("CREDITPULSE_MODEL"))
