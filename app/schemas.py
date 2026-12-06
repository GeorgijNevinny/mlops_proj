from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


Amount = Annotated[FiniteFloat, Field(strict=True, ge=0)]


class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenure: Annotated[int, Field(strict=True, ge=0, le=72)]
    MonthlyCharges: Amount
    TotalCharges: Amount | None = None
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]


class Prediction(BaseModel):
    churn: Literal[0, 1]
    churn_probability: float
    classification_threshold: float
    model_version: str
    request_id: str
