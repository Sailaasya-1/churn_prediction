from pydantic import BaseModel, Field
from typing import Optional, List


class CustomerData(BaseModel):
    gender: str = Field(..., example="Male")
    SeniorCitizen: int = Field(..., example=0, description="0 or 1")
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., example=12)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="Yes")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., example=70.35)
    TotalCharges: float = Field(..., example=845.50)

class FeatureContribution(BaseModel):
    feature: str
    value: str
    impact: str
    importance: float


class PredictionResponse(BaseModel):
    churn_prediction: str          # "Yes" or "No"
    churn_probability: float       # 0.0 to 1.0
    risk_level: str                # Low / Medium / High
    message: str
    top_factors: Optional[List[FeatureContribution]] = None 
    llm_explanation: Optional[str] = None 


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class RetrainResponse(BaseModel):
    status: str
    roc_auc: float
    message: str