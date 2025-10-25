from pydantic import BaseModel
from typing import List

class PredictionInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

class PredictionResponse(BaseModel):
    heart_disease: bool
    probability: float

class ModelInfo(BaseModel):
    model_type: str
    feature_names: List[str]
    accuracy: float

class HealthResponse(BaseModel):
    status: str
    message: str