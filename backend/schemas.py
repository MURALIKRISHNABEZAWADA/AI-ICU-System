from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

class VitalsInput(BaseModel):
    patient_id: Optional[str] = None
    heart_rate: float
    systolic_bp: float
    diastolic_bp: float
    spo2: float
    temperature: float
    respiratory_rate: float
    gcs: float
    urine_output: float
    lactate: float
    wbc: float
    creatinine: float
    map: float
    age: float = 50
    gender: int = 0
    admission_type: int = 0
    hours_in_icu: float = 24
    news2_score: float = 0

class AlertInfo(BaseModel):
    level: str
    color: str
    action: str

class Probabilities(BaseModel):
    normal: float
    deteriorating: float
    critical: float

class PredictionResponse(BaseModel):
    patient_id: Optional[str] = None
    risk_level: int
    risk_label: str
    risk_color: str
    confidence: float
    probabilities: Probabilities
    alert: AlertInfo
    recommendations: List[str]
    timestamp: str = ""

class BatchRequest(BaseModel):
    patients: List[VitalsInput]

class ModelInfo(BaseModel):
    accuracy: float
    auc_roc: float
    n_features: int
    model_version: str

class PatientSummary(BaseModel):
    total_patients: int
    critical_count: int
    deteriorating_count: int
    normal_count: int
    avg_news2: float
