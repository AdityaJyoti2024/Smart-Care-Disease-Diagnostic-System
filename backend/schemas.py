from pydantic import BaseModel
from typing import List, Optional, Union

class DiabetesInput(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int

class DiabetesPrediction(BaseModel):
    is_diabetic: bool
    probability: float
    input_data: dict
    explanation: Optional[List[List[Union[str, float]]]] = None # List of [feature, weight]
    uncertainty: Optional[float] = None # Standard deviation of predictions
    recommendation: Optional[str] = None
    inference_time: Optional[float] = None

class SkinPrediction(BaseModel):
    disease_class: str
    confidence: float
    heatmap_url: Optional[str] = None
    risk_level: str
    recommendation: Optional[str] = None
    inference_time: Optional[float] = None

class RiskAssessmentInput(BaseModel):
    diabetes_prob: float
    skin_severity_score: float # 0.0 to 1.0 (normalized from class)
    bmi: float
    age: int

class RiskAssessmentOutput(BaseModel):
    risk_score: float
    risk_category: str # Low, Medium, High
    recommendation: Optional[str] = None
