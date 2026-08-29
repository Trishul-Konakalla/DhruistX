from pydantic import BaseModel
from typing import Optional


class PredictionResult(BaseModel):
    class_id: int
    label: str
    confidence: float


class Probabilities(BaseModel):
    no_dr: float
    mild: float
    moderate: float
    severe: float
    proliferative: float


class GradCAMResult(BaseModel):
    heatmap_url: str
    overlay_url: str


class AnalyzeResponse(BaseModel):
    success: bool
    prediction: PredictionResult
    probabilities: Probabilities
    gradcam: GradCAMResult
    timing: dict
    message: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    checkpoint: str
