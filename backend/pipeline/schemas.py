"""Pydantic request and response schemas matching ARCHITECTURE.md."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    mlflow_connected: bool
    champion_loaded: bool
    champion_version: Optional[str] = None


class UploadAndTrainResponse(BaseModel):
    status: str
    dataset_rows: int
    champion_model: str
    gate_passed: bool
    api_key: str
    endpoint_url: str


class PredictRequest(BaseModel):
    features: Dict[str, Any]


class PredictResponse(BaseModel):
    prediction: int
    fraud_probability: float
    threshold_used: float
    model_name: str
    model_version: str
    latency_ms: float


class ThresholdUpdateRequest(BaseModel):
    decision_threshold: float = Field(..., ge=0.0, le=1.0)


class ChampionMetrics(BaseModel):
    pr_auc: float
    recall: float
    precision: float
    latency_ms: float


class ChampionStateResponse(BaseModel):
    model_name: str
    mlflow_run_id: str
    mlflow_version: str
    alias: str
    decision_threshold: float
    metrics: ChampionMetrics
    promoted_at: str


class CandidateModelScore(BaseModel):
    model: str
    pr_auc: float
    recall: float
    precision: float
    latency_ms: float
    shift_penalty: float
    final_score: float
    status: str
    reason: str


class LeaderboardResponse(BaseModel):
    run_timestamp: str
    constraints: Dict[str, float]
    candidates: List[CandidateModelScore]


class GateChecks(BaseModel):
    non_regression: bool
    hard_constraints: bool
    shifted_slice: bool


class GateLatestResponse(BaseModel):
    passed: bool
    checks: GateChecks
    details: str


class ControllerEvent(BaseModel):
    timestamp: str
    event_type: str
    drift_score: float
    quality_ok: bool
    action: str
    message: str
