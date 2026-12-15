"""FastAPI service entrypoint for AutoMLOps (backend/pipeline/main.py)."""

import importlib
from pathlib import Path
import secrets
import shutil
import time
from typing import Any, Dict, Optional
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.pipeline.auth import verify_api_key
from backend.pipeline.config import BASE_DIR, DATA_DIR, ENDPOINT_URL
from backend.pipeline.metrics import (
    CHAMPION_PR_AUC_GAUGE,
    CHAMPION_THRESHOLD_GAUGE,
    PREDICTION_COUNTER,
    PREDICTION_ERRORS,
    PREDICTION_LATENCY,
    REQUEST_COUNTER,
)
from backend.pipeline.model_loader import champion_manager
from backend.pipeline.schemas import (
    ChampionStateResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ThresholdUpdateRequest,
    UploadAndTrainResponse,
)
from backend.pipeline.state_manager import (
    append_event,
    load_active_project,
    load_champion_state,
    save_active_project,
    save_champion_state,
)
from backend.pipeline.trainer_bridge import run_training_pipeline

app = FastAPI(
    title="AutoMLOps Pipeline API",
    description="Self-healing MLOps serving, onboarding, and model lifecycle API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def record_request_metrics(request: Request, call_next):
    response = await call_next(request)
    if request.url.path != "/metrics":
        REQUEST_COUNTER.labels(
            method=request.method,
            endpoint=request.url.path,
            status=str(response.status_code),
        ).inc()
    return response


@app.on_event("startup")
def sync_initial_gauges() -> None:
    champion_state = load_champion_state()
    if champion_state:
        if "decision_threshold" in champion_state:
            CHAMPION_THRESHOLD_GAUGE.set(float(champion_state["decision_threshold"]))
        metrics = champion_state.get("metrics") or {}
        if "pr_auc" in metrics:
            CHAMPION_PR_AUC_GAUGE.set(float(metrics["pr_auc"]))
        try:
            champion_manager.get_champion_model()
        except Exception:
            pass


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health, MLflow connectivity, and @champion load status."""
    mlflow_ok = champion_manager.check_mlflow_connected()
    loaded, version = champion_manager.is_loaded()
    if not loaded and mlflow_ok and load_champion_state():
        try:
            champion_manager.get_champion_model()
            loaded, version = champion_manager.is_loaded()
        except Exception:
            pass
    return HealthResponse(
        status="ok",
        service="automlops-pipeline",
        mlflow_connected=mlflow_ok,
        champion_loaded=loaded,
        champion_version=version,
    )


@app.get("/metrics", tags=["System"])
def prometheus_metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _resolve_dataset_path(file: Optional[UploadFile]) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if file is not None and file.filename:
        safe_name = Path(file.filename).name
        if not safe_name.lower().endswith(".csv"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded dataset must be a .csv file.",
            )
        dest = DATA_DIR / safe_name
        with dest.open("wb") as out_fh:
            shutil.copyfileobj(file.file, out_fh)
        return dest

    candidates = [
        DATA_DIR / "creditcard.csv",
        DATA_DIR / "raw" / "creditcard.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="No CSV file uploaded and default data/creditcard.csv was not found.",
    )


@app.post(
    "/projects/upload-and-train",
    response_model=UploadAndTrainResponse,
    tags=["Onboarding"],
)
def upload_and_train(
    file: Optional[UploadFile] = File(default=None),
    target_column: str = Form(default="Class"),
    r_min: float = Form(default=0.75),
    p_min: float = Form(default=0.70),
    l_max_ms: float = Form(default=50.0),
    tuning_mode: str = Form(default="fast"),
) -> UploadAndTrainResponse:
    """Onboard dataset + constraints, persist active_project.json, and trigger training."""
    if tuning_mode not in {"fast", "deep"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="tuning_mode must be 'fast' or 'deep'.",
        )

    dataset_path = _resolve_dataset_path(file)
    try:
        df = pd.read_csv(dataset_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read CSV dataset: {exc}",
        ) from exc

    if target_column not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Target column '{target_column}' not found in dataset columns.",
        )

    feature_columns = [col for col in df.columns if col != target_column]
    if not feature_columns:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Dataset must contain at least one feature column.",
        )

    existing_project = load_active_project()
    api_key = existing_project.get("api_key") or f"amlops_live_{secrets.token_hex(12)}"
    constraints = {
        "r_min": float(r_min),
        "p_min": float(p_min),
        "l_max_ms": float(l_max_ms),
    }
    try:
        rel_dataset_path = dataset_path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        rel_dataset_path = f"data/{dataset_path.name}"

    active_project = {
        "project_name": existing_project.get(
            "project_name", dataset_path.stem.replace("_", " ").title()
        ),
        "dataset_path": rel_dataset_path,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "constraints": constraints,
        "tuning_mode": tuning_mode,
        "api_key": api_key,
    }
    save_active_project(active_project)

    result = run_training_pipeline(
        df=df,
        dataset_path=str(dataset_path),
        target_column=target_column,
        constraints=constraints,
        tuning_mode=tuning_mode,
    )

    return UploadAndTrainResponse(
        status="completed",
        dataset_rows=len(df),
        champion_model=str(result["champion_model"]),
        gate_passed=bool(result["gate_passed"]),
        api_key=api_key,
        endpoint_url=ENDPOINT_URL,
    )


def _prepare_feature_frame(
    features: Dict[str, Any], model: Any
) -> pd.DataFrame:
    if not features:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Request 'features' dictionary cannot be empty.",
        )

    project = load_active_project()
    expected_cols = project.get("feature_columns") or []
    if not expected_cols and hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)

    if expected_cols:
        row = {col: features.get(col, np.nan) for col in expected_cols}
        return pd.DataFrame([row], columns=expected_cols)

    return pd.DataFrame([features])


def _extract_positive_probability(model: Any, frame: pd.DataFrame) -> float:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(frame)
        if probs.shape[1] >= 2:
            return float(probs[0][1])
        return float(probs[0][0])

    preds = model.predict(frame)
    return float(preds[0])


def _record_drift_observation(features: Dict[str, Any]) -> None:
    """Forward incoming feature vector to backend.drift if available."""
    try:
        drift_mod = importlib.import_module("backend.drift")
    except ImportError:
        return
    record_fn = getattr(drift_mod, "record_feature_vector", None)
    if callable(record_fn):
        try:
            record_fn(features)
        except Exception:
            pass


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Inference"],
)
def predict(
    payload: PredictRequest,
    _api_key: str = Depends(verify_api_key),
) -> PredictResponse:
    """Serve real-time prediction using dynamically loaded MLflow @champion model."""
    start = time.perf_counter()
    try:
        champion = champion_manager.get_champion_model()
    except RuntimeError as exc:
        PREDICTION_ERRORS.inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    frame = _prepare_feature_frame(payload.features, champion.model)

    try:
        fraud_prob = _extract_positive_probability(champion.model, frame)
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Inference failed: {exc}",
        ) from exc

    champion_state = load_champion_state() or {}
    threshold_used = float(champion_state.get("decision_threshold", 0.5))
    prediction = 1 if fraud_prob >= threshold_used else 0
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    PREDICTION_COUNTER.labels(
        prediction=str(prediction),
        model_version=champion.version,
    ).inc()
    PREDICTION_LATENCY.observe(latency_ms)
    _record_drift_observation(payload.features)

    return PredictResponse(
        prediction=prediction,
        fraud_probability=round(fraud_prob, 6),
        threshold_used=threshold_used,
        model_name=champion.model_name,
        model_version=champion.version,
        latency_ms=latency_ms,
    )


@app.patch(
    "/champion/threshold",
    response_model=ChampionStateResponse,
    tags=["Champion"],
)
def update_champion_threshold(
    payload: ThresholdUpdateRequest,
) -> ChampionStateResponse:
    """Update decision_threshold in state/champion.json immediately without retraining."""
    champion_state = load_champion_state()
    if not champion_state:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active @champion model found in state/champion.json.",
        )

    old_threshold = champion_state.get("decision_threshold")
    champion_state["decision_threshold"] = payload.decision_threshold
    save_champion_state(champion_state)
    CHAMPION_THRESHOLD_GAUGE.set(payload.decision_threshold)

    append_event(
        event_type="THRESHOLD_UPDATE",
        action="CONTINUE",
        quality_ok=True,
        message=(
            f"Updated @champion decision_threshold from {old_threshold} "
            f"to {payload.decision_threshold}."
        ),
    )

    return ChampionStateResponse(**champion_state)


def _download_champion_artifact() -> Response:
    try:
        artifact_bytes, filename = champion_manager.export_champion_joblib_bytes()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return Response(
        content=artifact_bytes,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


@app.get("/champion/download", tags=["Champion"])
def download_champion(_api_key: str = Depends(verify_api_key)) -> Response:
    """Stream the serialized @champion .joblib artifact for download."""
    return _download_champion_artifact()


@app.get("/champion/export", tags=["Champion"])
def export_champion(_api_key: str = Depends(verify_api_key)) -> Response:
    """Contract-aligned alias for streaming the @champion .joblib artifact."""
    return _download_champion_artifact()
