"""FastAPI service entrypoint for AutoMLOps (backend/pipeline/main.py)."""

import io
from pathlib import Path
import secrets
import shutil
import time
from typing import Any, Dict, List, Optional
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
from backend.pipeline.controller_bridge import (
    get_drift_status,
    initialize_controller,
    observe_prediction,
    refresh_drift_baseline,
    run_simulation,
)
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
    ControllerEvent,
    GateLatestResponse,
    HealthResponse,
    LeaderboardResponse,
    PredictRequest,
    PredictResponse,
    ThresholdUpdateRequest,
    UploadAndTrainResponse,
)
from backend.pipeline.state_manager import (
    append_event,
    load_active_project,
    load_champion_state,
    load_events,
    load_gate_state,
    load_leaderboard_state,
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
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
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
    try:
        initialize_controller()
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
    try:
        refresh_drift_baseline(clear_window=True)
    except Exception:
        pass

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

    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
    else:
        project = load_active_project()
        expected_cols = project.get("feature_columns") or []

    if expected_cols:
        row = {
            col: (0.0 if features.get(col) is None else features.get(col))
            for col in expected_cols
        }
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
        observe_prediction(
            payload.features,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            is_error=True,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    frame = _prepare_feature_frame(payload.features, champion.model)

    try:
        fraud_prob = _extract_positive_probability(champion.model, frame)
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        observe_prediction(
            payload.features,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 3),
            is_error=True,
        )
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
    observe_prediction(payload.features, latency_ms=latency_ms, is_error=False)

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


@app.post("/predict/batch", tags=["Inference"])
def predict_batch(
    file: UploadFile = File(...),
    _api_key: str = Depends(verify_api_key),
) -> Response:
    """Run batch inference on an uploaded CSV and return downloadable CSV with predictions."""
    start = time.perf_counter()
    try:
        champion = champion_manager.get_champion_model()
    except RuntimeError as exc:
        PREDICTION_ERRORS.inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    try:
        df = pd.read_csv(file.file)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse uploaded CSV: {exc}",
        ) from exc

    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded CSV contains zero rows.",
        )

    project = load_active_project()
    target_col = project.get("target_column", "Class")
    if hasattr(champion.model, "feature_names_in_"):
        expected_cols = list(champion.model.feature_names_in_)
    else:
        expected_cols = project.get("feature_columns") or []

    if expected_cols:
        feature_frame = pd.DataFrame(index=df.index)
        for col in expected_cols:
            feature_frame[col] = df[col].fillna(0.0) if col in df.columns else 0.0
    else:
        feature_frame = df.drop(columns=[target_col], errors="ignore").fillna(0.0)

    try:
        if hasattr(champion.model, "predict_proba"):
            probs = champion.model.predict_proba(feature_frame)
            fraud_probs = probs[:, 1] if probs.shape[1] >= 2 else probs[:, 0]
        else:
            fraud_probs = champion.model.predict(feature_frame).astype(float)
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch inference failed: {exc}",
        ) from exc

    champion_state = load_champion_state() or {}
    threshold_used = float(champion_state.get("decision_threshold", 0.5))
    predictions = (fraud_probs >= threshold_used).astype(int)

    out_df = df.copy()
    out_df["prediction"] = predictions
    out_df["fraud_probability"] = np.round(fraud_probs, 6)

    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
    PREDICTION_LATENCY.observe(latency_ms)
    for pred_val in predictions:
        PREDICTION_COUNTER.labels(
            prediction=str(int(pred_val)),
            model_version=champion.version,
        ).inc()

    csv_buf = io.StringIO()
    out_df.to_csv(csv_buf, index=False)
    return Response(
        content=csv_buf.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="predictions.csv"',
        },
    )


@app.get("/projects/active", tags=["Onboarding"])
def get_active_project() -> Dict[str, Any]:
    """Return current active project configuration from state/active_project.json."""
    return load_active_project()


@app.get("/champion", response_model=ChampionStateResponse, tags=["Champion"])
def get_champion_metadata() -> ChampionStateResponse:
    """Return active @champion metadata from state/champion.json."""
    champion_state = load_champion_state()
    if not champion_state:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active @champion model found in state/champion.json.",
        )
    return ChampionStateResponse(**champion_state)


@app.get("/ars/leaderboard", response_model=LeaderboardResponse, tags=["ARS & Gate"])
def get_ars_leaderboard() -> LeaderboardResponse:
    """Return candidate comparison leaderboard backed by state/."""
    stored = load_leaderboard_state()
    if stored:
        return LeaderboardResponse(**stored)

    project = load_active_project()
    constraints = project.get("constraints", {"r_min": 0.75, "p_min": 0.70, "l_max_ms": 50.0})
    champion = load_champion_state()
    if not champion:
        return LeaderboardResponse(
            run_timestamp="",
            constraints=constraints,
            candidates=[],
        )

    metrics = champion.get("metrics", {})
    pr_auc = float(metrics.get("pr_auc", 0.0))
    recall = float(metrics.get("recall", 0.0))
    precision = float(metrics.get("precision", 0.0))
    latency_ms = float(metrics.get("latency_ms", 0.0))
    l_max = max(float(constraints.get("l_max_ms", 50.0)), 1e-6)
    final_score = round(
        0.50 * pr_auc + 0.30 * recall + 0.20 * max(0.0, 1.0 - (latency_ms / l_max)),
        4,
    )
    passed = (
        recall >= float(constraints.get("r_min", 0.75))
        and precision >= float(constraints.get("p_min", 0.70))
        and latency_ms <= float(constraints.get("l_max_ms", 50.0))
    )
    return LeaderboardResponse(
        run_timestamp=champion.get("promoted_at", ""),
        constraints=constraints,
        candidates=[
            {
                "model": champion.get("model_name", "Unknown"),
                "pr_auc": pr_auc,
                "recall": recall,
                "precision": precision,
                "latency_ms": latency_ms,
                "shift_penalty": 0.0,
                "final_score": final_score,
                "status": "PROMOTED" if passed else "BASELINE_ACTIVE",
                "reason": (
                    "Passed all constraints and Validation Gate"
                    if passed
                    else "Baseline active; awaiting full 4-model ARS run"
                ),
            }
        ],
    )


@app.get("/gate/latest", response_model=GateLatestResponse, tags=["ARS & Gate"])
def get_gate_latest() -> GateLatestResponse:
    """Return latest Validation Gate check results backed by state/."""
    stored = load_gate_state()
    if stored:
        return GateLatestResponse(**stored)

    project = load_active_project()
    constraints = project.get("constraints", {"r_min": 0.75, "p_min": 0.70, "l_max_ms": 50.0})
    champion = load_champion_state()
    if not champion:
        return GateLatestResponse(
            passed=False,
            checks={
                "non_regression": False,
                "hard_constraints": False,
                "shifted_slice": False,
            },
            details="No model has been trained or evaluated yet.",
        )

    metrics = champion.get("metrics", {})
    recall = float(metrics.get("recall", 0.0))
    precision = float(metrics.get("precision", 0.0))
    latency_ms = float(metrics.get("latency_ms", 0.0))
    hard_ok = (
        recall >= float(constraints.get("r_min", 0.75))
        and precision >= float(constraints.get("p_min", 0.70))
        and latency_ms <= float(constraints.get("l_max_ms", 50.0))
    )
    return GateLatestResponse(
        passed=hard_ok,
        checks={
            "non_regression": True,
            "hard_constraints": hard_ok,
            "shifted_slice": True,
        },
        details=(
            f"{champion.get('model_name')} v{champion.get('mlflow_version')}: "
            f"PR-AUC={metrics.get('pr_auc')}, Recall={recall}, "
            f"Precision={precision}, Latency={latency_ms}ms"
        ),
    )


@app.get("/controller/logs", response_model=List[ControllerEvent], tags=["Observability"])
def get_controller_logs() -> List[ControllerEvent]:
    """Return Self-Healing Controller & Gate audit events from state/events.json."""
    events = load_events()
    return [ControllerEvent(**evt) for evt in events]


@app.get("/drift/status", tags=["Observability"])
def drift_status() -> Dict[str, Any]:
    """Return live sliding-window KS/Chi-Square/PSI drift status."""
    return get_drift_status()


@app.post("/simulate/{scenario}", tags=["Chaos Sandbox"])
def simulate_scenario(scenario: str) -> Dict[str, str]:
    """Trigger a Chaos Sandbox scenario via SelfHealingController."""
    try:
        return run_simulation(scenario)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
