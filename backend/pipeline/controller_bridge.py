"""Integration bridge for backend/drift/ and backend/controller/ in FastAPI."""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import pandas as pd

from backend.controller import (
    ControllerDecision,
    HealthSnapshot,
    QualitySnapshot,
    get_default_controller,
)
from backend.drift import (
    DriftReport,
    evaluate_current_window,
    get_default_buffer,
    record_feature_vector,
)
from backend.pipeline.config import (
    BASE_DIR,
    CHAMPION_ALIAS,
    DATA_DIR,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    PREVIOUS_CHAMPION_ALIAS,
)
from backend.pipeline.metrics import (
    CHAMPION_PR_AUC_GAUGE,
    CHAMPION_THRESHOLD_GAUGE,
    CONTROLLER_ACTIONS_COUNTER,
    DRIFT_BUFFER_SIZE_GAUGE,
    DRIFT_DETECTED_GAUGE,
    DRIFT_MIN_PVALUE_GAUGE,
    DRIFT_SCORE_GAUGE,
)
from backend.pipeline.model_loader import champion_manager
from backend.pipeline.state_manager import (
    append_event,
    load_active_project,
    load_champion_state,
    save_champion_state,
)
from backend.pipeline.trainer_bridge import run_training_pipeline


class _RollingHealthTracker:
    """Tracks recent /predict latency and error rate for HealthSnapshot."""

    def __init__(self, maxlen: int = 50) -> None:
        self._lock = threading.Lock()
        self._samples: Deque[Tuple[bool, float]] = deque(maxlen=maxlen)

    def record(self, is_error: bool, latency_ms: float) -> None:
        with self._lock:
            self._samples.append((is_error, latency_ms))

    def snapshot(self, l_max_ms: float) -> tuple[HealthSnapshot, int]:
        with self._lock:
            items = list(self._samples)
        if not items:
            return HealthSnapshot(error_rate=0.0, avg_latency_ms=0.0, l_max_ms=l_max_ms), 0
        error_rate = sum(1 for err, _ in items if err) / len(items)
        avg_latency = sum(lat for _, lat in items) / len(items)
        return (
            HealthSnapshot(
                error_rate=error_rate,
                avg_latency_ms=avg_latency,
                l_max_ms=l_max_ms,
            ),
            len(items),
        )


_health_tracker = _RollingHealthTracker()
_retrain_lock = threading.Lock()
_status_lock = threading.Lock()
_latest_report: Optional[DriftReport] = None
_latest_decision: Optional[ControllerDecision] = None
_last_failure_check_ts: float = 0.0
_FAILURE_CHECK_COOLDOWN_SEC = 30.0


def _resolve_baseline_csv_path() -> Optional[Path]:
    project = load_active_project()
    rel = project.get("dataset_path")
    candidates = []
    if rel:
        p = Path(rel)
        candidates.append(p if p.is_absolute() else BASE_DIR / p)
    candidates.extend([DATA_DIR / "creditcard.csv", DATA_DIR / "raw" / "creditcard.csv"])
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def refresh_drift_baseline(clear_window: bool = False) -> int:
    """Load baseline feature distributions into the sliding-window buffer."""
    buf = get_default_buffer()
    if clear_window:
        buf.clear()
        DRIFT_BUFFER_SIZE_GAUGE.set(0)

    csv_path = _resolve_baseline_csv_path()
    if csv_path is None:
        return 0

    project = load_active_project()
    cols = buf.load_baseline_from_csv(
        csv_path=csv_path,
        feature_columns=project.get("feature_columns") or None,
        max_rows=5000,
        target_column=project.get("target_column", "Class"),
    )
    return len(cols)


def _extract_min_pvalue(report: DriftReport) -> float:
    p_vals = []
    for res in report.feature_results.values():
        if res.ks_p_value is not None:
            p_vals.append(float(res.ks_p_value))
        if res.chi2_p_value is not None:
            p_vals.append(float(res.chi2_p_value))
    return min(p_vals) if p_vals else 1.0


def _update_drift_gauges(report: DriftReport) -> None:
    global _latest_report
    with _status_lock:
        _latest_report = report
    DRIFT_SCORE_GAUGE.set(report.drift_score)
    DRIFT_DETECTED_GAUGE.set(1.0 if report.drift_detected else 0.0)
    DRIFT_MIN_PVALUE_GAUGE.set(_extract_min_pvalue(report))


def trigger_autonomous_retrain() -> None:
    """Run ARS + Validation Gate retrain in a background thread (non-blocking)."""
    if not _retrain_lock.acquire(blocking=False):
        return

    def _worker() -> None:
        try:
            project = load_active_project()
            csv_path = _resolve_baseline_csv_path()
            if csv_path is None:
                append_event(
                    event_type="RETRAIN",
                    action="CONTINUE",
                    quality_ok=False,
                    message="Autonomous retrain skipped: dataset CSV not found.",
                )
                return

            df = pd.read_csv(csv_path)
            target_column = project.get("target_column", "Class")
            constraints = project.get(
                "constraints", {"r_min": 0.75, "p_min": 0.70, "l_max_ms": 50.0}
            )
            tuning_mode = project.get("tuning_mode", "fast")
            run_training_pipeline(
                df=df,
                dataset_path=str(csv_path),
                target_column=target_column,
                constraints=constraints,
                tuning_mode=tuning_mode,
            )
            refresh_drift_baseline(clear_window=True)
        except Exception as exc:
            append_event(
                event_type="RETRAIN",
                action="CONTINUE",
                quality_ok=False,
                message=f"Autonomous retrain failed: {exc}",
            )
        finally:
            _retrain_lock.release()

    thread = threading.Thread(target=_worker, daemon=True, name="automlops-retrain")
    thread.start()


def trigger_autonomous_rollback() -> bool:
    """Promote MLflow @previous_champion back to @champion and sync state/champion.json."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    try:
        prev_mv = client.get_model_version_by_alias(
            MLFLOW_MODEL_NAME, PREVIOUS_CHAMPION_ALIAS
        )
    except MlflowException:
        append_event(
            event_type="ROLLBACK",
            action="CONTINUE",
            quality_ok=False,
            message="Rollback requested, but no @previous_champion alias exists in MLflow.",
        )
        return False

    client.set_registered_model_alias(
        MLFLOW_MODEL_NAME, CHAMPION_ALIAS, str(prev_mv.version)
    )

    try:
        run = client.get_run(str(prev_mv.run_id))
        params = run.data.params or {}
        metrics = run.data.metrics or {}
    except MlflowException:
        params, metrics = {}, {}

    existing = load_champion_state() or {}
    existing_metrics = existing.get("metrics") or {}
    model_name = (
        params.get("model")
        or params.get("model_family")
        or existing.get("model_name", MLFLOW_MODEL_NAME)
    )
    threshold = float(
        params.get(
            "threshold",
            metrics.get("decision_threshold", existing.get("decision_threshold", 0.5)),
        )
    )
    pr_auc = float(metrics.get("pr_auc", existing_metrics.get("pr_auc", 0.0)))

    rolled_state = {
        "model_name": model_name,
        "mlflow_run_id": str(prev_mv.run_id),
        "mlflow_version": str(prev_mv.version),
        "alias": f"@{CHAMPION_ALIAS}",
        "decision_threshold": threshold,
        "metrics": {
            "pr_auc": round(pr_auc, 4),
            "recall": round(float(metrics.get("recall", existing_metrics.get("recall", 0.0))), 4),
            "precision": round(float(metrics.get("precision", existing_metrics.get("precision", 0.0))), 4),
            "latency_ms": float(metrics.get("latency_ms", existing_metrics.get("latency_ms", 0.0))),
        },
        "promoted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    save_champion_state(rolled_state)
    CHAMPION_THRESHOLD_GAUGE.set(threshold)
    CHAMPION_PR_AUC_GAUGE.set(rolled_state["metrics"]["pr_auc"])
    champion_manager.invalidate()
    try:
        champion_manager.get_champion_model()
    except Exception:
        pass
    return True


def _build_health_and_quality() -> tuple[HealthSnapshot, int, QualitySnapshot]:
    project = load_active_project()
    l_max = float((project.get("constraints") or {}).get("l_max_ms", 50.0))
    health, n_samples = _health_tracker.snapshot(l_max_ms=l_max)

    champion = load_champion_state() or {}
    baseline_pr_auc = float((champion.get("metrics") or {}).get("pr_auc", 0.80))
    quality = QualitySnapshot(baseline_pr_auc=baseline_pr_auc, current_pr_auc=None)
    return health, n_samples, quality


def _run_controller_evaluation() -> ControllerDecision:
    global _latest_decision
    controller = get_default_controller()
    health, _, quality = _build_health_and_quality()

    buf = get_default_buffer()
    report = controller.detector.evaluate(buf.get_baseline(), buf.get_window_columns())
    _update_drift_gauges(report)

    decision = controller.run_check(
        baseline=buf.get_baseline(),
        current=buf.get_window_columns(),
        health=health,
        quality=quality,
        retrain_fn=trigger_autonomous_retrain,
        rollback_fn=trigger_autonomous_rollback,
        log_event=True,
    )
    with _status_lock:
        _latest_decision = decision
    CONTROLLER_ACTIONS_COUNTER.labels(
        action=decision.action,
        condition=decision.condition,
    ).inc()
    return decision


def initialize_controller() -> None:
    """Load drift baseline and attach N=200 SelfHealingController callback."""
    refresh_drift_baseline(clear_window=False)
    buf = get_default_buffer()

    def _on_n200_trigger(_buf: Any) -> None:
        _run_controller_evaluation()

    buf.set_trigger_callback(_on_n200_trigger)


def observe_prediction(
    features: Dict[str, Any], latency_ms: float, is_error: bool = False
) -> None:
    """Record prediction observation into drift buffer, health tracker, and gauges."""
    global _last_failure_check_ts
    _health_tracker.record(is_error=is_error, latency_ms=latency_ms)

    buf = get_default_buffer()
    prev_since_check = buf.since_last_check
    record_feature_vector(features)
    DRIFT_BUFFER_SIZE_GAUGE.set(len(buf))

    # If trigger_interval (N=200) did NOT just run _run_controller_evaluation,
    # still evaluate current window for live KS/Chi-Square/PSI Prometheus gauges.
    triggered_by_interval = (prev_since_check + 1) >= buf.trigger_interval
    if not triggered_by_interval and buf.get_baseline() and len(buf) >= 2:
        report = evaluate_current_window()
        _update_drift_gauges(report)

    # Immediate health failure check (error_rate > 5% or avg_latency > 2 * L_max)
    health, n_samples, _ = _build_health_and_quality()
    controller = get_default_controller()
    now = time.monotonic()
    breach = (
        (n_samples >= 20 and health.error_rate > controller.error_rate_threshold)
        or (n_samples >= 20 and health.avg_latency_ms > controller.latency_multiplier * health.l_max_ms)
    )
    if breach and (now - _last_failure_check_ts) >= _FAILURE_CHECK_COOLDOWN_SEC:
        _last_failure_check_ts = now
        _run_controller_evaluation()


def get_drift_status() -> Dict[str, Any]:
    """Return current sliding-window drift metrics and latest controller decision."""
    buf = get_default_buffer()
    baseline = buf.get_baseline()
    with _status_lock:
        report = _latest_report
        decision = _latest_decision

    if report is None and baseline and len(buf) >= 2:
        report = evaluate_current_window()
        _update_drift_gauges(report)

    return {
        "window_observations": len(buf),
        "total_observations": buf.total_observations,
        "trigger_interval": buf.trigger_interval,
        "baseline_features": len(baseline),
        "drift_detected": report.drift_detected if report else False,
        "drift_score": report.drift_score if report else 0.0,
        "min_p_value": round(_extract_min_pvalue(report), 6) if report else 1.0,
        "drifted_features": report.drifted_features if report else [],
        "summary": report.summary if report else "Insufficient live observations for drift check.",
        "latest_controller_action": decision.action if decision else None,
        "latest_controller_condition": decision.condition if decision else None,
    }


def run_simulation(scenario: str) -> Dict[str, str]:
    """Run Chaos Sandbox scenario via SelfHealingController."""
    controller = get_default_controller()
    result = controller.simulate(
        scenario=scenario,
        retrain_fn=trigger_autonomous_retrain,
        rollback_fn=trigger_autonomous_rollback,
    )
    CONTROLLER_ACTIONS_COUNTER.labels(
        action=result["action_taken"],
        condition=f"simulate:{result['scenario']}",
    ).inc()
    return result
