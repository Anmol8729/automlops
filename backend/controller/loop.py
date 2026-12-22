"""Self-Healing Controller decision loop (Owner: Tanay)."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from backend.controller.state import (
    append_controller_event,
    load_active_project,
    load_champion_state,
)
from backend.drift import (
    DriftDetector,
    DriftReport,
    SlidingWindowBuffer,
    get_default_buffer,
    get_default_detector,
)


@dataclass(frozen=True)
class HealthSnapshot:
    """Live inference service health metrics."""

    error_rate: float = 0.0
    avg_latency_ms: float = 0.0
    l_max_ms: float = 50.0


@dataclass(frozen=True)
class QualitySnapshot:
    """Rolling model quality metrics compared against champion baseline."""

    baseline_pr_auc: float = 0.80
    current_pr_auc: Optional[float] = None
    max_drop: float = 0.03

    @property
    def quality_drop(self) -> float:
        if self.current_pr_auc is None:
            return 0.0
        return max(0.0, self.baseline_pr_auc - self.current_pr_auc)

    @property
    def is_degraded(self) -> bool:
        return self.quality_drop > self.max_drop


@dataclass(frozen=True)
class ControllerDecision:
    """Structured output of the Self-Healing Controller decision matrix."""

    condition: str
    event_type: str
    action: str
    drift_detected: bool
    drift_score: float
    quality_ok: bool
    message: str
    timestamp: str


RetrainCallback = Callable[[], Any]
RollbackCallback = Callable[[], Any]


class SelfHealingController:
    """Evaluates drift + health/quality and triggers CONTINUE, RETRAIN, or ROLLBACK."""

    def __init__(
        self,
        detector: Optional[DriftDetector] = None,
        buffer: Optional[SlidingWindowBuffer] = None,
        error_rate_threshold: float = 0.05,
        latency_multiplier: float = 2.0,
    ) -> None:
        self.detector = detector if detector is not None else get_default_detector()
        self.buffer = buffer if buffer is not None else get_default_buffer()
        self.error_rate_threshold = error_rate_threshold
        self.latency_multiplier = latency_multiplier

    def decide(
        self,
        drift_report: DriftReport,
        health: Optional[HealthSnapshot] = None,
        quality: Optional[QualitySnapshot] = None,
    ) -> ControllerDecision:
        """Apply ARCHITECTURE.md Section 7 Self-Healing Controller Decision Matrix."""
        health = health or self._default_health()
        quality = quality or self._default_quality()
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Service Failure takes highest precedence (any drift state)
        latency_limit = self.latency_multiplier * health.l_max_ms
        if (
            health.error_rate > self.error_rate_threshold
            or health.avg_latency_ms > latency_limit
        ):
            return ControllerDecision(
                condition="Service Failure",
                event_type="ROLLBACK",
                action="ROLLBACK",
                drift_detected=drift_report.drift_detected,
                drift_score=drift_report.drift_score,
                quality_ok=False,
                message=(
                    f"Service failure detected (error_rate={health.error_rate:.3f}, "
                    f"latency_ms={health.avg_latency_ms:.2f} > {latency_limit:.2f}). "
                    "Rolling back @champion to @previous_champion."
                ),
                timestamp=ts,
            )

        # 2. Drift Detected -> Severe vs Benign Drift
        if drift_report.drift_detected:
            if quality.is_degraded:
                return ControllerDecision(
                    condition="Severe Drift",
                    event_type="RETRAIN",
                    action="RETRAIN",
                    drift_detected=True,
                    drift_score=drift_report.drift_score,
                    quality_ok=False,
                    message=(
                        f"Severe drift detected (score={drift_report.drift_score:.4f}, "
                        f"PR-AUC drop={quality.quality_drop:.4f} > {quality.max_drop:.2f}). "
                        "Triggering ARS retrain."
                    ),
                    timestamp=ts,
                )

            return ControllerDecision(
                condition="Benign Drift",
                event_type="DRIFT_CHECK",
                action="CONTINUE",
                drift_detected=True,
                drift_score=drift_report.drift_score,
                quality_ok=True,
                message=(
                    f"Benign drift detected (score={drift_report.drift_score:.4f}), "
                    "but model quality remains intact. Continuing without retrain."
                ),
                timestamp=ts,
            )

        # 3. Normal operation
        return ControllerDecision(
            condition="Normal",
            event_type="DRIFT_CHECK",
            action="CONTINUE",
            drift_detected=False,
            drift_score=drift_report.drift_score,
            quality_ok=True,
            message=(
                f"Routine drift check passed (score={drift_report.drift_score:.4f}); "
                "service healthy."
            ),
            timestamp=ts,
        )

    def run_check(
        self,
        baseline: Optional[Mapping[str, Sequence[Any]]] = None,
        current: Optional[Mapping[str, Sequence[Any]]] = None,
        health: Optional[HealthSnapshot] = None,
        quality: Optional[QualitySnapshot] = None,
        retrain_fn: Optional[RetrainCallback] = None,
        rollback_fn: Optional[RollbackCallback] = None,
        log_event: bool = True,
    ) -> ControllerDecision:
        """Evaluate drift + health/quality, log audit event, and execute action."""
        ref = baseline if baseline is not None else self.buffer.get_baseline()
        cur = current if current is not None else self.buffer.get_window_columns()
        report = self.detector.evaluate(ref, cur)
        decision = self.decide(report, health=health, quality=quality)

        if log_event:
            append_controller_event(
                event_type=decision.event_type,
                action=decision.action,
                message=decision.message,
                drift_score=decision.drift_score,
                quality_ok=decision.quality_ok,
            )

        if decision.action == "RETRAIN" and retrain_fn is not None:
            retrain_fn()
        elif decision.action == "ROLLBACK" and rollback_fn is not None:
            rollback_fn()

        return decision

    def attach_to_buffer(
        self,
        retrain_fn: Optional[RetrainCallback] = None,
        rollback_fn: Optional[RollbackCallback] = None,
    ) -> None:
        """Register automatic N=200 trigger callback on the sliding-window buffer."""

        def _on_trigger(_buf: SlidingWindowBuffer) -> None:
            self.run_check(retrain_fn=retrain_fn, rollback_fn=rollback_fn)

        self.buffer.set_trigger_callback(_on_trigger)

    def simulate(
        self,
        scenario: str,
        retrain_fn: Optional[RetrainCallback] = None,
        rollback_fn: Optional[RollbackCallback] = None,
    ) -> Dict[str, str]:
        """Execute a Chaos Sandbox scenario from ARCHITECTURE.md Section 5.5."""
        normalized = scenario.strip().lower()
        if normalized == "drift":
            report = DriftReport(
                drift_detected=True,
                drift_score=0.34,
                drifted_features=["V1", "Amount"],
                summary="Simulated covariate drift on V1 and Amount.",
            )
            decision = self.decide(
                report,
                health=self._default_health(),
                quality=QualitySnapshot(baseline_pr_auc=0.84, current_pr_auc=0.76),
            )
        elif normalized == "concept-shift":
            report = DriftReport(
                drift_detected=True,
                drift_score=0.41,
                drifted_features=["V2", "V4"],
                summary="Simulated concept shift with degraded PR-AUC.",
            )
            decision = self.decide(
                report,
                health=self._default_health(),
                quality=QualitySnapshot(baseline_pr_auc=0.84, current_pr_auc=0.72),
            )
        elif normalized == "bad-model":
            decision = ControllerDecision(
                condition="Validation Gate Block",
                event_type="GATE",
                action="ROLLBACK",
                drift_detected=False,
                drift_score=0.02,
                quality_ok=False,
                message=(
                    "Simulated bad challenger model failed Validation Gate; "
                    "retaining @champion / rolling back."
                ),
                timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        elif normalized == "outage":
            report = DriftReport(
                drift_detected=False,
                drift_score=0.01,
                summary="Simulated inference service outage.",
            )
            health = self._default_health()
            decision = self.decide(
                report,
                health=HealthSnapshot(
                    error_rate=0.18,
                    avg_latency_ms=health.l_max_ms * 3.0,
                    l_max_ms=health.l_max_ms,
                ),
                quality=self._default_quality(),
            )
        else:
            raise ValueError(
                f"Unsupported simulation scenario '{scenario}'. "
                "Expected one of: drift, concept-shift, bad-model, outage."
            )

        append_controller_event(
            event_type=decision.event_type,
            action=decision.action,
            message=f"[SIMULATE:{normalized}] {decision.message}",
            drift_score=decision.drift_score,
            quality_ok=decision.quality_ok,
        )

        if decision.action == "RETRAIN" and retrain_fn is not None:
            retrain_fn()
        elif decision.action == "ROLLBACK" and rollback_fn is not None:
            rollback_fn()

        return {
            "scenario": normalized,
            "action_taken": decision.action,
            "message": decision.message,
        }

    def _default_health(self) -> HealthSnapshot:
        project = load_active_project()
        constraints = project.get("constraints") or {}
        l_max = float(constraints.get("l_max_ms", 50.0))
        return HealthSnapshot(error_rate=0.0, avg_latency_ms=0.0, l_max_ms=l_max)

    def _default_quality(self) -> QualitySnapshot:
        champion = load_champion_state() or {}
        metrics = champion.get("metrics") or {}
        baseline_pr_auc = float(metrics.get("pr_auc", 0.80))
        return QualitySnapshot(baseline_pr_auc=baseline_pr_auc, current_pr_auc=None)
