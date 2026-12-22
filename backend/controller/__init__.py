"""Self-Healing Controller package (Owner: Tanay)."""

from backend.controller.loop import (
    ControllerDecision,
    HealthSnapshot,
    QualitySnapshot,
    SelfHealingController,
)
from backend.controller.state import (
    append_controller_event,
    load_active_project,
    load_champion_state,
    load_events,
)

_DEFAULT_CONTROLLER = SelfHealingController()


def get_default_controller() -> SelfHealingController:
    """Return the process-wide SelfHealingController instance."""
    return _DEFAULT_CONTROLLER


__all__ = [
    "ControllerDecision",
    "HealthSnapshot",
    "QualitySnapshot",
    "SelfHealingController",
    "append_controller_event",
    "get_default_controller",
    "load_active_project",
    "load_champion_state",
    "load_events",
]
