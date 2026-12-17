"""Thread-safe JSON state management for state/*.json."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from backend.pipeline.config import (
    ACTIVE_PROJECT_PATH,
    CHAMPION_STATE_PATH,
    DEFAULT_API_KEY,
    EVENTS_STATE_PATH,
    GATE_STATE_PATH,
    LEADERBOARD_STATE_PATH,
    STATE_DIR,
)

_STATE_LOCK = threading.Lock()


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        content = fh.read().strip()
        if not content:
            return default
        return json.loads(content)


def _write_json_atomic(path: Path, payload: Any) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp_path.replace(path)


def load_active_project() -> Dict[str, Any]:
    with _STATE_LOCK:
        default = {
            "project_name": "Credit Card Fraud Detection",
            "dataset_path": "data/creditcard.csv",
            "target_column": "Class",
            "feature_columns": [],
            "constraints": {
                "r_min": 0.75,
                "p_min": 0.70,
                "l_max_ms": 50.0,
            },
            "tuning_mode": "fast",
            "api_key": DEFAULT_API_KEY,
        }
        return _read_json(ACTIVE_PROJECT_PATH, default)


def save_active_project(data: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        _write_json_atomic(ACTIVE_PROJECT_PATH, data)


def load_champion_state() -> Optional[Dict[str, Any]]:
    with _STATE_LOCK:
        return _read_json(CHAMPION_STATE_PATH, None)


def save_champion_state(data: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        _write_json_atomic(CHAMPION_STATE_PATH, data)


def load_events() -> List[Dict[str, Any]]:
    with _STATE_LOCK:
        return _read_json(EVENTS_STATE_PATH, [])


def load_leaderboard_state() -> Optional[Dict[str, Any]]:
    with _STATE_LOCK:
        return _read_json(LEADERBOARD_STATE_PATH, None)


def save_leaderboard_state(data: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        _write_json_atomic(LEADERBOARD_STATE_PATH, data)


def load_gate_state() -> Optional[Dict[str, Any]]:
    with _STATE_LOCK:
        return _read_json(GATE_STATE_PATH, None)


def save_gate_state(data: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        _write_json_atomic(GATE_STATE_PATH, data)


def append_event(
    event_type: str,
    action: str,
    message: str,
    drift_score: float = 0.0,
    quality_ok: bool = True,
) -> Dict[str, Any]:
    event = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event_type": event_type,
        "drift_score": drift_score,
        "quality_ok": quality_ok,
        "action": action,
        "message": message,
    }
    with _STATE_LOCK:
        events = _read_json(EVENTS_STATE_PATH, [])
        if not isinstance(events, list):
            events = []
        events.append(event)
        _write_json_atomic(EVENTS_STATE_PATH, events)
    return event
