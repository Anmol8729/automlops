"""Thread-safe shared state helpers for Self-Healing Controller (state/*.json)."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

_BASE_DIR = Path(__file__).resolve().parents[2]
_STATE_LOCK = threading.Lock()


def get_state_dir() -> Path:
    return Path(os.getenv("STATE_DIR", str(_BASE_DIR / "state")))


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        content = fh.read().strip()
        if not content:
            return default
        return json.loads(content)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    tmp_path.replace(path)


def load_active_project() -> Dict[str, Any]:
    with _STATE_LOCK:
        return _read_json(get_state_dir() / "active_project.json", {})


def load_champion_state() -> Optional[Dict[str, Any]]:
    with _STATE_LOCK:
        return _read_json(get_state_dir() / "champion.json", None)


def load_events() -> List[Dict[str, Any]]:
    with _STATE_LOCK:
        data = _read_json(get_state_dir() / "events.json", [])
        return data if isinstance(data, list) else []


def append_controller_event(
    event_type: str,
    action: str,
    message: str,
    drift_score: float = 0.0,
    quality_ok: bool = True,
) -> Dict[str, Any]:
    """Append an audit event matching ARCHITECTURE.md Section 5.4 schema."""
    event = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event_type": event_type,
        "drift_score": round(float(drift_score), 4),
        "quality_ok": bool(quality_ok),
        "action": action,
        "message": message,
    }
    with _STATE_LOCK:
        events_path = get_state_dir() / "events.json"
        events = _read_json(events_path, [])
        if not isinstance(events, list):
            events = []
        events.append(event)
        _write_json_atomic(events_path, events)
    return event
