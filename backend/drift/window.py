"""Thread-safe sliding-window feature buffer and baseline loader for drift detection."""

from collections import deque
import csv
from pathlib import Path
import threading
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence


class SlidingWindowBuffer:
    """Bounded thread-safe sliding window of incoming /predict feature vectors."""

    def __init__(
        self,
        window_size: int = 200,
        trigger_interval: int = 200,
        on_trigger: Optional[Callable[["SlidingWindowBuffer"], None]] = None,
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if trigger_interval <= 0:
            raise ValueError("trigger_interval must be positive")

        self.window_size = window_size
        self.trigger_interval = trigger_interval
        self._on_trigger = on_trigger
        self._lock = threading.Lock()
        self._window: Deque[Dict[str, Any]] = deque(maxlen=window_size)
        self._baseline: Dict[str, List[Any]] = {}
        self._total_observations = 0
        self._since_last_check = 0

    def set_trigger_callback(
        self, callback: Optional[Callable[["SlidingWindowBuffer"], None]]
    ) -> None:
        """Register or clear the callback invoked every trigger_interval observations."""
        with self._lock:
            self._on_trigger = callback

    def append(self, features: Mapping[str, Any]) -> int:
        """Append a single feature vector and trigger callback if interval reached."""
        callback: Optional[Callable[["SlidingWindowBuffer"], None]] = None
        with self._lock:
            self._window.append(dict(features))
            self._total_observations += 1
            self._since_last_check += 1
            total = self._total_observations
            if self._since_last_check >= self.trigger_interval:
                self._since_last_check = 0
                callback = self._on_trigger

        if callback is not None:
            callback(self)
        return total

    def extend(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Append multiple feature vectors in order."""
        total = self.total_observations
        for row in rows:
            total = self.append(row)
        return total

    @property
    def total_observations(self) -> int:
        with self._lock:
            return self._total_observations

    @property
    def since_last_check(self) -> int:
        with self._lock:
            return self._since_last_check

    def __len__(self) -> int:
        with self._lock:
            return len(self._window)

    def snapshot_rows(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of buffered feature rows."""
        with self._lock:
            return [dict(row) for row in self._window]

    def get_window_columns(self) -> Dict[str, List[Any]]:
        """Transpose buffered rows into column-oriented lists."""
        rows = self.snapshot_rows()
        columns: Dict[str, List[Any]] = {}
        for row in rows:
            for key, value in row.items():
                columns.setdefault(key, []).append(value)
        return columns

    def set_baseline(self, baseline_columns: Mapping[str, Sequence[Any]]) -> None:
        """Store reference baseline feature distributions."""
        with self._lock:
            self._baseline = {
                str(col): list(vals) for col, vals in baseline_columns.items()
            }

    def get_baseline(self) -> Dict[str, List[Any]]:
        """Return a copy of the stored baseline feature distributions."""
        with self._lock:
            return {col: list(vals) for col, vals in self._baseline.items()}

    def load_baseline_from_csv(
        self,
        csv_path: Path,
        feature_columns: Optional[Sequence[str]] = None,
        max_rows: int = 5000,
        target_column: Optional[str] = None,
    ) -> Dict[str, List[Any]]:
        """Load baseline feature columns from a CSV file without requiring pandas."""
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Baseline CSV not found: {path}")

        columns: Dict[str, List[Any]] = {}
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return {}
            selected = (
                list(feature_columns)
                if feature_columns
                else [c for c in reader.fieldnames if c != target_column]
            )
            for col in selected:
                columns[col] = []

            for idx, row in enumerate(reader):
                if idx >= max_rows:
                    break
                for col in selected:
                    raw = row.get(col)
                    columns[col].append(_coerce_value(raw))

        self.set_baseline(columns)
        return columns

    def clear(self) -> None:
        """Clear buffered observations and reset counters (preserves baseline)."""
        with self._lock:
            self._window.clear()
            self._total_observations = 0
            self._since_last_check = 0


def _coerce_value(raw: Any) -> Any:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        return raw
    try:
        return float(raw)
    except (TypeError, ValueError):
        return str(raw)
