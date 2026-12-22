"""Drift detection package (Owner: Tanay).

Exposes sliding-window buffering and KS, Chi-Square, and PSI drift detectors.
`backend.pipeline.main` calls `record_feature_vector(features)` on each /predict.
"""

from typing import Any, Mapping, Optional

from backend.drift.detectors import (
    DriftDetector,
    DriftReport,
    FeatureDriftResult,
    compute_chi_square,
    compute_ks,
    compute_psi,
)
from backend.drift.window import SlidingWindowBuffer

_DEFAULT_BUFFER = SlidingWindowBuffer(window_size=200, trigger_interval=200)
_DEFAULT_DETECTOR = DriftDetector()


def get_default_buffer() -> SlidingWindowBuffer:
    """Return the process-wide sliding-window buffer."""
    return _DEFAULT_BUFFER


def get_default_detector() -> DriftDetector:
    """Return the process-wide statistical drift detector."""
    return _DEFAULT_DETECTOR


def record_feature_vector(features: Mapping[str, Any]) -> int:
    """Append an incoming /predict feature vector to the sliding-window buffer."""
    return _DEFAULT_BUFFER.append(features)


def evaluate_current_window(
    baseline: Optional[Mapping[str, Any]] = None,
) -> DriftReport:
    """Evaluate the current sliding window against baseline reference data."""
    ref = baseline if baseline is not None else _DEFAULT_BUFFER.get_baseline()
    current = _DEFAULT_BUFFER.get_window_columns()
    return _DEFAULT_DETECTOR.evaluate(ref, current)


__all__ = [
    "DriftDetector",
    "DriftReport",
    "FeatureDriftResult",
    "SlidingWindowBuffer",
    "compute_chi_square",
    "compute_ks",
    "compute_psi",
    "evaluate_current_window",
    "get_default_buffer",
    "get_default_detector",
    "record_feature_vector",
]
