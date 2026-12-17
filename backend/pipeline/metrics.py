"""Prometheus metrics definitions for the FastAPI pipeline."""

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNTER = Counter(
    "automlops_http_requests_total",
    "Total HTTP requests handled by FastAPI",
    ["method", "endpoint", "status"],
)

PREDICTION_COUNTER = Counter(
    "automlops_predictions_total",
    "Total predictions served",
    ["prediction", "model_version"],
)

PREDICTION_ERRORS = Counter(
    "automlops_prediction_errors_total",
    "Total prediction errors",
)

PREDICTION_LATENCY = Histogram(
    "automlops_prediction_latency_ms",
    "Inference latency in milliseconds",
    buckets=(1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0),
)

CHAMPION_THRESHOLD_GAUGE = Gauge(
    "automlops_champion_threshold",
    "Current @champion decision threshold",
)

CHAMPION_PR_AUC_GAUGE = Gauge(
    "automlops_champion_pr_auc",
    "Current @champion validation PR-AUC",
)
