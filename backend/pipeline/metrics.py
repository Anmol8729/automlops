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

DRIFT_SCORE_GAUGE = Gauge(
    "automlops_drift_psi_score",
    "Latest max PSI drift score across monitored features",
)

DRIFT_DETECTED_GAUGE = Gauge(
    "automlops_drift_detected",
    "Whether statistical drift was detected (1=yes, 0=no)",
)

DRIFT_MIN_PVALUE_GAUGE = Gauge(
    "automlops_drift_min_pvalue",
    "Minimum KS or Chi-Square p-value across monitored features",
)

DRIFT_BUFFER_SIZE_GAUGE = Gauge(
    "automlops_drift_window_size",
    "Current observation count in the drift sliding window",
)

CONTROLLER_ACTIONS_COUNTER = Counter(
    "automlops_controller_actions_total",
    "Total Self-Healing Controller actions evaluated",
    ["action", "condition"],
)
