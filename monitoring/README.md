# AutoMLOps Monitoring (`monitoring/`)

Owner: **Harsh** (per `ARCHITECTURE.md`)

## Contents
- `prometheus.yml` — Prometheus scrape configuration targeting `fastapi:8000/metrics` every `5s` (matches `docker-compose.yml`).
- `alert_rules.yml` — Prometheus alert rules aligned with `ARCHITECTURE.md` Section 7 (`L_max = 50 ms`, `2 * L_max = 100 ms`, `error_rate > 5%`).
- `grafana/dashboards/automlops_overview.json` — Importable / provisionable Grafana dashboard (`uid: automlops-overview`) visualizing all 6 FastAPI Prometheus metrics:
  - `automlops_champion_pr_auc`
  - `automlops_champion_threshold`
  - `automlops_prediction_latency_ms` (P50 / P95 / P99)
  - `automlops_predictions_total` (by `prediction` and `model_version`)
  - `automlops_prediction_errors_total`
  - `automlops_http_requests_total` (by `endpoint` and `status`)
- `grafana/provisioning/` — Provisioning configs for Prometheus datasource (`http://prometheus:9090`) and dashboard auto-loading.

## Usage
1. With Docker Compose running (`http://localhost:9090` for Prometheus, `http://localhost:3001` for Grafana):
   - Open Grafana (`admin` / `admin` or anonymous viewer).
   - Add Prometheus datasource `http://prometheus:9090` (if not provisioned).
   - Import `monitoring/grafana/dashboards/automlops_overview.json`.
