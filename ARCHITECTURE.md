# AutoMLOps — Master System Contract (`ARCHITECTURE.md`)

> **CRITICAL DIRECTIVE FOR ALL ANTIGRAVITY AGENTS:**
> This file is the single source of truth for the entire repository. Every agent session MUST read and obey these folder boundaries, MLflow aliases, state files, and REST API schemas before generating or modifying any files. Do NOT invent alternative endpoints, field names, or directory paths.

---

## 1. Repository Structure & Exclusive Ownership

Each teammate and their Antigravity agent may ONLY create or edit files inside their assigned directories:

```text
automlops/
├── ARCHITECTURE.md                  # Read-only shared contract (this file)
├── docker-compose.yml               # Owner: Anmol ONLY
├── requirements.txt                 # Owner: Anmol ONLY
├── .github/workflows/ci.yml         # Owner: Anmol ONLY
├── data/                            # Local datasets (gitignored, keep creditcard.csv here)
├── state/                           # Lightweight shared JSON bus between services
│   ├── active_project.json          # Current dataset path, target_col, constraints, api_key
│   ├── champion.json                # Active @champion metadata, threshold, metrics
│   └── events.json                  # Append-only Self-Healing Controller & Gate audit log
├── backend/
│   ├── pipeline/                    # Owner: Anmol (FastAPI app, auth, upload, predict, export)
│   ├── ars/                         # Owner: Nirav (Data prep, 4-model training, tuning, ranking)
│   ├── gate/                        # Owner: Nirav (Validation Gate & MLflow alias promotion)
│   ├── drift/                       # Owner: Tanay (Sliding-window KS, Chi-Square, PSI detectors)
│   └── controller/                  # Owner: Tanay (Self-Healing Controller decision loop)
├── frontend/                        # Owner: Anmol (React + TypeScript + Tailwind SaaS UI)
├── monitoring/                      # Owner: Harsh (Prometheus config & Grafana dashboard JSON)
└── experiments/                     # Owner: Harsh (10-seed B0-B3 vs Full ablation scripts & stats)
```

---

## 2. Tech Stack & Port Mappings (Docker Compose)

* **FastAPI Backend:** `http://localhost:8000` (Swagger docs at `/docs`)
* **React Frontend:** `http://localhost:3000`
* **MLflow Tracking & Registry:** `http://localhost:5000` (SQLite backend + local `./mlruns` artifact store)
* **Prometheus:** `http://localhost:9090`
* **Grafana:** `http://localhost:3001` (Anonymous viewer enabled or `admin` / `admin`)

---

## 3. MLflow Registry & Model Aliases (Strict Strings)

All candidate models must be logged to MLflow Experiment `"AutoMLOps-Production"` and registered under the model name `"automlops-classifier"`. Use ONLY these exact aliases:

* `@champion` — Currently live model serving `POST /predict`.
* `@challenger` — Top-ranked model from the latest ARS run awaiting Validation Gate approval.
* `@previous_champion` — Prior verified `@champion` retained for instant rollback.

---

## 4. Shared State Schemas (`state/*.json`)

### 4.1 `state/active_project.json`
```json
{
  "project_name": "Credit Card Fraud Detection",
  "dataset_path": "data/creditcard.csv",
  "target_column": "Class",
  "feature_columns": ["Time", "V1", "V2", "...", "Amount"],
  "constraints": {
    "r_min": 0.75,
    "p_min": 0.70,
    "l_max_ms": 50.0
  },
  "tuning_mode": "fast",
  "api_key": "amlops_live_default_key_2026"
}
```

### 4.2 `state/champion.json`
```json
{
  "model_name": "XGBoost",
  "mlflow_run_id": "abc123def456",
  "mlflow_version": "3",
  "alias": "@champion",
  "decision_threshold": 0.42,
  "metrics": {
    "pr_auc": 0.842,
    "recall": 0.815,
    "precision": 0.861,
    "latency_ms": 4.2
  },
  "promoted_at": "2026-12-14T19:30:00Z"
}
```

---

## 5. Locked REST API Contracts (`backend/pipeline/main.py`)

### 5.1 Onboarding & Training
* **`POST /projects/upload-and-train`** (`multipart/form-data`)
  * **Form Fields:**
    * `file`: CSV file (optional if reusing existing `data/creditcard.csv`)
    * `target_column`: `str` (default `"Class"`)
    * `r_min`: `float` (default `0.75`)
    * `p_min`: `float` (default `0.70`)
    * `l_max_ms`: `float` (default `50.0`)
    * `tuning_mode`: `str` (`"fast"` or `"deep"`, default `"fast"`)
  * **Response (`200 OK`):**
    ```json
    {
      "status": "completed",
      "dataset_rows": 284807,
      "champion_model": "XGBoost",
      "gate_passed": true,
      "api_key": "amlops_live_...",
      "endpoint_url": "http://localhost:8000/predict"
    }
    ```

### 5.2 Real-Time Client Prediction
* **`POST /predict`** (Header: `X-API-Key: <api_key>`)
  * **Request Body:**
    ```json
    {
      "features": { "Time": 406.0, "V1": -1.35, "Amount": 149.62 }
    }
    ```
  * **Response (`200 OK`):**
    ```json
    {
      "prediction": 0,
      "fraud_probability": 0.0312,
      "threshold_used": 0.42,
      "model_name": "XGBoost",
      "model_version": "3",
      "latency_ms": 3.8
    }
    ```
  * *Side Effect:* Appends incoming feature vector to `backend/drift/` sliding-window buffer and updates Prometheus metrics.

### 5.3 Client Batch Prediction, Threshold Tuning & Model Export
* **`POST /predict/batch`** (Header: `X-API-Key: <api_key>`, `multipart/form-data` with `file`: unlabeled CSV)
  * **Response:** Returns downloadable CSV file with `prediction` and `fraud_probability` columns appended.
* **`PATCH /champion/threshold`**
  * **Request Body:** `{ "decision_threshold": 0.35 }`
  * **Response:** Updates `state/champion.json` immediately without retraining and returns updated config.
* **`GET /champion/export`** (Header: `X-API-Key: <api_key>`)
  * **Response:** Streams the serialized `@champion` `.joblib` artifact file for client download.

### 5.4 ARS Leaderboard, Validation Gate & Controller Audit Logs
* **`GET /ars/leaderboard`**
  * **Response:**
    ```json
    {
      "run_timestamp": "2026-12-14T19:30:00Z",
      "constraints": { "r_min": 0.75, "p_min": 0.70, "l_max_ms": 50.0 },
      "candidates": [
        {
          "model": "XGBoost",
          "pr_auc": 0.842,
          "recall": 0.815,
          "precision": 0.861,
          "latency_ms": 4.2,
          "shift_penalty": 0.015,
          "final_score": 0.827,
          "status": "PROMOTED",
          "reason": "Passed all constraints and Validation Gate"
        }
      ]
    }
    ```
* **`GET /gate/latest`**
  * **Response:** `{ "passed": true, "checks": { "non_regression": true, "hard_constraints": true, "shifted_slice": true }, "details": "..." }`
* **`GET /controller/logs`**
  * **Response:** List of event objects `{ "timestamp": "...", "event_type": "DRIFT_CHECK | GATE | RETRAIN | ROLLBACK | THRESHOLD_UPDATE", "drift_score": 0.04, "quality_ok": true, "action": "CONTINUE | RETRAIN | ROLLBACK", "message": "..." }`

### 5.5 Stress-Test / Chaos Verification (Optional Side Tab)
* **`POST /simulate/{scenario}`** where `scenario` $\in$ `["drift", "concept-shift", "bad-model", "outage"]`
  * **Response:** `{ "scenario": "drift", "action_taken": "RETRAIN", "message": "..." }`

---

## 6. ARS Mathematical & Algorithmic Rules (`backend/ars/`)

1. **Candidate Pool (Exact 4 Models):**
   * `LogisticRegression` (`class_weight="balanced"`, `max_iter=1000`)
   * `RandomForestClassifier` (`class_weight="balanced"`, `n_estimators=100`, `n_jobs=-1`)
   * `HistGradientBoostingClassifier` (`class_weight="balanced"` — reported in UI/papers as `GradientBoosting`)
   * `XGBClassifier` (`scale_pos_weight` computed from train class ratio, `eval_metric="aucpr"`, `n_jobs=-1`)
2. **Tuning Modes:**
   * `"fast"`: Default hyperparameters + validation-set F1/PR threshold sweep (`0.05` to `0.95` step `0.01`).
   * `"deep"`: 5-iteration `RandomizedSearchCV` (scoring=`average_precision`, 3-fold stratified) + threshold sweep.
3. **Constraint Filtering:** Drop any candidate where `recall < r_min`, `precision < p_min`, or `latency_ms > l_max_ms` (measured over 100 single-row inference calls). Mark dropped models as `"DROPPED"` with explicit reason.
4. **Shift-Penalized Ranking Score:**
   $$\text{Score}(m) = 0.50 \cdot \text{PR-AUC}(m) + 0.30 \cdot \text{Recall}(m) + 0.20 \cdot \left(1 - \frac{\text{Latency}(m)}{L_{\max}}\right) - \lambda \cdot \Delta_{\text{shift}}(m)$$
   where $\lambda = 0.15$ and $\Delta_{\text{shift}}(m)$ is the PR-AUC drop on a synthetic covariate-perturbed validation slice.

---

## 7. Self-Healing Controller Decision Matrix (`backend/controller/`)

Triggered automatically after every $N = 200$ live `/predict` requests (or immediately on health check failure / manual trigger):

| Condition | Drift Detected (`PSI > 0.2` or `KS p < 0.01`) | Quality / Health Status | Autonomous Action |
| :--- | :--- | :--- | :--- |
| **Normal** | `False` | Healthy | `CONTINUE` — Log routine check. |
| **Benign Drift** | `True` | Quality intact (rolling PR-AUC / proxy within 3% of baseline) | `CONTINUE` — Log warning alert, no retrain. |
| **Severe Drift** | `True` | Quality degraded (> 3% drop) | `RETRAIN` — Trigger ARS pipeline on recent + baseline data. |
| **Service Failure** | Any | Inference error rate > 5% or latency > $2 \times L_{\max}$ | `ROLLBACK` — Promote `@previous_champion` to `@champion` immediately. |

---

## 8. Frontend Pages (`frontend/src/`)

Build a clean, dark-mode/enterprise SaaS React + TypeScript UI with 4 main navigation tabs and 1 isolated sandbox tab:
1. **Onboarding & Config:** CSV drag-and-drop upload, target column selector, `r_min` / `p_min` / `l_max_ms` sliders, `Fast` vs `Deep` tuning toggle, and *"Train & Deploy"* button.
2. **Client API & Live Tuning:** Copyable `POST /predict` URL & `X-API-Key`, interactive single-row JSON tester, batch CSV predictor download, `.joblib` model export button, and live **Decision Threshold Slider** (`PATCH /champion/threshold`).
3. **ARS Leaderboard & Gate:** Comparison table of all 4 candidates (`PROMOTED`, `BLOCKED`, `DROPPED`), constraint pass/fail badges, and Validation Gate check breakdown.
4. **Observability & Audit Logs:** Live `@champion` KPI cards, embedded Grafana link (`http://localhost:3001`), and real-time Self-Healing Controller event timeline.
5. **Chaos Sandbox (Side Tab):** Separated warning-styled tab to test drift, bad releases, and outage rollback via `POST /simulate/*`.