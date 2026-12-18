"""Configuration constants and environment settings for the FastAPI pipeline."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
STATE_DIR = Path(os.getenv("STATE_DIR", str(BASE_DIR / "state")))
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))

ACTIVE_PROJECT_PATH = STATE_DIR / "active_project.json"
CHAMPION_STATE_PATH = STATE_DIR / "champion.json"
EVENTS_STATE_PATH = STATE_DIR / "events.json"
LEADERBOARD_STATE_PATH = STATE_DIR / "leaderboard.json"
GATE_STATE_PATH = STATE_DIR / "gate_latest.json"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "AutoMLOps-Production")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "automlops-classifier")

CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"
PREVIOUS_CHAMPION_ALIAS = "previous_champion"

DEFAULT_API_KEY = "amlops_live_default_key_2026"
ENDPOINT_URL = os.getenv("PREDICT_ENDPOINT_URL", "http://localhost:8000/predict")
