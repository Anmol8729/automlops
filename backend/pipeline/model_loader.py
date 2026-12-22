"""Dynamic @champion model loader and exporter backed by MLflow Registry."""

from dataclasses import dataclass
import io
import threading
import time
from typing import Any, Optional
import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import requests

from backend.pipeline.config import (
    CHAMPION_ALIAS,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
)
from backend.pipeline.state_manager import load_champion_state


@dataclass
class LoadedChampion:
    model: Any
    model_name: str
    version: str
    run_id: str
    is_pyfunc: bool = False


class ChampionModelManager:
    """Thread-safe dynamic loader for the MLflow @champion model."""

    def __init__(self, refresh_ttl_seconds: float = 5.0) -> None:
        self._lock = threading.Lock()
        self._refresh_ttl_seconds = refresh_ttl_seconds
        self._last_checked_at: float = 0.0
        self._cached: Optional[LoadedChampion] = None

    def invalidate(self) -> None:
        with self._lock:
            self._last_checked_at = 0.0
            self._cached = None

    def check_mlflow_connected(self) -> bool:
        try:
            resp = requests.get(f"{MLFLOW_TRACKING_URI}/health", timeout=2.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def is_loaded(self) -> tuple[bool, Optional[str]]:
        with self._lock:
            if self._cached is not None:
                return True, self._cached.version
        state = load_champion_state()
        if state and state.get("mlflow_version"):
            return False, str(state["mlflow_version"])
        return False, None

    def _load_from_mlflow(self, version: str, run_id: str) -> LoadedChampion:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        model_uri = f"models:/{MLFLOW_MODEL_NAME}@{CHAMPION_ALIAS}"
        state = load_champion_state() or {}
        model_name = state.get("model_name", MLFLOW_MODEL_NAME)

        try:
            model = mlflow.sklearn.load_model(model_uri)
            return LoadedChampion(
                model=model,
                model_name=model_name,
                version=str(version),
                run_id=str(run_id),
                is_pyfunc=False,
            )
        except Exception:
            model = mlflow.pyfunc.load_model(model_uri)
            return LoadedChampion(
                model=model,
                model_name=model_name,
                version=str(version),
                run_id=str(run_id),
                is_pyfunc=True,
            )

    def get_champion_model(self) -> LoadedChampion:
        """Return the active @champion model, reloading if alias version changed."""
        state = load_champion_state() or {}
        state_version = state.get("mlflow_version")

        with self._lock:
            now = time.monotonic()
            cache_fresh = (
                self._cached is not None
                and (now - self._last_checked_at) < self._refresh_ttl_seconds
                and (not state_version or str(state_version) == self._cached.version)
            )
            if cache_fresh and self._cached is not None:
                return self._cached

            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
            try:
                mv = client.get_model_version_by_alias(
                    MLFLOW_MODEL_NAME, CHAMPION_ALIAS
                )
            except MlflowException as exc:
                raise RuntimeError(
                    f"No @{CHAMPION_ALIAS} model registered for '{MLFLOW_MODEL_NAME}': {exc}"
                ) from exc

            if self._cached is None or str(mv.version) != self._cached.version:
                self._cached = self._load_from_mlflow(
                    version=str(mv.version),
                    run_id=str(mv.run_id),
                )
            else:
                # Keep display model_name synced with state/champion.json
                self._cached.model_name = state.get(
                    "model_name", self._cached.model_name
                )

            self._last_checked_at = time.monotonic()
            return self._cached

    def export_champion_joblib_bytes(self) -> tuple[bytes, str]:
        """Serialize the current @champion model to .joblib bytes."""
        champion = self.get_champion_model()
        buf = io.BytesIO()
        joblib.dump(champion.model, buf)
        buf.seek(0)
        filename = f"automlops_champion_v{champion.version}.joblib"
        return buf.getvalue(), filename


champion_manager = ChampionModelManager()
