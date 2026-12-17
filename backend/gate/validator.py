import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "automlops-classifier"
STATE_DIR = Path("state")
CHAMPION_FILE = STATE_DIR / "champion.json"
GATE_FILE = STATE_DIR / "gate_latest.json"
EXPORT_FILE = STATE_DIR / "champion.joblib"


def evaluate_gate(
    challenger_entry: dict | None,
    model_obj,
    r_min: float,
    p_min: float,
    l_max_ms: float,
    max_shift_drop: float = 0.10,
) -> dict:
    """Run Validation Gate checks and promote @challenger -> @champion in MLflow."""
    if challenger_entry is None or model_obj is None:
        report = {
            "passed": False,
            "checks": {"non_regression": False, "hard_constraints": False, "shifted_slice": False},
            "details": "No candidate passed hard constraints.",
        }
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        GATE_FILE.write_text(json.dumps(report, indent=2))
        return report

    current_pr_auc = 0.0
    if CHAMPION_FILE.exists():
        current = json.loads(CHAMPION_FILE.read_text())
        current_pr_auc = float(current.get("metrics", {}).get("pr_auc", 0.0))

    checks = {
        "non_regression": challenger_entry["pr_auc"] >= current_pr_auc,
        "hard_constraints": (
            challenger_entry["recall"] >= r_min
            and challenger_entry["precision"] >= p_min
            and challenger_entry["latency_ms"] <= l_max_ms
        ),
        "shifted_slice": challenger_entry["shift_penalty"] <= max_shift_drop,
    }
    passed = all(checks.values())

    if passed:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        client = MlflowClient()
        try:
            prev = client.get_model_version_by_alias(MODEL_NAME, "champion")
            client.set_registered_model_alias(MODEL_NAME, "previous_champion", prev.version)
        except Exception:
            pass

        client.set_registered_model_alias(MODEL_NAME, "champion", challenger_entry["mlflow_version"])

        STATE_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_obj, EXPORT_FILE)

        champion_payload = {
            "model_name": challenger_entry["model"],
            "mlflow_run_id": challenger_entry["mlflow_run_id"],
            "mlflow_version": challenger_entry["mlflow_version"],
            "alias": "@champion",
            "decision_threshold": challenger_entry["threshold"],
            "metrics": {
                "pr_auc": challenger_entry["pr_auc"],
                "recall": challenger_entry["recall"],
                "precision": challenger_entry["precision"],
                "latency_ms": challenger_entry["latency_ms"],
            },
            "promoted_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        CHAMPION_FILE.write_text(json.dumps(champion_payload, indent=2))
        challenger_entry["status"] = "PROMOTED"
        challenger_entry["reason"] = "Passed all constraints and Validation Gate"
        details = f"Promoted {challenger_entry['model']} v{challenger_entry['mlflow_version']} to @champion."
    else:
        failed = [k for k, ok in checks.items() if not ok]
        challenger_entry["status"] = "BLOCKED"
        challenger_entry["reason"] = f"Blocked by Validation Gate: {', '.join(failed)}"
        details = challenger_entry["reason"]

    report = {"passed": passed, "checks": checks, "details": details}
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    GATE_FILE.write_text(json.dumps(report, indent=2))
    return report
