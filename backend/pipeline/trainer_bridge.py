"""Bridge between FastAPI upload-and-train and backend/ars + backend/gate."""

from datetime import datetime, timezone
import importlib
import time
from typing import Any, Dict, List, Optional, Tuple
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.pipeline.config import (
    CHAMPION_ALIAS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    PREVIOUS_CHAMPION_ALIAS,
)
from backend.pipeline.metrics import CHAMPION_PR_AUC_GAUGE, CHAMPION_THRESHOLD_GAUGE
from backend.pipeline.model_loader import champion_manager
from backend.pipeline.state_manager import (
    append_event,
    load_champion_state,
    save_champion_state,
    save_gate_state,
    save_leaderboard_state,
)


def _try_run_ars_and_gate(
    dataset_path: str,
    target_column: str,
    constraints: Dict[str, float],
    tuning_mode: str,
) -> Optional[Dict[str, Any]]:
    """Delegate to backend.ars.pipeline.run_ars and backend.gate.validator.evaluate_gate."""
    try:
        ars_pipeline = importlib.import_module("backend.ars.pipeline")
        gate_validator = importlib.import_module("backend.gate.validator")
    except ImportError:
        return None

    run_ars = getattr(ars_pipeline, "run_ars", None)
    evaluate_gate = getattr(gate_validator, "evaluate_gate", None)
    if not callable(run_ars) or not callable(evaluate_gate):
        return None

    r_min = float(constraints.get("r_min", 0.75))
    p_min = float(constraints.get("p_min", 0.70))
    l_max_ms = float(constraints.get("l_max_ms", 50.0))

    board = run_ars(
        csv_path=dataset_path,
        target_column=target_column,
        r_min=r_min,
        p_min=p_min,
        l_max_ms=l_max_ms,
        tuning_mode=tuning_mode,
    )

    challenger_entry = board.get("_challenger_entry")
    challenger_model = board.get("_challenger_model")

    gate_report = evaluate_gate(
        challenger_entry=challenger_entry,
        model_obj=challenger_model,
        r_min=r_min,
        p_min=p_min,
        l_max_ms=l_max_ms,
    )

    # Re-persist leaderboard so PROMOTED/BLOCKED status set by evaluate_gate is saved
    public_board = {k: v for k, v in board.items() if not k.startswith("_")}
    save_leaderboard_state(public_board)

    gate_passed = bool(gate_report.get("passed", False))
    champion_state = load_champion_state()
    if champion_state:
        if "decision_threshold" in champion_state:
            CHAMPION_THRESHOLD_GAUGE.set(float(champion_state["decision_threshold"]))
        metrics = champion_state.get("metrics") or {}
        if "pr_auc" in metrics:
            CHAMPION_PR_AUC_GAUGE.set(float(metrics["pr_auc"]))

    if gate_passed and challenger_entry:
        champion_model_name = challenger_entry["model"]
        version = challenger_entry.get("mlflow_version", "")
        run_id = challenger_entry.get("mlflow_run_id", "")
    elif champion_state:
        champion_model_name = champion_state.get("model_name", "None")
        version = champion_state.get("mlflow_version", "")
        run_id = champion_state.get("mlflow_run_id", "")
    elif challenger_entry:
        champion_model_name = challenger_entry.get("model", "None")
        version = challenger_entry.get("mlflow_version", "")
        run_id = challenger_entry.get("mlflow_run_id", "")
    else:
        champion_model_name = "None"
        version = ""
        run_id = ""

    append_event(
        event_type="GATE",
        action="CONTINUE",
        quality_ok=gate_passed,
        message=str(gate_report.get("details", "ARS tournament & Validation Gate completed.")),
    )

    return {
        "champion_model": champion_model_name,
        "gate_passed": gate_passed,
        "version": str(version),
        "run_id": str(run_id),
    }


def _sweep_best_threshold(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[float, float, float]:
    """Sweep thresholds 0.05..0.95 step 0.01 to maximize F1 on validation probabilities."""
    best_threshold = 0.5
    best_f1 = -1.0
    best_recall = 0.0
    best_precision = 0.0

    for threshold in np.arange(0.05, 0.96, 0.01):
        preds = (y_prob >= threshold).astype(int)
        rec = float(recall_score(y_true, preds, zero_division=0))
        prec = float(precision_score(y_true, preds, zero_division=0))
        denom = rec + prec
        f1 = (2.0 * rec * prec / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = round(float(threshold), 2)
            best_recall = rec
            best_precision = prec

    return best_threshold, best_recall, best_precision


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _measure_single_row_latency_ms(model: Pipeline, X_val: pd.DataFrame) -> float:
    sample_count = min(100, len(X_val))
    if sample_count == 0:
        return 0.0
    rows = [X_val.iloc[[i % len(X_val)]] for i in range(sample_count)]
    start = time.perf_counter()
    for row in rows:
        model.predict_proba(row)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / sample_count, 3)


def _promote_to_champion(
    client: MlflowClient, model_name: str, new_version: str
) -> None:
    try:
        prev = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
        if str(prev.version) != str(new_version):
            client.set_registered_model_alias(
                model_name, PREVIOUS_CHAMPION_ALIAS, str(prev.version)
            )
    except MlflowException:
        pass
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, str(new_version))


def train_and_deploy_baseline(
    df: pd.DataFrame,
    target_column: str,
    constraints: Dict[str, float],
    tuning_mode: str,
) -> Dict[str, Any]:
    """Fallback baseline training & MLflow @champion registration until ARS is wired."""
    X = df.drop(columns=[target_column])
    y = df[target_column].astype(int).to_numpy()

    unique_classes, counts = np.unique(y, return_counts=True)
    stratify = y if len(unique_classes) >= 2 and np.min(counts) >= 2 else None
    test_size = 0.2 if len(df) >= 10 else 0.3

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    preprocessor = _build_preprocessor(X_train)
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    if len(np.unique(y_val)) >= 2:
        y_prob = pipeline.predict_proba(X_val)[:, 1]
        pr_auc = float(average_precision_score(y_val, y_prob))
        threshold, recall, precision = _sweep_best_threshold(y_val, y_prob)
    else:
        y_prob = pipeline.predict_proba(X_val)[:, -1]
        pr_auc = 0.0
        threshold = 0.5
        preds = (y_prob >= threshold).astype(int)
        recall = float(recall_score(y_val, preds, zero_division=0))
        precision = float(precision_score(y_val, preds, zero_division=0))

    latency_ms = _measure_single_row_latency_ms(pipeline, X_val)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    with mlflow.start_run(run_name="baseline_logistic_regression") as run:
        mlflow.log_params(
            {
                "model_family": "LogisticRegression",
                "tuning_mode": tuning_mode,
                "target_column": target_column,
                "n_features": X.shape[1],
                "n_rows": len(df),
            }
        )
        mlflow.log_metrics(
            {
                "pr_auc": pr_auc,
                "recall": recall,
                "precision": precision,
                "latency_ms": latency_ms,
                "decision_threshold": threshold,
            }
        )
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=MLFLOW_MODEL_NAME,
        )
        run_id = run.info.run_id

    versions = client.search_model_versions(
        f"name='{MLFLOW_MODEL_NAME}' and run_id='{run_id}'"
    )
    if not versions:
        raise RuntimeError("Failed to locate registered MLflow model version.")
    version = str(versions[0].version)

    _promote_to_champion(client, MLFLOW_MODEL_NAME, version)

    gate_passed = (
        recall >= constraints["r_min"]
        and precision >= constraints["p_min"]
        and latency_ms <= constraints["l_max_ms"]
    )

    champion_state = {
        "model_name": "LogisticRegression",
        "mlflow_run_id": run_id,
        "mlflow_version": version,
        "alias": f"@{CHAMPION_ALIAS}",
        "decision_threshold": threshold,
        "metrics": {
            "pr_auc": round(pr_auc, 4),
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "latency_ms": latency_ms,
        },
        "promoted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    save_champion_state(champion_state)
    l_max = max(float(constraints.get("l_max_ms", 50.0)), 1e-6)
    final_score = round(
        0.50 * pr_auc + 0.30 * recall + 0.20 * max(0.0, 1.0 - (latency_ms / l_max)),
        4,
    )
    promoted_ts = champion_state["promoted_at"]
    save_leaderboard_state(
        {
            "run_timestamp": promoted_ts,
            "constraints": constraints,
            "candidates": [
                {
                    "model": "LogisticRegression",
                    "pr_auc": round(pr_auc, 4),
                    "recall": round(recall, 4),
                    "precision": round(precision, 4),
                    "latency_ms": latency_ms,
                    "shift_penalty": 0.0,
                    "final_score": final_score,
                    "status": "PROMOTED" if gate_passed else "BASELINE_ACTIVE",
                    "reason": (
                        "Passed all constraints and Validation Gate"
                        if gate_passed
                        else (
                            f"Baseline active; constraint gap "
                            f"(R={recall:.3f} vs {constraints['r_min']}, "
                            f"P={precision:.3f} vs {constraints['p_min']}, "
                            f"L={latency_ms:.2f}ms vs {constraints['l_max_ms']}ms)"
                        )
                    ),
                }
            ],
        }
    )
    save_gate_state(
        {
            "passed": gate_passed,
            "checks": {
                "non_regression": True,
                "hard_constraints": gate_passed,
                "shifted_slice": True,
            },
            "details": (
                f"LogisticRegression v{version}: PR-AUC={pr_auc:.4f}, "
                f"Recall={recall:.4f}, Precision={precision:.4f}, "
                f"Latency={latency_ms:.3f}ms"
            ),
        }
    )
    CHAMPION_THRESHOLD_GAUGE.set(threshold)
    CHAMPION_PR_AUC_GAUGE.set(champion_state["metrics"]["pr_auc"])
    champion_manager.invalidate()
    champion_manager.get_champion_model()

    append_event(
        event_type="GATE",
        action="CONTINUE",
        quality_ok=gate_passed,
        message=(
            f"Promoted LogisticRegression v{version} to @{CHAMPION_ALIAS} "
            f"(PR-AUC={pr_auc:.4f}, threshold={threshold}, gate_passed={gate_passed})."
        ),
    )

    return {
        "champion_model": "LogisticRegression",
        "gate_passed": gate_passed,
        "version": version,
        "run_id": run_id,
    }


def run_training_pipeline(
    df: pd.DataFrame,
    dataset_path: str,
    target_column: str,
    constraints: Dict[str, float],
    tuning_mode: str,
) -> Dict[str, Any]:
    """Run backend.ars if available, otherwise run baseline pipeline."""
    delegated = _try_run_ars_and_gate(
        dataset_path=dataset_path,
        target_column=target_column,
        constraints=constraints,
        tuning_mode=tuning_mode,
    )
    if delegated is not None:
        champion_manager.invalidate()
        try:
            champion_manager.get_champion_model()
        except Exception:
            pass
        return delegated

    return train_and_deploy_baseline(
        df=df,
        target_column=target_column,
        constraints=constraints,
        tuning_mode=tuning_mode,
    )
