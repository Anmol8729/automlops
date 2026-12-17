import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

EXPERIMENT_NAME = "AutoMLOps-Production"
MODEL_NAME = "automlops-classifier"
STATE_DIR = Path("state")

_PARAM_GRIDS = {
    "LogisticRegression": {"logisticregression__C": [0.1, 1.0, 10.0]},
    "RandomForest": {"n_estimators": [50, 100, 150], "max_depth": [None, 8, 16]},
    "GradientBoosting": {"max_iter": [50, 100, 150], "learning_rate": [0.05, 0.1, 0.2]},
    "XGBoost": {"n_estimators": [50, 100, 150], "max_depth": [3, 6, 9], "learning_rate": [0.05, 0.1, 0.2]},
}


def load_and_split(csv_path: str, target_column: str = "Class", seed: int = 42):
    """Load CSV, keep numeric features, and return stratified train/val/test + shifted val."""
    df = pd.read_csv(csv_path)
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in {csv_path}")

    y = df[target_column].astype(int)
    X = df.drop(columns=[target_column]).select_dtypes(include=[np.number]).fillna(0.0)

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )

    rng = np.random.default_rng(seed)
    col_std = X_val.std(axis=0).replace(0.0, 1.0).to_numpy()
    noise = rng.normal(0.0, 0.25 * col_std, size=X_val.shape)
    X_val_shifted = pd.DataFrame(X_val.to_numpy() + noise, columns=X_val.columns, index=X_val.index)
    return X_train, X_val, X_test, y_train, y_val, y_test, X_val_shifted


def tune_threshold(y_true, y_prob) -> float:
    """Sweep thresholds 0.05..0.95 (step 0.01) on validation probabilities for max F1."""
    best_t, best_f1 = 0.50, -1.0
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob)
    for t in np.arange(0.05, 0.96, 0.01):
        score = f1_score(y_arr, (p_arr >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, float(round(t, 2))
    return best_t


def measure_latency_ms(model, X_sample: pd.DataFrame, n: int = 100) -> float:
    """Measure average single-row predict_proba latency in milliseconds."""
    rows = [X_sample.iloc[[i % len(X_sample)]] for i in range(n)]
    start = time.perf_counter()
    for row in rows:
        model.predict_proba(row)
    return round(((time.perf_counter() - start) / n) * 1000.0, 3)


def _build_candidates(y_train: pd.Series, seed: int) -> dict:
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        ),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced", n_estimators=100, n_jobs=-1, random_state=seed
        ),
        "GradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=seed
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=pos_weight, eval_metric="aucpr", n_jobs=-1, random_state=seed
        ),
    }


def _fit_model(name: str, estimator, X_train, y_train, tuning_mode: str, seed: int):
    if tuning_mode == "deep":
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        search = RandomizedSearchCV(
            estimator,
            _PARAM_GRIDS[name],
            n_iter=5,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=seed,
        )
        search.fit(X_train, y_train)
        return search.best_estimator_
    estimator.fit(X_train, y_train)
    return estimator


def run_ars(
    csv_path: str,
    target_column: str = "Class",
    r_min: float = 0.75,
    p_min: float = 0.70,
    l_max_ms: float = 50.0,
    tuning_mode: str = "fast",
    seed: int = 42,
) -> dict:
    """Train 4 candidates, tune thresholds, filter constraints, rank, and log to MLflow."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    X_train, X_val, X_test, y_train, y_val, y_test, X_val_shifted = load_and_split(
        csv_path, target_column=target_column, seed=seed
    )
    candidates_map = _build_candidates(y_train, seed)

    results = []
    passing = []

    for name, estimator in candidates_map.items():
        model = _fit_model(name, estimator, X_train, y_train, tuning_mode, seed)

        val_prob = model.predict_proba(X_val)[:, 1]
        threshold = tune_threshold(y_val, val_prob)
        test_prob = model.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= threshold).astype(int)
        shifted_prob = model.predict_proba(X_val_shifted)[:, 1]

        pr_auc = float(average_precision_score(y_test, test_prob))
        recall = float(recall_score(y_test, test_pred, zero_division=0))
        precision = float(precision_score(y_test, test_pred, zero_division=0))
        latency_ms = measure_latency_ms(model, X_test, n=100)
        shift_drop = max(
            0.0,
            float(average_precision_score(y_val, val_prob) - average_precision_score(y_val, shifted_prob)),
        )
        final_score = (
            0.50 * pr_auc
            + 0.30 * recall
            + 0.20 * (1.0 - latency_ms / l_max_ms)
            - 0.15 * shift_drop
        )

        violations = []
        if recall < r_min:
            violations.append(f"recall {recall:.3f} < {r_min}")
        if precision < p_min:
            violations.append(f"precision {precision:.3f} < {p_min}")
        if latency_ms > l_max_ms:
            violations.append(f"latency {latency_ms:.2f}ms > {l_max_ms}ms")

        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({"model": name, "tuning_mode": tuning_mode, "threshold": threshold})
            mlflow.log_metrics({
                "pr_auc": pr_auc,
                "recall": recall,
                "precision": precision,
                "latency_ms": latency_ms,
                "shift_penalty": shift_drop,
                "final_score": final_score,
            })
            mlflow.sklearn.log_model(
                model, artifact_path="model", serialization_format="cloudpickle"
            )
            run_id = run.info.run_id

        entry = {
            "model": name,
            "pr_auc": round(pr_auc, 4),
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "latency_ms": latency_ms,
            "shift_penalty": round(shift_drop, 4),
            "final_score": round(final_score, 4),
            "threshold": threshold,
            "mlflow_run_id": run_id,
            "status": "DROPPED" if violations else "CANDIDATE",
            "reason": "; ".join(violations) if violations else "Passed hard constraints",
        }
        results.append(entry)
        if not violations:
            passing.append((entry, model))

    best_entry, best_model = None, None
    if passing:
        passing.sort(key=lambda item: item[0]["final_score"], reverse=True)
        best_entry, best_model = passing[0]
        reg = mlflow.register_model(f"runs:/{best_entry['mlflow_run_id']}/model", MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, "challenger", reg.version)
        best_entry["mlflow_version"] = str(reg.version)

    leaderboard = {
        "run_timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "constraints": {"r_min": r_min, "p_min": p_min, "l_max_ms": l_max_ms},
        "candidates": sorted(results, key=lambda c: c["final_score"], reverse=True),
        "_challenger_model": best_model,
        "_challenger_entry": best_entry,
    }

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    public_board = {k: v for k, v in leaderboard.items() if not k.startswith("_")}
    (STATE_DIR / "leaderboard.json").write_text(json.dumps(public_board, indent=2))
    return leaderboard


def run_ars_pipeline(
    dataset_path: str,
    target_column: str = "Class",
    constraints: dict | None = None,
    tuning_mode: str = "fast",
) -> dict:
    """Entry point expected by backend/pipeline/trainer_bridge.py."""
    from backend.gate.validator import CHAMPION_FILE, evaluate_gate

    c = constraints or {}
    r_min = float(c.get("r_min", 0.75))
    p_min = float(c.get("p_min", 0.70))
    l_max_ms = float(c.get("l_max_ms", 50.0))

    board = run_ars(
        csv_path=dataset_path,
        target_column=target_column,
        r_min=r_min,
        p_min=p_min,
        l_max_ms=l_max_ms,
        tuning_mode=tuning_mode,
    )
    gate = evaluate_gate(
        board["_challenger_entry"],
        board["_challenger_model"],
        r_min=r_min,
        p_min=p_min,
        l_max_ms=l_max_ms,
    )
    # Re-write leaderboard after gate updates status to PROMOTED/BLOCKED
    public_board = {k: v for k, v in board.items() if not k.startswith("_")}
    (STATE_DIR / "leaderboard.json").write_text(json.dumps(public_board, indent=2))

    champion_model = "None"
    if CHAMPION_FILE.exists():
        champion_model = json.loads(CHAMPION_FILE.read_text()).get("model_name", "None")

    return {
        "champion_model": champion_model,
        "gate_passed": bool(gate["passed"]),
    }
