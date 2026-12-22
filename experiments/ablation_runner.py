"""10-seed B0-B3 vs Full ablation runner for AutoMLOps.

Evaluates five system configurations across 10 random seeds under normal,
benign-drift, severe-drift, and service-failure phases:
  - B0: Static single model (LogisticRegression, no ARS, no Gate, no Controller)
  - B1: ARS without shift penalty (lambda=0), no Gate, no Controller
  - B2: Shift-penalized ARS + Validation Gate, no Self-Healing Controller
  - B3: ARS + Gate + blind periodic retrain (ignores benign-drift guard)
  - Full: Shift-penalized ARS + Validation Gate + Self-Healing Controller matrix
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

DEFAULT_SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
VARIANTS = ["B0", "B1", "B2", "B3", "Full"]


@dataclass(frozen=True)
class Constraints:
    r_min: float = 0.75
    p_min: float = 0.70
    l_max_ms: float = 50.0
    shift_lambda: float = 0.15


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) for a 1D feature array."""
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-6, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def detect_drift(X_ref: np.ndarray, X_cur: np.ndarray) -> tuple[bool, float]:
    """Check PSI > 0.2 or KS p < 0.01 across features (ARCHITECTURE.md Sec 7)."""
    max_psi = 0.0
    min_p = 1.0
    for col in range(X_ref.shape[1]):
        psi = compute_psi(X_ref[:, col], X_cur[:, col])
        max_psi = max(max_psi, psi)
        _, p_val = ks_2samp(X_ref[:, col], X_cur[:, col])
        min_p = min(min_p, float(p_val))
    return (max_psi > 0.2 or min_p < 0.01), max_psi


def measure_latency_ms(model: Any, X_sample: np.ndarray, n_calls: int = 100) -> float:
    """Measure average single-row inference latency over n_calls."""
    n = min(n_calls, len(X_sample))
    start = time.perf_counter()
    for i in range(n):
        model.predict_proba(X_sample[i : i + 1])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / max(n, 1)


def sweep_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    """Sweep decision threshold 0.05..0.95 step 0.01 to maximize F1."""
    best_t, best_f1, best_r, best_p = 0.50, -1.0, 0.0, 0.0
    for t in np.arange(0.05, 0.96, 0.01):
        preds = (y_prob >= t).astype(int)
        r = recall_score(y_true, preds, zero_division=0)
        p = precision_score(y_true, preds, zero_division=0)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t, best_r, best_p = f1, float(t), float(r), float(p)
    return best_t, best_r, best_p


def build_candidate_pool(y_train: np.ndarray, seed: int) -> dict[str, Any]:
    """Build the 4-model ARS candidate pool per ARCHITECTURE.md Sec 6.1."""
    pos = max(int(np.sum(y_train == 1)), 1)
    neg = max(int(np.sum(y_train == 0)), 1)
    pool: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed
        ),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced", n_estimators=100, n_jobs=-1, random_state=seed
        ),
        "GradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=seed
        ),
    }
    if HAS_XGBOOST:
        pool["XGBoost"] = XGBClassifier(
            scale_pos_weight=neg / pos,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=seed,
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
        )
    else:
        # Fallback if xgboost is not installed in local environment
        pool["XGBoost_Fallback"] = HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=150, learning_rate=0.08, random_state=seed
        )
    return pool


def run_ars(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    constraints: Constraints,
    use_shift_penalty: bool = True,
    apply_constraints: bool = True,
    static_only: bool = False,
) -> dict[str, Any]:
    """Train candidate models and select the top-ranked candidate."""
    rng = np.random.default_rng(seed)
    X_val_shifted = X_val + rng.normal(0.0, 0.35, size=X_val.shape)

    pool = build_candidate_pool(y_train, seed)
    if static_only:
        pool = {"LogisticRegression": pool["LogisticRegression"]}

    candidates = []
    for name, model in pool.items():
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_val)[:, 1]
        pr_auc = float(average_precision_score(y_val, y_prob))
        if static_only:
            thresh = 0.50
            preds = (y_prob >= thresh).astype(int)
            rec = float(recall_score(y_val, preds, zero_division=0))
            prec = float(precision_score(y_val, preds, zero_division=0))
        else:
            thresh, rec, prec = sweep_threshold(y_val, y_prob)

        lat_ms = measure_latency_ms(model, X_val, n_calls=100)
        y_prob_shift = model.predict_proba(X_val_shifted)[:, 1]
        pr_auc_shift = float(average_precision_score(y_val, y_prob_shift))
        delta_shift = max(0.0, pr_auc - pr_auc_shift)

        lam = constraints.shift_lambda if use_shift_penalty else 0.0
        score = (
            0.50 * pr_auc
            + 0.30 * rec
            + 0.20 * (1.0 - min(lat_ms / constraints.l_max_ms, 1.0))
            - lam * delta_shift
        )

        passes = (
            rec >= constraints.r_min
            and prec >= constraints.p_min
            and lat_ms <= constraints.l_max_ms
        )
        candidates.append(
            {
                "name": name,
                "model": model,
                "threshold": thresh,
                "pr_auc": pr_auc,
                "recall": rec,
                "precision": prec,
                "latency_ms": lat_ms,
                "delta_shift": delta_shift,
                "score": score,
                "passes": passes,
            }
        )

    eligible = [c for c in candidates if c["passes"]] if apply_constraints else candidates
    if not eligible:
        eligible = candidates
    eligible.sort(key=lambda c: c["score"], reverse=True)
    return eligible[0]


def generate_benchmark_data(
    seed: int, n_samples: int = 8000, n_features: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Generate imbalanced fraud-like dataset."""
    n_informative = max(2, int(n_features * 0.6))
    n_redundant = max(1, min(int(n_features * 0.2), n_features - n_informative - 1))
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        weights=[0.95, 0.05],
        flip_y=0.01,
        random_state=seed,
    )
    return X, y


def load_dataset(dataset_path: str | None, seed: int, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Load CSV dataset if provided and present, else generate synthetic benchmark."""
    if dataset_path and Path(dataset_path).exists():
        df = pd.read_csv(dataset_path)
        if len(df) > n_samples:
            df = df.sample(n=n_samples, random_state=seed)
        target_col = "Class" if "Class" in df.columns else df.columns[-1]
        y = df[target_col].to_numpy(dtype=int)
        X = df.drop(columns=[target_col]).to_numpy(dtype=float)
        return X, y
    return generate_benchmark_data(seed=seed, n_samples=n_samples)


def simulate_stream_phases(
    X_test: np.ndarray, y_test: np.ndarray, seed: int
) -> list[dict[str, Any]]:
    """Create 4 realistic production stream phases: Normal, Benign Drift, Severe Drift, Outage."""
    rng = np.random.default_rng(seed + 1000)
    n = len(X_test)
    q = n // 4

    # Phase 1: Normal
    X1, y1 = X_test[:q], y_test[:q]

    # Phase 2: Benign Covariate Drift (mean shift on features, label relationship intact)
    X2 = X_test[q : 2 * q].copy()
    X2[:, :5] += 0.65
    y2 = y_test[q : 2 * q]

    # Phase 3: Severe Concept Drift (covariate shift + decision boundary flip on top features)
    X3 = X_test[2 * q : 3 * q].copy()
    X3[:, :6] += 1.4
    y3 = y_test[2 * q : 3 * q].copy()
    flip_mask = (X3[:, 0] > np.median(X3[:, 0])) & (rng.random(len(y3)) < 0.35)
    y3 = np.where(flip_mask, 1 - y3, y3)

    # Phase 4: Service Failure / High-Latency Outage simulation
    X4, y4 = X_test[3 * q :], y_test[3 * q :]

    return [
        {"name": "normal", "X": X1, "y": y1, "outage": False},
        {"name": "benign_drift", "X": X2, "y": y2, "outage": False},
        {"name": "severe_drift", "X": X3, "y": y3, "outage": False},
        {"name": "outage", "X": X4, "y": y4, "outage": True},
    ]


def evaluate_variant(
    variant: str,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    phases: list[dict[str, Any]],
    constraints: Constraints,
) -> dict[str, Any]:
    """Run one variant (B0-B3 or Full) on a single seed across all stream phases."""
    use_shift = variant in ("B2", "B3", "Full")
    use_constraints = variant in ("B2", "B3", "Full")
    static_only = variant == "B0"

    champion = run_ars(
        X_train,
        y_train,
        X_val,
        y_val,
        seed=seed,
        constraints=constraints,
        use_shift_penalty=use_shift,
        apply_constraints=use_constraints,
        static_only=static_only,
    )
    prev_champion = champion
    baseline_pr_auc = champion["pr_auc"]

    phase_pr_aucs, phase_recalls, phase_precisions, phase_latencies = [], [], [], []
    sla_violations = 0
    retrain_count = 0
    rollback_count = 0
    false_retrains = 0

    for phase in phases:
        Xp, yp = phase["X"], phase["y"]
        y_prob = champion["model"].predict_proba(Xp)[:, 1]
        pr_auc = float(average_precision_score(yp, y_prob))
        preds = (y_prob >= champion["threshold"]).astype(int)
        rec = float(recall_score(yp, preds, zero_division=0))
        prec = float(precision_score(yp, preds, zero_division=0))
        lat_ms = champion["latency_ms"] + (85.0 if phase["outage"] else 0.0)
        err_rate = 0.08 if phase["outage"] else 0.0

        drift_detected, _ = detect_drift(X_train, Xp)
        quality_drop = baseline_pr_auc - pr_auc

        # Autonomous controller behavior per variant
        if variant == "B3":
            # Blind periodic retrain on every drift/window regardless of quality
            if phase["name"] != "normal":
                retrain_count += 1
                if phase["name"] == "benign_drift":
                    false_retrains += 1
                # Retrain on shifted data
                X_adapt = np.vstack([X_train[-len(Xp) :], Xp])
                y_adapt = np.concatenate([y_train[-len(yp) :], yp])
                champion = run_ars(
                    X_adapt,
                    y_adapt,
                    X_val,
                    y_val,
                    seed=seed + 1,
                    constraints=constraints,
                    use_shift_penalty=True,
                    apply_constraints=True,
                )
        elif variant == "Full":
            if err_rate > 0.05 or lat_ms > 2.0 * constraints.l_max_ms:
                # Rollback to @previous_champion
                champion = prev_champion
                rollback_count += 1
                lat_ms = champion["latency_ms"]
            elif drift_detected and quality_drop > 0.03:
                # Severe drift: retrain and gate-check
                retrain_count += 1
                X_adapt = np.vstack([X_train[-len(Xp) :], Xp])
                y_adapt = np.concatenate([y_train[-len(yp) :], yp])
                challenger = run_ars(
                    X_adapt,
                    y_adapt,
                    Xp,
                    yp,
                    seed=seed + 2,
                    constraints=constraints,
                    use_shift_penalty=True,
                    apply_constraints=True,
                )
                if challenger["pr_auc"] >= pr_auc:
                    prev_champion = champion
                    champion = challenger
                    y_prob = champion["model"].predict_proba(Xp)[:, 1]
                    pr_auc = float(average_precision_score(yp, y_prob))
                    preds = (y_prob >= champion["threshold"]).astype(int)
                    rec = float(recall_score(yp, preds, zero_division=0))
                    prec = float(precision_score(yp, preds, zero_division=0))

        if rec < constraints.r_min or prec < constraints.p_min or lat_ms > constraints.l_max_ms:
            sla_violations += 1

        phase_pr_aucs.append(pr_auc)
        phase_recalls.append(rec)
        phase_precisions.append(prec)
        phase_latencies.append(lat_ms)

    return {
        "seed": seed,
        "variant": variant,
        "pr_auc": float(np.mean(phase_pr_aucs)),
        "recall": float(np.mean(phase_recalls)),
        "precision": float(np.mean(phase_precisions)),
        "latency_ms": float(np.mean(phase_latencies)),
        "shift_delta": float(champion["delta_shift"]),
        "sla_violations": sla_violations,
        "retrain_count": retrain_count,
        "rollback_count": rollback_count,
        "false_retrains": false_retrains,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-seed B0-B3 vs Full ablation study.")
    parser.add_argument("--dataset", type=str, default="data/creditcard.csv")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--output", type=str, default="experiments/results/ablation_raw.csv")
    args = parser.parse_args()

    seeds = DEFAULT_SEEDS[: args.seeds] if args.seeds <= len(DEFAULT_SEEDS) else list(range(args.seeds))
    constraints = Constraints()
    rows: list[dict[str, Any]] = []

    for seed in seeds:
        X, y = load_dataset(args.dataset, seed=seed, n_samples=args.samples)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.5, stratify=y, random_state=seed
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.6, stratify=y_temp, random_state=seed
        )
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        phases = simulate_stream_phases(X_test, y_test, seed=seed)
        for variant in VARIANTS:
            res = evaluate_variant(
                variant, seed, X_train, y_train, X_val, y_val, phases, constraints
            )
            rows.append(res)
            print(
                f"[seed={seed} | {variant:4s}] PR-AUC={res['pr_auc']:.4f} "
                f"Rec={res['recall']:.4f} Prec={res['precision']:.4f} "
                f"Lat={res['latency_ms']:.2f}ms SLA_viol={res['sla_violations']}"
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved raw ablation results ({len(rows)} rows) to {out_path}")


if __name__ == "__main__":
    main()
