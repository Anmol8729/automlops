"""Dry-run self-check for ARS + Validation Gate on a 2,000-row stratified sample."""

from pathlib import Path
import tempfile

import pandas as pd
from sklearn.datasets import make_classification

from backend.ars.pipeline import run_ars
from backend.gate.validator import evaluate_gate


def main():
    creditcard = Path("data/creditcard.csv")
    if creditcard.exists():
        df = pd.read_csv(creditcard)
        sample = df.groupby("Class", group_keys=False).apply(
            lambda g: g.sample(n=max(1, int(round(2000 * len(g) / len(df)))), random_state=42)
        )
        csv_path = str(Path(tempfile.gettempdir()) / "creditcard_2k_sample.csv")
        sample.to_csv(csv_path, index=False)
        source = "data/creditcard.csv (2,000-row stratified sample)"
    else:
        # shortcut: synthetic imbalanced fallback when data/creditcard.csv is absent; remove once dataset is placed
        X, y = make_classification(
            n_samples=2000, n_features=10, weights=[0.95, 0.05], random_state=42
        )
        df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 11)])
        df["Class"] = y
        csv_path = str(Path(tempfile.gettempdir()) / "synthetic_2k_sample.csv")
        df.to_csv(csv_path, index=False)
        source = "synthetic 2,000-row imbalanced sample (data/creditcard.csv not found)"

    board = run_ars(csv_path, target_column="Class", r_min=0.50, p_min=0.40, l_max_ms=50.0)
    gate = evaluate_gate(
        board["_challenger_entry"],
        board["_challenger_model"],
        r_min=0.50,
        p_min=0.40,
        l_max_ms=50.0,
    )

    assert len(board["candidates"]) == 4, "Expected 4 candidates"
    assert gate["passed"] is True, f"Gate failed: {gate}"
    assert Path("state/champion.json").exists(), "Missing state/champion.json"
    assert Path("state/champion.joblib").exists(), "Missing state/champion.joblib"
    print(f"DRY-RUN PASSED on {source}")
    print("Champion:", board["_challenger_entry"]["model"], "PR-AUC:", board["_challenger_entry"]["pr_auc"])


if __name__ == "__main__":
    main()
