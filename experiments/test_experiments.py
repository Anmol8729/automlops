"""Smoke and unit tests for Harsh's monitoring & experiments modules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ablation_runner import (
    Constraints,
    compute_psi,
    detect_drift,
    evaluate_variant,
    generate_benchmark_data,
    simulate_stream_phases,
)
from experiments.statistical_analysis import (
    compare_full_vs_baselines,
    holm_bonferroni,
    summarize_variants,
)


def test_grafana_dashboard_json_valid() -> None:
    dash_path = Path("monitoring/grafana/dashboards/automlops_overview.json")
    assert dash_path.exists()
    data = json.loads(dash_path.read_text(encoding="utf-8"))
    assert data["uid"] == "automlops-overview"
    assert len(data["panels"]) >= 10


def test_psi_and_drift_detection() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=(500, 4))
    same = rng.normal(0.0, 1.0, size=(500, 4))
    shifted = rng.normal(2.5, 1.0, size=(500, 4))

    assert compute_psi(ref[:, 0], same[:, 0]) < 0.2
    drifted, max_psi = detect_drift(ref, shifted)
    assert drifted is True
    assert max_psi > 0.2


def test_holm_bonferroni_monotonic() -> None:
    adj = holm_bonferroni([0.001, 0.04, 0.02, 0.5])
    assert adj[0] < adj[2] < adj[1] < adj[3]
    assert all(0.0 <= p <= 1.0 for p in adj)


def test_ablation_single_seed_and_stats() -> None:
    X, y = generate_benchmark_data(seed=42, n_samples=800, n_features=10)
    phases = simulate_stream_phases(X[400:], y[400:], seed=42)
    constraints = Constraints()

    rows = []
    for variant in ["B0", "B1", "B2", "B3", "Full"]:
        res = evaluate_variant(
            variant, 42, X[:300], y[:300], X[300:400], y[300:400], phases, constraints
        )
        rows.append(res)

    df = pd.DataFrame(rows)
    summary = summarize_variants(df)
    assert set(summary["variant"]) == {"B0", "B1", "B2", "B3", "Full"}
    comps = compare_full_vs_baselines(df)
    assert len(comps) == 4
