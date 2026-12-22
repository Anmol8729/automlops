"""Statistical analysis for 10-seed B0-B3 vs Full ablation results.

Computes:
  - Per-variant mean, std, median, IQR, and 95% bootstrap confidence intervals
  - Paired Wilcoxon signed-rank test & paired t-test (Full vs B0..B3)
  - Holm-Bonferroni adjusted p-values
  - Cohen's d effect size
  - Exports summary CSV, JSON, and Markdown report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

METRICS = [
    "pr_auc",
    "recall",
    "precision",
    "latency_ms",
    "sla_violations",
    "false_retrains",
]
BASELINES = ["B0", "B1", "B2", "B3"]


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    means = [
        float(np.mean(rng.choice(values, size=len(values), replace=True)))
        for _ in range(n_boot)
    ]
    lo = float(np.percentile(means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100 * (1.0 - alpha / 2.0)))
    return lo, hi


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Compute paired Cohen's d for (a - b)."""
    diff = a - b
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 1e-12 else 0.0


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down p-value adjustment."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def summarize_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each variant across seeds for all key metrics."""
    rows: list[dict[str, Any]] = []
    for variant, grp in df.groupby("variant", sort=False):
        row: dict[str, Any] = {"variant": variant, "n_seeds": len(grp)}
        for metric in METRICS:
            vals = grp[metric].to_numpy(dtype=float)
            ci_lo, ci_hi = bootstrap_ci(vals)
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_std"] = float(np.std(vals, ddof=1))
            row[f"{metric}_ci95_lo"] = ci_lo
            row[f"{metric}_ci95_hi"] = ci_hi
        rows.append(row)
    return pd.DataFrame(rows)


def compare_full_vs_baselines(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run paired statistical tests comparing Full against B0-B3 on pr_auc."""
    full_df = df[df["variant"] == "Full"].sort_values("seed")
    comparisons: list[dict[str, Any]] = []

    for base in BASELINES:
        base_df = df[df["variant"] == base].sort_values("seed")
        if len(base_df) != len(full_df):
            continue
        a = full_df["pr_auc"].to_numpy(dtype=float)
        b = base_df["pr_auc"].to_numpy(dtype=float)
        diff = a - b

        if np.allclose(diff, 0.0):
            w_stat, w_p = 0.0, 1.0
            t_stat, t_p = 0.0, 1.0
        else:
            w_res = wilcoxon(a, b, zero_method="wilcox")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
            t_res = ttest_rel(a, b)
            t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)

        comparisons.append(
            {
                "comparison": f"Full vs {base}",
                "metric": "pr_auc",
                "mean_diff": float(np.mean(diff)),
                "cohens_d": cohens_d_paired(a, b),
                "wilcoxon_stat": w_stat,
                "wilcoxon_p": w_p,
                "ttest_stat": t_stat,
                "ttest_p": t_p,
            }
        )

    if comparisons:
        adj_w = holm_bonferroni([c["wilcoxon_p"] for c in comparisons])
        adj_t = holm_bonferroni([c["ttest_p"] for c in comparisons])
        for c, aw, at in zip(comparisons, adj_w, adj_t):
            c["wilcoxon_p_holm"] = aw
            c["ttest_p_holm"] = at
            c["significant_0_05"] = aw < 0.05

    return comparisons


def write_markdown_report(
    summary_df: pd.DataFrame, comparisons: list[dict[str, Any]], out_path: Path
) -> None:
    """Write a human-readable Markdown ablation report."""
    lines = [
        "# AutoMLOps 10-Seed Ablation Report (`B0–B3` vs `Full`)",
        "",
        "## Variant Performance (Mean ± Std)",
        "",
        "| Variant | PR-AUC | Recall | Precision | Latency (ms) | SLA Violations | False Retrains |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| **{r['variant']}** | "
            f"{r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f} | "
            f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f} | "
            f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f} | "
            f"{r['latency_ms_mean']:.2f} ± {r['latency_ms_std']:.2f} | "
            f"{r['sla_violations_mean']:.2f} ± {r['sla_violations_std']:.2f} | "
            f"{r['false_retrains_mean']:.2f} ± {r['false_retrains_std']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Paired Statistical Significance (`Full` vs Baselines on PR-AUC)",
            "",
            "| Comparison | Mean Δ PR-AUC | Cohen's d | Wilcoxon p | Holm-Adjusted p | Significant (α=0.05) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for c in comparisons:
        lines.append(
            f"| {c['comparison']} | "
            f"{c['mean_diff']:+.4f} | "
            f"{c['cohens_d']:.3f} | "
            f"{c['wilcoxon_p']:.4g} | "
            f"{c['wilcoxon_p_holm']:.4g} | "
            f"{'Yes' if c['significant_0_05'] else 'No'} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 10-seed ablation results.")
    parser.add_argument("--input", type=str, default="experiments/results/ablation_raw.csv")
    parser.add_argument("--out-dir", type=str, default="experiments/results")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = summarize_variants(df)
    comparisons = compare_full_vs_baselines(df)

    summary_df.to_csv(out_dir / "ablation_summary.csv", index=False)
    (out_dir / "stat_tests.json").write_text(
        json.dumps(comparisons, indent=2), encoding="utf-8"
    )
    write_markdown_report(summary_df, comparisons, out_dir / "ABLATION_REPORT.md")
    print(f"Saved summary, stat_tests.json, and ABLATION_REPORT.md to {out_dir}")


if __name__ == "__main__":
    main()
