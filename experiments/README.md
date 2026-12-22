# AutoMLOps Ablation & Statistical Experiments (`experiments/`)

Owner: **Harsh** (per `ARCHITECTURE.md`)

## Ablation Variants (`B0–B3` vs `Full`)
- **B0 (Static Baseline):** Single `LogisticRegression` model, fixed `0.5` threshold, no ARS, no Validation Gate, no Self-Healing Controller.
- **B1 (ARS Only):** 4-model ARS pool without shift penalty ($\lambda = 0$), without constraint filtering, and without Controller.
- **B2 (ARS + Gate):** Shift-penalized ARS ($\lambda = 0.15$) + Validation Gate constraints (`r_min=0.75`, `p_min=0.70`, `l_max_ms=50`), no autonomous Controller.
- **B3 (ARS + Gate + Blind Retrain):** Retrains on every drifted window regardless of quality, causing unnecessary retrains on benign drift.
- **Full (AutoMLOps):** Shift-penalized ARS + Validation Gate + Self-Healing Controller Decision Matrix (`CONTINUE` on benign drift, `RETRAIN` on severe drift, `ROLLBACK` on service failure).

## Usage
```bash
python experiments/ablation_runner.py --seeds 10
python experiments/statistical_analysis.py
```

Outputs are written to `experiments/results/`:
- `ablation_raw.csv`
- `ablation_summary.csv`
- `stat_tests.json`
- `ABLATION_REPORT.md`
