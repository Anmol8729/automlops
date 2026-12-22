"""Statistical drift detectors: KS two-sample, Chi-Square, and PSI."""

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from scipy import stats as _scipy_stats
except ImportError:  # pragma: no cover - fallback used when scipy is not installed
    _scipy_stats = None

_EPS = 1e-6


def _is_numeric_sequence(values: Sequence[Any]) -> bool:
    non_null = [v for v in values if v is not None and not _is_nan(v)]
    if not non_null:
        return True
    for v in non_null:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
    return True


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _clean_numeric(values: Sequence[Any]) -> List[float]:
    cleaned: List[float] = []
    for v in values:
        if v is None or isinstance(v, bool):
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isnan(num) and not math.isinf(num):
            cleaned.append(num)
    return cleaned


def _quantile_edges(sorted_vals: List[float], bins: int) -> List[float]:
    n = len(sorted_vals)
    edges = [sorted_vals[0]]
    for i in range(1, bins):
        pos = (i * (n - 1)) / bins
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
        if val > edges[-1]:
            edges.append(val)
    if sorted_vals[-1] > edges[-1]:
        edges.append(sorted_vals[-1])
    return edges


def compute_psi(
    expected: Sequence[Any],
    actual: Sequence[Any],
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) for numeric or categorical samples."""
    if not expected or not actual:
        return 0.0

    if _is_numeric_sequence(expected) and _is_numeric_sequence(actual):
        exp_num = sorted(_clean_numeric(expected))
        act_num = _clean_numeric(actual)
        if not exp_num or not act_num:
            return 0.0
        if exp_num[0] == exp_num[-1]:
            # Constant baseline: measure proportion of actual values differing from baseline
            diff_ratio = sum(1 for v in act_num if v != exp_num[0]) / len(act_num)
            if diff_ratio == 0.0:
                return 0.0
            p_exp_same = 1.0 - _EPS
            p_act_same = max(1.0 - diff_ratio, _EPS)
            p_exp_diff = _EPS
            p_act_diff = max(diff_ratio, _EPS)
            return round(
                (p_act_same - p_exp_same) * math.log(p_act_same / p_exp_same)
                + (p_act_diff - p_exp_diff) * math.log(p_act_diff / p_exp_diff),
                6,
            )

        edges = _quantile_edges(exp_num, max(2, bins))
        if len(edges) < 2:
            return 0.0

        exp_counts = _bin_counts(exp_num, edges)
        act_counts = _bin_counts(act_num, edges)
        return _psi_from_counts(exp_counts, act_counts)

    exp_cat = [str(v) for v in expected if v is not None]
    act_cat = [str(v) for v in actual if v is not None]
    if not exp_cat or not act_cat:
        return 0.0
    categories = sorted(set(exp_cat) | set(act_cat))
    exp_counter = Counter(exp_cat)
    act_counter = Counter(act_cat)
    return _psi_from_counts(
        [exp_counter[c] for c in categories],
        [act_counter[c] for c in categories],
    )


def _bin_counts(values: Sequence[float], edges: List[float]) -> List[int]:
    num_bins = len(edges) - 1
    counts = [0] * num_bins
    for v in values:
        placed = False
        for i in range(num_bins - 1):
            if v < edges[i + 1]:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


def _psi_from_counts(exp_counts: Sequence[int], act_counts: Sequence[int]) -> float:
    exp_total = sum(exp_counts)
    act_total = sum(act_counts)
    if exp_total == 0 or act_total == 0:
        return 0.0

    psi = 0.0
    for e_cnt, a_cnt in zip(exp_counts, act_counts):
        p_exp = max(e_cnt / exp_total, _EPS)
        p_act = max(a_cnt / act_total, _EPS)
        psi += (p_act - p_exp) * math.log(p_act / p_exp)
    return round(max(psi, 0.0), 6)


def compute_ks(expected: Sequence[Any], actual: Sequence[Any]) -> Tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    exp_num = _clean_numeric(expected)
    act_num = _clean_numeric(actual)
    if not exp_num or not act_num:
        return 0.0, 1.0

    if _scipy_stats is not None:
        res = _scipy_stats.ks_2samp(exp_num, act_num)
        return round(float(res.statistic), 6), round(float(res.pvalue), 6)

    # Pure-Python two-sample KS statistic + asymptotic Kolmogorov survival p-value
    exp_sorted = sorted(exp_num)
    act_sorted = sorted(act_num)
    n1 = len(exp_sorted)
    n2 = len(act_sorted)

    i = j = 0
    d_max = 0.0
    while i < n1 and j < n2:
        val = min(exp_sorted[i], act_sorted[j])
        while i < n1 and exp_sorted[i] == val:
            i += 1
        while j < n2 and act_sorted[j] == val:
            j += 1
        d = abs(i / n1 - j / n2)
        if d > d_max:
            d_max = d

    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_max
    if lam <= 0.0:
        p_val = 1.0
    else:
        total = 0.0
        for k in range(1, 101):
            term = (-1) ** (k - 1) * math.exp(-2.0 * (k**2) * (lam**2))
            total += term
            if abs(term) < 1e-12:
                break
        p_val = min(max(2.0 * total, 0.0), 1.0)
    return round(d_max, 6), round(p_val, 6)


def compute_chi_square(
    expected: Sequence[Any], actual: Sequence[Any]
) -> Tuple[float, float]:
    """Compute Chi-Square goodness-of-fit statistic and p-value for categorical data."""
    exp_cat = [str(v) for v in expected if v is not None]
    act_cat = [str(v) for v in actual if v is not None]
    if not exp_cat or not act_cat:
        return 0.0, 1.0

    categories = sorted(set(exp_cat) | set(act_cat))
    if len(categories) < 2:
        return 0.0, 1.0

    exp_counter = Counter(exp_cat)
    act_counter = Counter(act_cat)
    exp_total = len(exp_cat)
    act_total = len(act_cat)

    f_obs = [float(act_counter[c]) for c in categories]
    # Scale baseline proportions to actual sample size with tiny smoothing for unseen categories
    f_exp = [
        max((exp_counter[c] / exp_total) * act_total, _EPS * act_total)
        for c in categories
    ]
    scale = act_total / sum(f_exp)
    f_exp = [val * scale for val in f_exp]

    if _scipy_stats is not None:
        res = _scipy_stats.chisquare(f_obs=f_obs, f_exp=f_exp)
        return round(float(res.statistic), 6), round(float(res.pvalue), 6)

    chi2 = sum(((o - e) ** 2) / e for o, e in zip(f_obs, f_exp) if e > 0)
    df = len(categories) - 1
    p_val = _chi2_survival_approx(chi2, df)
    return round(chi2, 6), round(p_val, 6)


def _chi2_survival_approx(x: float, df: int) -> float:
    """Upper-tail survival probability for chi-square(df) via Wilson-Hilferty approx."""
    if x <= 0.0 or df <= 0:
        return 1.0
    if df == 1:
        return math.erfc(math.sqrt(x / 2.0))
    if df == 2:
        return math.exp(-x / 2.0)
    k = float(df)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(2.0 / (9.0 * k))
    return min(max(0.5 * math.erfc(z / math.sqrt(2.0)), 0.0), 1.0)


@dataclass
class FeatureDriftResult:
    """Per-feature drift evaluation output."""

    feature: str
    feature_type: str
    psi: float
    ks_statistic: Optional[float] = None
    ks_p_value: Optional[float] = None
    chi2_statistic: Optional[float] = None
    chi2_p_value: Optional[float] = None
    drift_detected: bool = False
    reason: str = "No significant drift"


@dataclass
class DriftReport:
    """Aggregated drift report across all evaluated features."""

    drift_detected: bool
    drift_score: float
    drifted_features: List[str] = field(default_factory=list)
    feature_results: Dict[str, FeatureDriftResult] = field(default_factory=dict)
    summary: str = ""


class DriftDetector:
    """Evaluates sliding-window feature distributions against baseline reference data."""

    def __init__(
        self,
        psi_threshold: float = 0.2,
        ks_alpha: float = 0.01,
        chi2_alpha: float = 0.01,
        psi_bins: int = 10,
    ) -> None:
        self.psi_threshold = psi_threshold
        self.ks_alpha = ks_alpha
        self.chi2_alpha = chi2_alpha
        self.psi_bins = psi_bins

    def evaluate(
        self,
        baseline: Mapping[str, Sequence[Any]],
        current: Mapping[str, Sequence[Any]],
    ) -> DriftReport:
        """Run KS, Chi-Square, and PSI checks for every shared feature."""
        results: Dict[str, FeatureDriftResult] = {}
        drifted: List[str] = []
        max_psi = 0.0

        shared_features = [col for col in baseline.keys() if col in current]
        for feature in shared_features:
            exp_vals = baseline[feature]
            act_vals = current[feature]
            if not exp_vals or not act_vals:
                continue

            psi = compute_psi(exp_vals, act_vals, bins=self.psi_bins)
            max_psi = max(max_psi, psi)

            if _is_numeric_sequence(exp_vals) and _is_numeric_sequence(act_vals):
                ks_stat, ks_p = compute_ks(exp_vals, act_vals)
                reasons = []
                if psi > self.psi_threshold:
                    reasons.append(f"PSI={psi:.3f}>{self.psi_threshold}")
                if ks_p < self.ks_alpha:
                    reasons.append(f"KS p={ks_p:.4f}<{self.ks_alpha}")
                is_drifted = bool(reasons)
                results[feature] = FeatureDriftResult(
                    feature=feature,
                    feature_type="numeric",
                    psi=psi,
                    ks_statistic=ks_stat,
                    ks_p_value=ks_p,
                    drift_detected=is_drifted,
                    reason=", ".join(reasons) if reasons else "No significant drift",
                )
            else:
                chi2_stat, chi2_p = compute_chi_square(exp_vals, act_vals)
                reasons = []
                if psi > self.psi_threshold:
                    reasons.append(f"PSI={psi:.3f}>{self.psi_threshold}")
                if chi2_p < self.chi2_alpha:
                    reasons.append(f"Chi2 p={chi2_p:.4f}<{self.chi2_alpha}")
                is_drifted = bool(reasons)
                results[feature] = FeatureDriftResult(
                    feature=feature,
                    feature_type="categorical",
                    psi=psi,
                    chi2_statistic=chi2_stat,
                    chi2_p_value=chi2_p,
                    drift_detected=is_drifted,
                    reason=", ".join(reasons) if reasons else "No significant drift",
                )

            if results[feature].drift_detected:
                drifted.append(feature)

        drift_detected = len(drifted) > 0
        drift_score = round(max_psi, 4)
        if drift_detected:
            summary = (
                f"Drift detected on {len(drifted)}/{len(results)} features "
                f"(max PSI={drift_score:.4f}; drifted={', '.join(drifted[:5])})."
            )
        else:
            summary = (
                f"No significant drift across {len(results)} features "
                f"(max PSI={drift_score:.4f})."
            )

        return DriftReport(
            drift_detected=drift_detected,
            drift_score=drift_score,
            drifted_features=drifted,
            feature_results=results,
            summary=summary,
        )
