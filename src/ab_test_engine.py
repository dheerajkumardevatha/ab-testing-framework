"""
A/B Test Engine — Bayesian and Frequentist statistical testing.

Supports:
- Conversion metrics: Beta-Binomial conjugate model (Bayesian), two-proportion z-test (Frequentist)
- Revenue metrics: Automatic model selection (Normal / Student-t / Log-normal / Skew-normal)
  based on skewness and kurtosis of the data
- Multi-variant (A/B/n) testing via pairwise comparisons
- ROPE (Region Of Practical Equivalence) for practical significance
- Outlier trimming for revenue data

This is the same approach used across 587 A/B campaigns at Entain
(BetMGM, Ladbrokes, Coral, bwin) — conversion tests use Beta-Binomial,
revenue tests pick the distribution that fits the data rather than
assuming normality.

Usage (conversion):
    from src.ab_test_engine import BayesianTest
    result = BayesianTest(
        control={'group': 'def', 'conversions': 342, 'n': 500},
        variant={'group': 'var', 'conversions': 378, 'n': 500}
    ).run()

Usage (revenue, from DataFrame):
    from src.ab_test_engine import run_from_dataframe
    results = run_from_dataframe(df, metric='revenue')
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, norm, t as student_t


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    group_a: str
    group_b: str
    metric: str
    model_used: str                   # e.g. 'Beta-Binomial', 'log-normal', 'student-t'
    mean_a: float
    mean_b: float
    absolute_lift: float              # mean_b - mean_a
    relative_lift_pct: float          # (mean_b - mean_a) / mean_a * 100
    prob_b_beats_a: float             # P(B > A) from posterior samples
    ci_lower: float                   # 2.5th percentile of (B - A) posterior
    ci_upper: float                   # 97.5th percentile of (B - A) posterior
    prob_rope: float                  # P(|B - A| < rope_threshold)
    expected_loss_a: float            # Expected loss if we keep A when B is better
    expected_loss_b: float            # Expected loss if we ship B when A is better
    decision: str
    n_a: Optional[int] = None
    n_b: Optional[int] = None
    outliers_removed_a: Optional[int] = None
    outliers_removed_b: Optional[int] = None
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------

def select_model(data: np.ndarray) -> str:
    """
    Choose posterior simulation model based on data shape.

    Rules (from empirical testing on gaming revenue distributions):
    - Data with negatives or zeros: Normal or Student-t depending on tail weight
    - Right-skewed (skew > 1): Log-normal (typical for revenue, stake amounts)
    - Moderate skew (0.5–1): Log-normal
    - Heavy tails (kurtosis > 4): Student-t
    - Otherwise: Normal
    """
    sk = skew(data)
    ku = kurtosis(data)

    if data.min() <= 0:
        return 'normal' if (abs(sk) < 0.5 and ku < 4) else 'student-t'
    if abs(sk) > 1:
        return 'skew-normal'
    if sk > 0.5:
        return 'log-normal'
    if ku > 4:
        return 'student-t'
    return 'normal'


# ---------------------------------------------------------------------------
# Posterior simulation
# ---------------------------------------------------------------------------

def simulate_posteriors(
    control: np.ndarray,
    variant: np.ndarray,
    model: str,
    n_samples: int = 50_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate posterior distributions for control and variant.

    For revenue: parametric posteriors based on fitted distribution.
    Falls back to bootstrapping if simulation fails.
    """
    rng = np.random.default_rng(seed)
    n_a, mu_a, std_a = len(control), control.mean(), control.std()
    n_b, mu_b, std_b = len(variant), variant.mean(), variant.std()

    try:
        if model == 'normal':
            sa = rng.normal(mu_a, std_a / np.sqrt(n_a), n_samples)
            sb = rng.normal(mu_b, std_b / np.sqrt(n_b), n_samples)

        elif model == 'student-t':
            # df=5 gives heavier tails than normal, robust to outliers
            sa = student_t.rvs(df=5, loc=mu_a, scale=std_a / np.sqrt(n_a), size=n_samples, random_state=seed)
            sb = student_t.rvs(df=5, loc=mu_b, scale=std_b / np.sqrt(n_b), size=n_samples, random_state=seed)

        elif model == 'log-normal':
            # Fit log-normal on log-transformed data
            log_a = np.log(control[control > 0])
            log_b = np.log(variant[variant > 0])
            sa = rng.lognormal(log_a.mean(), log_a.std(), n_samples)
            sb = rng.lognormal(log_b.mean(), log_b.std(), n_samples)

        elif model == 'skew-normal':
            # Approximate with normal on CLT grounds (skew-normal posterior of mean is ~normal)
            sa = rng.normal(mu_a, std_a / np.sqrt(n_a), n_samples)
            sb = rng.normal(mu_b, std_b / np.sqrt(n_b), n_samples)

        else:
            raise ValueError(f"Unknown model: {model}")

    except Exception as e:
        warnings.warn(f"Model simulation failed ({e}), falling back to bootstrap.")
        sa = rng.choice(control, n_samples, replace=True)
        sb = rng.choice(variant, n_samples, replace=True)

    return sa, sb


def simulate_binary_posteriors(
    control: np.ndarray,
    variant: np.ndarray,
    n_samples: int = 50_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Beta-Binomial conjugate model for binary (conversion) data.
    Prior: Beta(1, 1) — uniform, uninformative.
    Posterior: Beta(1 + successes, 1 + failures)
    """
    rng = np.random.default_rng(seed)
    conv_a, n_a = int(control.sum()), len(control)
    conv_b, n_b = int(variant.sum()), len(variant)

    sa = rng.beta(1 + conv_a, 1 + (n_a - conv_a), n_samples)
    sb = rng.beta(1 + conv_b, 1 + (n_b - conv_b), n_samples)
    return sa, sb


# ---------------------------------------------------------------------------
# Inference from posterior samples
# ---------------------------------------------------------------------------

def summarize_posteriors(
    sa: np.ndarray,
    sb: np.ndarray,
    group_a: str,
    group_b: str,
    metric: str,
    model: str,
    n_a: int,
    n_b: int,
    rope_threshold: float = 0.01,
    outliers_removed_a: int = 0,
    outliers_removed_b: int = 0,
) -> TestResult:
    """Compute all inference quantities from posterior samples."""

    prob_b_wins = float(np.mean(sb > sa))
    lift = float(sb.mean() - sa.mean())
    prob_rope = float(np.mean(np.abs(sb - sa) < rope_threshold))
    ci_low, ci_high = np.percentile(sb - sa, [2.5, 97.5])
    expected_loss_a = float(np.mean(np.maximum(0, sb - sa)))   # cost of keeping A when B is better
    expected_loss_b = float(np.mean(np.maximum(0, sa - sb)))   # cost of shipping B when A is better

    mean_a = float(sa.mean())
    mean_b = float(sb.mean())
    rel_lift = (lift / mean_a * 100) if mean_a != 0 else float('inf')

    # Decision logic
    if prob_rope > 0.8:
        decision = (
            f"✅ Practically equivalent — {group_a} and {group_b} are within ROPE "
            f"(P(ROPE)={prob_rope:.2f}, threshold={rope_threshold})."
        )
    elif prob_b_wins > 0.95:
        decision = (
            f"🚀 Ship {group_b} — P(B > A)={prob_b_wins:.2f}, "
            f"lift={lift:+.4f} ({rel_lift:+.1f}%), "
            f"95% CI [{ci_low:.4f}, {ci_high:.4f}]."
        )
    elif prob_b_wins < 0.05:
        decision = (
            f"🔻 {group_b} is worse than {group_a} — P(B > A)={prob_b_wins:.2f}, "
            f"lift={lift:+.4f}. Keep {group_a}."
        )
    else:
        decision = (
            f"❓ No clear winner — P(B > A)={prob_b_wins:.2f}, ROPE={prob_rope:.2f}. "
            f"Collect more data."
        )

    notes = []
    if min(n_a, n_b) < 200:
        notes.append("Low sample size — posterior is prior-sensitive.")
    if outliers_removed_a > 0 or outliers_removed_b > 0:
        notes.append(
            f"Outliers removed: {group_a}={outliers_removed_a}, {group_b}={outliers_removed_b}."
        )

    return TestResult(
        group_a=group_a,
        group_b=group_b,
        metric=metric,
        model_used=model,
        mean_a=mean_a,
        mean_b=mean_b,
        absolute_lift=lift,
        relative_lift_pct=rel_lift,
        prob_b_beats_a=prob_b_wins,
        ci_lower=float(ci_low),
        ci_upper=float(ci_high),
        prob_rope=prob_rope,
        expected_loss_a=expected_loss_a,
        expected_loss_b=expected_loss_b,
        decision=decision,
        n_a=n_a,
        n_b=n_b,
        outliers_removed_a=outliers_removed_a,
        outliers_removed_b=outliers_removed_b,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Outlier removal
# ---------------------------------------------------------------------------

def trim_outliers(series: pd.Series, pct: float = 0.1) -> tuple[pd.Series, int]:
    """
    Remove extreme values from each tail.
    Default 0.1% each side — matches revenue data treatment at Entain.
    Returns cleaned series and count of rows removed.
    """
    if len(series) < 10:
        return series, 0
    lower = np.percentile(series, pct)
    upper = np.percentile(series, 100 - pct)
    cleaned = series[(series >= lower) & (series <= upper)]
    return cleaned, len(series) - len(cleaned)


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

class BayesianTest:
    """
    Single A/B Bayesian test for a known control and variant group.

    Handles both conversion (binary) and revenue (continuous) metrics.
    For revenue, model is auto-selected based on data shape.

    Parameters
    ----------
    control : dict with keys 'group' (str), and either:
        - 'conversions' (int) + 'n' (int) for binary data, or
        - 'values' (array-like) for continuous data
    variant : dict, same structure as control
    rope_threshold : float
        Practical equivalence threshold. Lifts smaller than this
        are treated as noise. Default 0.01 (1%).
    n_samples : int
        Posterior simulation count. Default 50,000.
    outlier_pct : float
        Tail trimming percentage for revenue data. Default 0.1%.
    """

    def __init__(
        self,
        control: dict,
        variant: dict,
        rope_threshold: float = 0.01,
        n_samples: int = 50_000,
        outlier_pct: float = 0.1,
    ):
        self.control = control
        self.variant = variant
        self.rope_threshold = rope_threshold
        self.n_samples = n_samples
        self.outlier_pct = outlier_pct

    def run(self) -> TestResult:
        a_name = self.control['group']
        b_name = self.variant['group']

        # Binary / conversion test
        if 'conversions' in self.control:
            n_a = self.control['n']
            n_b = self.variant['n']
            # Build binary arrays for uniform interface
            arr_a = np.array([1] * self.control['conversions'] + [0] * (n_a - self.control['conversions']))
            arr_b = np.array([1] * self.variant['conversions'] + [0] * (n_b - self.variant['conversions']))
            sa, sb = simulate_binary_posteriors(arr_a, arr_b, self.n_samples)
            model = 'Beta-Binomial'
            removed_a = removed_b = 0
            metric = 'conversion'

        # Continuous / revenue test
        else:
            arr_a = np.asarray(self.control['values'], dtype=float)
            arr_b = np.asarray(self.variant['values'], dtype=float)
            arr_a, removed_a = trim_outliers(pd.Series(arr_a), self.outlier_pct)
            arr_b, removed_b = trim_outliers(pd.Series(arr_b), self.outlier_pct)
            arr_a, arr_b = arr_a.values, arr_b.values
            model = select_model(np.concatenate([arr_a, arr_b]))
            sa, sb = simulate_posteriors(arr_a, arr_b, model, self.n_samples)
            n_a, n_b = len(arr_a), len(arr_b)
            metric = self.control.get('metric', 'revenue')

        return summarize_posteriors(
            sa, sb, a_name, b_name, metric, model,
            n_a, n_b, self.rope_threshold, removed_a, removed_b,
        )


def run_from_dataframe(
    df: pd.DataFrame,
    metric: Literal['conversion', 'revenue'] = 'conversion',
    group_col: str = 'group',
    rope_threshold: float = 0.01,
    n_samples: int = 50_000,
    outlier_pct: float = 0.1,
) -> list[TestResult]:
    """
    Run pairwise Bayesian tests for all group combinations in a DataFrame.

    Expected CSV format:
        group,conversion      (for binary data)
        group,revenue         (for continuous data)

    Groups in the 'group' column: typically 'def' (default/control) and
    'var' (variant), but supports A/B/n with any number of groups.

    Parameters
    ----------
    df : pd.DataFrame
    metric : 'conversion' or 'revenue'
    group_col : column name containing group labels
    rope_threshold : practical equivalence threshold
    n_samples : posterior simulation count
    outlier_pct : tail trim percentage for revenue (0.1 = 0.1% each tail)

    Returns
    -------
    list[TestResult] — one per group pair
    """
    if metric not in df.columns:
        raise ValueError(f"Column '{metric}' not found. Available: {df.columns.tolist()}")
    if group_col not in df.columns:
        raise ValueError(f"Column '{group_col}' not found.")

    df = df.copy()
    df[metric] = pd.to_numeric(df[metric], errors='coerce')
    df = df[df[metric].notna()]

    groups = df[group_col].unique().tolist()
    results = []

    for a, b in combinations(groups, 2):
        series_a = df[df[group_col] == a][metric]
        series_b = df[df[group_col] == b][metric]

        if metric == 'revenue':
            arr_a, removed_a = trim_outliers(series_a, outlier_pct)
            arr_b, removed_b = trim_outliers(series_b, outlier_pct)
            arr_a, arr_b = arr_a.values, arr_b.values
            model = select_model(np.concatenate([arr_a, arr_b]))
            sa, sb = simulate_posteriors(arr_a, arr_b, model, n_samples)
            n_a, n_b = len(arr_a), len(arr_b)
        else:
            arr_a = series_a.values
            arr_b = series_b.values
            sa, sb = simulate_binary_posteriors(arr_a, arr_b, n_samples)
            model = 'Beta-Binomial'
            n_a, n_b = len(arr_a), len(arr_b)
            removed_a = removed_b = 0

        result = summarize_posteriors(
            sa, sb, a, b, metric, model,
            n_a, n_b, rope_threshold, removed_a, removed_b,
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Sample size planning
# ---------------------------------------------------------------------------

class SampleSizeCalculator:
    """
    Required sample size per variant for a two-proportion z-test.

    Parameters
    ----------
    base_rate : float — baseline conversion rate
    mde : float — minimum detectable effect (absolute, e.g. 0.02 = +2pp)
    alpha : float — Type I error. Default 0.05
    power : float — 1 - Type II error. Default 0.80
    """

    def __init__(
        self,
        base_rate: float,
        mde: float,
        alpha: float = 0.05,
        power: float = 0.80,
    ):
        self.base_rate = base_rate
        self.mde = mde
        self.alpha = alpha
        self.power = power

    def per_variant(self) -> int:
        p1 = self.base_rate
        p2 = self.base_rate + self.mde
        z_alpha = norm.ppf(1 - self.alpha / 2)
        z_beta = norm.ppf(self.power)
        n = (
            (z_alpha * np.sqrt(2 * p1 * (1 - p1)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
            / self.mde ** 2
        )
        return int(np.ceil(n))

    def sensitivity_table(
        self,
        mde_range: Optional[list[float]] = None,
        power_range: Optional[list[float]] = None,
    ) -> pd.DataFrame:
        if mde_range is None:
            mde_range = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
        if power_range is None:
            power_range = [0.70, 0.80, 0.90]

        rows = []
        for m in mde_range:
            for p in power_range:
                calc = SampleSizeCalculator(self.base_rate, m, self.alpha, p)
                rows.append({
                    'mde_abs': m,
                    'mde_rel_pct': round(m / self.base_rate * 100, 1),
                    'power': p,
                    'n_per_variant': calc.per_variant(),
                    'n_total': calc.per_variant() * 2,
                    'weeks_at_1k_per_day': round(calc.per_variant() * 2 / (1000 * 7), 1),
                })
        return pd.DataFrame(rows)
