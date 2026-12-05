"""
A/B Test Engine — Frequentist and Bayesian statistical testing.

Supports two-proportion z-tests, t-tests, chi-square tests, Bayesian
Beta-Binomial models, power analysis, and sample size calculation.

Usage:
    from src.ab_test_engine import FrequentistTest, BayesianTest, SampleSizeCalculator

    test = FrequentistTest(
        control_conversions=342, control_n=500,
        treatment_conversions=378, treatment_n=500
    )
    result = test.run()
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import betaln


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    test_type: str
    control_rate: float
    treatment_rate: float
    relative_lift: float          # (treatment - control) / control
    absolute_lift: float          # treatment - control
    p_value: float
    statistic: float
    ci_lower: float               # 95% CI on absolute lift
    ci_upper: float
    is_significant: bool
    alpha: float
    power_achieved: Optional[float] = None
    effect_size: Optional[float] = None
    sample_size_per_variant: Optional[int] = None
    notes: list[str] = field(default_factory=list)


@dataclass
class BayesianResult:
    control_rate: float
    treatment_rate: float
    relative_lift: float
    absolute_lift: float
    prob_treatment_wins: float    # P(treatment > control)
    expected_loss_control: float  # Expected loss if we keep control when treatment is better
    expected_loss_treatment: float
    ci_lower: float               # 95% credible interval on absolute lift
    ci_upper: float
    posterior_control_mean: float
    posterior_treatment_mean: float
    recommendation: str
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Frequentist Testing
# ---------------------------------------------------------------------------

class FrequentistTest:
    """
    Two-proportion z-test and chi-square test for conversion experiments.
    Also supports continuous metrics via Welch's t-test.

    Parameters
    ----------
    control_conversions : int
        Number of conversions (successes) in control.
    control_n : int
        Total observations in control.
    treatment_conversions : int
        Number of conversions (successes) in treatment.
    treatment_n : int
        Total observations in treatment.
    alpha : float
        Significance level. Default 0.05.
    alternative : str
        'two-sided', 'greater' (treatment > control), or 'less'.
    control_values : array-like, optional
        Raw continuous values for control (use instead of conversion counts).
    treatment_values : array-like, optional
        Raw continuous values for treatment.
    """

    def __init__(
        self,
        control_conversions: Optional[int] = None,
        control_n: Optional[int] = None,
        treatment_conversions: Optional[int] = None,
        treatment_n: Optional[int] = None,
        alpha: float = 0.05,
        alternative: Literal["two-sided", "greater", "less"] = "two-sided",
        control_values: Optional[np.ndarray] = None,
        treatment_values: Optional[np.ndarray] = None,
    ):
        self.alpha = alpha
        self.alternative = alternative

        # Conversion test inputs
        self.control_conversions = control_conversions
        self.control_n = control_n
        self.treatment_conversions = treatment_conversions
        self.treatment_n = treatment_n

        # Continuous test inputs
        self.control_values = np.asarray(control_values) if control_values is not None else None
        self.treatment_values = np.asarray(treatment_values) if treatment_values is not None else None

        self._validate()

    def _validate(self):
        has_counts = all(
            v is not None for v in [
                self.control_conversions, self.control_n,
                self.treatment_conversions, self.treatment_n
            ]
        )
        has_values = self.control_values is not None and self.treatment_values is not None

        if not has_counts and not has_values:
            raise ValueError(
                "Provide either (control_conversions, control_n, treatment_conversions, "
                "treatment_n) for conversion tests, or (control_values, treatment_values) "
                "for continuous metric tests."
            )

        if has_counts:
            if self.control_conversions > self.control_n:
                raise ValueError("control_conversions cannot exceed control_n")
            if self.treatment_conversions > self.treatment_n:
                raise ValueError("treatment_conversions cannot exceed treatment_n")
            if self.control_n < 1 or self.treatment_n < 1:
                raise ValueError("Sample sizes must be >= 1")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> TestResult:
        """Run the appropriate test and return a TestResult."""
        if self.control_values is not None:
            return self._run_ttest()
        return self._run_ztest()

    def run_chi_square(self) -> TestResult:
        """Run a chi-square test of independence."""
        if self.control_conversions is None:
            raise ValueError("Chi-square test requires conversion counts, not raw values.")

        control_no = self.control_n - self.control_conversions
        treatment_no = self.treatment_n - self.treatment_conversions

        contingency = np.array([
            [self.control_conversions, control_no],
            [self.treatment_conversions, treatment_no],
        ])

        chi2, p_value, _, _ = stats.chi2_contingency(contingency, correction=False)

        p_control = self.control_conversions / self.control_n
        p_treatment = self.treatment_conversions / self.treatment_n
        abs_lift = p_treatment - p_control
        rel_lift = abs_lift / p_control if p_control > 0 else float("inf")

        # 95% CI via normal approximation on the difference
        ci_lower, ci_upper = self._proportion_diff_ci(
            self.control_conversions, self.control_n,
            self.treatment_conversions, self.treatment_n,
        )

        # Cohen's h effect size
        h = 2 * np.arcsin(np.sqrt(p_treatment)) - 2 * np.arcsin(np.sqrt(p_control))

        return TestResult(
            test_type="chi-square",
            control_rate=p_control,
            treatment_rate=p_treatment,
            relative_lift=rel_lift,
            absolute_lift=abs_lift,
            p_value=p_value,
            statistic=chi2,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            is_significant=p_value < self.alpha,
            alpha=self.alpha,
            effect_size=abs(h),
        )

    def mde(
        self,
        base_rate: float,
        n: int,
        power: float = 0.80,
    ) -> float:
        """
        Minimum detectable effect (absolute) for a given sample size and power.
        Uses normal approximation.
        """
        z_alpha = stats.norm.ppf(1 - self.alpha / 2)
        z_beta = stats.norm.ppf(power)

        # Solve for delta: z_alpha * SE_null + z_beta * SE_alt = 0
        # Approximate by assuming SE_null ≈ SE_alt ≈ sqrt(2 * p * (1-p) / n)
        se = np.sqrt(2 * base_rate * (1 - base_rate) / n)
        mde = (z_alpha + z_beta) * se
        return mde

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_ztest(self) -> TestResult:
        """Two-proportion z-test."""
        p_c = self.control_conversions / self.control_n
        p_t = self.treatment_conversions / self.treatment_n

        # Pooled proportion under H0
        p_pool = (self.control_conversions + self.treatment_conversions) / (
            self.control_n + self.treatment_n
        )

        se = np.sqrt(p_pool * (1 - p_pool) * (1 / self.control_n + 1 / self.treatment_n))

        if se == 0:
            warnings.warn("Standard error is zero — identical proportions and pooled rate.")
            z_stat = 0.0
        else:
            z_stat = (p_t - p_c) / se

        if self.alternative == "two-sided":
            p_value = 2 * stats.norm.sf(abs(z_stat))
        elif self.alternative == "greater":
            p_value = stats.norm.sf(z_stat)
        else:
            p_value = stats.norm.cdf(z_stat)

        abs_lift = p_t - p_c
        rel_lift = abs_lift / p_c if p_c > 0 else float("inf")

        ci_lower, ci_upper = self._proportion_diff_ci(
            self.control_conversions, self.control_n,
            self.treatment_conversions, self.treatment_n,
        )

        # Cohen's h
        h = 2 * np.arcsin(np.sqrt(p_t)) - 2 * np.arcsin(np.sqrt(p_c))

        # Achieved power
        power = self._achieved_power(p_c, p_t)

        notes = []
        if min(self.control_n, self.treatment_n) < 30:
            notes.append("Small sample — normal approximation may be unreliable.")
        if p_pool < 0.05 or p_pool > 0.95:
            notes.append("Extreme proportion — consider exact test (Fisher's).")

        return TestResult(
            test_type="two-proportion z-test",
            control_rate=p_c,
            treatment_rate=p_t,
            relative_lift=rel_lift,
            absolute_lift=abs_lift,
            p_value=p_value,
            statistic=z_stat,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            is_significant=p_value < self.alpha,
            alpha=self.alpha,
            power_achieved=power,
            effect_size=abs(h),
            sample_size_per_variant=min(self.control_n, self.treatment_n),
            notes=notes,
        )

    def _run_ttest(self) -> TestResult:
        """Welch's t-test for continuous metrics."""
        c = self.control_values
        t = self.treatment_values

        statistic, p_value = stats.ttest_ind(t, c, equal_var=False, alternative=self.alternative)

        mean_c = np.mean(c)
        mean_t = np.mean(t)
        abs_lift = mean_t - mean_c
        rel_lift = abs_lift / mean_c if mean_c != 0 else float("inf")

        # 95% CI on mean difference via t-distribution
        se = np.sqrt(np.var(t, ddof=1) / len(t) + np.var(c, ddof=1) / len(c))
        df = len(c) + len(t) - 2  # approximate
        t_crit = stats.t.ppf(1 - self.alpha / 2, df=df)
        ci_lower = abs_lift - t_crit * se
        ci_upper = abs_lift + t_crit * se

        # Cohen's d
        pooled_std = np.sqrt(
            (np.var(c, ddof=1) * (len(c) - 1) + np.var(t, ddof=1) * (len(t) - 1))
            / (len(c) + len(t) - 2)
        )
        d = abs_lift / pooled_std if pooled_std > 0 else 0.0

        notes = []
        if min(len(c), len(t)) < 30:
            notes.append("Small sample — check normality assumption.")

        return TestResult(
            test_type="welch t-test",
            control_rate=mean_c,
            treatment_rate=mean_t,
            relative_lift=rel_lift,
            absolute_lift=abs_lift,
            p_value=p_value,
            statistic=statistic,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            is_significant=p_value < self.alpha,
            alpha=self.alpha,
            effect_size=abs(d),
            sample_size_per_variant=min(len(c), len(t)),
            notes=notes,
        )

    def _proportion_diff_ci(
        self,
        c_conv: int, c_n: int,
        t_conv: int, t_n: int,
    ) -> tuple[float, float]:
        """95% CI on (p_treatment - p_control) via normal approximation."""
        p_c = c_conv / c_n
        p_t = t_conv / t_n
        se = np.sqrt(p_c * (1 - p_c) / c_n + p_t * (1 - p_t) / t_n)
        z = stats.norm.ppf(1 - self.alpha / 2)
        diff = p_t - p_c
        return diff - z * se, diff + z * se

    def _achieved_power(self, p_c: float, p_t: float) -> float:
        """Post-hoc power given observed rates and sample sizes."""
        p_pool = (p_c * self.control_n + p_t * self.treatment_n) / (
            self.control_n + self.treatment_n
        )
        se_null = np.sqrt(p_pool * (1 - p_pool) * (1 / self.control_n + 1 / self.treatment_n))
        se_alt = np.sqrt(
            p_c * (1 - p_c) / self.control_n + p_t * (1 - p_t) / self.treatment_n
        )
        if se_null == 0 or se_alt == 0:
            return 0.0
        z_alpha = stats.norm.ppf(1 - self.alpha / 2)
        z = abs(p_t - p_c) / se_alt - z_alpha * se_null / se_alt
        return float(stats.norm.cdf(z))


# ---------------------------------------------------------------------------
# Bayesian Testing
# ---------------------------------------------------------------------------

class BayesianTest:
    """
    Bayesian A/B test using Beta-Binomial conjugate model.

    The prior Beta(alpha_prior, beta_prior) is updated with observed
    successes/failures to yield a Beta posterior. Probability to beat control
    and expected loss are computed via Monte Carlo sampling.

    Parameters
    ----------
    control_conversions : int
    control_n : int
    treatment_conversions : int
    treatment_n : int
    alpha_prior : float
        Prior Beta alpha parameter. Default 1 (uniform).
    beta_prior : float
        Prior Beta beta parameter. Default 1 (uniform).
    n_samples : int
        Monte Carlo samples for posterior inference.
    rope : float
        Region Of Practical Equivalence — lifts smaller than this are
        treated as practically zero. Default 0.0 (disabled).
    decision_threshold : float
        P(treatment > control) threshold for a "ship it" recommendation.
    """

    def __init__(
        self,
        control_conversions: int,
        control_n: int,
        treatment_conversions: int,
        treatment_n: int,
        alpha_prior: float = 1.0,
        beta_prior: float = 1.0,
        n_samples: int = 100_000,
        rope: float = 0.0,
        decision_threshold: float = 0.95,
    ):
        self.control_conversions = control_conversions
        self.control_n = control_n
        self.treatment_conversions = treatment_conversions
        self.treatment_n = treatment_n
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.n_samples = n_samples
        self.rope = rope
        self.decision_threshold = decision_threshold

        self._rng = np.random.default_rng(42)

        # Posterior parameters
        self.alpha_post_control = alpha_prior + control_conversions
        self.beta_post_control = beta_prior + (control_n - control_conversions)
        self.alpha_post_treatment = alpha_prior + treatment_conversions
        self.beta_post_treatment = beta_prior + (treatment_n - treatment_conversions)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> BayesianResult:
        """Sample posteriors and compute all inference quantities."""
        samples_c = self._rng.beta(self.alpha_post_control, self.beta_post_control, self.n_samples)
        samples_t = self._rng.beta(self.alpha_post_treatment, self.beta_post_treatment, self.n_samples)

        prob_win = float(np.mean(samples_t > samples_c))

        # Expected loss
        # Loss of choosing treatment when control is better
        loss_treatment = float(np.mean(np.maximum(samples_c - samples_t, 0)))
        # Loss of keeping control when treatment is better
        loss_control = float(np.mean(np.maximum(samples_t - samples_c, 0)))

        abs_diff = samples_t - samples_c
        ci_lower = float(np.percentile(abs_diff, 2.5))
        ci_upper = float(np.percentile(abs_diff, 97.5))

        p_c = self.alpha_post_control / (self.alpha_post_control + self.beta_post_control)
        p_t = self.alpha_post_treatment / (self.alpha_post_treatment + self.beta_post_treatment)
        abs_lift = p_t - p_c
        rel_lift = abs_lift / p_c if p_c > 0 else float("inf")

        recommendation = self._recommend(prob_win, loss_treatment, loss_control)

        notes = []
        total_data = self.control_n + self.treatment_n
        if total_data < 200:
            notes.append("Low data volume — posterior is prior-sensitive. Collect more data.")
        if self.alpha_prior == 1 and self.beta_prior == 1:
            notes.append("Using flat (uninformative) prior. Consider an informative prior from historical data.")

        return BayesianResult(
            control_rate=self.control_conversions / self.control_n,
            treatment_rate=self.treatment_conversions / self.treatment_n,
            relative_lift=rel_lift,
            absolute_lift=abs_lift,
            prob_treatment_wins=prob_win,
            expected_loss_control=loss_control,
            expected_loss_treatment=loss_treatment,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            posterior_control_mean=p_c,
            posterior_treatment_mean=p_t,
            recommendation=recommendation,
            notes=notes,
        )

    def get_posterior_samples(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (control_samples, treatment_samples) from posteriors."""
        samples_c = self._rng.beta(self.alpha_post_control, self.beta_post_control, self.n_samples)
        samples_t = self._rng.beta(self.alpha_post_treatment, self.beta_post_treatment, self.n_samples)
        return samples_c, samples_t

    def log_bayes_factor(self) -> float:
        """
        Log Bayes Factor comparing H1 (different rates) to H0 (same rate).
        Uses the Beta-Binomial marginal likelihood ratio.
        """
        # Log marginal likelihood under H0 (single pooled rate)
        total_conv = self.control_conversions + self.treatment_conversions
        total_n = self.control_n + self.treatment_n
        log_ml_h0 = (
            betaln(self.alpha_prior + total_conv, self.beta_prior + total_n - total_conv)
            - betaln(self.alpha_prior, self.beta_prior)
        )

        # Log marginal likelihood under H1 (independent rates)
        log_ml_h1 = (
            betaln(self.alpha_prior + self.control_conversions,
                   self.beta_prior + self.control_n - self.control_conversions)
            - betaln(self.alpha_prior, self.beta_prior)
            + betaln(self.alpha_prior + self.treatment_conversions,
                     self.beta_prior + self.treatment_n - self.treatment_conversions)
            - betaln(self.alpha_prior, self.beta_prior)
        )
        return log_ml_h1 - log_ml_h0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _recommend(self, prob_win: float, loss_t: float, loss_c: float) -> str:
        if prob_win >= self.decision_threshold:
            return f"Ship treatment — P(win)={prob_win:.1%}, expected loss if wrong={loss_t:.4f}"
        elif prob_win <= (1 - self.decision_threshold):
            return f"Keep control — P(treatment wins)={prob_win:.1%}, expected loss={loss_c:.4f}"
        else:
            return (
                f"Inconclusive — P(win)={prob_win:.1%}. "
                "Collect more data or accept the uncertainty."
            )


# ---------------------------------------------------------------------------
# Sample Size Calculator
# ---------------------------------------------------------------------------

class SampleSizeCalculator:
    """
    Required sample size per variant for a two-proportion z-test.

    Parameters
    ----------
    base_rate : float
        Baseline conversion rate (control).
    mde : float
        Minimum detectable effect, as absolute change. E.g. 0.02 means +2pp.
    alpha : float
        Type I error rate. Default 0.05.
    power : float
        1 - Type II error rate. Default 0.80.
    alternative : str
        'two-sided' or 'one-sided'. Default 'two-sided'.
    """

    def __init__(
        self,
        base_rate: float,
        mde: float,
        alpha: float = 0.05,
        power: float = 0.80,
        alternative: Literal["two-sided", "one-sided"] = "two-sided",
    ):
        if not 0 < base_rate < 1:
            raise ValueError("base_rate must be between 0 and 1 (exclusive).")
        if mde <= 0:
            raise ValueError("MDE must be positive.")
        if not 0 < alpha < 1 or not 0 < power < 1:
            raise ValueError("alpha and power must be in (0, 1).")

        self.base_rate = base_rate
        self.mde = mde
        self.alpha = alpha
        self.power = power
        self.alternative = alternative

    def per_variant(self) -> int:
        """Sample size per variant (rounded up)."""
        divisor = 2 if self.alternative == "two-sided" else 1
        z_alpha = stats.norm.ppf(1 - self.alpha / divisor)
        z_beta = stats.norm.ppf(self.power)

        p1 = self.base_rate
        p2 = self.base_rate + self.mde

        n = (
            (z_alpha * np.sqrt(2 * p1 * (1 - p1)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
            / self.mde ** 2
        )
        return int(np.ceil(n))

    def total(self) -> int:
        """Total sample size across both variants."""
        return self.per_variant() * 2

    def sensitivity_table(
        self,
        mde_range: Optional[list[float]] = None,
        power_range: Optional[list[float]] = None,
    ) -> pd.DataFrame:
        """
        Return a DataFrame showing sample size requirements across MDE and power values.
        Useful for planning experiments.
        """
        if mde_range is None:
            mde_range = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
        if power_range is None:
            power_range = [0.70, 0.80, 0.90]

        rows = []
        for m in mde_range:
            for p in power_range:
                calc = SampleSizeCalculator(
                    base_rate=self.base_rate,
                    mde=m,
                    alpha=self.alpha,
                    power=p,
                    alternative=self.alternative,
                )
                rows.append({
                    "mde_abs": m,
                    "mde_rel_pct": round(m / self.base_rate * 100, 1),
                    "power": p,
                    "n_per_variant": calc.per_variant(),
                    "n_total": calc.total(),
                    "weeks_at_1k_per_day": round(calc.total() / (1000 * 7), 1),
                })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class ABTestReport:
    """
    Wraps frequentist and/or Bayesian results into a structured summary dict
    suitable for logging, dashboards, or automated decision pipelines.

    Parameters
    ----------
    experiment_name : str
    frequentist_result : TestResult, optional
    bayesian_result : BayesianResult, optional
    business_metric : str
        Human-readable name of the metric being tested.
    minimum_practical_effect : float
        Smallest lift the business cares about (absolute). Used to flag
        statistically significant but practically negligible results.
    """

    def __init__(
        self,
        experiment_name: str,
        frequentist_result: Optional[TestResult] = None,
        bayesian_result: Optional[BayesianResult] = None,
        business_metric: str = "conversion rate",
        minimum_practical_effect: float = 0.0,
    ):
        self.experiment_name = experiment_name
        self.freq = frequentist_result
        self.bayes = bayesian_result
        self.business_metric = business_metric
        self.mpe = minimum_practical_effect

        if frequentist_result is None and bayesian_result is None:
            raise ValueError("At least one of frequentist_result or bayesian_result is required.")

    def generate(self) -> dict:
        """Return a flat summary dictionary."""
        summary: dict = {
            "experiment_name": self.experiment_name,
            "business_metric": self.business_metric,
        }

        if self.freq:
            summary.update({
                "freq_control_rate": round(self.freq.control_rate, 4),
                "freq_treatment_rate": round(self.freq.treatment_rate, 4),
                "freq_absolute_lift": round(self.freq.absolute_lift, 4),
                "freq_relative_lift_pct": round(self.freq.relative_lift * 100, 2),
                "freq_p_value": round(self.freq.p_value, 4),
                "freq_ci_lower": round(self.freq.ci_lower, 4),
                "freq_ci_upper": round(self.freq.ci_upper, 4),
                "freq_is_significant": self.freq.is_significant,
                "freq_effect_size": round(self.freq.effect_size, 4) if self.freq.effect_size else None,
            })

        if self.bayes:
            summary.update({
                "bayes_prob_treatment_wins": round(self.bayes.prob_treatment_wins, 4),
                "bayes_expected_loss_control": round(self.bayes.expected_loss_control, 6),
                "bayes_expected_loss_treatment": round(self.bayes.expected_loss_treatment, 6),
                "bayes_ci_lower": round(self.bayes.ci_lower, 4),
                "bayes_ci_upper": round(self.bayes.ci_upper, 4),
                "bayes_recommendation": self.bayes.recommendation,
            })

        summary["verdict"] = self._verdict()
        summary["recommendation"] = self._recommendation()
        return summary

    def _verdict(self) -> str:
        signals = []
        if self.freq:
            if self.freq.is_significant:
                practical = abs(self.freq.absolute_lift) >= self.mpe if self.mpe > 0 else True
                signals.append("significant" if practical else "significant_but_trivial")
            else:
                signals.append("not_significant")
        if self.bayes:
            if self.bayes.prob_treatment_wins >= 0.95:
                signals.append("bayesian_win")
            elif self.bayes.prob_treatment_wins <= 0.05:
                signals.append("bayesian_loss")
            else:
                signals.append("bayesian_inconclusive")

        if not signals:
            return "unknown"
        # Both agree treatment wins
        if set(signals) <= {"significant", "bayesian_win"}:
            return "SHIP"
        # Both say not significant or treatment loses
        if set(signals) <= {"not_significant", "bayesian_inconclusive", "bayesian_loss"}:
            return "HOLD"
        # Statistical significance but practically meaningless
        if "significant_but_trivial" in signals:
            return "TRIVIAL"
        return "MIXED"

    def _recommendation(self) -> str:
        v = self._verdict()
        recs = {
            "SHIP": "Ship treatment variant. Both statistical and practical significance confirmed.",
            "HOLD": "Do not ship. No evidence of meaningful improvement.",
            "TRIVIAL": (
                f"Statistically significant but absolute lift ({self.freq.absolute_lift:.4f}) "
                f"is below the practical threshold ({self.mpe}). Business decision required."
            ),
            "MIXED": (
                "Frequentist and Bayesian results disagree. "
                "Collect more data or escalate to senior analyst."
            ),
            "unknown": "Insufficient evidence to make a recommendation.",
        }
        return recs.get(v, "Review results manually.")

    def print_summary(self):
        """Pretty-print the report to stdout."""
        d = self.generate()
        width = 60
        print("=" * width)
        print(f"  A/B TEST REPORT: {d['experiment_name']}")
        print(f"  Metric: {d['business_metric']}")
        print("=" * width)

        if self.freq:
            print("\n── FREQUENTIST ──────────────────────────────────")
            print(f"  Control rate  : {d['freq_control_rate']:.4f} ({d['freq_control_rate']*100:.2f}%)")
            print(f"  Treatment rate: {d['freq_treatment_rate']:.4f} ({d['freq_treatment_rate']*100:.2f}%)")
            print(f"  Abs lift      : {d['freq_absolute_lift']:+.4f} ({d['freq_relative_lift_pct']:+.2f}%)")
            print(f"  95% CI        : [{d['freq_ci_lower']:.4f}, {d['freq_ci_upper']:.4f}]")
            print(f"  p-value       : {d['freq_p_value']:.4f}")
            sig = "✅ SIGNIFICANT" if d['freq_is_significant'] else "❌ NOT SIGNIFICANT"
            print(f"  Result        : {sig} (α={self.freq.alpha})")

        if self.bayes:
            print("\n── BAYESIAN ─────────────────────────────────────")
            print(f"  P(treatment wins)   : {d['bayes_prob_treatment_wins']:.4f} ({d['bayes_prob_treatment_wins']*100:.1f}%)")
            print(f"  Expected loss (ctrl): {d['bayes_expected_loss_control']:.6f}")
            print(f"  Expected loss (trt) : {d['bayes_expected_loss_treatment']:.6f}")
            print(f"  95% Credible int.   : [{d['bayes_ci_lower']:.4f}, {d['bayes_ci_upper']:.4f}]")
            print(f"  Recommendation      : {d['bayes_recommendation']}")

        print(f"\n── VERDICT: {d['verdict']} ─────────────────────────────")
        print(f"  {d['recommendation']}")
        print("=" * width)
