"""
PyMC Bayesian A/B Test Engine

Full probabilistic models using PyMC 5.x + NUTS sampler.
This is the approach that couldn't be used at Entain due to policy restrictions
on installing conda/PyMC in the corporate environment — now implemented properly.

Two model families:

1. CONVERSION (binary 0/1 data)
   - Beta-Binomial hierarchical model
   - Priors: HalfNormal on alpha/beta hyperparameters
   - Likelihood: Bernoulli observations
   - Inference on theta_a, theta_b (conversion rates)

2. REVENUE (continuous data)
   - Model selected automatically from data shape:
       normal     → pm.Normal likelihood
       student-t  → pm.StudentT likelihood (robust to outliers)
       log-normal → pm.Lognormal likelihood (right-skewed revenue)
       skew-normal → pm.SkewNormal likelihood
   - Priors: weakly informative (Normal on mu, Exponential on sigma)
   - Deterministic nodes for lift and effect size

Both models compute:
   - P(B > A) from posterior samples
   - 95% HDI on lift
   - ROPE probability
   - Expected loss
   - ArviZ trace with full diagnostics (R-hat, ESS, divergences)

Usage:
    from src.pymc_engine import PyMCTest

    result, trace = PyMCTest(
        data_a=control_values,
        data_b=variant_values,
        metric_type='revenue',
        group_a='def',
        group_b='var'
    ).run()

    print(result.decision)
    result.plot_trace()       # ArviZ trace plot
    result.plot_posterior()   # Posterior distributions + lift
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PyMCResult:
    group_a: str
    group_b: str
    metric_type: str          # 'conversion' or 'revenue'
    model_used: str           # e.g. 'log-normal', 'student-t', 'beta-binomial'
    mean_a: float
    mean_b: float
    absolute_lift: float
    relative_lift_pct: float
    prob_b_beats_a: float     # P(B > A) from posterior
    hdi_lower: float          # 2.5th percentile of lift posterior (95% HDI)
    hdi_upper: float          # 97.5th percentile
    prob_rope: float          # P(|B - A| < rope_threshold)
    expected_loss_a: float
    expected_loss_b: float
    r_hat_max: float          # Max R-hat across parameters (< 1.01 = converged)
    ess_min: int              # Min effective sample size (> 400 = reliable)
    n_divergences: int        # NUTS divergences (0 = healthy)
    decision: str
    trace: object = field(default=None, repr=False)   # az.InferenceData
    n_a: Optional[int] = None
    n_b: Optional[int] = None
    notes: list[str] = field(default_factory=list)

    def plot_posterior(self, figsize=(14, 5)):
        """
        Plot posterior distributions for both groups and the lift distribution.
        """
        if self.trace is None:
            print("No trace available.")
            return

        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(1, 2, figure=fig)

        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])

        posterior = self.trace.posterior

        # Get the right variable names depending on model
        if self.metric_type == 'conversion':
            key_a, key_b = 'theta_a', 'theta_b'
        else:
            key_a, key_b = 'mu_a', 'mu_b'

        samples_a = posterior[key_a].values.flatten()
        samples_b = posterior[key_b].values.flatten()
        lift_samples = posterior['lift'].values.flatten()

        # Posterior distributions
        ax1.hist(samples_a, bins=100, alpha=0.5, density=True,
                 color='steelblue', label=f'{self.group_a} (control)')
        ax1.hist(samples_b, bins=100, alpha=0.5, density=True,
                 color='darkorange', label=f'{self.group_b} (variant)')
        ax1.axvline(samples_a.mean(), color='steelblue', linestyle='--', alpha=0.8)
        ax1.axvline(samples_b.mean(), color='darkorange', linestyle='--', alpha=0.8)
        ax1.set_title(f'Posterior Distributions ({self.model_used})')
        ax1.set_xlabel(self.metric_type)
        ax1.legend()

        # Lift distribution
        ax2.hist(lift_samples, bins=100, alpha=0.7, density=True,
                 color='mediumseagreen', label='Lift posterior')
        ax2.axvline(0, color='red', linestyle='--', alpha=0.8, label='No effect')
        ax2.axvline(lift_samples.mean(), color='black', linestyle='-',
                    alpha=0.9, label=f'Mean lift: {lift_samples.mean():.4f}')
        ax2.axvspan(self.hdi_lower, self.hdi_upper, alpha=0.15,
                    color='green', label='95% HDI')
        ax2.set_title(f'Lift: {self.group_b} − {self.group_a}  |  P(B>A)={self.prob_b_beats_a:.3f}')
        ax2.set_xlabel('Lift')
        ax2.legend()

        plt.suptitle(
            f'{self.group_b} vs {self.group_a}  ·  {self.decision[:60]}',
            fontsize=10, y=1.01
        )
        plt.tight_layout()
        return fig

    def plot_trace(self):
        """Full ArviZ trace plot with R-hat and ESS diagnostics."""
        if self.trace is None:
            print("No trace available.")
            return
        if self.metric_type == 'conversion':
            var_names = ['theta_a', 'theta_b', 'lift']
        else:
            var_names = ['mu_a', 'mu_b', 'lift']
        return az.plot_trace(self.trace, var_names=var_names, combined=False)

    def summary(self) -> pd.DataFrame:
        """ArviZ summary table with R-hat and ESS for all parameters."""
        if self.trace is None:
            return pd.DataFrame()
        return az.summary(self.trace)


# ---------------------------------------------------------------------------
# Model selection (same logic as your existing engine)
# ---------------------------------------------------------------------------

def select_model(data: np.ndarray) -> str:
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
# Outlier trimming
# ---------------------------------------------------------------------------

def trim_outliers(arr: np.ndarray, pct: float = 0.1) -> tuple[np.ndarray, int]:
    if pct <= 0 or len(arr) < 10:
        return arr, 0
    lower = np.percentile(arr, pct)
    upper = np.percentile(arr, 100 - pct)
    mask = (arr >= lower) & (arr <= upper)
    return arr[mask], int((~mask).sum())


# ---------------------------------------------------------------------------
# PyMC model builders
# ---------------------------------------------------------------------------

def _build_conversion_model(data_a: np.ndarray, data_b: np.ndarray) -> pm.Model:
    """
    Hierarchical Beta-Binomial model for binary conversion data.

    Priors:
        alpha, beta ~ HalfNormal(sigma=10)   — hyperpriors on Beta shape
        theta_a ~ Beta(alpha_a, beta_a)       — conversion rate group A
        theta_b ~ Beta(alpha_b, beta_b)       — conversion rate group B

    Likelihood:
        obs_a ~ Bernoulli(theta_a)
        obs_b ~ Bernoulli(theta_b)

    Deterministics:
        lift        = theta_b - theta_a
        effect_size = lift / pooled_std
    """
    pooled_std = float(np.std(np.concatenate([data_a, data_b]))) + 1e-8

    with pm.Model() as model:
        # Hyperpriors
        alpha_a = pm.HalfNormal('alpha_a', sigma=10)
        beta_a  = pm.HalfNormal('beta_a',  sigma=10)
        alpha_b = pm.HalfNormal('alpha_b', sigma=10)
        beta_b  = pm.HalfNormal('beta_b',  sigma=10)

        # Conversion rate posteriors
        theta_a = pm.Beta('theta_a', alpha=alpha_a, beta=beta_a)
        theta_b = pm.Beta('theta_b', alpha=alpha_b, beta=beta_b)

        # Likelihood
        pm.Bernoulli('obs_a', p=theta_a, observed=data_a)
        pm.Bernoulli('obs_b', p=theta_b, observed=data_b)

        # Derived quantities
        pm.Deterministic('lift', theta_b - theta_a)
        pm.Deterministic('effect_size', (theta_b - theta_a) / pooled_std)

    return model


def _build_revenue_model(
    data_a: np.ndarray,
    data_b: np.ndarray,
    model_name: str,
) -> pm.Model:
    """
    Continuous revenue model with distribution selected from data shape.

    Priors (weakly informative):
        mu    ~ Normal(mu=data_mean, sigma=data_std * 2)
        sigma ~ Exponential(lam=1/data_std)

    Model variants:
        normal     → pm.Normal likelihood
        student-t  → pm.StudentT with nu ~ Gamma(2, 0.1)  [robust]
        log-normal → pm.Lognormal on log-transformed data
        skew-normal → pm.SkewNormal with alpha ~ Normal(0, 1)
    """
    all_data = np.concatenate([data_a, data_b])
    pooled_std = float(np.std(all_data)) + 1e-8
    pooled_mean = float(np.mean(all_data))

    with pm.Model() as model:

        if model_name == 'normal':
            mu_a    = pm.Normal('mu_a',    mu=pooled_mean, sigma=pooled_std * 2)
            sigma_a = pm.Exponential('sigma_a', lam=1.0 / pooled_std)
            mu_b    = pm.Normal('mu_b',    mu=pooled_mean, sigma=pooled_std * 2)
            sigma_b = pm.Exponential('sigma_b', lam=1.0 / pooled_std)
            pm.Normal('obs_a', mu=mu_a, sigma=sigma_a, observed=data_a)
            pm.Normal('obs_b', mu=mu_b, sigma=sigma_b, observed=data_b)

        elif model_name == 'student-t':
            # nu controls tail weight; Gamma(2, 0.1) puts mass on 2–30 df
            nu      = pm.Gamma('nu', alpha=2, beta=0.1)
            mu_a    = pm.Normal('mu_a',    mu=pooled_mean, sigma=pooled_std * 2)
            sigma_a = pm.Exponential('sigma_a', lam=1.0 / pooled_std)
            mu_b    = pm.Normal('mu_b',    mu=pooled_mean, sigma=pooled_std * 2)
            sigma_b = pm.Exponential('sigma_b', lam=1.0 / pooled_std)
            pm.StudentT('obs_a', nu=nu, mu=mu_a, sigma=sigma_a, observed=data_a)
            pm.StudentT('obs_b', nu=nu, mu=mu_b, sigma=sigma_b, observed=data_b)

        elif model_name == 'log-normal':
            # Work in log-space
            log_a = np.log(data_a[data_a > 0])
            log_b = np.log(data_b[data_b > 0])
            log_mean = float(np.mean(np.concatenate([log_a, log_b])))
            log_std  = float(np.std(np.concatenate([log_a, log_b]))) + 1e-8
            mu_a    = pm.Normal('mu_a',    mu=log_mean, sigma=log_std * 2)
            sigma_a = pm.Exponential('sigma_a', lam=1.0 / log_std)
            mu_b    = pm.Normal('mu_b',    mu=log_mean, sigma=log_std * 2)
            sigma_b = pm.Exponential('sigma_b', lam=1.0 / log_std)
            pm.Lognormal('obs_a', mu=mu_a, sigma=sigma_a, observed=data_a[data_a > 0])
            pm.Lognormal('obs_b', mu=mu_b, sigma=sigma_b, observed=data_b[data_b > 0])

        elif model_name == 'skew-normal':
            alpha_sk = pm.Normal('alpha_sk', mu=0, sigma=1)   # skewness parameter
            mu_a    = pm.Normal('mu_a',    mu=pooled_mean, sigma=pooled_std * 2)
            sigma_a = pm.Exponential('sigma_a', lam=1.0 / pooled_std)
            mu_b    = pm.Normal('mu_b',    mu=pooled_mean, sigma=pooled_std * 2)
            sigma_b = pm.Exponential('sigma_b', lam=1.0 / pooled_std)
            pm.SkewNormal('obs_a', mu=mu_a, sigma=sigma_a, alpha=alpha_sk, observed=data_a)
            pm.SkewNormal('obs_b', mu=mu_b, sigma=sigma_b, alpha=alpha_sk, observed=data_b)

        else:
            raise ValueError(f"Unknown model: {model_name}")

        pm.Deterministic('lift', model['mu_b'] - model['mu_a'])
        pm.Deterministic('effect_size', (model['mu_b'] - model['mu_a']) / pooled_std)

    return model


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class PyMCTest:
    """
    Full Bayesian A/B test using PyMC 5.x NUTS sampler.

    Compared to the conjugate/Monte Carlo approach in ab_test_engine.py,
    this gives you:
    - Proper posterior inference (not approximations)
    - Hierarchical priors
    - Full diagnostics: R-hat, ESS, divergences
    - ArviZ integration for trace plots, forest plots, pair plots
    - Robust Student-t model for heavy-tailed revenue data
    - Skew-normal for asymmetric distributions

    Parameters
    ----------
    data_a : array-like — raw observations for control group
    data_b : array-like — raw observations for variant group
    metric_type : 'conversion' (binary 0/1) or 'revenue' (continuous)
    group_a : label for control, default 'def'
    group_b : label for variant, default 'var'
    rope_threshold : practical equivalence range, default 0.01
    outlier_pct : tail trim % for revenue data, default 0.1
    draws : NUTS posterior draws per chain, default 2000
    tune : NUTS tuning steps, default 1000
    chains : number of MCMC chains, default 4
    target_accept : NUTS target acceptance rate, default 0.95
    """

    def __init__(
        self,
        data_a,
        data_b,
        metric_type: Literal['conversion', 'revenue'] = 'conversion',
        group_a: str = 'def',
        group_b: str = 'var',
        rope_threshold: float = 0.01,
        outlier_pct: float = 0.1,
        draws: int = 2000,
        tune: int = 1000,
        chains: int = 4,
        target_accept: float = 0.95,
    ):
        self.data_a_raw = np.asarray(data_a, dtype=float)
        self.data_b_raw = np.asarray(data_b, dtype=float)
        self.metric_type = metric_type
        self.group_a = group_a
        self.group_b = group_b
        self.rope_threshold = rope_threshold
        self.outlier_pct = outlier_pct
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.target_accept = target_accept

    def run(self) -> tuple[PyMCResult, az.InferenceData]:
        """
        Build model, sample with NUTS, compute inference quantities.
        Returns (PyMCResult, az.InferenceData).
        """
        # Prep data
        if self.metric_type == 'revenue':
            data_a, removed_a = trim_outliers(self.data_a_raw, self.outlier_pct)
            data_b, removed_b = trim_outliers(self.data_b_raw, self.outlier_pct)
            model_name = select_model(np.concatenate([data_a, data_b]))
            pymc_model = _build_revenue_model(data_a, data_b, model_name)
        else:
            data_a, data_b = self.data_a_raw, self.data_b_raw
            removed_a = removed_b = 0
            model_name = 'beta-binomial'
            pymc_model = _build_conversion_model(data_a, data_b)

        # Sample
        with pymc_model:
            trace = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                target_accept=self.target_accept,
                return_inferencedata=True,
                progressbar=True,
            )

        # Extract posterior samples for lift
        lift_samples = trace.posterior['lift'].values.flatten()

        # Inference quantities
        prob_b_wins   = float(np.mean(lift_samples > 0))
        prob_rope     = float(np.mean(np.abs(lift_samples) < self.rope_threshold))
        hdi           = az.hdi(trace, var_names=['lift'], hdi_prob=0.95)
        hdi_lower     = float(hdi['lift'].values[0])
        hdi_upper     = float(hdi['lift'].values[1])
        expected_loss_a = float(np.mean(np.maximum(0, lift_samples)))   # loss if we keep A
        expected_loss_b = float(np.mean(np.maximum(0, -lift_samples)))  # loss if we ship B

        # Diagnostics
        summary_df    = az.summary(trace, var_names=['lift'])
        r_hat_max     = float(az.rhat(trace).max().to_array().max())
        ess_min       = int(az.ess(trace).min().to_array().min())
        n_divergences = int(trace.sample_stats['diverging'].values.sum())

        # Group means from posterior
        posterior = trace.posterior
        if self.metric_type == 'conversion':
            mean_a = float(posterior['theta_a'].values.mean())
            mean_b = float(posterior['theta_b'].values.mean())
        else:
            mean_a = float(posterior['mu_a'].values.mean())
            mean_b = float(posterior['mu_b'].values.mean())

        abs_lift  = mean_b - mean_a
        rel_lift  = (abs_lift / mean_a * 100) if mean_a != 0 else float('inf')

        # Decision
        decision = self._decide(prob_b_wins, prob_rope, abs_lift, hdi_lower, hdi_upper)

        # Convergence notes
        notes = []
        if removed_a > 0 or removed_b > 0:
            notes.append(f"Outliers removed — {self.group_a}: {removed_a}, {self.group_b}: {removed_b}.")
        if r_hat_max > 1.01:
            notes.append(f"⚠ R-hat={r_hat_max:.3f} > 1.01 — chains may not have converged. Run more tuning steps.")
        if ess_min < 400:
            notes.append(f"⚠ ESS={ess_min} < 400 — increase draws for reliable estimates.")
        if n_divergences > 0:
            notes.append(f"⚠ {n_divergences} divergences — consider increasing target_accept or reparameterising.")
        else:
            notes.append(f"✅ Sampling healthy — R-hat={r_hat_max:.3f}, ESS={ess_min}, divergences={n_divergences}.")

        result = PyMCResult(
            group_a=self.group_a,
            group_b=self.group_b,
            metric_type=self.metric_type,
            model_used=model_name,
            mean_a=mean_a,
            mean_b=mean_b,
            absolute_lift=abs_lift,
            relative_lift_pct=rel_lift,
            prob_b_beats_a=prob_b_wins,
            hdi_lower=hdi_lower,
            hdi_upper=hdi_upper,
            prob_rope=prob_rope,
            expected_loss_a=expected_loss_a,
            expected_loss_b=expected_loss_b,
            r_hat_max=r_hat_max,
            ess_min=ess_min,
            n_divergences=n_divergences,
            decision=decision,
            trace=trace,
            n_a=len(data_a),
            n_b=len(data_b),
            notes=notes,
        )

        return result, trace

    def _decide(
        self,
        prob_b_wins: float,
        prob_rope: float,
        abs_lift: float,
        hdi_lower: float,
        hdi_upper: float,
    ) -> str:
        if prob_rope > 0.8:
            return (
                f"✅ Practically equivalent — P(ROPE)={prob_rope:.2f}. "
                f"The lift ({abs_lift:+.4f}) is within practical equivalence range."
            )
        elif prob_b_wins >= 0.95:
            return (
                f"🚀 Ship {self.group_b} — P(B>A)={prob_b_wins:.2f}, "
                f"lift={abs_lift:+.4f} ({self.relative_lift_str(abs_lift)}), "
                f"95% HDI [{hdi_lower:.4f}, {hdi_upper:.4f}]."
            )
        elif prob_b_wins <= 0.05:
            return (
                f"🔻 Keep {self.group_a} — {self.group_b} is worse. "
                f"P(B>A)={prob_b_wins:.2f}, lift={abs_lift:+.4f}."
            )
        else:
            return (
                f"❓ Inconclusive — P(B>A)={prob_b_wins:.2f}, ROPE={prob_rope:.2f}. "
                f"95% HDI [{hdi_lower:.4f}, {hdi_upper:.4f}]. Collect more data."
            )

    def relative_lift_str(self, abs_lift: float) -> str:
        # Need mean_a to compute relative — approximate from raw data
        mean_a = float(np.mean(self.data_a_raw))
        if mean_a == 0:
            return "N/A"
        return f"{abs_lift / mean_a * 100:+.1f}%"


# ---------------------------------------------------------------------------
# Convenience: run from DataFrame (same interface as ab_test_engine)
# ---------------------------------------------------------------------------

def run_pymc_from_dataframe(
    df: pd.DataFrame,
    metric: Literal['conversion', 'revenue'] = 'conversion',
    group_col: str = 'group',
    control_name: str = 'def',
    rope_threshold: float = 0.01,
    outlier_pct: float = 0.1,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.95,
) -> list[tuple[PyMCResult, az.InferenceData]]:
    """
    Run PyMC Bayesian test for all group pairs in a DataFrame.

    control_name sets which group appears as 'A' in each pair.
    Other groups are tested against it.

    Returns list of (PyMCResult, trace) tuples.
    """
    from itertools import combinations

    if metric not in df.columns:
        raise ValueError(f"Column '{metric}' not found.")

    df = df.copy()
    df[metric] = pd.to_numeric(df[metric], errors='coerce')
    df = df[df[metric].notna()]

    groups = sorted(df[group_col].unique().tolist())
    results = []

    # Put control_name first in each pair
    pairs = []
    for g in groups:
        if g != control_name:
            pairs.append((control_name, g))
    # If control not found, fall back to all combinations
    if not pairs:
        pairs = list(combinations(groups, 2))

    for a, b in pairs:
        data_a = df[df[group_col] == a][metric].values
        data_b = df[df[group_col] == b][metric].values

        test = PyMCTest(
            data_a=data_a,
            data_b=data_b,
            metric_type=metric,
            group_a=a,
            group_b=b,
            rope_threshold=rope_threshold,
            outlier_pct=outlier_pct,
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
        )
        result, trace = test.run()
        results.append((result, trace))

    return results
