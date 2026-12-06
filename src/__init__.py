"""
ab-testing-framework — statistical A/B testing utilities.

Two engines:
  ab_test_engine  — fast conjugate / Monte Carlo (no heavy deps)
  pymc_engine     — full PyMC 5.x NUTS sampler (requires pymc, arviz)
"""

from .ab_test_engine import (
    BayesianTest,
    SampleSizeCalculator,
    TestResult,
    run_from_dataframe,
    select_model,
    trim_outliers,
)

__all__ = [
    "BayesianTest",
    "SampleSizeCalculator",
    "TestResult",
    "run_from_dataframe",
    "select_model",
    "trim_outliers",
]
