"""
ab-testing-framework — statistical A/B testing utilities.
"""

from .ab_test_engine import (
    FrequentistTest,
    BayesianTest,
    SampleSizeCalculator,
    ABTestReport,
    TestResult,
    BayesianResult,
)
from .data_simulator import (
    simulate_conversion_test,
    simulate_revenue_test,
    simulate_login_success_rate,
    simulate_deposit_funnel,
    simulate_cta_button_test,
)

__all__ = [
    "FrequentistTest",
    "BayesianTest",
    "SampleSizeCalculator",
    "ABTestReport",
    "TestResult",
    "BayesianResult",
    "simulate_conversion_test",
    "simulate_revenue_test",
    "simulate_login_success_rate",
    "simulate_deposit_funnel",
    "simulate_cta_button_test",
]
