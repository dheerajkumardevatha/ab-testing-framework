# ab-testing-framework

Over five years at Entain I ran 587 A/B test campaigns across BetMGM, Ladbrokes, Coral, and bwin. The cumulative revenue uplift was approximately £35M.

That number sounds clean. The process behind it wasn't. We ran tests where the metric was binary (did the user deposit?), tests where it was continuous and right-skewed (how much did they deposit?), tests with three or four variants, tests that ran for two days and tests that ran for eight weeks. The statistical approach that worked for a login button test didn't work for a revenue-per-session test on a dataset where 40% of values were zero and the top 0.1% were ten times the median.

This repo is the engine we built to handle that. Two implementations — fast conjugate/Monte Carlo for daily use, full PyMC NUTS sampler for final decisions and complex distributions.

---

## Two engines

| | Conjugate / Monte Carlo | PyMC NUTS |
|---|---|---|
| Speed | ~1 second | ~30–60 seconds |
| Use when | Quick read, large n, known distribution | Small n, final decision, revenue data |
| File | `src/ab_test_engine.py` | `src/pymc_engine.py` |
| App | `app.py` (Streamlit) | Tab 2 in same app |

The conjugate engine was used in production at Entain. The PyMC approach was what we wanted — it was blocked by policy on installing conda in the shared environment. Both are here now.

---

## How the revenue model works

Betting revenue distributions are not normal. They're right-skewed (most sessions generate nothing, a few generate a lot), zero-inflated, and have occasional genuine outliers — a £50,000 session is real data, not a data error.

Assuming normality on this data overstates variance and understates the significance of real effects. The engine auto-selects the posterior model based on the shape of the combined distribution:

| Data shape | Model used |
|---|---|
| Negative values, low skew | Normal |
| Negative values, high kurtosis | Student-t |
| Skew > 1 (right-skewed) | Log-normal |
| Moderate skew, positive only | Skew-normal |
| Heavy tails (kurtosis > 4) | Student-t |

---

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV with two columns:

```
group,conversion    # for binary tests (0/1)
group,revenue       # for revenue tests (continuous)
```

Group labels are `def` (default/control) and `var` (variant). Multi-variant (A/B/n) works automatically.

---

## ROPE — why we use it

Standard Bayesian testing tells you P(B > A). That's useful but incomplete. If you have 500,000 users in a test, you have enough power to detect a 0.001pp lift as "statistically credible" — but that lift is commercially worthless.

ROPE (Region of Practical Equivalence) adds a second condition: P(|B - A| < threshold) > 0.8 means the two variants are practically the same, regardless of the direction the posterior leans. Default threshold is 1% of the metric value. It's adjustable in the sidebar.

---

## Notebooks

Four separate approaches, same dataset:

| Notebook | Approach | When to use |
|---|---|---|
| `01_frequentist_analysis.ipynb` | z-test, p-value, CI | Regulated context, stakeholders want p-values |
| `02_bayesian_conjugate.ipynb` | Beta-Binomial conjugate | Fast binary tests, prior sensitivity analysis |
| `03_entain_revenue_analysis.ipynb` | Auto model selection + ROPE | Revenue metrics, real gaming data distributions |
| `04_pymc_full_posterior.ipynb` | NUTS + ArviZ diagnostics | Final decisions, small n, full uncertainty quantification |

---

## Sample size planning

```python
from src.ab_test_engine import SampleSizeCalculator

calc = SampleSizeCalculator(base_rate=0.05, mde=0.005, alpha=0.05, power=0.80)
print(calc.per_variant())        # required n per variant
print(calc.sensitivity_table())  # MDE × power grid
```

---

## Stack
Python · PyMC 5.x · ArviZ · NumPy · SciPy · pandas · Streamlit · matplotlib
