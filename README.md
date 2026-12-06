# ab-testing-framework

Bayesian A/B/n testing engine built from running 587 campaigns across BetMGM, Ladbrokes, Coral, and bwin.

Two engines — same interface, different depth:

| Engine | Speed | Inference | Use when |
|--------|-------|-----------|----------|
| **Conjugate / Monte Carlo** (`ab_test_engine.py`) | ~1s | Approximate | Quick decisions, large n, daily use |
| **PyMC NUTS** (`pymc_engine.py`) | ~30–60s | Full posterior | Small n, complex distributions, final decisions |

The conjugate engine was used in production at Entain. The PyMC engine is what we wanted to use — it was blocked by corporate policy on installing conda packages in the shared environment. Now both are here.

---

## Quick start

```bash
# Option 1: conda (recommended for PyMC)
conda env create -f environment.yml
conda activate ab-testing
streamlit run app.py

# Option 2: pip + Python 3.11+
pip install -r requirements.txt
streamlit run app.py
```

---

## Input format

Upload a CSV with two columns:

**Conversion test** (binary 0/1):
```
group,conversion
def,0
def,1
var,1
var,1
```

**Revenue test** (continuous):
```
group,revenue
def,12.50
def,0.00
var,18.75
```

Group labels are `def` (default/control) and `var` (variant). Multi-variant (A/B/n) works automatically — all pairs tested.

---

## How the model is chosen

For revenue data, model is selected from the combined distribution shape:

| Condition | Model |
|-----------|-------|
| Negative values, low skew | Normal |
| Negative values, high kurtosis | Student-t |
| Skew > 1 | Skew-normal |
| Skew 0.5–1 | Log-normal |
| Kurtosis > 4 | Student-t |
| Otherwise | Normal |

Conversion data always uses Beta-Binomial (conjugate) or Beta/Bernoulli (PyMC).

---

## PyMC models

**Conversion:**
```python
alpha_a ~ HalfNormal(sigma=10)    # hyperpriors on Beta shape
beta_a  ~ HalfNormal(sigma=10)
theta_a ~ Beta(alpha_a, beta_a)   # conversion rate
obs_a   ~ Bernoulli(theta_a)      # data likelihood

lift         = theta_b - theta_a  # Deterministic
effect_size  = lift / pooled_std
```

**Revenue (normal example):**
```python
mu_a    ~ Normal(mu=data_mean, sigma=data_std*2)   # weakly informative
sigma_a ~ Exponential(lam=1/data_std)
obs_a   ~ Normal(mu_a, sigma_a)

lift         = mu_b - mu_a        # Deterministic
effect_size  = lift / pooled_std
```

Sampling: NUTS with `target_accept=0.95`, 4 chains, 2000 draws, 1000 tuning steps.

---

## Decisions

| P(B > A) | P(ROPE) | Decision |
|----------|---------|----------|
| ≥ 0.95 | < 0.8 | 🚀 Ship variant |
| ≤ 0.05 | < 0.8 | 🔻 Keep control |
| Any | ≥ 0.8 | ✅ Practically equivalent |
| 0.05–0.95 | < 0.8 | ❓ Collect more data |

ROPE threshold default = 0.01. Adjustable in sidebar.

---

## Diagnostics (PyMC only)

After sampling, check:
- **R-hat < 1.01** — chains converged
- **ESS > 400** — enough effective samples
- **Divergences = 0** — NUTS explored the posterior cleanly

If any check fails, the result flags it automatically.

---

## Use from Python directly

**Fast engine:**
```python
from src.ab_test_engine import BayesianTest, run_from_dataframe

# Single test
result = BayesianTest(
    control={'group': 'def', 'conversions': 342, 'n': 500},
    variant={'group': 'var', 'conversions': 378, 'n': 500}
).run()
print(result.decision)

# From DataFrame
results = run_from_dataframe(df, metric='revenue')
```

**PyMC engine:**
```python
from src.pymc_engine import PyMCTest, run_pymc_from_dataframe

result, trace = PyMCTest(
    data_a=control_values,
    data_b=variant_values,
    metric_type='revenue',
).run()

result.plot_posterior()   # posterior + lift distribution
result.plot_trace()       # ArviZ trace plot
print(result.summary())   # R-hat, ESS per parameter
print(result.decision)
```

---

## Sample size planning

```python
from src.ab_test_engine import SampleSizeCalculator

calc = SampleSizeCalculator(base_rate=0.05, mde=0.005, alpha=0.05, power=0.80)
print(calc.per_variant())       # n per variant
print(calc.sensitivity_table()) # MDE × power grid
```

---

## Stack
Python 3.11 · PyMC 5.x · ArviZ · NumPy · SciPy · pandas · Streamlit · matplotlib
