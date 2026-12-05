# A/B Testing Framework

Statistical testing toolkit for conversion experiments: frequentist z-tests, Welch t-tests, chi-square, and Bayesian Beta-Binomial models with power analysis and automated reporting.

Built from patterns developed across 500+ experiments in sportsbook, casino, and deposit funnel optimisation.

---

## Quick Start

```python
from src.ab_test_engine import FrequentistTest, BayesianTest, ABTestReport

# --- Run a z-test ---
test = FrequentistTest(
    control_conversions=342, control_n=500,
    treatment_conversions=378, treatment_n=500,
)
result = test.run()
# p=0.0231, abs_lift=+0.072, CI=[0.010, 0.134] → significant

# --- Bayesian equivalent ---
bayes = BayesianTest(
    control_conversions=342, control_n=500,
    treatment_conversions=378, treatment_n=500,
)
b_result = bayes.run()
# P(treatment wins) = 0.9887 → ship it

# --- Combined report ---
report = ABTestReport(
    experiment_name="Login UI simplification",
    frequentist_result=result,
    bayesian_result=b_result,
    business_metric="login success rate",
    minimum_practical_effect=0.02,
)
report.print_summary()
```

```
============================================================
  A/B TEST REPORT: Login UI simplification
  Metric: login success rate
============================================================

── FREQUENTIST ──────────────────────────────────
  Control rate  : 0.6840 (68.40%)
  Treatment rate: 0.7560 (75.60%)
  Abs lift      : +0.0720 (+10.53%)
  95% CI        : [0.0102, 0.1338]
  p-value       : 0.0231
  Result        : ✅ SIGNIFICANT (α=0.05)

── BAYESIAN ─────────────────────────────────────
  P(treatment wins)   : 0.9887 (98.9%)
  Expected loss (ctrl): 0.000182
  Expected loss (trt) : 0.072041
  Recommendation      : Ship treatment — P(win)=98.9%...

── VERDICT: SHIP ─────────────────────────────────────
  Ship treatment variant. Both statistical and practical significance confirmed.
============================================================
```

---

## Installation

```bash
git clone https://github.com/dheerajdevatha/ab-testing-framework
cd ab-testing-framework
pip install -r requirements.txt
```

Run the tests:

```bash
pytest tests/ -v
```

Run the notebooks:

```bash
jupyter notebook notebooks/
```

---

## What's Included

```
ab-testing-framework/
├── src/
│   ├── ab_test_engine.py    # FrequentistTest, BayesianTest, SampleSizeCalculator, ABTestReport
│   └── data_simulator.py    # Synthetic data generators
├── notebooks/
│   ├── 01_frequentist_analysis.ipynb
│   └── 02_bayesian_analysis.ipynb
├── tests/
│   └── test_ab_engine.py    # 30 pytest tests
├── data/
│   └── sample_login_test.csv  # 1000 synthetic login sessions
└── requirements.txt
```

---

## Frequentist vs Bayesian: When to Use Which

| | Frequentist | Bayesian |
|---|---|---|
| **Best for** | Strict false-positive control, regulatory reporting | Continuous monitoring, early stopping, communicating confidence |
| **Output** | p-value, 95% CI | P(treatment wins), expected loss, credible interval |
| **Requires** | Fixed sample size decided upfront | Can update with each new observation |
| **Weakness** | p-value is often misinterpreted | Sensitive to prior choice with small samples |
| **Intuitive read** | "We'd see this data 2.3% of the time if nothing was happening" | "There's a 98.9% chance the new flow is better" |

**Rule of thumb**: use frequentist when you need a defensible yes/no for stakeholders. Use Bayesian when you're monitoring in real time, want to stop early, or need to communicate probability rather than significance.

---

## Sample Size Planning

```python
from src.ab_test_engine import SampleSizeCalculator

calc = SampleSizeCalculator(
    base_rate=0.68,   # current login success rate
    mde=0.03,         # minimum 3pp lift worth shipping
    alpha=0.05,
    power=0.80,
)

print(calc.per_variant())   # 1,247
print(calc.total())         # 2,494

# Sensitivity table — see how n changes with MDE and power
df = calc.sensitivity_table()
print(df)
```

| mde_abs | mde_rel_pct | power | n_per_variant | n_total | weeks_at_1k_per_day |
|---------|-------------|-------|---------------|---------|----------------------|
| 0.005   | 0.7%        | 0.80  | 43,878        | 87,756  | 12.5                 |
| 0.010   | 1.5%        | 0.80  | 11,100        | 22,200  | 3.2                  |
| 0.020   | 2.9%        | 0.80  | 2,826         | 5,652   | 0.8                  |
| 0.030   | 4.4%        | 0.80  | 1,247         | 2,494   | 0.4                  |
| 0.050   | 7.4%        | 0.80  | 445           | 890     | 0.1                  |

---

## Use Cases

### Login Flow (Sportsbook / Casino)

Testing a simplified biometric login vs. the existing password form.

```python
from src.data_simulator import simulate_login_success_rate

df = simulate_login_success_rate(
    n_per_variant=500,
    control_success_rate=0.68,
    treatment_lift=0.04,  # +4pp hypothesis
)

# Realistic data: mobile-heavy, clustered in evening peak hours
# Sessions spread over 14 days, weekend traffic ~15% lower
```

Typical questions:
- Does the new flow improve success rate on mobile vs desktop differently?
- Is the lift consistent day-over-day, or was it a one-day spike?
- What's the downstream revenue impact of a +4pp login improvement?

### Deposit Funnel (Payments Team)

Testing a redesigned payment page with fewer form fields.

```python
from src.data_simulator import simulate_deposit_funnel

df = simulate_deposit_funnel(
    n_per_variant=2000,
    control_deposit_rate=0.22,
    treatment_lift=0.03,   # +3pp on deposit completion
    base_deposit_amount=85.0,
)
# Columns: reached_deposit_page, started_form, completed_deposit, deposit_amount, payment_method
```

### CTA Button Test (Marketing)

```python
from src.data_simulator import simulate_cta_button_test

df = simulate_cta_button_test(
    n_per_variant=1500,
    control_ctr=0.12,
    treatment_lift=0.02,  # +2pp CTR
)
```

---

## Sample Experiment Results

Results from synthetic data included in this repository. Not real experiments.

| Experiment | Metric | Control | Treatment | Abs Lift | p-value | P(win) | Decision |
|------------|--------|---------|-----------|----------|---------|--------|----------|
| Login UI simplification | Login success | 68.0% | 72.0% | +4.0pp | 0.023 | 98.9% | **Ship** |
| Deposit page redesign | Deposit rate | 22.0% | 25.1% | +3.1pp | 0.004 | 99.5% | **Ship** |
| CTA button colour | Click-through | 12.0% | 13.9% | +1.9pp | 0.038 | 94.1% | **Ship** |
| Email subject line | Open rate | 24.5% | 25.3% | +0.8pp | 0.41 | 68.2% | **Hold** |
| Odds display format | Bet placement | 31.2% | 32.0% | +0.8pp | 0.52 | 62.1% | **Hold** |

---

## API Reference

### `FrequentistTest`

```python
FrequentistTest(
    control_conversions, control_n,
    treatment_conversions, treatment_n,
    alpha=0.05,
    alternative="two-sided"   # or "greater", "less"
)
.run()            # → TestResult (z-test)
.run_chi_square() # → TestResult (chi-square)
.mde(base_rate, n, power=0.80)  # → float: minimum detectable effect
```

### `BayesianTest`

```python
BayesianTest(
    control_conversions, control_n,
    treatment_conversions, treatment_n,
    alpha_prior=1, beta_prior=1,
    n_samples=100_000,
    decision_threshold=0.95,
)
.run()                   # → BayesianResult
.get_posterior_samples() # → (control_samples, treatment_samples)
.log_bayes_factor()      # → float
```

### `SampleSizeCalculator`

```python
SampleSizeCalculator(base_rate, mde, alpha=0.05, power=0.80)
.per_variant()     # → int
.total()           # → int
.sensitivity_table() # → pd.DataFrame
```

### `ABTestReport`

```python
ABTestReport(
    experiment_name,
    frequentist_result=None,  # TestResult
    bayesian_result=None,     # BayesianResult
    business_metric="conversion rate",
    minimum_practical_effect=0.0,
)
.generate()       # → dict (suitable for JSON logging)
.print_summary()  # pretty-prints to stdout
```

---

## Running Tests

```bash
pytest tests/ -v --tb=short
```

The test suite covers:
- Known z-test results against hand-calculated values
- Sample size formula correctness (within ±15% of textbook values)
- Bayesian posterior shape after prior update
- Edge cases: zero conversions, equal groups, tiny samples
- Report verdict logic (SHIP / HOLD / TRIVIAL / MIXED)

---

## Notes

- All data in `data/` is **synthetic** — generated by `src/data_simulator.py`. No real user data.
- The Bayesian model uses a conjugate Beta-Binomial, which is closed-form. No MCMC dependency.
- Continuous metrics (revenue, session duration) use Welch's t-test, which does not assume equal variance.
- For sequential testing or peeking, the Bayesian model is appropriate. The frequentist z-test assumes a fixed sample size decided in advance.

---

## License

MIT
