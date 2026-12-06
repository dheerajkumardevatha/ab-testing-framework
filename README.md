# ab-testing-framework

Bayesian A/B/n testing engine built from running 587 campaigns across BetMGM, Ladbrokes, Coral, and bwin.

Handles both conversion and revenue metrics. For revenue, the model is auto-selected based on data shape (skewness, kurtosis) rather than assuming normality — because betting revenue distributions are rarely normal.

---

## Quick start

```bash
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py

# Or use the engine directly
python -c "
from src.ab_test_engine import BayesianTest

result = BayesianTest(
    control={'group': 'def', 'conversions': 342, 'n': 500},
    variant={'group': 'var', 'conversions': 378, 'n': 500}
).run()
print(result.decision)
"
```

---

## Input format

Upload a CSV with two columns:

**Conversion test:**
```
group,conversion
def,0
def,1
var,1
var,1
```

**Revenue test:**
```
group,revenue
def,12.50
def,0.00
var,18.75
var,22.00
```

Group labels are typically `def` (default/control) and `var` (variant). Multi-variant (A/B/n) works automatically — all pairwise combinations are tested.

---

## How the model is chosen

For revenue data, the model is selected per test based on the combined distribution:

| Condition | Model |
|-----------|-------|
| Negative values, low skew | Normal |
| Negative values, high kurtosis | Student-t (df=5) |
| Skew > 1 (right-skewed) | Skew-normal |
| Skew 0.5–1 | Log-normal |
| Kurtosis > 4 (heavy tails) | Student-t |
| Otherwise | Normal |

Conversion data always uses Beta-Binomial conjugate model.

---

## What ROPE means

ROPE = Region Of Practical Equivalence. If `P(|B - A| < threshold) > 0.8`, the variants are practically equivalent regardless of P(B > A). Useful when you have high power and detect tiny lifts that don't matter commercially.

Default threshold: 1% of the metric. Adjustable in the sidebar.

---

## Decisions

| P(B > A) | P(ROPE) | Decision |
|----------|---------|----------|
| > 0.95 | < 0.8 | 🚀 Ship variant |
| < 0.05 | < 0.8 | 🔻 Keep control |
| Any | > 0.8 | ✅ Practically equivalent |
| 0.05–0.95 | < 0.8 | ❓ Collect more data |

---

## Sample size planning

Built into the app under "Sample Size Planner". Also available directly:

```python
from src.ab_test_engine import SampleSizeCalculator

calc = SampleSizeCalculator(base_rate=0.05, mde=0.005, alpha=0.05, power=0.80)
print(calc.per_variant())       # e.g. 7,744
print(calc.sensitivity_table()) # MDE × power grid
```

---

## Running from a DataFrame

```python
import pandas as pd
from src.ab_test_engine import run_from_dataframe

df = pd.read_csv("data/sample_login_test.csv")
results = run_from_dataframe(df, metric='conversion', rope_threshold=0.01)

for r in results:
    print(r.decision)
```

---

## Stack
Python · NumPy · SciPy · pandas · Streamlit · matplotlib
