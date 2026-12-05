"""
Synthetic A/B test data generator.

All data is fabricated for demonstration and testing. No real user data.

Usage:
    from src.data_simulator import simulate_conversion_test, simulate_deposit_funnel

    df = simulate_conversion_test(n_control=500, n_treatment=500, base_rate=0.68, lift=0.06)
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Core simulators
# ---------------------------------------------------------------------------

def simulate_conversion_test(
    n_control: int,
    n_treatment: int,
    base_rate: float,
    lift: float,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a binary conversion A/B test.

    Parameters
    ----------
    n_control : int
        Number of users in control group.
    n_treatment : int
        Number of users in treatment group.
    base_rate : float
        Conversion probability for control.
    lift : float
        Absolute lift added to treatment (e.g. 0.04 means treatment rate = base_rate + 0.04).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns: user_id, variant, converted
    """
    rng = np.random.default_rng(seed)

    treatment_rate = min(base_rate + lift, 1.0)

    control_converted = rng.binomial(1, base_rate, n_control)
    treatment_converted = rng.binomial(1, treatment_rate, n_treatment)

    control_df = pd.DataFrame({
        "user_id": range(1, n_control + 1),
        "variant": "control",
        "converted": control_converted,
    })
    treatment_df = pd.DataFrame({
        "user_id": range(n_control + 1, n_control + n_treatment + 1),
        "variant": "treatment",
        "converted": treatment_converted,
    })

    return pd.concat([control_df, treatment_df], ignore_index=True)


def simulate_revenue_test(
    n_control: int,
    n_treatment: int,
    base_revenue: float,
    lift: float,
    distribution: str = "lognormal",
    conversion_rate: float = 0.40,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate revenue per user for an A/B test. Non-converting users get revenue = 0.

    Parameters
    ----------
    base_revenue : float
        Mean revenue for converting control users.
    lift : float
        Multiplicative lift for treatment (e.g. 0.10 means +10% mean revenue).
    distribution : str
        'lognormal' (default) or 'gamma'. Both are right-skewed, as real revenue is.
    conversion_rate : float
        Fraction of users who generate any revenue at all.
    seed : int

    Returns
    -------
    pd.DataFrame with columns: user_id, variant, converted, revenue
    """
    rng = np.random.default_rng(seed)
    treatment_revenue_mean = base_revenue * (1 + lift)

    def _draw_revenue(n: int, mean: float, dist: str) -> np.ndarray:
        if dist == "lognormal":
            # Parameterise lognormal from desired mean
            sigma = 1.0
            mu = np.log(mean) - 0.5 * sigma ** 2
            return rng.lognormal(mu, sigma, n)
        elif dist == "gamma":
            shape = 2.0
            scale = mean / shape
            return rng.gamma(shape, scale, n)
        else:
            raise ValueError(f"Unknown distribution '{dist}'. Use 'lognormal' or 'gamma'.")

    rows = []
    for i, (n, mean, variant) in enumerate([
        (n_control, base_revenue, "control"),
        (n_treatment, treatment_revenue_mean, "treatment"),
    ]):
        offset = n_control if i == 1 else 0
        converted = rng.binomial(1, conversion_rate, n)
        raw_revenue = _draw_revenue(n, mean, distribution)
        revenue = np.where(converted == 1, raw_revenue, 0.0)
        rows.append(pd.DataFrame({
            "user_id": range(offset + 1, offset + n + 1),
            "variant": variant,
            "converted": converted,
            "revenue": np.round(revenue, 2),
        }))

    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Gaming-specific simulators
# ---------------------------------------------------------------------------

def simulate_login_success_rate(
    n_per_variant: int = 500,
    control_success_rate: float = 0.68,
    treatment_lift: float = 0.04,
    start_date: Optional[date] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a login flow A/B test (e.g. biometric vs. password, or new UI vs. old).

    Realistic characteristics:
    - Login attempts cluster in morning (7-9am), lunch (12-2pm), and evening (7-10pm)
    - Weekend traffic is ~15% lower
    - Mobile has slightly lower success rate than desktop

    Returns
    -------
    pd.DataFrame: user_id, variant, converted (login success), platform,
                  session_date, session_hour, revenue
    """
    rng = np.random.default_rng(seed)
    n_total = n_per_variant * 2

    if start_date is None:
        start_date = date(2024, 11, 1)

    # --- Variants ---
    variants = np.array(["control"] * n_per_variant + ["treatment"] * n_per_variant)

    # --- Platform ---
    platforms = rng.choice(["mobile", "desktop", "tablet"], size=n_total, p=[0.58, 0.35, 0.07])

    # --- Dates spread over 14 days, weighted by day-of-week ---
    days = [start_date + timedelta(days=d) for d in range(14)]
    day_weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.85, 0.85])  # Mon-Sun
    day_weights_full = np.tile(day_weights, 2)  # 2 weeks
    day_weights_full /= day_weights_full.sum()
    chosen_day_idx = rng.choice(len(days), size=n_total, p=day_weights_full)
    session_dates = [days[i] for i in chosen_day_idx]

    # --- Hours ---
    hour_weights = np.zeros(24)
    hour_weights[7:10] = 3.0   # morning peak
    hour_weights[12:14] = 2.5  # lunch peak
    hour_weights[19:23] = 4.0  # evening peak
    hour_weights[0:6] = 0.3    # overnight
    hour_weights[10:12] = 1.0
    hour_weights[14:19] = 1.5
    hour_weights /= hour_weights.sum()
    session_hours = rng.choice(24, size=n_total, p=hour_weights)

    # --- Conversion (login success) ---
    # Platform modifier
    platform_mod = np.where(platforms == "desktop", 0.02, 
                   np.where(platforms == "tablet", 0.01, 0.0))
    
    base_rates = np.where(
        variants == "control",
        control_success_rate + platform_mod,
        control_success_rate + treatment_lift + platform_mod,
    )
    base_rates = np.clip(base_rates, 0, 1)
    converted = rng.binomial(1, base_rates)

    # --- Revenue (only for successful logins who then bet) ---
    # ~35% of successful logins result in a bet; lognormal stake distribution
    bet_prob = rng.binomial(1, 0.35 * converted)
    raw_stake = rng.lognormal(mean=3.2, sigma=0.9, size=n_total)  # ~£24 median
    revenue = np.where(bet_prob == 1, np.round(raw_stake, 2), 0.0)

    df = pd.DataFrame({
        "user_id": range(1, n_total + 1),
        "variant": variants,
        "converted": converted,
        "platform": platforms,
        "session_date": session_dates,
        "session_hour": session_hours,
        "revenue": revenue,
    })

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def simulate_deposit_funnel(
    n_per_variant: int = 2000,
    control_deposit_rate: float = 0.22,
    treatment_lift: float = 0.03,
    base_deposit_amount: float = 85.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a deposit flow A/B test (e.g. new payment page, simplified form,
    added payment methods).

    Models a 3-step funnel:
      1. Reached deposit page
      2. Started the form
      3. Completed deposit

    Returns
    -------
    pd.DataFrame with funnel stages and deposit amount.
    """
    rng = np.random.default_rng(seed)
    n_total = n_per_variant * 2
    variants = np.array(["control"] * n_per_variant + ["treatment"] * n_per_variant)

    # --- Funnel step probabilities ---
    # Control: 85% start form of those who reach page, 22% of starters complete
    ctrl_start_rate = 0.85
    ctrl_complete_rate = control_deposit_rate / ctrl_start_rate

    # Treatment: improved UX increases form start and completion
    trt_start_rate = ctrl_start_rate + 0.03
    trt_complete_rate = (control_deposit_rate + treatment_lift) / trt_start_rate

    start_rates = np.where(variants == "control", ctrl_start_rate, trt_start_rate)
    complete_rates = np.where(variants == "control", ctrl_complete_rate, trt_complete_rate)
    complete_rates = np.clip(complete_rates, 0, 1)

    started = rng.binomial(1, start_rates)
    # Can only complete if started
    completed = rng.binomial(1, complete_rates * started)

    # --- Deposit amount (lognormal) ---
    amount_mu = np.log(base_deposit_amount) - 0.5 * 0.8 ** 2
    raw_amounts = rng.lognormal(amount_mu, 0.8, n_total)
    # Deposits come in round numbers more often
    round_factor = rng.choice([1, 5, 10, 20, 25, 50], size=n_total, p=[0.05, 0.1, 0.3, 0.25, 0.1, 0.2])
    rounded_amounts = np.round(raw_amounts / round_factor) * round_factor
    deposit_amount = np.where(completed == 1, np.maximum(rounded_amounts, 10), 0.0)

    # --- Payment method ---
    payment_methods = rng.choice(
        ["card", "paypal", "apple_pay", "bank_transfer", "crypto"],
        size=n_total,
        p=[0.45, 0.25, 0.15, 0.10, 0.05],
    )
    payment_methods = np.where(completed == 1, payment_methods, "none")

    df = pd.DataFrame({
        "user_id": range(1, n_total + 1),
        "variant": variants,
        "reached_deposit_page": 1,
        "started_form": started,
        "completed_deposit": completed,
        "deposit_amount": deposit_amount,
        "payment_method": payment_methods,
    })

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def simulate_cta_button_test(
    n_per_variant: int = 1500,
    control_ctr: float = 0.12,
    treatment_lift: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a CTA button A/B test (e.g. 'Bet Now' vs 'Place Bet', colour change,
    size or position change).

    Returns
    -------
    pd.DataFrame: user_id, variant, page_viewed, button_clicked, converted (downstream)
    """
    rng = np.random.default_rng(seed)
    n_total = n_per_variant * 2
    variants = np.array(["control"] * n_per_variant + ["treatment"] * n_per_variant)

    ctr = np.where(variants == "control", control_ctr, control_ctr + treatment_lift)
    clicked = rng.binomial(1, ctr)

    # Downstream conversion: ~35% of clicks convert
    downstream_conv_rate = 0.35
    converted = rng.binomial(1, downstream_conv_rate * clicked)

    device = rng.choice(["mobile", "desktop"], size=n_total, p=[0.65, 0.35])

    return pd.DataFrame({
        "user_id": range(1, n_total + 1),
        "variant": variants,
        "device": device,
        "page_viewed": 1,
        "button_clicked": clicked,
        "converted": converted,
    }).sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CSV export helper
# ---------------------------------------------------------------------------

def export_sample_csv(path: str = "data/sample_login_test.csv", seed: int = 42):
    """
    Generate and save the sample login test CSV used by the notebooks.
    1000 rows, ~68% control / ~72% treatment conversion.
    """
    df = simulate_login_success_rate(
        n_per_variant=500,
        control_success_rate=0.68,
        treatment_lift=0.04,
        seed=seed,
    )
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows to {path}")
    print(f"Control rate  : {df[df.variant=='control']['converted'].mean():.4f}")
    print(f"Treatment rate: {df[df.variant=='treatment']['converted'].mean():.4f}")
    return df


if __name__ == "__main__":
    export_sample_csv()
