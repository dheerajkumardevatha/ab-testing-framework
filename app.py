"""
Bayesian A/B/n Test Analyzer — Streamlit App

Upload a CSV with columns: group, conversion  OR  group, revenue
Supports any number of groups (A/B/n) via pairwise comparison.

Run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

from src.ab_test_engine import (
    run_from_dataframe,
    SampleSizeCalculator,
    select_model,
    trim_outliers,
)

st.set_page_config(page_title="Bayesian A/B/n Test Analyzer", layout="wide")
st.title("🧠 Bayesian A/B/n Test Analyzer")
st.caption("Fast conjugate engine for quick results · PyMC NUTS sampler for full posterior inference")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Configuration")
rope_threshold = st.sidebar.slider(
    "ROPE Threshold (practical equivalence)",
    min_value=0.001, max_value=0.05, value=0.01, step=0.001,
    help="Lifts smaller than this are treated as practically zero."
)
n_simulations = st.sidebar.number_input(
    "Posterior Simulations",
    min_value=1000, max_value=100_000, value=50_000, step=1000
)
outlier_pct = st.sidebar.selectbox(
    "Outlier Removal (each tail %)",
    options=[0.1, 1.0, 2.0], index=0,
    help="Applied to revenue data only. 0.1% removes extreme values."
)
enable_outlier_removal = st.sidebar.checkbox("Enable Outlier Removal (revenue)", value=True)

# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------
st.markdown("### Upload Test Data")
st.markdown(
    "CSV format: `group` column + either `conversion` (0/1) or `revenue` (numeric). "
    "Groups are typically `def` (default/control) and `var` (variant)."
)

uploaded_file = st.file_uploader("Upload CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df):,} rows.")

    # Detect metric
    if 'conversion' in df.columns:
        metric = 'conversion'
    elif 'revenue' in df.columns:
        metric = 'revenue'
    else:
        st.error("CSV must have a 'conversion' or 'revenue' column.")
        st.stop()

    df[metric] = pd.to_numeric(df[metric], errors='coerce')
    df = df[df[metric].notna()]

    groups = sorted(df['group'].unique().tolist())
    st.write(f"**Groups detected:** {groups}  |  **Metric:** `{metric}`")

    # Summary stats
    summary = df.groupby('group')[metric].agg(['count', 'mean', 'std', 'median'])
    summary.columns = ['N', 'Mean', 'Std Dev', 'Median']
    st.dataframe(summary.style.format({'Mean': '{:.4f}', 'Std Dev': '{:.4f}', 'Median': '{:.4f}'}))

    # ---------------------------------------------------------------------------
    # Run tests
    # ---------------------------------------------------------------------------
    tab1, tab2 = st.tabs(["⚡ Fast (Conjugate / Monte Carlo)", "🔬 Full PyMC (NUTS Sampler)"])

    with tab2:
        from src.pymc_streamlit import render_pymc_tab
        render_pymc_tab(
            df=df, metric=metric,
            rope_threshold=rope_threshold,
            outlier_pct=outlier_pct,
            draws=2000, chains=4,
        )

    with tab1:
        pass  # existing analysis button below runs in this tab

    if st.button("▶ Run Fast Analysis"):
        trim_pct = outlier_pct if enable_outlier_removal else 0.0

        with st.spinner("Simulating posteriors..."):
            results = run_from_dataframe(
                df,
                metric=metric,
                rope_threshold=rope_threshold,
                n_samples=n_simulations,
                outlier_pct=trim_pct,
            )

        st.markdown("---")
        all_rows = []

        for result in results:
            st.subheader(f"📊 {result.group_b} vs {result.group_a}")
            st.markdown(f"**Model:** `{result.model_used}` &nbsp;|&nbsp; "
                        f"N({result.group_a})={result.n_a:,}, N({result.group_b})={result.n_b:,}")
            st.info(result.decision)

            # Metrics columns
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(f"Mean {result.group_a}", f"{result.mean_a:.4f}")
            col2.metric(f"Mean {result.group_b}", f"{result.mean_b:.4f}",
                        delta=f"{result.relative_lift_pct:+.1f}%")
            col3.metric("P(B > A)", f"{result.prob_b_beats_a:.3f}")
            col4.metric("P(ROPE)", f"{result.prob_rope:.3f}")

            st.markdown(
                f"**95% CI on lift:** [{result.ci_lower:.4f}, {result.ci_upper:.4f}]  |  "
                f"**Expected loss (keep A):** {result.expected_loss_a:.5f}  |  "
                f"**Expected loss (ship B):** {result.expected_loss_b:.5f}"
            )

            # Posterior plot — rebuild samples for visualization
            rng = np.random.default_rng(42)
            series_a = df[df['group'] == result.group_a][metric]
            series_b = df[df['group'] == result.group_b][metric]

            if metric == 'conversion':
                sa = rng.beta(1 + int(series_a.sum()), 1 + len(series_a) - int(series_a.sum()), n_simulations)
                sb = rng.beta(1 + int(series_b.sum()), 1 + len(series_b) - int(series_b.sum()), n_simulations)
            else:
                from src.ab_test_engine import simulate_posteriors
                arr_a = trim_outliers(series_a, trim_pct)[0].values
                arr_b = trim_outliers(series_b, trim_pct)[0].values
                model = select_model(np.concatenate([arr_a, arr_b]))
                sa, sb = simulate_posteriors(arr_a, arr_b, model, n_simulations)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

            # Posterior distributions
            ax1.hist(sa, bins=100, alpha=0.5, label=result.group_a, density=True, color='steelblue')
            ax1.hist(sb, bins=100, alpha=0.5, label=result.group_b, density=True, color='darkorange')
            ax1.axvline(sa.mean(), color='steelblue', linestyle='--', alpha=0.7)
            ax1.axvline(sb.mean(), color='darkorange', linestyle='--', alpha=0.7)
            ax1.set_title(f"Posterior Distributions ({result.model_used})")
            ax1.set_xlabel(metric)
            ax1.legend()

            # Lift distribution
            lift_samples = sb - sa
            ax2.hist(lift_samples, bins=100, alpha=0.7, color='mediumseagreen', density=True)
            ax2.axvline(0, color='red', linestyle='--', alpha=0.7, label='No lift')
            ax2.axvline(lift_samples.mean(), color='black', linestyle='-', alpha=0.9, label='Mean lift')
            ci_lo, ci_hi = np.percentile(lift_samples, [2.5, 97.5])
            ax2.axvspan(ci_lo, ci_hi, alpha=0.15, color='green', label='95% CI')
            ax2.set_title(f"Lift Distribution: {result.group_b} - {result.group_a}")
            ax2.set_xlabel("Lift")
            ax2.legend()

            plt.tight_layout()
            st.pyplot(fig)

            if result.notes:
                for note in result.notes:
                    st.warning(note)

            all_rows.append({
                'Group A': result.group_a,
                'Group B': result.group_b,
                'Model': result.model_used,
                'N(A)': result.n_a,
                'N(B)': result.n_b,
                'Mean A': round(result.mean_a, 4),
                'Mean B': round(result.mean_b, 4),
                'Lift (abs)': round(result.absolute_lift, 4),
                'Lift (%)': round(result.relative_lift_pct, 2),
                'P(B > A)': round(result.prob_b_beats_a, 4),
                'P(ROPE)': round(result.prob_rope, 4),
                '95% CI': f"[{result.ci_lower:.4f}, {result.ci_upper:.4f}]",
                'Exp Loss A': round(result.expected_loss_a, 6),
                'Exp Loss B': round(result.expected_loss_b, 6),
                'Decision': result.decision,
            })

        # Download
        results_df = pd.DataFrame(all_rows)
        st.markdown("---")
        st.markdown("### Results Summary")
        st.dataframe(results_df)
        st.download_button(
            "📥 Download Results CSV",
            data=results_df.to_csv(index=False),
            file_name="bayesian_ab_results.csv",
        )

# ---------------------------------------------------------------------------
# Sample size planning tab
# ---------------------------------------------------------------------------
st.markdown("---")
with st.expander("📐 Sample Size Planner"):
    col1, col2, col3 = st.columns(3)
    base_rate = col1.number_input("Baseline conversion rate", value=0.05, min_value=0.001, max_value=0.999, step=0.001, format="%.3f")
    mde = col2.number_input("Min detectable effect (absolute)", value=0.005, min_value=0.001, max_value=0.5, step=0.001, format="%.3f")
    alpha = col3.number_input("Significance level (α)", value=0.05, min_value=0.01, max_value=0.20, step=0.01)

    calc = SampleSizeCalculator(base_rate=base_rate, mde=mde, alpha=alpha)
    table = calc.sensitivity_table()
    st.markdown(f"**Base rate:** {base_rate:.3f} | **MDE:** {mde:.3f} | **α:** {alpha}")
    st.dataframe(table)
