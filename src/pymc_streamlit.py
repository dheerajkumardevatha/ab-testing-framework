"""
PyMC Bayesian A/B Test — Streamlit page.
Imported by app.py as a tab alongside the fast conjugate engine.

Gives the full NUTS-sampled posterior with ArviZ diagnostics.
Slower than the conjugate approach (~30–60s per test) but gives
proper uncertainty quantification and convergence diagnostics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def render_pymc_tab(df: pd.DataFrame, metric: str, rope_threshold: float,
                    outlier_pct: float, draws: int, chains: int):
    """Render the PyMC analysis tab. Called from app.py."""

    try:
        from src.pymc_engine import run_pymc_from_dataframe
        import arviz as az
    except ImportError as e:
        st.error(f"PyMC not installed: {e}")
        st.code("pip install pymc arviz")
        return

    st.info(
        "PyMC uses full NUTS sampling — slower than the conjugate engine (~30–60s per test) "
        "but gives proper posterior inference with convergence diagnostics (R-hat, ESS, divergences)."
    )

    control_name = st.selectbox(
        "Control group name",
        options=sorted(df['group'].unique().tolist()),
        index=0,
    )

    col1, col2, col3 = st.columns(3)
    draws_input  = col1.number_input("Draws per chain", value=draws, min_value=500, max_value=10000, step=500)
    tune_input   = col2.number_input("Tuning steps",    value=1000,  min_value=200, max_value=5000,  step=200)
    chains_input = col3.number_input("Chains",          value=chains, min_value=2, max_value=8, step=1)

    if st.button("▶ Run PyMC Analysis"):
        with st.spinner("Sampling posteriors with NUTS... (this takes ~30–60s)"):
            results = run_pymc_from_dataframe(
                df,
                metric=metric,
                control_name=control_name,
                rope_threshold=rope_threshold,
                outlier_pct=outlier_pct if metric == 'revenue' else 0.0,
                draws=draws_input,
                tune=tune_input,
                chains=chains_input,
            )

        for result, trace in results:
            st.subheader(f"📊 {result.group_b} vs {result.group_a}  ({result.model_used})")
            st.info(result.decision)

            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(f"Mean {result.group_a}", f"{result.mean_a:.4f}")
            col2.metric(f"Mean {result.group_b}", f"{result.mean_b:.4f}",
                        delta=f"{result.relative_lift_pct:+.1f}%")
            col3.metric("P(B > A)", f"{result.prob_b_beats_a:.3f}")
            col4.metric("P(ROPE)", f"{result.prob_rope:.3f}")

            # HDI
            st.markdown(
                f"**95% HDI on lift:** [{result.hdi_lower:.4f}, {result.hdi_upper:.4f}]  |  "
                f"**Expected loss (keep A):** {result.expected_loss_a:.5f}  |  "
                f"**Expected loss (ship B):** {result.expected_loss_b:.5f}"
            )

            # Diagnostics
            diag_color = "green" if result.r_hat_max < 1.01 and result.n_divergences == 0 else "red"
            st.markdown(
                f"**Diagnostics** — "
                f"R-hat max: `{result.r_hat_max:.3f}` {'✅' if result.r_hat_max < 1.01 else '⚠'}  |  "
                f"ESS min: `{result.ess_min}` {'✅' if result.ess_min > 400 else '⚠'}  |  "
                f"Divergences: `{result.n_divergences}` {'✅' if result.n_divergences == 0 else '⚠'}"
            )

            # Posterior plots
            fig = result.plot_posterior()
            if fig:
                st.pyplot(fig)
                plt.close()

            # ArviZ trace plot
            if st.checkbox(f"Show trace plot ({result.group_b} vs {result.group_a})", value=False):
                trace_fig = result.plot_trace()
                st.pyplot(plt.gcf())
                plt.close('all')

            # ArviZ summary table
            if st.checkbox(f"Show parameter summary ({result.group_b} vs {result.group_a})", value=False):
                st.dataframe(result.summary())

            for note in result.notes:
                st.warning(note)

            st.markdown("---")
