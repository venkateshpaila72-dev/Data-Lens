import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.helpers import get_column_types


def detect_outliers_iqr(df, col):
    # IQR method — industry standard
    # Returns a boolean Series where True = outlier
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outlier_mask = (df[col] < lower) | (df[col] > upper)

    return outlier_mask, lower, upper, Q1, Q3, IQR


def detect_outliers_zscore(df, col, threshold=3):
    # Z-score method
    # Returns a boolean Series where True = outlier
    mean = df[col].mean()
    std = df[col].std()

    if std == 0:
        return pd.Series([False] * len(df)), mean, std

    z_scores = np.abs((df[col] - mean) / std)
    outlier_mask = z_scores > threshold

    return outlier_mask, mean, std


def get_outlier_summary(df, numeric_cols):
    # Generate a summary of outliers across all numeric columns
    # Shown automatically before user picks anything
    summary = []

    for col in numeric_cols:
        col_clean = df[col].dropna()
        if len(col_clean) == 0:
            continue

        iqr_mask, lower, upper, Q1, Q3, IQR = detect_outliers_iqr(df, col)
        zscore_mask, mean, std = detect_outliers_zscore(df, col)

        iqr_count = iqr_mask.sum()
        zscore_count = zscore_mask.sum()

        summary.append({
            "Column": col,
            "IQR outliers": int(iqr_count),
            "IQR outlier %": f"{round(iqr_count/len(df)*100, 1)}%",
            "Z-score outliers": int(zscore_count),
            "Z-score outlier %": f"{round(zscore_count/len(df)*100, 1)}%",
            "Min": round(df[col].min(), 2),
            "Max": round(df[col].max(), 2),
            "Mean": round(df[col].mean(), 2),
            "Std dev": round(df[col].std(), 2)
        })

    return pd.DataFrame(summary)


def show_outliers(df):

    numeric_cols, categorical_cols, _ = get_column_types(df)

    if not numeric_cols:
        st.warning("No numeric columns found for outlier detection.")
        return

    # ── auto shown: summary across all columns ────────────
    st.subheader("Outlier summary — all numeric columns")
    st.caption("Overview of how many outliers exist in each column using both methods")

    summary_df = get_outlier_summary(df, numeric_cols)

    if summary_df.empty:
        st.info("No numeric data available for outlier analysis.")
        return

    st.dataframe(summary_df, width='stretch')

    # ── visual overview: outlier counts bar chart ──────────
    fig_overview = go.Figure()

    fig_overview.add_trace(go.Bar(
        name="IQR method",
        x=summary_df["Column"],
        y=summary_df["IQR outliers"],
        marker_color="#E24B4A"
    ))
    fig_overview.add_trace(go.Bar(
        name="Z-score method",
        x=summary_df["Column"],
        y=summary_df["Z-score outliers"],
        marker_color="#7F77DD"
    ))

    fig_overview.update_layout(
        barmode="group",
        title="Outlier count per column — IQR vs Z-score",
        xaxis_title="Column",
        yaxis_title="Outlier count"
    )
    st.plotly_chart(fig_overview, width='stretch')

    st.markdown("---")

    # ── method explanation ────────────────────────────────
    with st.expander("IQR vs Z-score — which should I trust?"):
        st.markdown("""
| | IQR Method | Z-score Method |
|---|---|---|
| **How it works** | Uses Q1, Q3 and the middle 50% range | Uses mean and standard deviation |
| **Best for** | Skewed data, real-world datasets | Normally distributed data |
| **Sensitive to outliers?** | No — robust | Yes — extreme values affect mean/std |
| **Threshold** | 1.5 × IQR beyond Q1/Q3 | More than 3 standard deviations from mean |
| **Recommended** | ✅ Use this first | Use as a second opinion |

**Rule of thumb:** If IQR and Z-score agree a row is an outlier, it almost certainly is.
If only one method flags it, investigate manually.
        """)

    st.markdown("---")

    # ── column selector ───────────────────────────────────
    st.subheader("Deep dive — column outlier analysis")
    st.caption("Select columns to see detailed outlier breakdown and visualizations")

    selected_cols = st.multiselect(
        "Choose columns to analyze",
        options=numeric_cols,
        default=numeric_cols[:2] if len(numeric_cols) >= 2 else numeric_cols
    )

    if not selected_cols:
        st.info("Select at least one column above to see detailed outlier analysis")
        return

    method = st.radio(
        "Detection method",
        options=["IQR", "Z-score", "Both"],
        horizontal=True
    )

    st.markdown("---")

    for col in selected_cols:

        st.markdown(f"## Column: `{col}`")

        col_clean = df[col].dropna()

        # ── IQR analysis ──────────────────────────────────
        iqr_mask, lower, upper, Q1, Q3, IQR = detect_outliers_iqr(df, col)
        zscore_mask, mean, std = detect_outliers_zscore(df, col)

        if method in ["IQR", "Both"]:
            st.markdown("### IQR Method")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Q1 (25th pct)", round(Q1, 2))
            with m2:
                st.metric("Q3 (75th pct)", round(Q3, 2))
            with m3:
                st.metric("IQR", round(IQR, 2))
            with m4:
                st.metric("Outliers found", int(iqr_mask.sum()))

            f1, f2 = st.columns(2)
            with f1:
                st.info(f"Lower fence: {round(lower, 2)}  \nValues below this are outliers")
            with f2:
                st.info(f"Upper fence: {round(upper, 2)}  \nValues above this are outliers")

        if method in ["Z-score", "Both"]:
            st.markdown("### Z-score Method")

            z1, z2, z3 = st.columns(3)
            with z1:
                st.metric("Mean", round(mean, 2))
            with z2:
                st.metric("Std deviation", round(std, 2))
            with z3:
                st.metric("Outliers found", int(zscore_mask.sum()))

            st.info(f"Threshold: values with |Z-score| > 3  \n"
                   f"Range: {round(mean - 3*std, 2)} to {round(mean + 3*std, 2)}")

        # ── determine which rows to show ──────────────────
        if method == "IQR":
            final_mask = iqr_mask
        elif method == "Z-score":
            final_mask = zscore_mask
        else:
            # Both — union of both methods
            final_mask = iqr_mask | zscore_mask

        # ── box plot visualization ────────────────────────
        st.markdown("### Box plot")
        st.caption("Dots outside the whiskers are the outliers")

        fig_box = go.Figure()

        # Non-outlier points
        fig_box.add_trace(go.Box(
            y=df[col],
            name=col,
            boxpoints="outliers",
            marker=dict(
                color="#E24B4A",
                size=6,
                opacity=0.7
            ),
            line=dict(color="#7F77DD"),
            fillcolor="rgba(127,119,221,0.2)"
        ))

        fig_box.update_layout(
            title=f"Box plot — {col} with outliers highlighted",
            yaxis_title=col,
            showlegend=False
        )
        st.plotly_chart(fig_box, width='stretch')

        # ── distribution with outliers marked ────────────
        st.markdown("### Distribution with outliers highlighted")

        # Create color column for the histogram
        plot_df = df[[col]].copy()
        plot_df["Type"] = "Normal"
        plot_df.loc[final_mask, "Type"] = "Outlier"

        fig_dist = px.histogram(
            plot_df.dropna(),
            x=col,
            color="Type",
            color_discrete_map={"Normal": "#7F77DD", "Outlier": "#E24B4A"},
            nbins=40,
            title=f"Distribution of {col} — outliers in red",
            barmode="overlay",
            opacity=0.7
        )

        # Add fence lines for IQR
        if method in ["IQR", "Both"]:
            fig_dist.add_vline(x=lower, line_dash="dash", line_color="orange",
                              annotation_text=f"Lower fence: {round(lower,1)}")
            fig_dist.add_vline(x=upper, line_dash="dash", line_color="orange",
                              annotation_text=f"Upper fence: {round(upper,1)}")

        st.plotly_chart(fig_dist, width='stretch')

        # ── outlier rows table ────────────────────────────
        outlier_rows = df[final_mask].copy()

        if len(outlier_rows) == 0:
            st.success(f"No outliers detected in `{col}` using {method} method")
        else:
            st.markdown(f"### Outlier rows — {len(outlier_rows)} found")
            st.caption("These are the actual rows flagged as outliers")

            # Add the outlier value and why it's an outlier
            outlier_display = outlier_rows.copy()
            outlier_display[f"{col}_value"] = outlier_display[col]

            if method in ["IQR", "Both"]:
                outlier_display["Why outlier (IQR)"] = outlier_display[col].apply(
                    lambda x: f"Below lower fence ({round(lower,2)})" if x < lower
                    else f"Above upper fence ({round(upper,2)})"
                    if not pd.isna(x) else "Missing"
                )

            if method in ["Z-score", "Both"]:
                outlier_display["Z-score"] = ((outlier_display[col] - mean) / std).round(2)

            st.dataframe(outlier_display, width='stretch')

            # Interpretation help
            with st.expander("How to interpret these outliers"):
                pct = round(len(outlier_rows)/len(df)*100, 1)
                st.markdown(f"""
**{len(outlier_rows)} rows ({pct}% of data)** were flagged as outliers in `{col}`.

**Questions to ask yourself:**
- Are these genuine extreme values or data entry errors?
- Do these rows make sense in the real world?
- Is the percentage small enough to ignore (<1%) or large enough to investigate (>5%)?

**What to do:**
- **Keep them** if they're real rare events (VIP customer, extreme weather day)
- **Flag them** for investigation if they might be errors
- **Use robust models** (Random Forest, XGBoost) that handle outliers naturally
- **Use median instead of mean** for columns with many outliers
                """)

        st.markdown("---")