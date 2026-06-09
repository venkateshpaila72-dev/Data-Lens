import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.helpers import get_column_types


def get_quick_stats(df):
    # Generate a summary stats table for all numeric columns
    # This is shown automatically before user picks anything
    numeric_cols, _, _ = get_column_types(df)

    if not numeric_cols:
        return None

    stats = []
    for col in numeric_cols:
        col_data = df[col].dropna()
        stats.append({
            "Column": col,
            "Count": len(col_data),
            "Mean": round(col_data.mean(), 2),
            "Median": round(col_data.median(), 2),
            "Std dev": round(col_data.std(), 2),
            "Min": round(col_data.min(), 2),
            "Max": round(col_data.max(), 2),
            "Skewness": round(col_data.skew(), 2),
            "Kurtosis": round(col_data.kurtosis(), 2)
        })

    return pd.DataFrame(stats)


def interpret_skewness(skew):
    # Plain English explanation of skewness value
    if abs(skew) < 0.5:
        return "approximately symmetric", "success"
    elif abs(skew) < 1:
        if skew > 0:
            return "moderately skewed right", "warning"
        else:
            return "moderately skewed left", "warning"
    else:
        if skew > 0:
            return "highly skewed right — consider log transform before modelling", "error"
        else:
            return "highly skewed left — consider reflection + log transform", "error"


def interpret_kurtosis(kurt):
    # Plain English explanation of kurtosis value
    if kurt > 3:
        return "heavy tails — more extreme values than normal", "warning"
    elif kurt < 3:
        return "light tails — fewer extreme values than normal", "success"
    else:
        return "normal tail weight", "success"


def show_eda(df):

    numeric_cols, categorical_cols, _ = get_column_types(df)

    # ── auto shown: quick stats table ─────────────────────
    st.subheader("Quick statistics — all numeric columns")
    st.caption("Overview of every numeric column at a glance")

    if not numeric_cols:
        st.warning("No numeric columns found in this dataset")
    else:
        stats_df = get_quick_stats(df)

        # Color code skewness — high skew should stand out
        st.dataframe(stats_df, width='stretch')

        # Quick explanation of the columns
        with st.expander("What do these numbers mean?"):
            st.markdown("""
| Term | What it means |
|---|---|
| **Mean** | Average value — sum of all values divided by count |
| **Median** | Middle value when sorted — not affected by outliers |
| **Std dev** | Standard deviation — how spread out values are around the mean |
| **Min / Max** | Smallest and largest values |
| **Skewness** | How asymmetric the distribution is. 0 = perfect symmetry |
| **Kurtosis** | How heavy the tails are. 3 = normal baseline |
            """)

    st.markdown("---")

    # ── categorical columns overview ──────────────────────
    if categorical_cols:
        st.subheader("Categorical columns overview")
        cat_stats = []
        for col in categorical_cols:
            cat_stats.append({
                "Column": col,
                "Unique values": df[col].nunique(),
                "Most frequent": str(df[col].mode()[0]) if not df[col].mode().empty else "N/A",
                "Frequency": df[col].value_counts().iloc[0] if len(df[col].dropna()) > 0 else 0,
                "Missing": df[col].isnull().sum()
            })
        st.dataframe(pd.DataFrame(cat_stats), width='stretch')
        st.markdown("---")

    # ── column selector ───────────────────────────────────
    st.subheader("Deep dive — column analysis")
    st.caption("Select one or more columns to explore in detail")

    all_cols = numeric_cols + categorical_cols

    selected_cols = st.multiselect(
        "Choose columns to analyze",
        options=all_cols,
        default=all_cols[:2] if len(all_cols) >= 2 else all_cols
    )

    if not selected_cols:
        st.info("Select at least one column above to see detailed analysis")
        return

    st.markdown("---")

    # ── analyze each selected column ──────────────────────
    for col in selected_cols:

        st.markdown(f"## Column: `{col}`")

        is_numeric = col in numeric_cols
        col_data = df[col].dropna()

        if is_numeric:
            # ── numeric column analysis ───────────────────

            # Key stats in a row
            s1, s2, s3, s4, s5 = st.columns(5)
            with s1:
                st.metric("Mean", round(col_data.mean(), 2))
            with s2:
                st.metric("Median", round(col_data.median(), 2))
            with s3:
                st.metric("Std dev", round(col_data.std(), 2))
            with s4:
                skew_val = round(col_data.skew(), 2)
                st.metric("Skewness", skew_val)
            with s5:
                kurt_val = round(col_data.kurtosis(), 2)
                st.metric("Kurtosis", kurt_val)

            # Skewness and kurtosis interpretation
            skew_interp, skew_color = interpret_skewness(col_data.skew())
            kurt_interp, kurt_color = interpret_kurtosis(col_data.kurtosis())

            if skew_color == "success":
                st.success(f"Skewness: {skew_interp}")
            elif skew_color == "warning":
                st.warning(f"Skewness: {skew_interp}")
            else:
                st.error(f"Skewness: {skew_interp}")

            if kurt_color == "success":
                st.success(f"Kurtosis: {kurt_interp}")
            else:
                st.warning(f"Kurtosis: {kurt_interp}")

            # ── charts side by side ───────────────────────
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                # Histogram with normal curve overlay
                fig_hist = px.histogram(
                    col_data,
                    nbins=30,
                    title=f"Distribution of {col}",
                    labels={"value": col},
                    marginal="rug"   # adds a rug plot at the top
                )
                # Add mean and median lines
                fig_hist.add_vline(
                    x=col_data.mean(),
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Mean: {round(col_data.mean(),1)}"
                )
                fig_hist.add_vline(
                    x=col_data.median(),
                    line_dash="dash",
                    line_color="blue",
                    annotation_text=f"Median: {round(col_data.median(),1)}"
                )
                st.plotly_chart(fig_hist, width='stretch')

            with chart_col2:
                # Box plot
                # Box plots show Q1, median, Q3, and outliers clearly
                fig_box = px.box(
                    df,
                    y=col,
                    title=f"Box plot of {col}",
                    points="outliers"  # show outlier dots
                )
                st.plotly_chart(fig_box, width='stretch')

            # ── percentiles ───────────────────────────────
            with st.expander("Percentile breakdown"):
                percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
                perc_df = pd.DataFrame({
                    "Percentile": [f"{p}th" for p in percentiles],
                    "Value": [round(np.percentile(col_data, p), 2) for p in percentiles]
                })
                st.dataframe(perc_df, width='stretch')
                st.caption("""
Percentiles tell you what % of values fall below a given point.
25th = Q1 (bottom 25%), 50th = median, 75th = Q3 (top 25%)
""")

        else:
            # ── categorical column analysis ───────────────

            value_counts = df[col].value_counts()
            total = len(df[col].dropna())

            # Key stats
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Unique values", df[col].nunique())
            with c2:
                st.metric("Most frequent", str(value_counts.index[0]))
            with c3:
                st.metric("Top frequency", f"{value_counts.iloc[0]} ({round(value_counts.iloc[0]/total*100,1)}%)")

            # Charts
            chart_c1, chart_c2 = st.columns(2)

            with chart_c1:
                # Bar chart of value counts
                vc_df = value_counts.reset_index()
                vc_df.columns = [col, "Count"]

                fig_bar = px.bar(
                    vc_df,
                    x=col,
                    y="Count",
                    title=f"Value counts — {col}",
                    color="Count",
                    color_continuous_scale="blues"
                )
                fig_bar.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_bar, width='stretch')

            with chart_c2:
                # Pie chart — good for seeing proportions
                # Only use pie chart if fewer than 10 categories
                # More than 10 slices makes a pie chart unreadable
                if df[col].nunique() <= 10:
                    fig_pie = px.pie(
                        vc_df,
                        names=col,
                        values="Count",
                        title=f"Proportion — {col}"
                    )
                    st.plotly_chart(fig_pie, width='stretch')
                else:
                    # Too many categories for pie — show horizontal bar instead
                    fig_hbar = px.bar(
                        vc_df.head(15),
                        x="Count",
                        y=col,
                        orientation="h",
                        title=f"Top 15 values — {col}",
                        color="Count",
                        color_continuous_scale="blues"
                    )
                    fig_hbar.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(fig_hbar, width='stretch')

            # Value counts table
            with st.expander("Full value counts table"):
                vc_full = value_counts.reset_index()
                vc_full.columns = [col, "Count"]
                vc_full["Percentage"] = (vc_full["Count"] / total * 100).round(1).astype(str) + "%"
                st.dataframe(vc_full, width='stretch')

        st.markdown("---")