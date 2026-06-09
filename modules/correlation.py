import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from utils.helpers import get_column_types


def interpret_correlation(corr_val):
    # Plain English interpretation of a correlation value
    abs_corr = abs(corr_val)
    direction = "positive" if corr_val > 0 else "negative"

    if abs_corr >= 0.9:
        strength = "very strong"
        color = "error"
    elif abs_corr >= 0.7:
        strength = "strong"
        color = "error"
    elif abs_corr >= 0.5:
        strength = "moderate"
        color = "warning"
    elif abs_corr >= 0.3:
        strength = "weak"
        color = "info"
    else:
        strength = "very weak or no"
        color = "info"

    return f"{strength} {direction} correlation", color


def detect_multicollinearity(corr_matrix, threshold=0.8):
    # Find pairs of features that are too highly correlated
    # These are potential multicollinearity problems
    pairs = []
    cols = corr_matrix.columns

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) >= threshold:
                pairs.append({
                    "Column A": cols[i],
                    "Column B": cols[j],
                    "Correlation": round(corr_val, 3),
                    "Strength": "Very strong" if abs(corr_val) >= 0.9 else "Strong",
                    "Risk": "High multicollinearity risk" if abs(corr_val) >= 0.9 else "Moderate risk"
                })

    return pd.DataFrame(pairs)



def show_correlation(df):

    numeric_cols, categorical_cols, _ = get_column_types(df)

    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns to calculate correlation.")
        return

    # ── auto shown: full correlation heatmap ─────────────
    st.subheader("Correlation heatmap — all numeric columns")
    st.caption("Shows how every numeric column relates to every other. Darker = stronger relationship.")

    # Let user choose correlation method
    method = st.radio(
        "Correlation method",
        options=["pearson", "spearman"],
        horizontal=True,
        help="Pearson = linear relationships. Spearman = monotonic relationships, robust to outliers."
    )

    # Calculate full correlation matrix
    corr_matrix = df[numeric_cols].corr(method=method)

    # Plot heatmap
    fig_heatmap = px.imshow(
        corr_matrix,
        color_continuous_scale="RdBu_r",  # red = negative, blue = positive
        zmin=-1,
        zmax=1,
        title=f"Correlation matrix ({method.title()})",
        text_auto=".2f",    # show values inside cells
        aspect="auto"
    )
    fig_heatmap.update_layout(
        coloraxis_colorbar=dict(
            title="Correlation",
            tickvals=[-1, -0.5, 0, 0.5, 1],
            ticktext=["-1 (negative)", "-0.5", "0 (none)", "0.5", "1 (positive)"]
        )
    )
    st.plotly_chart(fig_heatmap, width='stretch')

    # Correlation scale legend
    with st.expander("How to read this heatmap"):
        st.markdown("""
| Color | Value | Meaning |
|---|---|---|
| Deep blue | Close to 1.0 | Strong positive — both go up together |
| Light | Close to 0.0 | No relationship |
| Deep red | Close to -1.0 | Strong negative — one goes up, other goes down |

**Important:** Correlation only measures LINEAR relationships. Two columns can be strongly related in a non-linear way but show low correlation here.
        """)

    st.markdown("---")

    # ── multicollinearity check (auto shown) ──────────────
    st.subheader("Multicollinearity check")
    st.caption("Pairs of columns that are too similar — keeping both may hurt your model")

    multi_df = detect_multicollinearity(corr_matrix, threshold=0.8)

    if len(multi_df) == 0:
        st.success("No multicollinearity detected — all features are sufficiently independent")
    else:
        st.warning(f"{len(multi_df)} highly correlated pairs detected")
        st.dataframe(multi_df, width='stretch')

        with st.expander("Why is multicollinearity a problem?"):
            st.markdown("""
When two features are highly correlated:
- **Linear models** get confused — they can't figure out which feature is actually driving the outcome
- **Coefficients become unstable** — small changes in data cause huge changes in model weights
- **Interpretability suffers** — you can't trust which feature is more important

**What to do:** In Feature Selection (Phase 8) you'll be able to pick which one to keep and drop the other.
            """)

    st.markdown("---")

    # ── target correlation (if target set) ────────────────
    if st.session_state.get("target_col") and st.session_state.target_col in numeric_cols:
        target = st.session_state.target_col
        st.subheader(f"Correlation with target: `{target}`")
        st.caption("How strongly each feature relates to what you're trying to predict")

        target_corr = corr_matrix[target].drop(target).sort_values(key=abs, ascending=False)

        target_corr_df = pd.DataFrame({
            "Feature": target_corr.index,
            "Correlation": target_corr.values.round(3),
            "Abs correlation": abs(target_corr.values).round(3),
            "Strength": [interpret_correlation(v)[0] for v in target_corr.values]
        })

        fig_target = px.bar(
            target_corr_df,
            x="Feature",
            y="Correlation",
            color="Correlation",
            color_continuous_scale="RdBu_r",
            range_color=[-1, 1],
            title=f"Feature correlation with {target}",
            text="Correlation"
        )
        fig_target.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig_target.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_target, width='stretch')

        st.markdown("---")

    # ── column selector for deep dive ─────────────────────
    st.subheader("Deep dive — explore specific columns")
    st.caption("Select columns to see their exact correlation values and scatter plots")

    selected_cols = st.multiselect(
        "Choose columns to explore",
        options=numeric_cols,
        default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols
    )

    if len(selected_cols) < 2:
        st.info("Select at least 2 columns to see correlation details")
        return

    st.markdown("---")

    # ── selected columns mini heatmap ─────────────────────
    st.subheader("Correlation — selected columns")

    sub_corr = df[selected_cols].corr(method=method)

    fig_sub = px.imshow(
        sub_corr,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Correlation — selected columns",
        text_auto=".2f",
        aspect="auto"
    )
    st.plotly_chart(fig_sub, width='stretch')

    # ── correlation pairs table ───────────────────────────
    st.subheader("Correlation scores — all pairs")

    pairs = []
    for i in range(len(selected_cols)):
        for j in range(i + 1, len(selected_cols)):
            col_a = selected_cols[i]
            col_b = selected_cols[j]
            corr_val = sub_corr.loc[col_a, col_b]
            interp, _ = interpret_correlation(corr_val)

            # Also calculate p-value to show if correlation is statistically significant
            clean = df[[col_a, col_b]].dropna()
            _, p_value = stats.pearsonr(clean[col_a], clean[col_b])

            pairs.append({
                "Column A": col_a,
                "Column B": col_b,
                "Correlation": round(corr_val, 3),
                "Interpretation": interp,
                "P-value": round(p_value, 4),
                "Significant": "Yes" if p_value < 0.05 else "No"
            })

    pairs_df = pd.DataFrame(pairs).sort_values("Correlation", key=abs, ascending=False)
    st.dataframe(pairs_df, width='stretch')

    with st.expander("What is a p-value?"):
        st.markdown("""
A **p-value** tells you whether the correlation is statistically significant or just happened by chance.

- **p < 0.05** → correlation is statistically significant (less than 5% chance it's random)
- **p > 0.05** → correlation might just be noise — be careful relying on it

Example: If Age and Fare have correlation 0.3 but p = 0.4, that correlation is not reliable.
        """)

    st.markdown("---")

    # ── scatter plot explorer ─────────────────────────────
    st.subheader("Scatter plot explorer")
    st.caption("Pick any two columns to see their relationship visually")

    scatter_col1, scatter_col2 = st.columns(2)
    with scatter_col1:
        x_col = st.selectbox("X axis", options=selected_cols)
    with scatter_col2:
        remaining = [c for c in selected_cols if c != x_col]
        y_col = st.selectbox("Y axis", options=remaining if remaining else selected_cols)

    color_col = st.selectbox(
        "Color by (optional)",
        options=["None"] + categorical_cols
    )

    show_trend = st.checkbox("Show trendline", value=True)

    if x_col != y_col:
        color = None if color_col == "None" else color_col
        trendline = "ols" if show_trend else None

        fig_scatter = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color,
            trendline=trendline,
            title=f"Scatter: {x_col} vs {y_col}",
            marginal_x="histogram",
            marginal_y="histogram",
            hover_data=df.columns[:4].tolist()
        )
        st.plotly_chart(fig_scatter, width='stretch')

        # Show interpretation below scatter
        corr_val = df[[x_col, y_col]].dropna().corr().iloc[0, 1]
        interp, color_type = interpret_correlation(corr_val)

        if color_type == "error":
            st.error(f"Correlation = {round(corr_val, 3)} — {interp}")
        elif color_type == "warning":
            st.warning(f"Correlation = {round(corr_val, 3)} — {interp}")
        else:
            st.info(f"Correlation = {round(corr_val, 3)} — {interp}")