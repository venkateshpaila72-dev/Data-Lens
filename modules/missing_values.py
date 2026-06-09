import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt

from utils.helpers import get_column_types


def get_missing_info(df):
    # Calculate missing value stats for every column
    # We return a DataFrame so it's easy to display as a table
    missing_count = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing count": missing_count.values,
        "Missing %": missing_pct.round(1).values,
        "Present count": (len(df) - missing_count).values,
        "Data type": df.dtypes.values.astype(str)
    })

    # Only keep columns that actually have missing values
    missing_df = missing_df[missing_df["Missing count"] > 0]
    missing_df = missing_df.sort_values("Missing %", ascending=False)
    missing_df = missing_df.reset_index(drop=True)

    return missing_df


def suggest_imputation(df, col):
    # This is the smart recommendation engine
    # It looks at the column properties and suggests the best method
    numeric_cols, categorical_cols, _ = get_column_types(df)

    missing_pct = df[col].isnull().sum() / len(df) * 100

    # If more than 50% is missing, suggest dropping
    if missing_pct > 50:
        return "drop", "More than 50% of values are missing. Dropping this column is recommended."

    if col in categorical_cols:
        # For text/category columns, mode is the only sensible choice
        top_val = df[col].mode()[0] if not df[col].mode().empty else "N/A"
        return "mode", f"Categorical column — fill with most frequent value: '{top_val}'"

    if col in numeric_cols:
        # Check for outliers using IQR method
        # IQR = Interquartile Range = Q3 - Q1
        # Values outside 1.5 * IQR are considered outliers
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)][col].count()

        if outliers > 0:
            median_val = round(df[col].median(), 2)
            return "median", f"Outliers detected ({outliers} rows) — fill with median value: {median_val}"
        else:
            mean_val = round(df[col].mean(), 2)
            return "mean", f"No outliers — fill with mean value: {mean_val}"

    return "knn", "Complex column — KNN imputation recommended for best accuracy"


def show_missing_values(df):

    numeric_cols, categorical_cols, _ = get_column_types(df)

    # ── basic overview (auto shown) ───────────────────────
    total_cells = df.shape[0] * df.shape[1]
    total_missing = df.isnull().sum().sum()
    total_missing_pct = round(total_missing / total_cells * 100, 2)
    cols_with_missing = (df.isnull().sum() > 0).sum()

    # Show summary cards at the top — always visible
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total missing values", f"{total_missing:,}")
    with c2:
        st.metric("Missing %", f"{total_missing_pct}%")
    with c3:
        st.metric("Columns affected", cols_with_missing)
    with c4:
        st.metric("Complete columns", df.shape[1] - cols_with_missing)

    st.markdown("---")

    # ── missing values overview chart ─────────────────────
    # Show all columns with missing values as a bar chart
    # This gives the user the big picture immediately
    missing_df = get_missing_info(df)

    if len(missing_df) == 0:
        st.success("No missing values found in this dataset — it is complete!")
        return

    st.subheader("Missing values overview")

    fig = px.bar(
        missing_df,
        x="Column",
        y="Missing %",
        color="Missing %",
        color_continuous_scale="reds",
        title="Missing percentage per column",
        text="Missing %"
    )
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, width='stretch')

    st.markdown("---")

    # ── missing values heatmap ────────────────────────────
    # A heatmap shows WHERE values are missing in the dataset
    # Dark = missing, Light = present
    # This reveals patterns — e.g. if certain rows are always missing
    st.subheader("Missing values heatmap")
    st.caption("Dark cells = missing value. Helps spot patterns in missingness.")

    # We limit to first 100 rows so the chart isn't too big
    sample_df = df[missing_df["Column"].tolist()].head(100)

    fig2 = px.imshow(
        sample_df.isnull().astype(int),
        color_continuous_scale=["#e8f5e9", "#c62828"],
        title="Missing value pattern (first 100 rows)",
        aspect="auto"
    )
    fig2.update_coloraxes(showscale=False)
    st.plotly_chart(fig2, width='stretch')

    st.markdown("---")

    # ── detailed missing values table ─────────────────────
    st.subheader("Missing values detail")
    st.dataframe(missing_df, width='stretch')

    st.markdown("---")

    # ── column selector for deep dive ─────────────────────
    # Now user picks a column to get imputation recommendations
    st.subheader("Imputation recommendations")
    st.caption("Select a column with missing values to see the best way to handle it")

    missing_cols_list = missing_df["Column"].tolist()

    selected_col = st.selectbox(
        "Choose a column to analyze",
        options=missing_cols_list
    )

    if selected_col:

        method, explanation = suggest_imputation(df, selected_col)

        # Show the recommendation
        st.markdown(f"### Column: `{selected_col}`")

        # Color the recommendation box based on severity
        missing_pct = df[selected_col].isnull().sum() / len(df) * 100
        if missing_pct > 50:
            st.error(f"Recommendation: **Drop this column** — {explanation}")
        elif method in ["mean", "median"]:
            st.success(f"Recommendation: **{method.title()} imputation** — {explanation}")
        else:
            st.info(f"Recommendation: **{method.title()} imputation** — {explanation}")

        st.markdown("---")

        # ── explain all methods for this column ───────────
        st.markdown("### All imputation methods explained")
        st.caption("Here is what each method would do for this specific column")

        is_numeric = selected_col in numeric_cols

        # We show each method as an expander so it's not overwhelming
        if is_numeric:

            with st.expander("Mean imputation"):
                mean_val = round(df[selected_col].mean(), 2)
                st.markdown(f"""
**What it does:** Replaces all {df[selected_col].isnull().sum()} missing values with the mean: `{mean_val}`

**How mean is calculated:**
Sum of all values ÷ count of values = mean

**When to use:** When data is normally distributed (bell shaped) with no extreme outliers.

**When NOT to use:** When there are outliers. One extreme value like 999999 pulls the mean far from the typical value.

**Example:** Age column has values [20, 22, 25, NaN, 24]. Mean = (20+22+25+24)/4 = 22.75. So NaN becomes 22.75.
                """)

            with st.expander("Median imputation"):
                median_val = round(df[selected_col].median(), 2)
                st.markdown(f"""
**What it does:** Replaces all {df[selected_col].isnull().sum()} missing values with the median: `{median_val}`

**How median is calculated:**
Sort all values → pick the middle one

**When to use:** When data has outliers. Median is not affected by extreme values.

**When NOT to use:** When data has no outliers — mean is slightly more accurate in that case.

**Example:** Income column [30k, 35k, 40k, NaN, 500k]. Mean = 151k (pulled up by 500k). Median = 37.5k (much more realistic).
                """)

            with st.expander("KNN imputation"):
                st.markdown(f"""
**What it does:** Finds the K most similar rows to the one with the missing value, then uses their average to fill in the gap.

**How it works:**
1. Look at all other columns in the row with the missing value
2. Find K rows that are most similar overall (using Euclidean distance)
3. Average their values for the missing column
4. Use that average as the fill value

**When to use:** When missing values are related to other columns. For example, Age might be related to Pclass and Fare — so similar passengers probably have similar ages.

**When NOT to use:** Very large datasets — it can be slow because it compares every row to every other row.

**K value:** Typically K=5 (use 5 nearest neighbors). More K = smoother but slower.
                """)

            with st.expander("Forward fill"):
                st.markdown(f"""
**What it does:** Fills missing value with the value from the row immediately above it.

**How it works:**
Row 1: 22.0
Row 2: NaN  → becomes 22.0 (copied from row 1)
Row 3: 25.0
Row 4: NaN  → becomes 25.0 (copied from row 3)

**When to use:** Time series data — sensor readings, stock prices, daily temperatures. The most recent reading is usually the best estimate.

**When NOT to use:** Regular tabular data where row order has no meaning.
                """)

        else:
            with st.expander("Mode imputation"):
                mode_val = df[selected_col].mode()[0] if not df[selected_col].mode().empty else "N/A"
                st.markdown(f"""
**What it does:** Replaces all {df[selected_col].isnull().sum()} missing values with the most frequent value: `'{mode_val}'`

**How mode is calculated:**
Count how many times each value appears → pick the most common one

**When to use:** Always for categorical columns. Mean and median don't apply to text.

**Example:** Embarked column has values [S, C, S, NaN, S, Q]. Mode = S. So NaN becomes S.
                """)

            with st.expander("KNN imputation"):
                st.markdown(f"""
**What it does:** Finds the K most similar rows and uses their most common category value.

**When to use:** When the missing category is likely related to other columns.

**Example:** If Cabin is missing, KNN might look at Pclass and Fare to find similar passengers and use their Cabin value.
                """)

        st.markdown("---")

        # ── visual distribution ───────────────────────────
        # Show the distribution of the column so user can
        # visually understand the data before choosing a method
        st.subheader(f"Distribution of `{selected_col}` (non-missing values)")

        if is_numeric:
            fig3 = px.histogram(
                df[selected_col].dropna(),
                nbins=30,
                title=f"Distribution of {selected_col}",
                labels={"value": selected_col}
            )
            # Add vertical lines for mean and median
            mean_v = df[selected_col].mean()
            median_v = df[selected_col].median()
            fig3.add_vline(x=mean_v, line_dash="dash",
                          line_color="red",
                          annotation_text=f"Mean: {round(mean_v,1)}")
            fig3.add_vline(x=median_v, line_dash="dash",
                          line_color="blue",
                          annotation_text=f"Median: {round(median_v,1)}")
            st.plotly_chart(fig3, width='stretch')
            st.caption("Red = mean, Blue = median. If they are far apart, outliers exist → use median.")

        else:
            value_counts = df[selected_col].value_counts().reset_index()
            value_counts.columns = [selected_col, "Count"]
            fig3 = px.bar(
                value_counts,
                x=selected_col,
                y="Count",
                title=f"Value counts for {selected_col}"
            )
            st.plotly_chart(fig3, width='stretch')
            st.caption("The tallest bar is the mode — what will be used for imputation.")