import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.helpers import get_column_types


def show_visualization(df):

    numeric_cols, categorical_cols, datetime_cols = get_column_types(df)
    all_cols = numeric_cols + categorical_cols + datetime_cols

    # ── auto shown: column overview ───────────────────────
    st.subheader("Available columns")
    st.caption("Here are all columns and their types — use them to build charts below")

    col_overview = []
    for col in df.columns:
        if col in numeric_cols:
            col_type = "Numeric"
            compatible = "Bar, Scatter, Line, Histogram, Box, Violin, Bubble"
        elif col in categorical_cols:
            col_type = "Categorical"
            compatible = "Bar, Pie, Box, Violin, Heatmap"
        elif col in datetime_cols:
            col_type = "Datetime"
            compatible = "Line"
        else:
            col_type = "Other"
            compatible = "Bar"

        col_overview.append({
            "Column": col,
            "Type": col_type,
            "Unique values": df[col].nunique(),
            "Compatible charts": compatible
        })

    st.dataframe(pd.DataFrame(col_overview), width='stretch')

    st.markdown("---")

    # ── chart builder ─────────────────────────────────────
    st.subheader("Chart builder")
    st.caption("Pick a chart type and columns — the chart will appear below")

    # Chart type selector
    chart_type = st.selectbox(
        "Select chart type",
        options=[
            "Bar chart",
            "Scatter plot",
            "Line chart",
            "Histogram",
            "Box plot",
            "Violin plot",
            "Pie chart",
            "Bubble chart",
            "Heatmap"
        ]
    )

    st.markdown("---")

    # ── show explanation of selected chart ────────────────
    chart_explanations = {
        "Bar chart": "Compares values across categories. X axis = category, Y axis = value.",
        "Scatter plot": "Shows relationship between two numeric columns. Each dot = one row.",
        "Line chart": "Shows trends — best for time series or ordered data.",
        "Histogram": "Shows distribution of one numeric column. Taller bars = more common values.",
        "Box plot": "Shows Q1, median, Q3, and outliers. Great for comparing distributions.",
        "Violin plot": "Like a box plot but also shows the full distribution shape.",
        "Pie chart": "Shows proportions. Best when you have fewer than 6 categories.",
        "Bubble chart": "Scatter plot with bubble size as a third variable.",
        "Heatmap": "Shows values across two categorical dimensions using color intensity."
    }

    st.info(f"**{chart_type}:** {chart_explanations[chart_type]}")

    st.markdown("---")

    # ── column selectors based on chart type ──────────────
    fig = None

    if chart_type == "Bar chart":
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("X axis (category)", options=categorical_cols + numeric_cols)
        with col2:
            y_col = st.selectbox("Y axis (value)", options=numeric_cols)

        color_col = st.selectbox(
            "Color by (optional)",
            options=["None"] + categorical_cols
        )

        agg_func = st.radio(
            "Aggregation",
            options=["mean", "sum", "count", "median"],
            horizontal=True
        )

        if st.button("Generate chart"):
            if color_col == "None":
                agg_df = df.groupby(x_col)[y_col].agg(agg_func).reset_index()
                fig = px.bar(
                    agg_df,
                    x=x_col,
                    y=y_col,
                    title=f"{agg_func.title()} of {y_col} by {x_col}",
                    color=y_col,
                    color_continuous_scale="blues"
                )
                fig.update_layout(coloraxis_showscale=False)
            else:
                agg_df = df.groupby([x_col, color_col])[y_col].agg(agg_func).reset_index()
                fig = px.bar(
                    agg_df,
                    x=x_col,
                    y=y_col,
                    color=color_col,
                    barmode="group",
                    title=f"{agg_func.title()} of {y_col} by {x_col} colored by {color_col}"
                )

    elif chart_type == "Scatter plot":
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("X axis (numeric)", options=numeric_cols)
        with col2:
            y_col = st.selectbox("Y axis (numeric)", options=numeric_cols, index=min(1, len(numeric_cols)-1))

        color_col = st.selectbox(
            "Color by (optional)",
            options=["None"] + categorical_cols + numeric_cols
        )

        show_trendline = st.checkbox("Show trendline", value=True)

        if st.button("Generate chart"):
            color = None if color_col == "None" else color_col
            trendline = "ols" if show_trendline else None

            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color=color,
                trendline=trendline,
                title=f"{x_col} vs {y_col}",
                hover_data=df.columns[:4].tolist()
            )

    elif chart_type == "Line chart":
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("X axis", options=all_cols)
        with col2:
            y_cols = st.multiselect(
                "Y axis (can select multiple)",
                options=numeric_cols,
                default=numeric_cols[:1]
            )

        color_col = st.selectbox(
            "Group by (optional)",
            options=["None"] + categorical_cols
        )

        if st.button("Generate chart"):
            if y_cols:
                if color_col == "None":
                    fig = px.line(
                        df.sort_values(x_col),
                        x=x_col,
                        y=y_cols,
                        title=f"Line chart — {', '.join(y_cols)} over {x_col}"
                    )
                else:
                    if len(y_cols) == 1:
                        fig = px.line(
                            df.sort_values(x_col),
                            x=x_col,
                            y=y_cols[0],
                            color=color_col,
                            title=f"{y_cols[0]} over {x_col} grouped by {color_col}"
                        )
                    else:
                        st.warning("Select only one Y column when grouping by a category")

    elif chart_type == "Histogram":
        x_col = st.selectbox("Column", options=numeric_cols)

        col1, col2 = st.columns(2)
        with col1:
            n_bins = st.slider("Number of bins", min_value=5, max_value=100, value=30)
        with col2:
            color_col = st.selectbox(
                "Split by (optional)",
                options=["None"] + categorical_cols
            )

        if st.button("Generate chart"):
            color = None if color_col == "None" else color_col
            fig = px.histogram(
                df,
                x=x_col,
                nbins=n_bins,
                color=color,
                title=f"Distribution of {x_col}",
                marginal="box",
                barmode="overlay" if color else None,
                opacity=0.7
            )

    elif chart_type == "Box plot":
        col1, col2 = st.columns(2)
        with col1:
            y_col = st.selectbox("Value column (numeric)", options=numeric_cols)
        with col2:
            x_col = st.selectbox(
                "Group by (optional)",
                options=["None"] + categorical_cols
            )

        show_points = st.checkbox("Show individual points", value=False)
        points = "all" if show_points else "outliers"

        if st.button("Generate chart"):
            x = None if x_col == "None" else x_col
            fig = px.box(
                df,
                x=x,
                y=y_col,
                color=x,
                points=points,
                title=f"Box plot of {y_col}" + (f" by {x_col}" if x else "")
            )

    elif chart_type == "Violin plot":
        col1, col2 = st.columns(2)
        with col1:
            y_col = st.selectbox("Value column (numeric)", options=numeric_cols)
        with col2:
            x_col = st.selectbox(
                "Group by (optional)",
                options=["None"] + categorical_cols
            )

        if st.button("Generate chart"):
            x = None if x_col == "None" else x_col
            fig = px.violin(
                df,
                x=x,
                y=y_col,
                color=x,
                box=True,      # include box plot inside violin
                points="outliers",
                title=f"Violin plot of {y_col}" + (f" by {x_col}" if x else "")
            )

    elif chart_type == "Pie chart":
        names_col = st.selectbox("Category column", options=categorical_cols)

        if df[names_col].nunique() > 10:
            st.warning(f"'{names_col}' has {df[names_col].nunique()} unique values. Pie charts work best with fewer than 10 categories.")
            top_n = st.slider("Show top N categories", min_value=3, max_value=10, value=6)
        else:
            top_n = df[names_col].nunique()

        if st.button("Generate chart"):
            vc = df[names_col].value_counts().head(top_n).reset_index()
            vc.columns = [names_col, "Count"]
            fig = px.pie(
                vc,
                names=names_col,
                values="Count",
                title=f"Proportion of {names_col}"
            )

    elif chart_type == "Bubble chart":
        col1, col2, col3 = st.columns(3)
        with col1:
            x_col = st.selectbox("X axis", options=numeric_cols)
        with col2:
            y_col = st.selectbox("Y axis", options=numeric_cols, index=min(1, len(numeric_cols)-1))
        with col3:
            size_col = st.selectbox("Bubble size", options=numeric_cols, index=min(2, len(numeric_cols)-1))

        color_col = st.selectbox(
            "Color by (optional)",
            options=["None"] + categorical_cols
        )

        if st.button("Generate chart"):
            color = None if color_col == "None" else color_col

            # Remove rows where size column is negative or zero
            # Bubble size must be positive
            plot_df = df[df[size_col] > 0].copy()

            fig = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                size=size_col,
                color=color,
                title=f"{x_col} vs {y_col} (bubble size = {size_col})",
                hover_data=df.columns[:4].tolist()
            )

    elif chart_type == "Heatmap":
        col1, col2 = st.columns(2)
        with col1:
            x_col = st.selectbox("X axis (category)", options=categorical_cols)
        with col2:
            y_col = st.selectbox(
                "Y axis (category)",
                options=categorical_cols,
                index=min(1, len(categorical_cols)-1)
            )

        value_col = st.selectbox("Values (numeric)", options=numeric_cols)
        agg_func = st.radio(
            "Aggregation",
            options=["mean", "sum", "count"],
            horizontal=True
        )

        if st.button("Generate chart"):
            pivot_df = df.groupby([x_col, y_col])[value_col].agg(agg_func).reset_index()
            pivot_table = pivot_df.pivot(index=y_col, columns=x_col, values=value_col)

            fig = px.imshow(
                pivot_table,
                title=f"{agg_func.title()} of {value_col} by {x_col} and {y_col}",
                color_continuous_scale="blues",
                aspect="auto"
            )

    # ── render the chart ──────────────────────────────────
    if fig:
        st.plotly_chart(fig, width='stretch')

        # Chart insights
        st.markdown("---")
        st.subheader("Chart insights")

        if chart_type == "Scatter plot" and 'x_col' in dir() and 'y_col' in dir():
            try:
                corr = df[[x_col, y_col]].dropna().corr().iloc[0, 1]
                corr_strength = abs(corr)
                if corr_strength > 0.7:
                    direction = "positive" if corr > 0 else "negative"
                    st.success(f"Strong {direction} correlation detected: {round(corr, 3)}")
                elif corr_strength > 0.4:
                    direction = "positive" if corr > 0 else "negative"
                    st.warning(f"Moderate {direction} correlation: {round(corr, 3)}")
                else:
                    st.info(f"Weak or no correlation: {round(corr, 3)}")
            except Exception:
                pass

        elif chart_type == "Bar chart":
            st.info("Tip: Look for the tallest and shortest bars — they show the highest and lowest performing categories.")

        elif chart_type == "Histogram":
            st.info("Tip: If the histogram is bell-shaped the data is normally distributed. If it has a long tail it is skewed.")

        elif chart_type == "Box plot":
            st.info("Tip: Dots outside the whiskers are outliers. A box far from center means skewed distribution.")