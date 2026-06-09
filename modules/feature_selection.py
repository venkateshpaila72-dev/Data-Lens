import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder
from pandas.api.types import is_numeric_dtype

from utils.helpers import get_column_types


def encode_features(df, cols):
    df_encoded = df[cols].copy()
    encoders = {}

    for col in cols:

        if not pd.api.types.is_numeric_dtype(df_encoded[col]):
            le = LabelEncoder()

            df_encoded[col] = (
                df_encoded[col]
                .fillna("missing")
                .astype(str)
            )

            df_encoded[col] = le.fit_transform(df_encoded[col])

            encoders[col] = le

        else:
            df_encoded[col] = df_encoded[col].fillna(
                df_encoded[col].median()
            )

    return df_encoded, encoders

def detect_problem_type(df, target_col):
    unique_vals = df[target_col].nunique()

    if not pd.api.types.is_numeric_dtype(df[target_col]):
        return "classification"

    elif unique_vals <= 15:
        return "classification"

    else:
        return "regression"


def get_variance_info(df, feature_cols):

    variance_info = []

    for col in feature_cols:

        if pd.api.types.is_numeric_dtype(df[col]):

            var = float(df[col].var())

            variance_info.append({
                "Feature": col,
                "Type": "Numeric",
                "Value": str(round(var, 4)),
                "Useful": "Low variance" if var < 0.01 else "OK"
            })

        else:

            vc = (
                df[col]
                .fillna("Missing")
                .astype(str)
                .value_counts(normalize=True)
            )

            top_pct = vc.iloc[0] if len(vc) else 1.0
            top_value = vc.index[0] if len(vc) else "Unknown"

            variance_info.append({
                "Feature": col,
                "Type": "Categorical",
                "Value": f"{round(top_pct * 100, 1)}% are '{top_value}'",
                "Useful": "Low variance" if top_pct > 0.95 else "OK"
            })

    result = pd.DataFrame(variance_info)

    # Force every column to string except Useful
    result["Feature"] = result["Feature"].astype(str)
    result["Type"] = result["Type"].astype(str)
    result["Value"] = result["Value"].astype(str)
    result["Useful"] = result["Useful"].astype(str)

    return result
    variance_info = []

    for col in feature_cols:

        try:

            if pd.api.types.is_numeric_dtype(df[col]):

                var = df[col].var()

                variance_info.append({
                    "Feature": col,
                    "Type": "Numeric",
                    "Variance / Dominance": round(float(var), 4),
                    "Useful": "Low variance" if var < 0.01 else "OK"
                })

            else:

                series = (
                    df[col]
                    .fillna("Missing")
                    .astype(str)
                )

                vc = series.value_counts(normalize=True)

                top_pct = vc.iloc[0] if len(vc) > 0 else 1.0
                top_value = vc.index[0] if len(vc) > 0 else "Unknown"

                variance_info.append({
                    "Feature": col,
                    "Type": "Categorical",
                    "Variance / Dominance": (
                        f"{round(top_pct * 100, 1)}% "
                        f"are '{top_value}'"
                    ),
                    "Useful": "Low variance" if top_pct > 0.95 else "OK"
                })

        except Exception as e:

            variance_info.append({
                "Feature": col,
                "Type": str(df[col].dtype),
                "Variance / Dominance": f"Error: {str(e)}",
                "Useful": "Unknown"
            })

    return pd.DataFrame(variance_info)


def get_correlation_importance(df, feature_cols, target_col):
    # Simple correlation-based importance
    # Works only for numeric features vs numeric target
    numeric_cols, _, _ = get_column_types(df)
    importance = []

    for col in feature_cols:
        if col in numeric_cols and target_col in numeric_cols:
            corr = abs(df[[col, target_col]].dropna().corr().iloc[0, 1])
            importance.append({"Feature": col, "Importance": round(corr, 4)})
        else:
            importance.append({"Feature": col, "Importance": 0.0})

    imp_df = pd.DataFrame(importance).sort_values("Importance", ascending=False)
    imp_df["Rank"] = range(1, len(imp_df) + 1)
    return imp_df


def get_tree_importance(df, feature_cols, target_col, problem_type):
    # Random Forest feature importance
    # Most reliable method — works for both linear and non-linear relationships
    # Also works for categorical features (after encoding)

    all_cols = feature_cols + [target_col]
    df_clean = df[all_cols].dropna()

    if len(df_clean) < 10:
        return None

    X = df_clean[feature_cols]
    y = df_clean[target_col]

    # Encode everything
    X_encoded, _ = encode_features(df_clean, feature_cols)

    if problem_type == "classification":
        le = LabelEncoder()
        y_encoded = le.fit_transform(y.astype(str))
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        y_encoded = y.fillna(y.median())
        model = RandomForestRegressor(n_estimators=100, random_state=42)

    try:
        model.fit(X_encoded, y_encoded)
        importances = model.feature_importances_

        imp_df = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": importances.round(4)
        }).sort_values("Importance", ascending=False)
        imp_df["Rank"] = range(1, len(imp_df) + 1)
        imp_df["Importance %"] = (imp_df["Importance"] * 100).round(1).astype(str) + "%"

        return imp_df

    except Exception as e:
        st.error(f"Could not calculate tree importance: {e}")
        return None


def get_mutual_info_importance(df, feature_cols, target_col, problem_type):
    # Mutual information measures how much knowing a feature
    # reduces uncertainty about the target
    # Works for any kind of relationship — not just linear
    all_cols = feature_cols + [target_col]
    df_clean = df[all_cols].dropna()

    if len(df_clean) < 10:
        return None

    X_encoded, _ = encode_features(df_clean, feature_cols)

    y = df_clean[target_col]
    if problem_type == "classification":
        le = LabelEncoder()
        y_encoded = le.fit_transform(y.astype(str))
        mi_scores = mutual_info_classif(X_encoded, y_encoded, random_state=42)
    else:
        y_encoded = y.fillna(y.median())
        mi_scores = mutual_info_regression(X_encoded, y_encoded, random_state=42)

    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Mutual Info Score": mi_scores.round(4)
    }).sort_values("Mutual Info Score", ascending=False)
    imp_df["Rank"] = range(1, len(imp_df) + 1)

    return imp_df


def show_feature_selection(df):

    numeric_cols, categorical_cols, _ = get_column_types(df)
    all_cols = df.columns.tolist()

    # ── auto shown: all columns overview ──────────────────
    st.subheader("All available columns")
    st.caption("Overview of every column — use this to decide what to include as features")

    col_overview = []
    for col in all_cols:
        col_overview.append({
            "Column": col,
            "Type": "Numeric" if col in numeric_cols else "Categorical",
            "Unique values": df[col].nunique(),
            "Missing %": f"{round(df[col].isnull().sum()/len(df)*100, 1)}%",
            "Suggested role": "Feature" if col not in [
                "id", "ID", "Id", "PassengerId", "index", "Index"
            ] else "Drop (ID column)"
        })

    st.dataframe(pd.DataFrame(col_overview), width='stretch')

    st.markdown("---")

    # ── target column selector ────────────────────────────
    st.subheader("Step 1 — Select target column")
    st.caption("The target is what you want to predict. Everything else becomes a feature.")

    target_col = st.selectbox(
        "Select target column",
        options=["-- not selected --"] + all_cols,
        index=0
    )

    if target_col != "-- not selected --":
        # Save to session state so other pages can use it
        st.session_state.target_col = target_col

        problem_type = detect_problem_type(df, target_col)

        if problem_type == "classification":
            st.success(f"Problem type detected: **Classification** — predicting which category `{target_col}` belongs to")
            st.caption(f"Unique values in target: {df[target_col].unique()[:10]}")
        else:
            st.success(f"Problem type detected: **Regression** — predicting the numeric value of `{target_col}`")
            st.caption(f"Target range: {df[target_col].min()} to {df[target_col].max()}")

        st.markdown("---")

        # ── feature selector ──────────────────────────────
        st.subheader("Step 2 — Select candidate features")
        st.caption("Pick the columns you want to evaluate as features. Exclude ID columns and leakage columns.")

        available_features = [col for col in all_cols if col != target_col]

        selected_features = st.multiselect(
            "Choose features to evaluate",
            options=available_features,
            default=[col for col in available_features if col.lower() not in
                    ["passengerid", "id", "name", "ticket", "cabin", "index"]]
        )

        if not selected_features:
            st.info("Select at least one feature to continue")
            return

        st.markdown("---")

        # ── variance check ────────────────────────────────
        st.subheader("Step 3 — Variance check")
        st.caption("Features with very low variance carry almost no information for the model")

        variance_df = get_variance_info(df, selected_features)

        st.dataframe(variance_df.astype(str),width='stretch')

        low_var = variance_df[variance_df["Useful"] == "Low variance"]["Feature"].tolist()
        if low_var:
            st.warning(f"Low variance features: {', '.join(low_var)} — consider removing these")
        else:
            st.success("All selected features have sufficient variance")

        st.markdown("---")

        # ── feature importance method selector ────────────
        st.subheader("Step 4 — Feature importance")
        st.caption("Choose a method to rank how useful each feature is for predicting the target")

        imp_method = st.radio(
            "Importance method",
            options=[
                "Tree-based (Random Forest)",
                "Mutual Information",
                "Correlation (numeric only)"
            ],
            horizontal=True
        )

        with st.expander("Which method should I use?"):
            st.markdown("""
| Method | Best for | Limitation |
|---|---|---|
| **Tree-based** | Any data type, non-linear relationships | Slower on large datasets |
| **Mutual Information** | Any relationship type, catches non-linear patterns | Can be noisy on small datasets |
| **Correlation** | Quick check, numeric features only | Only detects linear relationships |

**Recommendation:** Use Tree-based for best results. Use Correlation as a quick sanity check.
            """)

        # ── run importance ────────────────────────────────
        if st.button("Calculate feature importance", type="primary"):

            with st.spinner("Calculating feature importance..."):

                if imp_method == "Tree-based (Random Forest)":
                    imp_df = get_tree_importance(df, selected_features, target_col, problem_type)
                    method_name = "Random Forest"

                elif imp_method == "Mutual Information":
                    imp_df = get_mutual_info_importance(df, selected_features, target_col, problem_type)
                    method_name = "Mutual Information"

                else:
                    imp_df = get_correlation_importance(df, selected_features, target_col)
                    method_name = "Correlation"

            if imp_df is not None and len(imp_df) > 0:

                # Store recommended features in session state
                score_col = [c for c in imp_df.columns if c not in ["Feature", "Rank", "Importance %"]][0]
                top_features = imp_df[imp_df[score_col] > 0]["Feature"].tolist()
                st.session_state["recommended_features"] = top_features

                # ── importance bar chart ──────────────────
                st.subheader(f"Feature importance — {method_name}")

                fig_imp = px.bar(
                    imp_df,
                    x=score_col,
                    y="Feature",
                    orientation="h",
                    color=score_col,
                    color_continuous_scale="blues",
                    title=f"Feature importance ({method_name})",
                    text=score_col
                )
                fig_imp.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                fig_imp.update_layout(
                    yaxis=dict(categoryorder='total ascending'),
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_imp, width='stretch')

                # ── importance table ──────────────────────
                st.dataframe(imp_df, width='stretch')

                st.markdown("---")

                # ── recommendations ───────────────────────
                st.subheader("Feature selection recommendations")

                # Top features (above median importance)
                median_imp = imp_df[score_col].median()
                strong_features = imp_df[imp_df[score_col] > median_imp]["Feature"].tolist()
                weak_features = imp_df[imp_df[score_col] <= median_imp]["Feature"].tolist()

                col_a, col_b = st.columns(2)

                with col_a:
                    st.success(f"**Recommended features ({len(strong_features)})**")
                    for f in strong_features:
                        score = imp_df[imp_df["Feature"] == f][score_col].values[0]
                        st.markdown(f"✅ `{f}` — score: {round(score, 4)}")

                with col_b:
                    st.warning(f"**Consider dropping ({len(weak_features)})**")
                    for f in weak_features:
                        score = imp_df[imp_df["Feature"] == f][score_col].values[0]
                        st.markdown(f"⚠️ `{f}` — score: {round(score, 4)}")

                st.markdown("---")

                # ── feature interaction heatmap ───────────
                st.subheader("Feature correlation heatmap")
                st.caption("Check for redundant features — highly correlated features carry duplicate information")

                num_features = [f for f in selected_features if f in numeric_cols]
                if len(num_features) >= 2:
                    corr_matrix = df[num_features].corr()
                    fig_corr = px.imshow(
                        corr_matrix,
                        color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1,
                        title="Feature correlation matrix",
                        text_auto=".2f",
                        aspect="auto"
                    )
                    st.plotly_chart(fig_corr, width='stretch')

                # ── save selection for models phase ───────
                st.markdown("---")
                st.subheader("Confirm feature selection for modelling")
                st.caption("These features will be pre-filled in the Models section")

                final_features = st.multiselect(
                    "Final selected features",
                    options=selected_features,
                    default=strong_features
                )

                if final_features:
                    st.session_state["final_features"] = final_features
                    st.session_state["target_col"] = target_col
                    st.session_state["problem_type"] = problem_type
                    st.success(f"Saved! {len(final_features)} features selected for modelling → go to Models section")

    else:
        st.info("Select a target column above to begin feature selection analysis")