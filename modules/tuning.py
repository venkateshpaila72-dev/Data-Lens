import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier, XGBRegressor

from utils.helpers import get_column_types


def get_param_grid(model_name, search_type):
    # Parameter grids for each model
    # GridSearch uses exact values, RandomSearch uses distributions

    grids = {
        "Logistic Regression": {
            "C": [0.001, 0.01, 0.1, 1, 10, 100],
            "solver": ["lbfgs", "liblinear"],
            "max_iter": [100, 500, 1000]
        },
        "Decision Tree": {
            "max_depth": [3, 5, 7, 10, 15, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4, 8],
            "criterion": ["gini", "entropy"]
        },
        "Random Forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]
        },
        "KNN": {
            "n_neighbors": [3, 5, 7, 9, 11, 15],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan", "minkowski"]
        },
        "SVM": {
            "C": [0.1, 1, 10, 100],
            "kernel": ["rbf", "linear", "poly"],
            "gamma": ["scale", "auto"]
        },
        "XGBoost": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0]
        },
        "Linear Regression": {},
        "Ridge Regression": {
            "alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000]
        },
        "Lasso Regression": {
            "alpha": [0.001, 0.01, 0.1, 1, 10, 100]
        },
        "Decision Tree (Regressor)": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]
        },
        "Random Forest (Regressor)": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 10, None],
            "min_samples_split": [2, 5, 10]
        },
        "XGBoost (Regressor)": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2]
        }
    }
    return grids.get(model_name, {})


def get_param_descriptions(model_name):
    # Plain English explanations of each parameter
    descriptions = {
        "Logistic Regression": {
            "C": "Regularization strength. Smaller = stronger regularization = simpler model. Larger = less regularization = more complex. Default: 1.0",
            "solver": "Algorithm used to find optimal coefficients. 'lbfgs' is good for most cases. 'liblinear' is better for small datasets.",
            "max_iter": "Maximum number of iterations for the solver to converge. Increase if model warns about convergence."
        },
        "Decision Tree": {
            "max_depth": "How deep the tree can grow. None = unlimited (overfits). Lower values = simpler model = less overfitting.",
            "min_samples_split": "Minimum samples needed to split a node. Higher = more conservative tree = less overfitting.",
            "min_samples_leaf": "Minimum samples required at leaf nodes. Higher = smoother model = less overfitting.",
            "criterion": "How to measure split quality. 'gini' = Gini impurity. 'entropy' = information gain. Usually similar results."
        },
        "Random Forest": {
            "n_estimators": "Number of trees to build. More trees = better accuracy but slower. 100-200 is usually good.",
            "max_depth": "Maximum depth of each tree. None = unlimited. Limiting depth reduces overfitting.",
            "min_samples_split": "Minimum samples to split a node. Higher = simpler trees.",
            "min_samples_leaf": "Minimum samples at leaf nodes. Higher = smoother predictions."
        },
        "KNN": {
            "n_neighbors": "How many nearest neighbors to consider. Low K = complex boundary = overfitting. High K = smooth boundary = underfitting.",
            "weights": "'uniform' = all neighbors equal vote. 'distance' = closer neighbors count more.",
            "metric": "How to measure distance between points. 'euclidean' = straight line. 'manhattan' = grid distance."
        },
        "SVM": {
            "C": "Penalty for misclassification. High C = tries to classify all points correctly = may overfit. Low C = allows some errors = better generalization.",
            "kernel": "Maps data to higher dimensions. 'rbf' handles non-linear data. 'linear' for linearly separable data. 'poly' for polynomial boundaries.",
            "gamma": "How far each training sample's influence reaches. 'scale' is usually best. 'auto' uses 1/n_features."
        },
        "XGBoost": {
            "n_estimators": "Number of trees. More = better but slower. Watch for overfitting with too many.",
            "max_depth": "Maximum tree depth. Lower = simpler model. 3-7 is usually optimal.",
            "learning_rate": "How much each tree contributes. Lower = more conservative learning. Lower rate needs more trees.",
            "subsample": "Fraction of data used per tree. < 1.0 adds randomness and prevents overfitting.",
            "colsample_bytree": "Fraction of features used per tree. < 1.0 adds randomness and prevents overfitting."
        },
        "Ridge Regression": {
            "alpha": "Regularization strength. Higher = stronger penalty on large coefficients = simpler model = less overfitting."
        },
        "Lasso Regression": {
            "alpha": "Regularization strength. Higher = more coefficients pushed to zero = automatic feature selection."
        }
    }
    return descriptions.get(model_name, {})


def get_base_model(model_name, problem_type):
    # Return fresh model instance
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
            if problem_type == "classification"
            else DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42)
            if problem_type == "classification"
            else RandomForestRegressor(random_state=42),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(probability=True, random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0)
            if problem_type == "classification"
            else XGBRegressor(random_state=42, verbosity=0),
        "Ridge Regression": Ridge(random_state=42),
        "Lasso Regression": Lasso(random_state=42),
    }
    return models.get(model_name)


def encode_for_tuning(df, feature_cols, target_col, problem_type):
    # Same encoding logic as models.py
    df_work = df[feature_cols + [target_col]].copy()
    df_work = df_work.dropna(subset=[target_col])

    X = df_work[feature_cols].copy()
    y = df_work[target_col].copy()

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if categorical_features:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X[categorical_features] = cat_imputer.fit_transform(X[categorical_features])
        for col in categorical_features:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    if numeric_features:
        num_imputer = SimpleImputer(strategy="median")
        X[numeric_features] = num_imputer.fit_transform(X[numeric_features])

    X = X.astype(float)

    if problem_type == "classification" and y.dtype == "object":
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))
    elif problem_type == "regression":
        y = pd.to_numeric(y, errors="coerce").fillna(
            pd.to_numeric(y, errors="coerce").median()
        )

    return X, np.array(y)


def show_tuning(df):

    all_cols = df.columns.tolist()

    # ── check if models phase was run ─────────────────────
    trained = st.session_state.get("trained_models")
    best_model_name = st.session_state.get("best_model_name")
    model_results = st.session_state.get("model_results")

    # ── auto shown: best model from phase 9 ───────────────
    st.subheader("Results from Models phase")

    if model_results is not None:
        st.success(f"Best model from Phase 9: **{best_model_name}**")
        st.dataframe(model_results, width='stretch')
    else:
        st.info("Run the Models phase first to see results here. You can still tune manually below.")

    st.markdown("---")

    # ── setup ─────────────────────────────────────────────
    st.subheader("Step 1 — Setup")

    col1, col2 = st.columns(2)

    with col1:
        # Target column
        pre_target = st.session_state.get("target_col")
        target_options = ["-- select --"] + all_cols
        default_idx = target_options.index(pre_target) \
            if pre_target in target_options else 0

        target_col = st.selectbox(
            "Target column",
            options=target_options,
            index=default_idx
        )

    with col2:
        # Problem type
        if target_col != "-- select --":
            unique_vals = df[target_col].nunique()
            dtype = df[target_col].dtype
            if dtype == "object" or unique_vals <= 15:
                problem_type = "classification"
                st.success("Classification problem")
            else:
                problem_type = "regression"
                st.success("Regression problem")
        else:
            problem_type = "classification"

    if target_col == "-- select --":
        st.warning("Select a target column to continue")
        return

    # Feature selector
    available = [c for c in all_cols if c != target_col]
    pre_features = st.session_state.get("final_features", [])
    default_features = [f for f in pre_features if f in available] if pre_features else [
        c for c in available if c.lower() not in
        ["passengerid", "id", "name", "ticket", "cabin", "index"]
    ]

    selected_features = st.multiselect(
        "Features to use",
        options=available,
        default=default_features
    )

    if not selected_features:
        st.info("Select features to continue")
        return

    st.markdown("---")

    # ── model selector ────────────────────────────────────
    st.subheader("Step 2 — Choose model to tune")

    classification_models = [
        "Logistic Regression", "Decision Tree", "Random Forest",
        "KNN", "SVM", "XGBoost"
    ]
    regression_models = [
        "Linear Regression", "Ridge Regression", "Lasso Regression",
        "Decision Tree", "Random Forest", "XGBoost"
    ]

    model_options = classification_models if problem_type == "classification" \
        else regression_models

    # Pre-select best model from phase 9
    default_model_idx = 0
    if best_model_name and best_model_name in model_options:
        default_model_idx = model_options.index(best_model_name)

    selected_model = st.selectbox(
        "Model to tune",
        options=model_options,
        index=default_model_idx
    )

    st.markdown("---")

    # ── parameter explanations ────────────────────────────
    st.subheader("Step 3 — Understand the parameters")
    st.caption("Read what each parameter does before tuning")

    param_desc = get_param_descriptions(selected_model)
    param_grid = get_param_grid(selected_model, "grid")

    if not param_grid:
        st.info(f"{selected_model} has no hyperparameters to tune.")
        return

    for param, desc in param_desc.items():
        if param in param_grid:
            with st.expander(f"Parameter: `{param}`"):
                st.markdown(f"**What it does:** {desc}")
                st.markdown(f"**Values to try:** `{param_grid[param]}`")

    st.markdown("---")

    # ── search method ─────────────────────────────────────
    st.subheader("Step 4 — Choose search method")

    search_method = st.radio(
        "Search method",
        options=["GridSearchCV", "RandomizedSearchCV"],
        horizontal=True
    )

    with st.expander("GridSearch vs RandomizedSearch — which to use?"):
        st.markdown("""
| | GridSearchCV | RandomizedSearchCV |
|---|---|---|
| **How it works** | Tries every combination | Tries random subset of combinations |
| **Speed** | Slower | Much faster |
| **Coverage** | Complete | Partial |
| **Best for** | Small parameter grids | Large parameter grids |
| **When to use** | < 50 combinations | > 50 combinations |

**Rule of thumb:** Start with RandomizedSearch to narrow down, then GridSearch on the best range.
        """)

    cv_folds = st.slider("Cross-validation folds", min_value=3, max_value=10, value=5)

    if search_method == "RandomizedSearchCV":
        n_iter = st.slider(
            "Number of random combinations to try",
            min_value=5, max_value=50, value=20
        )
        st.caption(f"Will try {n_iter} random combinations out of all possible")

    st.markdown("---")

    # ── custom parameter ranges ───────────────────────────
    st.subheader("Step 5 — Customize parameter ranges (optional)")
    st.caption("Leave as default or adjust the ranges you want to search")

    custom_params = {}
    for param, values in param_grid.items():
        custom_params[param] = st.multiselect(
            f"`{param}`",
            options=values,
            default=values
        )

    # Filter out empty selections
    custom_params = {k: v for k, v in custom_params.items() if v}

    if not custom_params:
        st.warning("Select at least one value for each parameter")
        return

    # Total combinations calculation
    total_combinations = 1
    for v in custom_params.values():
        total_combinations *= len(v)

    st.info(f"Total combinations: **{total_combinations}** "
            f"× {cv_folds} folds = **{total_combinations * cv_folds}** model fits")

    st.markdown("---")

    # ── run tuning ────────────────────────────────────────
    st.subheader("Step 6 — Run parameter tuning")

    if st.button("Start parameter tuning", type="primary"):

        with st.spinner("Encoding data..."):
            try:
                X, y = encode_for_tuning(df, selected_features, target_col, problem_type)
            except Exception as e:
                st.error(f"Data preparation failed: {e}")
                return

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        base_model = get_base_model(selected_model, problem_type)

        if base_model is None:
            st.error(f"Could not create model: {selected_model}")
            return

        scoring = "accuracy" if problem_type == "classification" else "r2"

        if problem_type == "classification":
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        else:
            cv = cv_folds

        with st.spinner(f"Running {search_method} — this may take a minute..."):
            try:
                if search_method == "GridSearchCV":
                    searcher = GridSearchCV(
                        base_model,
                        custom_params,
                        cv=cv,
                        scoring=scoring,
                        n_jobs=-1,       # use all CPU cores
                        verbose=0
                    )
                else:
                    searcher = RandomizedSearchCV(
                        base_model,
                        custom_params,
                        n_iter=min(n_iter, total_combinations),
                        cv=cv,
                        scoring=scoring,
                        n_jobs=-1,
                        random_state=42,
                        verbose=0
                    )

                searcher.fit(X_scaled, y)

            except Exception as e:
                st.error(f"Tuning failed: {e}")
                return

        # Save results to session state
        st.session_state["tuning_results"] = {
            "searcher": searcher,
            "X_scaled": X_scaled,
            "y": y,
            "model_name": selected_model,
            "problem_type": problem_type,
            "scoring": scoring,
            "features": selected_features
        }
        st.session_state["tuning_done"] = True

    # ── show tuning results ───────────────────────────────
    if st.session_state.get("tuning_done") and \
       st.session_state.get("tuning_results") is not None:

        tuning = st.session_state["tuning_results"]
        searcher = tuning["searcher"]
        problem_type_saved = tuning["problem_type"]
        model_name_saved = tuning["model_name"]

        st.markdown("---")
        st.subheader("Tuning results")

        # ── best parameters ───────────────────────────────
        st.markdown("### Best parameters found")

        best_params_df = pd.DataFrame([{
            "Parameter": k,
            "Best value": str(v)
        } for k, v in searcher.best_params_.items()])

        st.dataframe(best_params_df, width='stretch')

        # ── before vs after ───────────────────────────────
        st.markdown("### Before vs After tuning")

        best_cv_score = round(searcher.best_score_, 4)

        # Get default model score from phase 9 results
        default_score = None
        if model_results is not None and model_name_saved in model_results["Model"].values:
            score_col = "CV Score (mean)" if "CV Score (mean)" in model_results.columns \
                else "CV R² (mean)" if "CV R² (mean)" in model_results.columns \
                else None
            if score_col:
                row = model_results[model_results["Model"] == model_name_saved]
                if len(row) > 0:
                    default_score = row[score_col].values[0]

        metric_label = "Accuracy" if problem_type_saved == "classification" else "R²"

        b1, b2, b3 = st.columns(3)
        with b1:
            if default_score:
                st.metric("Default score", round(default_score, 4))
            else:
                st.metric("Default score", "N/A")
        with b2:
            st.metric(f"Tuned score ({metric_label})", best_cv_score)
        with b3:
            if default_score:
                improvement = round(best_cv_score - default_score, 4)
                st.metric(
                    "Improvement",
                    f"+{improvement}" if improvement >= 0 else str(improvement),
                    delta=improvement
                )

        st.markdown("---")

        # ── all results ranked ────────────────────────────
        st.markdown("### All combinations ranked")
        st.caption("Every parameter combination that was tried, sorted by score")

        cv_results = pd.DataFrame(searcher.cv_results_)

        # Get parameter columns
        param_cols = [c for c in cv_results.columns if c.startswith("param_")]
        display_cols = param_cols + ["mean_test_score", "std_test_score", "rank_test_score"]
        display_cols = [c for c in display_cols if c in cv_results.columns]

        results_display = cv_results[display_cols].sort_values(
            "rank_test_score"
        ).reset_index(drop=True)

        # Rename columns for clarity
        results_display.columns = [
            c.replace("param_", "").replace("mean_test_score", "CV Score")
             .replace("std_test_score", "Std").replace("rank_test_score", "Rank")
            for c in results_display.columns
        ]
        results_display["CV Score"] = results_display["CV Score"].round(4)
        results_display["Std"] = results_display["Std"].round(4)

        st.dataframe(results_display, width='stretch')

        # ── score distribution ────────────────────────────
        st.markdown("### Score distribution across all combinations")
        st.caption("Shows how much the score varies across different parameter settings")

        fig_dist = px.histogram(
            cv_results,
            x="mean_test_score",
            nbins=20,
            title=f"Distribution of CV scores — {model_name_saved}",
            labels={"mean_test_score": f"CV {metric_label}"}
        )
        fig_dist.add_vline(
            x=searcher.best_score_,
            line_dash="dash",
            line_color="green",
            annotation_text=f"Best: {round(searcher.best_score_, 4)}"
        )
        st.plotly_chart(fig_dist, width='stretch')

        # ── parameter impact ──────────────────────────────
        st.markdown("### Parameter impact analysis")
        st.caption("How much each parameter affects the score")

        for param_col in param_cols:
            param_name = param_col.replace("param_", "")
            try:
                param_impact = cv_results.groupby(param_col)["mean_test_score"].mean().reset_index()
                param_impact.columns = [param_name, "Mean CV Score"]
                param_impact[param_name] = param_impact[param_name].astype(str)
                param_impact["Mean CV Score"] = param_impact["Mean CV Score"].round(4)

                fig_param = px.bar(
                    param_impact,
                    x=param_name,
                    y="Mean CV Score",
                    title=f"Effect of `{param_name}` on score",
                    color="Mean CV Score",
                    color_continuous_scale="blues",
                    text="Mean CV Score"
                )
                fig_param.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                fig_param.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_param, width='stretch')
            except Exception:
                pass

        # ── best model summary ────────────────────────────
        st.markdown("---")
        st.subheader("Best model configuration")
        st.caption("Use these settings when deploying your model")

        st.code(f"""
# Best {model_name_saved} configuration
model = {model_name_saved.replace(' ', '')}(
{chr(10).join(f'    {k}={repr(v)},' for k, v in searcher.best_params_.items())}
)

# Expected CV {metric_label}: {round(searcher.best_score_, 4)}
        """)

        st.success(f"Phase 10 complete! Your best {model_name_saved} achieves "
                  f"{metric_label} = **{round(searcher.best_score_, 4)}** "
                  f"with the parameters shown above.")