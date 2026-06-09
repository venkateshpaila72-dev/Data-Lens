import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    r2_score, mean_absolute_error, mean_squared_error
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from utils.helpers import get_column_types


def encode_all(df, feature_cols, target_col, problem_type):
    from sklearn.impute import SimpleImputer

    all_cols = feature_cols + [target_col]
    df_work = df[all_cols].copy()

    # Only drop rows where TARGET is missing
    df_work = df_work.dropna(subset=[target_col])

    X = df_work[feature_cols].copy()
    y = df_work[target_col].copy()

    # Step 1 — separate numeric and categorical columns
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Step 2 — impute categoricals FIRST with most frequent
    # then encode to numbers
    if categorical_features:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X[categorical_features] = cat_imputer.fit_transform(
            X[categorical_features]
        )
        # Now encode to numbers
        for col in categorical_features:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    # Step 3 — impute numerics with median
    if numeric_features:
        num_imputer = SimpleImputer(strategy="median")
        X[numeric_features] = num_imputer.fit_transform(
            X[numeric_features]
        )

    # Step 4 — convert everything to float
    X = X.astype(float)

    # Step 5 — encode target
    target_encoder = None
    if problem_type == "classification" and y.dtype == "object":
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y.astype(str))
    elif problem_type == "regression":
        y = pd.to_numeric(y, errors="coerce").fillna(
            pd.to_numeric(y, errors="coerce").median()
        )

    y = np.array(y)

    return X, y, target_encoder


def get_models(problem_type):
    if problem_type == "classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(probability=True, random_state=42),
            "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0)
        }
    else:
        return {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(random_state=42),
            "Lasso Regression": Lasso(random_state=42),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "XGBoost": XGBRegressor(random_state=42, verbosity=0)
        }


def get_model_description(model_name):
    descriptions = {
        "Logistic Regression": "Draws a line/boundary to separate classes. Fast, interpretable, works well on linearly separable data.",
        "Decision Tree": "Asks yes/no questions to split data. Very interpretable — you can visualize every decision.",
        "Random Forest": "Builds 100s of decision trees and votes. More accurate than a single tree, handles noise well.",
        "KNN": "Finds K most similar rows and uses their label. Simple but slow on large datasets.",
        "SVM": "Finds the widest possible boundary between classes. Works well on small datasets.",
        "XGBoost": "Builds trees sequentially — each one fixes the previous one's mistakes. Usually the most accurate.",
        "Linear Regression": "Fits a straight line through the data. Fast and interpretable.",
        "Ridge Regression": "Linear regression with L2 regularization — prevents overfitting by penalizing large coefficients.",
        "Lasso Regression": "Linear regression with L1 regularization — can zero out weak features automatically.",
        "Decision Tree (Regressor)": "Asks yes/no questions to predict a numeric value.",
    }
    return descriptions.get(model_name, "A machine learning model.")


def check_class_imbalance(y):
    if hasattr(y, 'value_counts'):
        counts = pd.Series(y).value_counts()
    else:
        unique, counts_arr = np.unique(y, return_counts=True)
        counts = pd.Series(counts_arr, index=unique)

    total = counts.sum()
    pcts = (counts / total * 100).round(1)
    minority_pct = pcts.min()
    return counts, pcts, minority_pct


def show_models(df):

    numeric_cols, categorical_cols, _ = get_column_types(df)
    all_cols = df.columns.tolist()

    # ── carry over from feature selection ─────────────────
    pre_target = st.session_state.get("target_col")
    pre_features = st.session_state.get("final_features")

    st.subheader("Step 1 — Confirm target column")

    if pre_target:
        st.info(f"Target column carried over from Feature Selection: **{pre_target}**")

    target_options = ["-- select target --"] + all_cols
    default_idx = target_options.index(pre_target) if pre_target in target_options else 0

    target_col = st.selectbox(
        "Target column (what to predict)",
        options=target_options,
        index=default_idx,
        key="models_target_col"
    )

    if target_col == "-- select target --":
        st.warning("You must select a target column to run models")
        return

    # Save to session state so it persists when navigating away and back
    st.session_state["target_col"] = target_col

    # ── detect problem type ───────────────────────────────
    unique_vals = df[target_col].nunique()
    dtype = df[target_col].dtype

    if dtype == "object" or unique_vals <= 15:
        problem_type = "classification"
        st.session_state["problem_type"] = "classification"
        st.success(f"Classification problem — predicting category of `{target_col}`")
    else:
        problem_type = "regression"
        st.session_state["problem_type"] = "regression"
        st.success(f"Regression problem — predicting numeric value of `{target_col}`")

    st.markdown("---")

    # ── class imbalance check ─────────────────────────────
    if problem_type == "classification":
        st.subheader("Class imbalance check")

        y_temp = df[target_col].dropna()
        counts, pcts, minority_pct = check_class_imbalance(y_temp)

        imb_df = pd.DataFrame({
            "Class": counts.index.astype(str),
            "Count": counts.values,
            "Percentage": pcts.values
        })

        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.dataframe(imb_df, width='stretch')
        with col_b:
            fig_imb = px.bar(
                imb_df, x="Class", y="Count",
                color="Percentage",
                color_continuous_scale="reds",
                title="Class distribution"
            )
            fig_imb.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_imb, width='stretch')

        if minority_pct < 20:
            st.error(f"Severe class imbalance detected! Minority class = {minority_pct}%")
            with st.expander("What does this mean and what to do?"):
                st.markdown("""
**Class imbalance** means one class has far fewer samples than another.

**Why it is a problem:**
A model trained on 95% No and 5% Yes will just predict No every time and get 95% accuracy — but it is useless!

**What to do:**
- Use **F1 score** instead of accuracy as your main metric
- Use **class_weight='balanced'** in models like Logistic Regression
- Collect more data for the minority class

DataLens will still run all models — pay attention to F1 score over accuracy.
                """)
        elif minority_pct < 40:
            st.warning(f"Mild class imbalance — minority class = {minority_pct}%. Consider using F1 score.")
        else:
            st.success("Classes are reasonably balanced")

        st.markdown("---")

    # ── feature selector ──────────────────────────────────
    st.subheader("Step 2 — Select features")
    st.caption("Tip: Remove ID columns, name columns, and columns with too many missing values")

    available = [c for c in all_cols if c != target_col]
    default_features = pre_features if pre_features else [
        c for c in available if c.lower() not in
        ["passengerid", "id", "name", "ticket", "cabin", "index"]
    ]
    default_features = [f for f in default_features if f in available]

    selected_features = st.multiselect(
        "Select features to use",
        options=available,
        default=default_features
    )

    if not selected_features:
        st.info("Select at least one feature to continue")
        return

    st.markdown("---")

    # ── train/test split settings ─────────────────────────
    st.subheader("Step 3 — Train / test split")

    col1, col2 = st.columns(2)
    with col1:
        test_size = st.slider(
            "Test set size %",
            min_value=10, max_value=40, value=20, step=5
        )
        st.caption(f"Training on {100-test_size}%, testing on {test_size}%")

    with col2:
        use_cv = st.checkbox("Use cross-validation (more reliable)", value=True)
        if use_cv:
            cv_folds = st.slider("Number of folds", min_value=3, max_value=10, value=5)
            st.caption(f"{cv_folds}-fold cross-validation")

    with st.expander("What is train/test split?"):
        st.markdown(f"""
We split the dataset into two parts:
- **Training set ({100-test_size}%)** — the model learns patterns from this
- **Test set ({test_size}%)** — hidden from the model, used to measure real accuracy

**Why cross-validation is better:**
A single split can get lucky or unlucky. Cross-validation does {cv_folds if use_cv else 5} different splits
and averages the results — much more reliable.

**Stratified split:** We use stratified splitting which ensures every split
has the same class ratio as the full dataset. This prevents the "all 5 fits failed" error.
        """)

    st.markdown("---")

    # ── run models ────────────────────────────────────────
    st.subheader("Step 4 — Train and compare all models")

    if st.button("Train and compare all models", type="primary"):

        with st.spinner("Preparing data..."):
            try:
                X, y, target_encoder = encode_all(
                    df, selected_features, target_col, problem_type
                )
            except Exception as e:
                st.error(f"Data preparation failed: {e}")
                return

        if len(X) < 20:
            st.error("Need at least 20 rows after removing missing values")
            return

        non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            st.error(f"These columns could not be encoded: {non_numeric}")
            return

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y,
            test_size=test_size / 100,
            random_state=42,
            stratify=y if problem_type == "classification" else None
        )

        models = get_models(problem_type)
        results = []

        progress = st.progress(0)
        status = st.empty()

        for i, (name, model) in enumerate(models.items()):
            status.text(f"Training {name}...")
            try:
                if use_cv:
                    scoring = "accuracy" if problem_type == "classification" else "r2"
                    if problem_type == "classification":
                        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
                    else:
                        cv = cv_folds

                    cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring=scoring)
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                    if problem_type == "classification":
                        results.append({
                            "Model": name,
                            "CV Score (mean)": round(cv_scores.mean(), 4),
                            "CV Std": round(cv_scores.std(), 4),
                            "Test Accuracy": round(accuracy_score(y_test, y_pred), 4),
                            "F1 Score": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4)
                        })
                    else:
                        results.append({
                            "Model": name,
                            "CV R² (mean)": round(cv_scores.mean(), 4),
                            "CV Std": round(cv_scores.std(), 4),
                            "Test R²": round(r2_score(y_test, y_pred), 4),
                            "MAE": round(mean_absolute_error(y_test, y_pred), 4)
                        })
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    if problem_type == "classification":
                        results.append({
                            "Model": name,
                            "Test Accuracy": round(accuracy_score(y_test, y_pred), 4),
                            "F1 Score": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4)
                        })
                    else:
                        results.append({
                            "Model": name,
                            "Test R²": round(r2_score(y_test, y_pred), 4),
                            "MAE": round(mean_absolute_error(y_test, y_pred), 4)
                        })

            except Exception as e:
                import traceback
                st.warning(f"{name} failed: {str(e)[:120]}")
                continue

            progress.progress((i + 1) / len(models))

        status.text("All models trained!")
        progress.empty()

        if not results:
            st.error("All models failed.")
            return

        results_df = pd.DataFrame(results)

        # ── save EVERYTHING to session state ─────────────────
        # This is the key fix — we store results so they
        # survive when user interacts with the page
        st.session_state["model_results"] = results_df
        st.session_state["trained_models"] = {
            "models": models,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "X_scaled": X_scaled,
            "y": y,
            "scaler": scaler,
            "features": selected_features,
            "problem_type": problem_type,
            "target_col": target_col
        }
        st.session_state["model_trained"] = True

    # ── show results from session state ──────────────────────
    # This block runs ALWAYS — not just when button is clicked
    # So selecting a model never wipes the results
    if st.session_state.get("model_trained") and st.session_state.get("model_results") is not None:

        results_df = st.session_state["model_results"]
        trained = st.session_state["trained_models"]
        models = trained["models"]
        X_train = trained["X_train"]
        X_test = trained["X_test"]
        y_train = trained["y_train"]
        y_test = trained["y_test"]
        problem_type = trained["problem_type"]
        selected_features = trained["features"]

        st.markdown("---")
        st.subheader("Model comparison results")

        score_col = (
            "CV Score (mean)" if "CV Score (mean)" in results_df.columns
            else "Test Accuracy" if problem_type == "classification"
            else "CV R² (mean)" if "CV R² (mean)" in results_df.columns
            else "Test R²"
        )

        if score_col in results_df.columns:
            valid = results_df[results_df[score_col].notna()]
            if len(valid) > 0:
                best_idx = valid[score_col].idxmax()
                best_model = results_df.loc[best_idx, "Model"]
                best_score = results_df.loc[best_idx, score_col]
                st.success(f"Best model: **{best_model}** with score: **{best_score}**")
                st.session_state["best_model_name"] = best_model

        st.dataframe(results_df, width='stretch')

        if score_col in results_df.columns:
            chart_df = results_df[results_df[score_col].notna()].sort_values(score_col, ascending=True)
            fig_results = px.bar(
                chart_df,
                x=score_col, y="Model",
                orientation="h",
                color=score_col,
                color_continuous_scale="blues",
                title=f"Model comparison — {score_col}",
                text=score_col
            )
            fig_results.update_traces(texttemplate='%{text:.4f}', textposition='outside')
            fig_results.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_results, width='stretch')

        st.markdown("---")

        # ── model deep dive ───────────────────────────────────
        # This selectbox now works without re-triggering training
        st.subheader("Step 5 — Model deep dive")
        st.caption("Select a model to see its detailed performance and explanations")

        working_models = results_df["Model"].tolist()
        selected_model_name = st.selectbox(
            "Choose a model to inspect",
            options=working_models,
            key="model_deep_dive_selector"   # ← unique key prevents reset
        )

        if selected_model_name:
            model = get_models(problem_type)[selected_model_name]
            st.info(f"**About {selected_model_name}:** {get_model_description(selected_model_name)}")

            # Retrain selected model
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y = trained["y"]

            if problem_type == "classification":

                # ── confusion matrix ──────────────────────
                st.markdown("### Confusion Matrix")
                st.caption("Shows correct vs incorrect predictions for each class")

                cm = confusion_matrix(y_test, y_pred)
                classes = np.unique(y)

                fig_cm = px.imshow(
                    cm,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=[str(c) for c in classes],
                    y=[str(c) for c in classes],
                    color_continuous_scale="blues",
                    title=f"Confusion Matrix — {selected_model_name}",
                    text_auto=True
                )
                st.plotly_chart(fig_cm, width='stretch')

                with st.expander("How to read the confusion matrix"):
                    st.markdown("""
The confusion matrix shows:
- **Diagonal cells** = correct predictions
- **Off-diagonal cells** = mistakes

For binary classification (0 vs 1):
| | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | True Negative ✅ | False Positive ❌ |
| **Actual 1** | False Negative ❌ | True Positive ✅ |

A perfect model has all values on the diagonal with zeros everywhere else.
                    """)

                # ── classification report ─────────────────
                st.markdown("### Classification Report")

                report = classification_report(
                    y_test, y_pred,
                    output_dict=True,
                    zero_division=0
                )
                report_df = pd.DataFrame(report).transpose().round(3)
                st.dataframe(report_df, width='stretch')

                with st.expander("What do precision, recall, F1 mean?"):
                    st.markdown("""
| Metric | Meaning | Best when |
|---|---|---|
| **Precision** | Of all predicted positives, how many were actually positive? | False positives are costly (spam filter) |
| **Recall** | Of all actual positives, how many did we correctly find? | False negatives are costly (cancer detection) |
| **F1 Score** | Balance between precision and recall | Classes are imbalanced |
| **Support** | Number of actual samples in that class | Understanding class sizes |

**Weighted avg** = average weighted by class size. Use this as your main F1 metric.
                    """)

                # ── learning curve ────────────────────────
                st.markdown("### Learning Curve")
                st.caption("Shows how accuracy improves as the model gets more training data")

                train_sizes = np.linspace(0.1, 1.0, 8)
                train_scores_list = []
                test_scores_list = []
                size_list = []

                for size in train_sizes:
                    n = max(int(size * len(X_train)), 10)
                    X_sub = X_train[:n]
                    y_sub = y_train[:n]

                    if len(np.unique(y_sub)) < 2:
                        continue

                    try:
                        m = get_models(problem_type)[selected_model_name]
                        m.fit(X_sub, y_sub)
                        train_scores_list.append(
                            accuracy_score(y_sub, m.predict(X_sub))
                        )
                        test_scores_list.append(
                            accuracy_score(y_test, m.predict(X_test))
                        )
                        size_list.append(n)
                    except Exception:
                        pass

                if size_list:
                    lc_df = pd.DataFrame({
                        "Training samples": size_list,
                        "Training score": train_scores_list,
                        "Test score": test_scores_list
                    })

                    fig_lc = go.Figure()
                    fig_lc.add_trace(go.Scatter(
                        x=lc_df["Training samples"],
                        y=lc_df["Training score"],
                        name="Training score",
                        line=dict(color="#7F77DD")
                    ))
                    fig_lc.add_trace(go.Scatter(
                        x=lc_df["Training samples"],
                        y=lc_df["Test score"],
                        name="Test score",
                        line=dict(color="#1D9E75")
                    ))
                    fig_lc.update_layout(
                        title=f"Learning curve — {selected_model_name}",
                        xaxis_title="Training samples",
                        yaxis_title="Accuracy",
                        yaxis=dict(range=[0, 1.05])
                    )
                    st.plotly_chart(fig_lc, width='stretch')

                    with st.expander("How to read the learning curve"):
                        st.markdown("""
**Training score (purple):** Accuracy on training data.
**Test score (green):** Accuracy on unseen data.

**What to look for:**
- Training score high, test score low → **Overfitting** — model memorized training data
- Both scores low → **Underfitting** — model is too simple
- Both scores high and close → **Good fit**
- Test score still rising → **More data would help**
                        """)

                # ── feature importance ────────────────────
                if hasattr(model, "feature_importances_"):
                    st.markdown("### Feature Importance")
                    imp_df = pd.DataFrame({
                        "Feature": selected_features,
                        "Importance": model.feature_importances_
                    }).sort_values("Importance", ascending=False)

                    fig_fi = px.bar(
                        imp_df,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color="Importance",
                        color_continuous_scale="blues",
                        title=f"Feature importance — {selected_model_name}"
                    )
                    fig_fi.update_layout(
                        yaxis=dict(categoryorder='total ascending'),
                        coloraxis_showscale=False
                    )
                    st.plotly_chart(fig_fi, width='stretch')

                # ── logistic regression coefficients ──────
                if selected_model_name == "Logistic Regression":
                    st.markdown("### Feature Coefficients")
                    st.caption("Positive = pushes toward class 1, Negative = pushes toward class 0")

                    if hasattr(model, "coef_"):
                        coef = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
                        coef_df = pd.DataFrame({
                            "Feature": selected_features,
                            "Coefficient": coef
                        }).sort_values("Coefficient", ascending=False)

                        fig_coef = px.bar(
                            coef_df,
                            x="Coefficient",
                            y="Feature",
                            orientation="h",
                            color="Coefficient",
                            color_continuous_scale="RdBu",
                            title="Logistic Regression coefficients"
                        )
                        fig_coef.update_layout(
                            yaxis=dict(categoryorder='total ascending'),
                            coloraxis_showscale=False
                        )
                        st.plotly_chart(fig_coef, width='stretch')

            else:
                # ── regression metrics ────────────────────
                st.markdown("### Regression Metrics")

                r2 = r2_score(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("R² Score", round(r2, 4))
                with m2:
                    st.metric("MAE", round(mae, 4))
                with m3:
                    st.metric("RMSE", round(rmse, 4))

                with st.expander("What do R², MAE, RMSE mean?"):
                    st.markdown("""
| Metric | Meaning | Perfect value |
|---|---|---|
| **R²** | How much variance in target the model explains | 1.0 |
| **MAE** | Average prediction error in original units | 0 |
| **RMSE** | Like MAE but penalizes large errors more | 0 |

R² of 0.8 means the model explains 80% of the variation in the target.
                    """)

                # Actual vs predicted
                st.markdown("### Actual vs Predicted")
                pred_df = pd.DataFrame({
                    "Actual": y_test,
                    "Predicted": y_pred
                })
                fig_pred = px.scatter(
                    pred_df,
                    x="Actual",
                    y="Predicted",
                    title="Actual vs Predicted values",
                    trendline="ols"
                )
                fig_pred.add_shape(
                    type="line",
                    x0=pred_df["Actual"].min(),
                    y0=pred_df["Actual"].min(),
                    x1=pred_df["Actual"].max(),
                    y1=pred_df["Actual"].max(),
                    line=dict(color="red", dash="dash")
                )
                st.plotly_chart(fig_pred, width='stretch')
                st.caption("Red dashed line = perfect prediction. Closer to line = better model.")

                # Learning curve for regression
                st.markdown("### Learning Curve")
                train_sizes = np.linspace(0.1, 1.0, 8)
                train_scores_list = []
                test_scores_list = []
                size_list = []

                for size in train_sizes:
                    n = max(int(size * len(X_train)), 10)
                    X_sub = X_train[:n]
                    y_sub = y_train[:n]
                    try:
                        m = get_models(problem_type)[selected_model_name]
                        m.fit(X_sub, y_sub)
                        train_scores_list.append(r2_score(y_sub, m.predict(X_sub)))
                        test_scores_list.append(r2_score(y_test, m.predict(X_test)))
                        size_list.append(n)
                    except Exception:
                        pass

                if size_list:
                    lc_df = pd.DataFrame({
                        "Training samples": size_list,
                        "Training score": train_scores_list,
                        "Test score": test_scores_list
                    })

                    fig_lc = go.Figure()
                    fig_lc.add_trace(go.Scatter(
                        x=lc_df["Training samples"],
                        y=lc_df["Training score"],
                        name="Training R²",
                        line=dict(color="#7F77DD")
                    ))
                    fig_lc.add_trace(go.Scatter(
                        x=lc_df["Training samples"],
                        y=lc_df["Test score"],
                        name="Test R²",
                        line=dict(color="#1D9E75")
                    ))
                    fig_lc.update_layout(
                        title=f"Learning curve — {selected_model_name}",
                        xaxis_title="Training samples",
                        yaxis_title="R² Score"
                    )
                    st.plotly_chart(fig_lc, width='stretch')

                # Feature importance for regression trees
                if hasattr(model, "feature_importances_"):
                    st.markdown("### Feature Importance")
                    imp_df = pd.DataFrame({
                        "Feature": selected_features,
                        "Importance": model.feature_importances_
                    }).sort_values("Importance", ascending=False)

                    fig_fi = px.bar(
                        imp_df,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color="Importance",
                        color_continuous_scale="blues",
                        title=f"Feature importance — {selected_model_name}"
                    )
                    fig_fi.update_layout(
                        yaxis=dict(categoryorder='total ascending'),
                        coloraxis_showscale=False
                    )
                    st.plotly_chart(fig_fi, width='stretch')