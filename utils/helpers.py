import pandas as pd
import numpy as np


def get_column_types(df):
    for col in df.select_dtypes(include=["object"]).columns:
        try:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > len(df) * 0.8:
                df[col] = converted
        except Exception:
            pass
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime"]).columns.tolist()
    return numeric_cols, categorical_cols, datetime_cols


def get_true_numeric_cols(df):
    numeric_cols, _, _ = get_column_types(df)
    return [col for col in numeric_cols if df[col].nunique() > 10]


def get_df_info(df):
    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "memory": round(df.memory_usage(deep=True).sum() / 1024, 2)
    }


def calculate_quality_score(df):
    score = 100
    missing_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
    score -= missing_pct * 50
    dup_pct = df.duplicated().sum() / df.shape[0]
    score -= dup_pct * 30
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    score -= len(constant_cols) * 5
    return max(0, round(score))


def generate_smart_summary(df, filename):
    # NOTE: No em dashes used here - PDF font only supports Latin-1
    rows, cols = df.shape
    numeric_cols, categorical_cols, _ = get_column_types(df)
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    duplicates = df.duplicated().sum()

    summary = f"This dataset contains {rows:,} rows and {cols} columns. "
    summary += f"It has {len(numeric_cols)} numeric and {len(categorical_cols)} categorical columns. "

    if len(missing_cols) == 0:
        summary += "No missing values were found - the data is complete. "
    else:
        top_missing = missing_cols.sort_values(ascending=False).head(3)
        missing_desc = ", ".join([
            f"{col} ({round(val/rows*100)}%)"
            for col, val in top_missing.items()
        ])
        summary += f"{len(missing_cols)} columns have missing values - {missing_desc}. "

    if duplicates > 0:
        summary += f"{duplicates} duplicate rows were detected. "

    possible_targets = ["target", "label", "survived", "outcome",
                        "class", "y", "output", "result", "price", "sales"]
    found_target = None
    for col in df.columns:
        if col.lower() in possible_targets:
            found_target = col
            break

    if found_target:
        unique_vals = df[found_target].nunique()
        if unique_vals <= 10:
            summary += f"The column '{found_target}' looks like a target - "
            summary += f"this appears to be a classification problem with {unique_vals} classes. "
        else:
            summary += f"The column '{found_target}' looks like a target - "
            summary += "this appears to be a regression problem. "
    else:
        summary += "No obvious target column detected - set one manually in the sidebar. "

    return summary