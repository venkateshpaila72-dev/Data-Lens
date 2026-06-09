import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from utils.helpers import (
    get_df_info,
    get_column_types,
    calculate_quality_score,
    generate_smart_summary
)


def show_overview(df, filename):

    info = get_df_info(df)
    numeric_cols, categorical_cols, datetime_cols = get_column_types(df)
    quality_score = calculate_quality_score(df)
    other_cols = [c for c in df.columns if c not in numeric_cols + categorical_cols + datetime_cols]

    # ── stat cards ────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Rows", f"{info['rows']:,}")
    with c2:
        st.metric("Columns", info['cols'])
    with c3:
        st.metric("Duplicates", info['duplicates'])
    with c4:
        st.metric("Quality score", f"{quality_score}%")

    # quality bar under the last metric
    bar_color = "#10b981" if quality_score >= 80 else "#f59e0b" if quality_score >= 60 else "#ef4444"
    st.markdown(
        f'''<div style="margin-top:-8px;margin-bottom:1rem;">
        <div style="background:#252840;border-radius:99px;height:5px;max-width:220px;margin-left:auto;">
          <div style="width:{quality_score}%;height:5px;border-radius:99px;background:{bar_color};"></div>
        </div></div>''',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── column type pills ─────────────────────────────────
    st.markdown(
        f'''<div class="dl-card">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.75rem;">
            <span style="font-weight:600;color:#ffffff;font-size:0.95rem;">⊞ Column types</span>
            <span style="color:#8b92a5;font-size:0.8rem;">{info['cols']} total</span>
        </div>
        <div>''',
        unsafe_allow_html=True
    )

    pills_html = ""
    for col in numeric_cols:
        pills_html += f'<span class="pill pill-numeric">{col}</span>'
    for col in categorical_cols:
        pills_html += f'<span class="pill pill-category">{col}</span>'
    for col in other_cols + datetime_cols:
        pills_html += f'<span class="pill pill-other">{col}</span>'

    st.markdown(pills_html, unsafe_allow_html=True)

    # legend
    st.markdown(
        f'''<div style="margin-top:0.75rem;display:flex;gap:16px;flex-wrap:wrap;">
            <span style="font-size:0.75rem;color:#818cf8;">● numeric {len(numeric_cols)}</span>
            <span style="font-size:0.75rem;color:#10b981;">● categorical {len(categorical_cols)}</span>
            <span style="font-size:0.75rem;color:#f59e0b;">● other {len(other_cols)+len(datetime_cols)}</span>
        </div></div>''',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── data quality checks ───────────────────────────────
    st.markdown('<div class="dl-card">', unsafe_allow_html=True)
    st.markdown('<span style="font-weight:600;color:#ffffff;font-size:0.95rem;">⚠ Data quality checks</span>', unsafe_allow_html=True)

    checks = []

    # Duplicates check
    if info['duplicates'] == 0:
        checks.append(("✅", "No duplicate rows found", "passed", "badge-green"))
    else:
        checks.append(("⚠️", f"{info['duplicates']} duplicate rows detected", "warning", "badge-yellow"))

    # Missing values
    missing_count = int((df.isnull().sum() > 0).sum())
    if missing_count == 0:
        checks.append(("✅", "No missing values found", "passed", "badge-green"))
    else:
        checks.append(("⚠️", f"{missing_count} columns have missing values", "warning", "badge-yellow"))

    # Data type suggestions
    suggestions = []
    for col in categorical_cols:
        try:
            pd.to_numeric(df[col])
            suggestions.append(col)
        except Exception:
            pass
        if any(k in col.lower() for k in ["date","time","year","month","day"]):
            if col not in suggestions:
                suggestions.append(col)
    if suggestions:
        checks.append(("ℹ️", f"{len(suggestions)} columns may have wrong data types", "suggestion", "badge-blue"))
    else:
        checks.append(("✅", "No obvious type issues detected", "passed", "badge-green"))

    # Constant columns
    constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
    if constant_cols:
        checks.append(("❌", f"{len(constant_cols)} constant columns detected (no info)", "failed", "badge-red"))
    else:
        checks.append(("✅", "No constant columns detected", "passed", "badge-green"))

    checks_html = ''
    for icon, msg, label, badge_cls in checks:
        checks_html += f'''
        <div class="check-row">
            <span><span style="margin-right:8px;">{icon}</span>{msg}</span>
            <span class="badge {badge_cls}">{label}</span>
        </div>'''

    st.markdown(checks_html + "</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ── AI summary ────────────────────────────────────────
    summary = generate_smart_summary(df, filename)

    st.markdown(
        f'''<div class="ai-card">
        <div class="ai-card-header">✦ AI summary <span class="badge badge-blue" style="margin-left:auto;">generated</span></div>
        <div class="ai-card-body">{summary}</div>
        </div>''',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── dataset preview ───────────────────────────────────
    with st.expander("Dataset preview", expanded=True):
        n_rows = st.slider("Rows to preview", min_value=5, max_value=50, value=10, step=5, key=f"preview_slider_{filename}")
        st.dataframe(df.head(n_rows), use_container_width=True)

    st.markdown("---")

    # ── memory usage ──────────────────────────────────────
    st.subheader("Memory usage")
    mem_df = pd.DataFrame({
        "Column": df.columns,
        "Memory (KB)": [round(df[col].memory_usage(deep=True)/1024, 2) for col in df.columns]
    }).sort_values("Memory (KB)", ascending=False)

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.metric("Total memory", f"{info['memory']} KB")
    with col_b:
        fig = px.bar(mem_df, x="Column", y="Memory (KB)", title="Memory usage per column",
                     color="Memory (KB)", color_continuous_scale="blues")
        fig.update_layout(coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_color="#c8ccd8")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── duplicate rows ────────────────────────────────────
    if info['duplicates'] > 0:
        st.subheader("Duplicate rows")
        st.warning(f"{info['duplicates']} duplicate rows detected")
        with st.expander("View duplicate rows"):
            st.dataframe(df[df.duplicated(keep=False)], use_container_width=True)

    # ── column deep dive ──────────────────────────────────
    st.subheader("Column deep dive")
    st.caption("Select any column to see detailed statistics")

    selected_col = st.selectbox("Choose a column", options=df.columns.tolist())

    if selected_col:
        col_x, col_y = st.columns(2)
        with col_x:
            st.markdown(f"**Column:** `{selected_col}`")
            st.markdown(f"**Type:** `{df[selected_col].dtype}`")
            st.markdown(f"**Unique values:** {df[selected_col].nunique()}")
            st.markdown(f"**Missing:** {df[selected_col].isnull().sum()}")
        with col_y:
            if selected_col in numeric_cols:
                st.markdown(f"**Min:** {df[selected_col].min()}")
                st.markdown(f"**Max:** {df[selected_col].max()}")
                st.markdown(f"**Mean:** {round(df[selected_col].mean(), 2)}")
                st.markdown(f"**Std dev:** {round(df[selected_col].std(), 2)}")
            else:
                st.markdown("**Top 5 values:**")
                st.dataframe(df[selected_col].value_counts().head(5).reset_index(), use_container_width=True)