import streamlit as st

st.set_page_config(
    page_title="DataLens",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pandas as pd
import numpy as np

from modules.overview import show_overview
from modules.missing_values import show_missing_values
from modules.eda import show_eda
from modules.visualization import show_visualization
from modules.correlation import show_correlation
from modules.outliers import show_outliers
from modules.feature_selection import show_feature_selection
from modules.models import show_models
from modules.tuning import show_tuning
from modules.report import show_report


# ── global CSS ────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }

[data-testid="stSidebar"] { background: #0f1117; border-right: 1px solid #1e2130; }
[data-testid="stSidebar"] .stMarkdown h2 { font-size:1.1rem;font-weight:700;color:#fff;letter-spacing:-0.02em; }

[data-testid="metric-container"] { background:#1a1d2e;border:1px solid #252840;border-radius:12px;padding:1rem 1.25rem; }
[data-testid="metric-container"] label { color:#8b92a5 !important;font-size:0.75rem !important;font-weight:500;text-transform:uppercase;letter-spacing:0.05em; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color:#ffffff !important;font-size:1.75rem !important;font-weight:700; }

h1 { font-size:1.75rem !important;font-weight:700 !important;color:#ffffff !important;letter-spacing:-0.03em;margin-bottom:1.5rem !important; }
h2, h3 { color:#ffffff !important;font-weight:600 !important;letter-spacing:-0.02em; }
h3 { font-size:1.05rem !important; }

[data-testid="stDataFrame"] { border:1px solid #252840;border-radius:10px;overflow:hidden; }
[data-testid="stExpander"] { border:1px solid #252840 !important;border-radius:10px !important;background:#1a1d2e !important; }
[data-testid="stExpander"] summary { color:#c8ccd8 !important;font-weight:500; }

.stButton > button { border-radius:8px;font-weight:600;font-size:0.875rem;padding:0.5rem 1.25rem;transition:all 0.2s;border:none; }
.stButton > button[kind="primary"] { background:linear-gradient(135deg,#6366f1,#8b5cf6);color:white; }
.stButton > button[kind="primary"]:hover { background:linear-gradient(135deg,#4f52e0,#7a4de6);transform:translateY(-1px);box-shadow:0 4px 15px rgba(99,102,241,0.4); }
.stButton > button:not([kind="primary"]) { background:#1e2130;color:#c8ccd8;border:1px solid #252840; }
.stButton > button:not([kind="primary"]):hover { background:#252840;color:#ffffff; }

[data-testid="stAlert"] { border-radius:10px;border:none; }
.stSuccess { background:rgba(16,185,129,0.12) !important;color:#10b981 !important; }
.stWarning { background:rgba(245,158,11,0.12) !important;color:#f59e0b !important; }
.stError   { background:rgba(239,68,68,0.12) !important;color:#ef4444 !important; }
.stInfo    { background:rgba(99,102,241,0.12) !important;color:#818cf8 !important; }

[data-testid="stTabs"] button { font-weight:500;color:#8b92a5;border-bottom:2px solid transparent; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#6366f1;border-bottom-color:#6366f1; }

[data-testid="stPlotlyChart"] { border-radius:12px;overflow:hidden;border:1px solid #252840; }
hr { border-color:#1e2130;margin:1.5rem 0; }
[data-testid="stCaptionContainer"] p { color:#8b92a5 !important;font-size:0.8rem; }
[data-testid="stProgress"] > div > div { background:linear-gradient(90deg,#6366f1,#8b5cf6);border-radius:99px; }

.dl-card { background:#1a1d2e;border:1px solid #252840;border-radius:14px;padding:1.25rem 1.5rem;margin-bottom:1rem; }
.dl-card-title { font-size:0.75rem;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:#8b92a5;margin-bottom:0.5rem; }

.pill { display:inline-block;padding:3px 12px;border-radius:99px;font-size:0.78rem;font-weight:500;margin:3px 2px; }
.pill-numeric  { background:rgba(99,102,241,0.15);color:#818cf8;border:1px solid rgba(99,102,241,0.3); }
.pill-category { background:rgba(16,185,129,0.15);color:#10b981;border:1px solid rgba(16,185,129,0.3); }
.pill-other    { background:rgba(245,158,11,0.15);color:#f59e0b;border:1px solid rgba(245,158,11,0.3); }

.check-row { display:flex;align-items:center;justify-content:space-between;padding:10px 0;border-bottom:1px solid #1e2130;font-size:0.875rem;color:#c8ccd8; }
.check-row:last-child { border-bottom:none; }
.badge { display:inline-block;padding:2px 10px;border-radius:99px;font-size:0.72rem;font-weight:600;letter-spacing:0.03em; }
.badge-green  { background:rgba(16,185,129,0.15);color:#10b981; }
.badge-yellow { background:rgba(245,158,11,0.15);color:#f59e0b; }
.badge-blue   { background:rgba(99,102,241,0.15);color:#818cf8; }
.badge-red    { background:rgba(239,68,68,0.15);color:#ef4444; }

.ai-card { background:linear-gradient(135deg,rgba(99,102,241,0.08),rgba(139,92,246,0.08));border:1px solid rgba(99,102,241,0.25);border-radius:14px;padding:1.25rem 1.5rem;margin-top:1rem; }
.ai-card-header { display:flex;align-items:center;gap:8px;margin-bottom:0.75rem;font-weight:600;color:#818cf8;font-size:0.9rem; }
.ai-card-body { color:#c8ccd8;font-size:0.875rem;line-height:1.6; }
.ai-card-body strong { color:#ffffff; }

/* dataset switcher buttons */
.ds-btn { display:block;width:100%;text-align:left;background:#1a1d2e;border:1px solid #252840;
          border-radius:8px;padding:8px 12px;font-size:0.8rem;color:#c8ccd8;margin:3px 0;
          cursor:pointer;transition:all 0.15s; }
.ds-btn-active { border-color:#6366f1 !important;background:rgba(99,102,241,0.12) !important;color:#818cf8 !important; }
</style>
""", unsafe_allow_html=True)


# ── session state ─────────────────────────────────────────
defaults = {
    "df": None,
    "df2": None,
    "target_col": None,
    "filename": None,
    "filename2": None,
    "active_dataset": 1,          # 1 = first dataset, 2 = second dataset
    "dataset_mode": "Analyze separately",
    "final_features": None,
    "problem_type": None,
    "best_model_name": None,
    "model_results": None,
    "trained_models": None,
    "model_trained": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def load_file(file):
    try:
        name = file.name.lower()
        if name.endswith(".csv"):
            return pd.read_csv(file)
        elif name.endswith((".xlsx", ".xls")):
            return pd.read_excel(file)
        elif name.endswith(".json"):
            return pd.read_json(file)
    except Exception as e:
        st.error(f"Failed to load {file.name}: {e}")
        return None


# ── sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 DataLens")
    st.markdown("---")

    uploaded_file  = st.file_uploader("Upload dataset", type=["csv","xlsx","xls","json"], key="file1")
    uploaded_file2 = st.file_uploader("Upload second dataset (optional)", type=["csv","xlsx","xls","json"], key="file2")

    if uploaded_file:
        loaded = load_file(uploaded_file)
        if loaded is not None:
            st.session_state.df = loaded
            st.session_state.filename = uploaded_file.name

    if uploaded_file2:
        loaded2 = load_file(uploaded_file2)
        if loaded2 is not None:
            st.session_state.df2 = loaded2
            st.session_state.filename2 = uploaded_file2.name

    # ── dataset switcher ──────────────────────────────────
    if st.session_state.df is not None:
        st.markdown('<p style="font-size:0.7rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:#8b92a5;margin:8px 0 4px;">ACTIVE DATASET</p>', unsafe_allow_html=True)

        ds1_active = st.session_state.active_dataset == 1
        ds2_active = st.session_state.active_dataset == 2

        col1, col2 = st.columns([1, 1]) if st.session_state.df2 is not None else (st.columns(1)[0], None)

        with col1:
            label1 = f"📄 {st.session_state.filename}\n{st.session_state.df.shape[0]:,}r · {st.session_state.df.shape[1]}c"
            if st.button(st.session_state.filename, key="switch_ds1",
                         type="primary" if ds1_active else "secondary",
                         use_container_width=True):
                st.session_state.active_dataset = 1
                st.rerun()

        if st.session_state.df2 is not None and col2 is not None:
            with col2:
                if st.button(st.session_state.filename2, key="switch_ds2",
                             type="primary" if ds2_active else "secondary",
                             use_container_width=True):
                    st.session_state.active_dataset = 2
                    st.rerun()

        # show active dataset info
        active_df   = st.session_state.df  if ds1_active else st.session_state.df2
        active_name = st.session_state.filename if ds1_active else st.session_state.filename2
        st.markdown(
            f'<div style="background:#1a1d2e;border:1px solid #252840;border-radius:8px;'
            f'padding:6px 12px;font-size:0.78rem;color:#8b92a5;margin:4px 0 8px;">'
            f'{active_df.shape[0]:,} rows · {active_df.shape[1]} cols</div>',
            unsafe_allow_html=True
        )

    # ── target / problem type status ──────────────────────
    if st.session_state.df is not None:
        st.markdown("---")
        target = st.session_state.target_col
        prob   = st.session_state.problem_type

        if target:
            st.markdown(
                f'<div style="background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.25);'
                f'border-radius:8px;padding:8px 12px;font-size:0.8rem;color:#10b981;margin:4px 0;">'
                f'🎯 Target: <b>{target}</b></div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div style="background:#1a1d2e;border:1px solid #252840;border-radius:8px;'
                'padding:8px 12px;font-size:0.8rem;color:#8b92a5;margin:4px 0;">'
                '🎯 Target: not set</div>', unsafe_allow_html=True)

        if prob:
            color  = "#6366f1" if prob == "classification" else "#f59e0b"
            bg     = "rgba(99,102,241,0.1)"  if prob == "classification" else "rgba(245,158,11,0.1)"
            border = "rgba(99,102,241,0.25)" if prob == "classification" else "rgba(245,158,11,0.25)"
            icon   = "🔷" if prob == "classification" else "📈"
            st.markdown(
                f'<div style="background:{bg};border:1px solid {border};border-radius:8px;'
                f'padding:8px 12px;font-size:0.8rem;color:{color};margin:4px 0;">'
                f'{icon} {prob.title()}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<p style="font-size:0.7rem;font-weight:600;text-transform:uppercase;letter-spacing:0.08em;color:#8b92a5;margin-bottom:4px;">ANALYSIS</p>', unsafe_allow_html=True)

        page = st.radio("nav", [
            "Overview", "Missing Values", "EDA", "Visualization",
            "Correlation", "Outlier Detection", "Feature Selection",
            "Models", "Parameter Tuning", "Report"
        ], label_visibility="collapsed")
    else:
        page = "Overview"


# ── main area ─────────────────────────────────────────────
if st.session_state.df is None:
    st.markdown("""
    <div style="max-width:580px;margin:5rem auto;text-align:center;">
        <div style="font-size:3rem;margin-bottom:1rem;">🔍</div>
        <h1 style="font-size:2.2rem;font-weight:800;color:#ffffff;margin-bottom:0.5rem;">DataLens</h1>
        <p style="color:#8b92a5;font-size:1rem;margin-bottom:2.5rem;">
            Upload a CSV, Excel, or JSON file from the sidebar to begin.
        </p>
    </div>
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;max-width:860px;margin:0 auto;">
        <div class="dl-card"><div class="dl-card-title">Explore</div>
        <div style="color:#c8ccd8;font-size:0.85rem;">Overview · EDA · Missing Values · Outliers · Correlation</div></div>
        <div class="dl-card"><div class="dl-card-title">Model</div>
        <div style="color:#c8ccd8;font-size:0.85rem;">Feature Selection · 6 ML models · Parameter Tuning</div></div>
        <div class="dl-card"><div class="dl-card-title">Export</div>
        <div style="color:#c8ccd8;font-size:0.85rem;">Full PDF report or multi-sheet Excel workbook</div></div>
    </div>
    """, unsafe_allow_html=True)

else:
    # Resolve active dataframe based on switcher
    if st.session_state.active_dataset == 2 and st.session_state.df2 is not None:
        df           = st.session_state.df2
        active_fname = st.session_state.filename2
    else:
        st.session_state.active_dataset = 1   # fallback if df2 was removed
        df           = st.session_state.df
        active_fname = st.session_state.filename

    if page == "Overview":            st.title("Overview");                show_overview(df, active_fname)
    elif page == "Missing Values":    st.title("Missing Values");          show_missing_values(df)
    elif page == "EDA":               st.title("Exploratory Data Analysis"); show_eda(df)
    elif page == "Visualization":     st.title("Visualization");           show_visualization(df)
    elif page == "Correlation":       st.title("Correlation");             show_correlation(df)
    elif page == "Outlier Detection": st.title("Outlier Detection");       show_outliers(df)
    elif page == "Feature Selection": st.title("Feature Selection");       show_feature_selection(df)
    elif page == "Models":            st.title("Models");                  show_models(df)
    elif page == "Parameter Tuning":  st.title("Parameter Tuning");        show_tuning(df)
    elif page == "Report":            st.title("Report");                  show_report(df, active_fname)