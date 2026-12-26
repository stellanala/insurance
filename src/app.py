"""Entry point: streamlit run src/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.components import ui

st.set_page_config(page_title="INSIGHTCARE AI", page_icon="🩺", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

st.markdown(
    """
    <style>
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1722 0%, #0b1117 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.16);
      }
      .sidebar-brand {
        background: rgba(45, 212, 191, 0.08);
        border: 1px solid rgba(45, 212, 191, 0.28);
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
      }
      .sidebar-title {
        color: #f8fafc;
        font-weight: 700;
        font-size: 1rem;
        margin: 0;
      }
      .sidebar-sub {
        color: #94a3b8;
        font-size: 0.78rem;
        margin-top: 2px;
      }
      .sidebar-meta {
        background: #131c26;
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 10px;
        padding: 10px 12px;
        font-size: 0.8rem;
        color: #cbd5e1;
        margin-top: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
artifact_checks = {
    "Models": (ROOT_DIR / "models").exists() or (ROOT_DIR / "artifacts").exists(),
    "Plots": (ROOT_DIR / "artifacts" / "plots").exists(),
}

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
      <div class="sidebar-title">INSIGHTCARE AI</div>
      <div class="sidebar-sub">Risk Classification • UAP ML</div>
    </div>
    """,
    unsafe_allow_html=True,
)

pages = [
    ("dashboard", "Dashboard", "📊"),
    ("exploration", "Data Exploration", "🔎"),
    ("prediction", "AI Prediction", "🧠"),
    ("performance", "Model Performance", "📈"),
    ("about", "About Project", "ℹ️"),
]
page = st.navigation([st.Page(f"views/{f}.py", title=t, icon=i) for f, t, i in pages])

st.sidebar.divider()
status_text = " • ".join(f"{k}: {'OK' if v else 'Cek'}" for k, v in artifact_checks.items())
st.sidebar.markdown(
    f"""
    <div class="sidebar-meta">
      <b>Target:</b> <code>is_high_risk</code><br/>
      <b>Model Unggulan:</b> Random Forest<br/>
      <b>Test Set:</b> 20.000 baris<br/>
      <b>Artefak:</b> {status_text}<br/>
      <b>Author:</b> Bima Nalasakti N.<br/>
      <code>202510370110143</code>
    </div>
    """,
    unsafe_allow_html=True,
)

history_keys = [k for k in st.session_state.keys() if "history" in k.lower() and isinstance(st.session_state[k], list) and st.session_state[k]]
if history_keys:
    if st.sidebar.button("Bersihkan Riwayat Sesi", use_container_width=True):
        for k in history_keys:
            st.session_state[k] = []
        st.rerun()

st.sidebar.caption("Proyek edukasi. Bukan alat diagnosis medis atau dasar keputusan asuransi.")
page.run()