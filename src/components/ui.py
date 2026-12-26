"""Gaya, komponen, dan data bersama untuk semua halaman."""
import json

import streamlit as st

from src import config
from src.data.preprocessing import load_data
from src.models.predict import load_model

NAVY, TEAL, GRAY = "#10233f", "#2dd4bf", "#94a3b8"
CSS = """<style>
.hero{background:linear-gradient(120deg,#0f1f33,#153e56);border:1px solid rgba(45,212,191,.28);border-radius:16px;padding:22px 26px;margin-bottom:18px}
.hero h1{color:#f8fafc;font-size:1.7rem;margin:0;padding:0}.hero p{color:#99f6e4;margin:6px 0 0}
[data-testid="stMetric"]{background:#131c26 !important;border:1px solid rgba(148,163,184,.22) !important;border-left:4px solid #2dd4bf !important;border-radius:12px;padding:14px 16px}
[data-testid="stMetricLabel"]{color:#94a3b8 !important}
[data-testid="stMetricValue"]{color:#f8fafc !important}
</style>"""


def header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def show(fig, height=330, **layout_kwargs):
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=45, b=10),
        height=height,
    )
    layout.update(layout_kwargs)
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch")


@st.cache_data
def data():
    return load_data()


@st.cache_data
def report():
    return json.loads((config.ARTIFACTS_DIR / "metrics.json").read_text())


@st.cache_resource
def model(name):
    return load_model(name)