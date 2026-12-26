import plotly.express as px
import streamlit as st

from src.components import ui

ui.header("INSIGHTCARE AI", "Medical Insurance Risk Prediction System")
df, rep = ui.data(), ui.report()
high = int(df.is_high_risk.sum())
a, b, c, d = st.columns(4)
a.metric("Total data", f"{len(df):,}")
b.metric("Fitur model", len(rep["features"]))
c.metric("Risiko tinggi", f"{high:,}")
d.metric("Persentase risiko tinggi", f"{high / len(df):.1%}")

left, right = st.columns(2)
risk = df.is_high_risk.map({0: "Low Risk", 1: "High Risk"})
with left:
    ui.show(px.pie(names=risk, hole=.6, title="Distribusi risiko", color=risk,
                   color_discrete_map={"Low Risk": ui.NAVY, "High Risk": ui.TEAL}))
with right:
    ui.show(px.histogram(df, x="age", nbins=40, title="Distribusi usia",
                         color_discrete_sequence=[ui.TEAL]))

best = rep["best_model"]
m = rep["models"][best]["test"]
st.subheader(f"Model terbaik: {best}")
for col, key in zip(st.columns(4), ["accuracy", "precision", "recall", "f1"]):
    col.metric(key.title(), f"{m[key]:.2%}")
st.caption("Skor sangat tinggi karena target pada dataset tampaknya dibentuk dari aturan sederhana.")
