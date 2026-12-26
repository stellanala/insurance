import plotly.express as px
import streamlit as st

from src.components import ui

ui.header("Data Exploration", "Kenali isi dan pola dataset")
df = ui.data()
t1, t2, t3, t4 = st.tabs(["Preview", "Distribusi", "Missing values", "Korelasi"])
with t1:
    st.dataframe(df.head(100), width="stretch")
    st.dataframe(df.describe().T, width="stretch")
with t2:
    col = st.selectbox("Variabel", [c for c in df.columns if c not in ("person_id", "is_high_risk")])
    plot = df[[col, "is_high_risk"]].assign(is_high_risk=df.is_high_risk.astype(str))
    ui.show(
        px.histogram(
            plot,
            x=col,
            color="is_high_risk",
            nbins=50,
            barmode="overlay",
            color_discrete_sequence=[ui.NAVY, ui.TEAL],
        )
    )
with t3:
    missing = df.isna().sum()
    if missing.sum():
        st.dataframe(missing[missing > 0])
    else:
        st.success("Tidak ada missing value. 'None' pada alcohol_freq adalah kategori.")
with t4:
    num = df.select_dtypes("number").drop(columns="person_id")
    corr = num.corr()
    top = corr.is_high_risk.abs().sort_values(ascending=False).head(12).index
    fig = px.imshow(
        corr.loc[top, top],
        text_auto=".2f",
        color_continuous_scale="Tealrose",
        zmin=-1,
        zmax=1,
        title="12 kolom teratas terhadap target",
    )
    fig.update_traces(textfont=dict(size=11))
    ui.show(
        fig,
        height=680,
        margin=dict(l=140, r=40, t=55, b=140),
        font=dict(color="#e2e8f0", size=12),
    )
    st.caption("risk_score berkorelasi tinggi karena leakage, sehingga tidak dipakai model.")