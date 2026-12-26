import pandas as pd
import plotly.express as px
import streamlit as st

from src.components import ui

ui.header("Model Performance", "Random Forest vs MLP pada data test yang sama")
rep = ui.report()
keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
table = pd.DataFrame({n: {k: r["test"][k] for k in keys} for n, r in rep["models"].items()})
st.dataframe(table.style.format("{:.4f}"), width="stretch")
ui.show(px.bar(table, barmode="group", title="Perbandingan performa",
               color_discrete_sequence=[ui.TEAL, ui.NAVY]))
for col, (name, r) in zip(st.columns(2), rep["models"].items()):
    with col:
        axis = ["Low", "High"]
        ui.show(px.imshow(r["test"]["confusion_matrix"], x=axis, y=axis, text_auto=True,
                          color_continuous_scale="Teal", title=f"Confusion matrix: {name}",
                          labels=dict(x="Prediksi", y="Aktual")))
        st.code(r["test"]["classification_report"])
st.subheader("Fitur paling berpengaruh (Random Forest)")
imp = pd.Series(rep["rf_permutation_importance"]).sort_values().tail(8)
ui.show(px.bar(x=imp.values, y=imp.index, orientation="h", color_discrete_sequence=[ui.TEAL],
               labels={"x": "Penurunan F1 jika diacak", "y": ""}))
st.markdown("""
- **Random Forest:** paling akurat dan cocok untuk aturan berbasis ambang, tetapi file modelnya lebih besar.
- **MLP:** model lebih kecil dan batasnya halus, tetapi butuh scaling dan lebih banyak salah di dekat ambang.
""")
