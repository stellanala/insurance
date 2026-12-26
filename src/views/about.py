import streamlit as st

from src.components import ui

ui.header("About Project", "UAP Pembelajaran Mesin, Informatika UMM")
st.markdown("""
**Latar belakang.** Proyek ini mempelajari klasifikasi risiko peserta asuransi dari data tabular.

**Tujuan.** Menganalisis data, membandingkan dua model, dan menyajikan prediksi secara interaktif.

**Dataset.** `medical_insurance.csv`, 100.000 baris. Sumber: Kaggle — *Medical Insurance Cost Prediction* (`mohankrishnathalla/medical-insurance-cost-prediction`).

**Metode.** Split stratified 80/20, seleksi fitur pada data training, Random Forest dan MLP (Keras).

**Teknologi.** Python, PDM, Pandas, scikit-learn, TensorFlow, Plotly, Streamlit.

**Pengembang.** BIMA NALASAKTI NUGRAHA / 202510370110143 / INFORMATIKA UMM
""")