import pandas as pd
import streamlit as st

from src import config
from src.components import ui
from src.data.preprocessing import load_data
from src.models.predict import MODEL_NAMES, predict_batch, predict_proba, prepare_input

ui.header("AI Prediction", "Prediksi tingkat risiko peserta")
df, features = ui.data(), ui.report()["features"]
name = st.radio("Model", MODEL_NAMES, horizontal=True)
st.info("Hasil terutama ditentukan oleh usia, jumlah penyakit kronis, status merokok, dan BMI. "
        "Input lain hampir tidak berpengaruh.")


def label(col):
    return col.replace("_", " ").title()


def number(box, col, low, high, step):
    return box.number_input(label(col), low, high, type(low)(df[col].median()), step)


def choose(box, col):
    return box.selectbox(label(col), sorted(df[col].unique()))


single, batch, history = st.tabs(["Satu peserta", "Batch CSV", "Riwayat"])
with single:
    with st.form("predict"):
        row = {}
        st.subheader("Personal Information")
        a, b, c = st.columns(3)
        row["age"] = number(a, "age", 0, 100, 1)
        row["sex"], row["region"] = choose(b, "sex"), choose(c, "region")
        st.subheader("Socioeconomic Information")
        a, b, c = st.columns(3)
        row["income"] = number(a, "income", 0.0, 2_000_000.0, 1000.0)
        row["education"], row["marital_status"] = choose(b, "education"), choose(c, "marital_status")
        st.subheader("Health Information")
        a, b, c = st.columns(3)
        row["bmi"] = number(a, "bmi", 10.0, 60.0, 0.1)
        row["smoker"], row["alcohol_freq"] = choose(b, "smoker"), choose(c, "alcohol_freq")
        row["systolic_bp"] = number(a, "systolic_bp", 60.0, 220.0, 1.0)
        row["diastolic_bp"] = number(b, "diastolic_bp", 40.0, 130.0, 1.0)
        row["ldl"] = number(c, "ldl", 30.0, 300.0, 1.0)
        st.subheader("Medical History")
        cols = st.columns(3)
        for i, disease in enumerate(config.DISEASES):
            row[disease] = int(cols[i % 3].checkbox(label(disease)))
        st.subheader("Insurance Information")
        a, b = st.columns(2)
        row["plan_type"], row["network_tier"] = choose(a, "plan_type"), choose(b, "network_tier")
        submitted = st.form_submit_button("Predict Risk", type="primary")

    if submitted:
        if row["diastolic_bp"] >= row["systolic_bp"]:
            st.error("Diastolic BP harus lebih kecil dari Systolic BP.")
        else:
            try:
                with st.spinner("Menghitung..."):
                    X = prepare_input(pd.DataFrame([row]), features)
                    p = float(predict_proba(ui.model(name), name, X)[0])
                result = "High Risk" if p >= 0.5 else "Low Risk"
                (st.warning if p >= 0.5 else st.success)(f"Kategori: **{result}** (model {name})")
                st.metric("Probabilitas risiko tinggi menurut model", f"{p:.1%}")
                st.progress(min(max(p, 0.0), 1.0))
                st.caption(f"Profil: usia {row['age']}, {int(X.chronic_count.iloc[0])} penyakit kronis, "
                           f"merokok {row['smoker']}, BMI {row['bmi']:.1f}. Probabilitas ini belum "
                           "dikalibrasi dan bukan peluang medis.")
                st.session_state.setdefault("history", []).append(
                    {"model": name, "hasil": result, "probabilitas": round(p, 4), **row})
            except Exception as err:
                st.error(f"Prediksi gagal: {err}")

with batch:
    st.caption("Kolom wajib: " + ", ".join(f for f in features if f != "chronic_count")
               + ", serta chronic_count atau 10 kolom penyakit.")
    upload = st.file_uploader("Upload CSV", type="csv")
    if upload and st.button("Prediksi batch"):
        try:
            with st.spinner("Memproses..."):
                numeric = list(df[features].select_dtypes("number").columns)
                out, invalid = predict_batch(ui.model(name), name, load_data(upload), features, numeric)
            if invalid:
                st.warning("Nilai kosong atau tidak valid diisi otomatis oleh preprocessing.")
            st.dataframe(out.head(100), width="stretch")
            st.download_button("Download hasil", out.to_csv(index=False), "hasil_prediksi.csv")
        except Exception as err:
            st.error(f"File tidak bisa diproses: {err}")

with history:
    if st.session_state.get("history"):
        st.dataframe(pd.DataFrame(st.session_state["history"]), width="stretch")
    else:
        st.write("Belum ada prediksi pada sesi ini.")
