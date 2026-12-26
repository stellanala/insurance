# INSIGHTCARE AI: Medical Insurance Risk Prediction System

Aplikasi web edukasi berbasis Streamlit untuk mengklasifikasikan tingkat risiko peserta asuransi (`is_high_risk`) pada data tabular serta membandingkan performa model **Random Forest** dan **MLP (Keras)** secara interaktif.

## Daftar Isi
- [Deskripsi Proyek](#deskripsi-proyek)
- [Latar Belakang dan Tujuan](#latar-belakang-dan-tujuan)
- [Dataset dan Sumber Data](#dataset-dan-sumber-data)
- [Prapemrosesan Data](#prapemrosesan-data)
- [Arsitektur dan Konfigurasi Model](#arsitektur-dan-konfigurasi-model)
- [Evaluasi dan Perbandingan Performa](#evaluasi-dan-perbandingan-performa)
- [Struktur Repositori](#struktur-repositori)
- [Instalasi](#instalasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Fitur Aplikasi](#fitur-aplikasi)
- [Screenshot](#screenshot)
- [Tautan Demo Langsung](#tautan-demo-langsung)
- [Informasi Pengembang](#informasi-pengembang)
- [Catatan Etika dan Batasan](#catatan-etika-dan-batasan)

## Deskripsi Proyek
**INSIGHTCARE AI** dikembangkan untuk Ujian Akhir Praktikum (UAP) Mata Kuliah Pembelajaran Mesin, Program Studi Informatika, Universitas Muhammadiyah Malang. Aplikasi ini menyediakan alur kerja end-to-end: eksplorasi data, inspeksi korelasi dan distribusi, prediksi satu peserta, prediksi *batch* CSV dengan unduhan hasil, riwayat sesi, serta perbandingan metrik dua model klasifikasi biner.

## Latar Belakang dan Tujuan
- **Latar belakang:** Dataset kesehatan tabular dapat dimanfaatkan untuk mempelajari siklus pengembangan *machine learning* mulai dari pembersihan fitur, pencegahan *data leakage*, pelatihan model, evaluasi, hingga *deployment* antarmuka web.
- **Tujuan:**
  - Menganalisis karakteristik, distribusi, dan korelasi `medical_insurance.csv`.
  - Membangun dua model klasifikasi tanpa kebocoran target (`is_high_risk`).
  - Membandingkan kinerja Random Forest dan MLP (Keras) secara objektif.
  - Menyajikan prediksi interaktif melalui aplikasi web yang responsif.

## Dataset dan Sumber Data
- **Berkas:** `data/medical_insurance.csv` (100.000 baris, 54 kolom, tanpa duplikat).
- **Distribusi target (`is_high_risk`):** 63,2% risiko rendah dan 36,8% risiko tinggi.
- **Catatan kategori:** Nilai `"None"` pada `alcohol_freq` diperlakukan sebagai kategori tersendiri, bukan *missing value*.
- **Sumber dataset:** Kaggle — *Medical Insurance Cost Prediction* oleh Mohan Krishna Thalla (`mohankrishnathalla/medical-insurance-cost-prediction`, berkas `medical_insurance.csv`, ±22,07 MB). Pola distribusi mengindikasikan kemungkinan data sintetis; label `is_high_risk` dan alur prapemrosesan dikelola di repositori ini.

## Prapemrosesan Data
- **Penghapusan kolom bocor / tidak relevan:** `person_id`, `risk_score` (*target leakage*), serta kolom biaya, premi, dan klaim dikeluarkan sebelum pemodelan.
- **Pembagian data:** *Stratified split* 80/20 (`seed=42`), menghasilkan *test set* 20.000 baris.
- **Seleksi fitur:** 20 fitur dipilih per kelompok input menggunakan *permutation importance* pada data *training*.
- **Transformasi:** Imputasi median/modus, *one-hot encoding*, serta *scaling* (khusus MLP) yang di-`fit` hanya pada data *training* untuk mencegah kebocoran informasi.

## Arsitektur dan Konfigurasi Model
- **Random Forest:** 150 pohon, `max_depth=18`, `max_features=0.5`, `min_samples_leaf=3` (hasil *grid search* dengan 3-fold CV).
- **MLP (Keras):** Lapisan *Dense* 64 dan 32 (ReLU), *dropout* 0.2, keluaran *sigmoid*, optimizer Adam (`lr=0.001`), *batch size* 256, 45 epoch.

## Evaluasi dan Perbandingan Performa
Evaluasi dilakukan pada *test set* 20.000 baris dengan ambang probabilitas `0.5`. Metrik *precision*, *recall*, dan *F1-score* difokuskan pada kelas risiko tinggi (`is_high_risk = 1`).

| Model | Accuracy | Precision | Recall | F1-Score | FN | FP |
| --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** | 99,99% | 100% | 99,97% | 99,99% | 2 | 0 |
| **MLP (Keras)** | 99,74% | 99,51% | 99,78% | 99,65% | 16 | 36 |

![Perbandingan Model](artifacts/plots/comparison.png)
![Confusion Matrix Random Forest](artifacts/plots/cm_random_forest.png)
![Confusion Matrix MLP](artifacts/plots/cm_mlp.png)

**Analisis singkat:** Random Forest dipilih sebagai model utama berdasarkan F1-score validasi. Skor yang sangat tinggi muncul karena batas keputusan target pada dataset ini dapat ditiru secara tajam oleh aturan berbasis fitur klinis/demografis utama (seperti `age`, `chronic_count`, `smoker`, dan `bmi`), bukan karena model memiliki validitas klinis untuk mendiagnosis pasien.

## Struktur Repositori
```text
INSIGHTCARE-AI/
├── artifacts/
│   ├── metrics.json
│   └── plots/
│       ├── comparison.png
│       ├── cm_random_forest.png
│       └── cm_mlp.png
├── data/
├── docs/
├── models/
├── notebooks/
├── src/
│   ├── app.py
│   ├── config.py
│   ├── train.py
│   ├── components/
│   │   └── ui.py
│   ├── data/
│   │   ├── feature_selection.py
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   ├── train_mlp.py
│   │   └── train_random_forest.py
│   └── views/
│       ├── about.py
│       └── exploration.py
├── tests/
├── .gitignore
└── README.md
```

## Instalasi
```bash
# Menggunakan PDM
pip install pdm
pdm install

# Atau menggunakan venv & pip
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Cara Menjalankan
```bash
# Menjalankan aplikasi Streamlit
pdm run streamlit run src/app.py

# Menjalankan unit test
pdm run pytest

# Melatih ulang model (opsional; artefak sudah tersedia)
pdm run python -m src.train

# Melanjutkan pelatihan jika terhenti
pdm run python -m src.train --resume
```

## Fitur Aplikasi
- Dashboard: Ringkasan KPI dengan tema gelap kontras tinggi.
- Data Exploration: Preview tabel, distribusi fitur, missing value, dan heatmap korelasi.
- AI Prediction: Prediksi satu peserta, prediksi batch CSV beserta unduhan hasil, dan riwayat sesi.
- Model Comparison & Feature Importance: Perbandingan metrik, confusion matrix, dan kontribusi fitur.
- About Project: Ringkasan metodologi, sumber data, dan identitas pengembang.

## Screenshot
- ![Dashboard](docs/dashboard.png)
- ![Exploration](docs/exploration.png)
- ![Prediction](docs/prediction.png)
- ![Performance](docs/performance.png)
- ![About](docs/about.png)

## Tautan Demo Langsung
Belum di-deploy. Setelah repositori di-push ke GitHub:
1. Buka share.streamlit.io.
2. Pilih repositori INSIGHTCARE-AI dengan main file src/app.py.
3. Atur Advanced settings ke Python 3.12, lalu deploy dan ganti baris ini dengan URL publiknya.

## Informasi Pengembang
 - **Nama: Bima Nalasakti Nugraha**
 - **NIM: 202510370110143**
 - **Program Studi: Informatika, Universitas Muhammadiyah Malang**

## Catatan Etika dan Batasan
> Proyek ini dibuat untuk keperluan akademik/edukasi dan bukan alat diagnosis medis, rekomendasi klinis, maupun dasar penentuan polis asuransi. Probabilitas keluaran model belum dikalibrasi secara medis.
