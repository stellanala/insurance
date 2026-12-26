# Panduan Live Demo

1. **Project:** klasifikasi risiko peserta asuransi dengan dua model, disajikan lewat Streamlit.
2. **Dataset:** 100.000 baris, 54 kolom, target `is_high_risk` (36,8% positif). Sumber: sebutkan setelah diverifikasi.
3. **Preprocessing:** buang ID dan leakage, split 80/20 stratified, pilih 20 fitur dari training, imputasi, encoding, scaling.
4. **Model 1, MLP:** 64-32 neuron, ReLU, dropout 0.2, sigmoid.
5. **Model 2, Random Forest:** 150 pohon hasil tuning.
6. **Perbandingan:** buka Model Performance; tunjukkan recall, F1, dan confusion matrix (FN 2 vs 16).
7. **Aplikasi:** Dashboard, Data Exploration, AI Prediction, Model Performance, About.
8. **Prediksi:** pilih model, isi form, tekan Predict Risk. Coba usia 30 tanpa penyakit, lalu usia 65 dengan dua penyakit dan perokok aktif.
9. **Hasil:** kategori dan probabilitas model (bukan peluang medis). Ambang 0,5.
10. **Kesimpulan:** Random Forest terbaik, tetapi skor tinggi berasal dari target yang berbasis aturan.

## Tanya Jawab
1. **Apa itu machine learning?** Metode agar komputer mempelajari pola dari data untuk membuat prediksi.
2. **Mengapa dataset ini?** Memenuhi syarat modul (minimal 20.000 baris, 12 kolom) dan berisi fitur numerik serta kategorikal.
3. **Mengapa target is_high_risk?** Label biner yang jelas untuk klasifikasi.
4. **Fungsi preprocessing?** Menyiapkan data agar bisa dipakai model secara konsisten.
5. **Mengapa dua model?** Untuk membandingkan dua cara belajar pada data uji yang sama.
6. **Beda MLP dan Random Forest?** MLP belajar bobot lewat backpropagation; RF menggabungkan banyak pohon keputusan. RF bukan deep learning.
7. **Training dan testing?** Training untuk belajar, testing untuk menilai pada data yang tidak dipakai belajar.
8. **Stratified splitting?** Menjaga proporsi kelas sama di training dan testing.
9. **Overfitting?** Hafal data training tetapi buruk pada data baru. Di sini skor train dan test hampir sama.
10. **Accuracy, precision, recall, F1?** Proporsi benar; ketepatan prediksi positif; proporsi positif yang ditemukan; rata-rata harmonik precision dan recall.
11. **Mengapa recall penting?** Peserta risiko tinggi yang terlewat adalah kesalahan yang merugikan.
12. **Confusion matrix?** Tabel TN, FP, FN, TP.
13. **Cara kerja prediksi?** Input, preprocessing tersimpan, model menghasilkan probabilitas, lalu ambang 0,5.
14. **Hyperparameter?** Pengaturan yang ditentukan sebelum training, misalnya jumlah pohon atau learning rate.
15. **Cara meningkatkan performa?** Di sini sudah hampir maksimal; yang lebih berguna adalah data nyata, validasi eksternal, dan kalibrasi.
16. **Cara menghindari leakage?** Buang risk_score dan kolom pasca-kejadian; fit preprocessing, seleksi, dan tuning hanya pada training.
17. **Cara model disimpan?** RF dengan Joblib; MLP sebagai .keras dan preprocessor dengan Joblib.
18. **Bagaimana Streamlit mengakses model?** `load_model` dipanggil sekali lalu disimpan dengan `st.cache_resource`.
19. **Kelebihan dan kekurangan?** Modular dan teruji; datanya kemungkinan sintetis dan sumbernya belum terverifikasi.
20. **Pengembangan selanjutnya?** Data nyata, kalibrasi probabilitas, penjelasan per prediksi, pemeriksaan bias (usia, jenis kelamin).
21. **Mengapa akurasi hampir 100%?** Target tampaknya dibentuk dari aturan usia, penyakit kronis, merokok, dan BMI.
22. **Mengapa risk_score dibuang?** Ambang sekitar 0,6 memisahkan target secara sempurna.
23. **Mengapa mengubah tekanan darah tidak mengubah hasil?** Fitur itu hampir tidak berpengaruh terhadap target pada dataset ini.
