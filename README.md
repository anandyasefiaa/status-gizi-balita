# Deploy Aplikasi Klasifikasi Status Gizi Balita

Aplikasi web (Streamlit) untuk men-*deploy* model **Random Forest + MinMaxScaler + SMOTE + GridSearchCV** (Skenario 2) hasil penelitian klasifikasi status gizi balita.

---

## 1. Arsitektur Deploy

```
            ┌─────────────────────────────────────────────┐
   Pengguna │  Browser (kader Posyandu / tenaga kesehatan) │
            └───────────────────┬─────────────────────────┘
                                │  input data balita
                                ▼
            ┌─────────────────────────────────────────────┐
            │            Aplikasi Streamlit (app.py)        │
            │  1. Baca input (form / file batch)            │
            │  2. Encode JK (L=1, P=0) & susun 5 fitur      │
            │  3. scaler_final.transform()  ← normalisasi   │
            │  4. model.predict() + predict_proba()         │
            │  5. label_encoder.inverse_transform()         │
            └───────────────────┬─────────────────────────┘
                                │  memuat (joblib)
                                ▼
            ┌─────────────────────────────────────────────┐
            │  Artefak model (folder models/)               │
            │   • final_model_s2.pkl                        │
            │   • scaler_final.pkl                          │
            │   • label_encoder.pkl                         │
            │   • metadata_model.json (opsional)            │
            └─────────────────────────────────────────────┘
```

Alur prediksi mengikuti **persis** pipeline pelatihan: input → encode JK → **normalisasi MinMaxScaler** → Random Forest → decode label. Karena model Skenario 2 dilatih pada data ternormalisasi, langkah `scaler_final.transform()` wajib dilakukan sebelum `predict()`.

---

## 2. Struktur Folder

```
status-gizi-balita/
├── app.py                 # aplikasi Streamlit
├── requirements.txt
├── README.md
└── models/
    ├── final_model_s2.pkl
    ├── scaler_final.pkl
    ├── label_encoder.pkl
    └── metadata_model.json   (opsional)
```

## 3. Menyiapkan Artefak Model

Artefak dihasilkan oleh sel terakhir notebook (`Simpan Model & Artefak`). Setelah dijalankan di Google Colab, unduh berkas dari Google Drive (`.../STUNTING/output/model_artefak/`) lalu letakkan di folder `models/` di samping `app.py`.

## 4. Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```
Aplikasi terbuka di `http://localhost:8501`.

## 5. Deploy ke Streamlit Community Cloud (gratis)

1. Buat repository GitHub berisi `app.py`, `requirements.txt`, dan folder `models/`.
2. Buka https://share.streamlit.io → **New app** → hubungkan repository.
3. Isi **Main file path**: `app.py`, lalu **Deploy**.
4. Aplikasi akan dapat diakses lewat URL publik.

> Alternatif: **Hugging Face Spaces** (pilih SDK Streamlit) dengan struktur folder yang sama.

## 6. Fitur Aplikasi

- **Prediksi Tunggal** — form input (JK, Usia tahun, Berat, Tinggi, LiLA) → kelas status gizi + grafik probabilitas tiap kelas + keterangan.
- **Prediksi Massal** — unggah `.xlsx`/`.csv` (kolom JK, Usia, Berat, Tinggi, LiLA) → tabel hasil + tombol unduh CSV.
- **Info Model** — ringkasan algoritma, fitur, encoding, kelas, metrik, dan *disclaimer*.

## 7. Catatan Penting

- **Versi scikit-learn**: gunakan versi yang sama/serupa dengan saat melatih model di Colab agar pemuatan `.pkl` tidak bermasalah. Sesuaikan `requirements.txt` bila perlu.
- **Encoding & satuan**: aplikasi memetakan Jenis Kelamin Laki-laki = 1, Perempuan = 0, dan Usia dalam **tahun** — harus konsisten dengan model.
- **Domain shift**: akurasi pada data lapangan lebih rendah daripada hasil validasi; tampilkan hasil sebagai pendukung keputusan, bukan diagnosis final.
- **Keamanan/akun**: untuk penggunaan berkelanjutan di Posyandu, kembangkan tahap lanjutan berupa autentikasi pengguna dan penyimpanan riwayat (database).
