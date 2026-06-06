"""
Aplikasi Web Klasifikasi Status Gizi Balita
Model: Random Forest + MinMaxScaler + SMOTE + GridSearchCV (Skenario 2)

Cara menjalankan (lokal):
    pip install -r requirements.txt
    streamlit run app.py

Aplikasi memuat artefak model dari folder ./models:
    models/final_model_s2.pkl
    models/scaler_final.pkl
    models/label_encoder.pkl
    models/metadata_model.json   (opsional)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Konfigurasi & konstanta (kontrak input/output model)
# --------------------------------------------------------------------------
MODEL_DIR = "models"
FITUR = ["JK", "Usia", "Berat", "Tinggi", "LiLA"]   # urutan WAJIB sama dgn training
MAP_JK = {"Laki-laki": 1, "Perempuan": 0}            # sesuai Tabel 3.8

# Keterangan tiap kelas untuk ditampilkan ke pengguna
KETERANGAN_KELAS = {
    "Gizi Baik": "Status gizi seimbang sesuai kebutuhan tubuh.",
    "Gizi Buruk": "Kekurangan energi & protein tingkat berat, perlu rujukan tenaga kesehatan.",
    "Gizi Kurang": "Berat badan di bawah rata-rata; perlu perbaikan asupan gizi.",
    "Gizi Lebih": "Kelebihan berat badan, belum mencapai obesitas.",
    "Obesitas": "Penimbunan lemak berlebih yang dapat mengganggu kesehatan.",
    "Resiko Gizi Lebih": "Peringatan dini kecenderungan kelebihan berat badan.",
}

st.set_page_config(page_title="Klasifikasi Status Gizi Balita",
                   page_icon="🍎", layout="centered")


# --------------------------------------------------------------------------
# Pemuatan artefak model (di-cache agar tidak dimuat ulang tiap interaksi)
# --------------------------------------------------------------------------
@st.cache_resource
def muat_artefak():
    model = joblib.load(os.path.join(MODEL_DIR, "final_model_s2.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler_final.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    meta_path = os.path.join(MODEL_DIR, "metadata_model.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    return model, scaler, le, meta


def prediksi(df_fitur, model, scaler, le):
    """df_fitur: DataFrame dengan kolom sesuai FITUR (sudah numerik)."""
    X = df_fitur[FITUR].values.astype(float)
    X_scaled = scaler.transform(X)            # normalisasi sama spt training
    pred = model.predict(X_scaled)
    proba = model.predict_proba(X_scaled)
    label = le.inverse_transform(pred)
    return label, proba


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("🍎 Klasifikasi Status Gizi Balita")
st.caption("Random Forest + Normalisasi (MinMaxScaler) + SMOTE + GridSearchCV")

try:
    model, scaler, le, meta = muat_artefak()
    KELAS = list(le.classes_)
except Exception as e:
    st.error(
        "Artefak model tidak ditemukan / gagal dimuat. Pastikan folder "
        "`models/` berisi `final_model_s2.pkl`, `scaler_final.pkl`, dan "
        "`label_encoder.pkl`.\n\nDetail: " + str(e)
    )
    st.stop()

st.info(
    "⚠️ Hasil bersifat **skrining/pendukung keputusan**, bukan diagnosis final. "
    "Selalu konfirmasikan dengan tenaga kesehatan."
)

tab1, tab2, tab3 = st.tabs(["🔎 Prediksi Tunggal", "📑 Prediksi Massal", "ℹ️ Info Model"])

# --------------------------------------------------------------------------
# TAB 1 — Prediksi tunggal
# --------------------------------------------------------------------------
with tab1:
    st.subheader("Masukkan Data Balita")
    c1, c2 = st.columns(2)
    with c1:
        jk = st.selectbox("Jenis Kelamin", list(MAP_JK.keys()))
        usia = st.number_input("Usia (tahun)", min_value=0.0, max_value=6.0,
                               value=3.0, step=0.5)
        lila = st.number_input("LiLA (cm)", min_value=5.0, max_value=30.0,
                               value=14.0, step=0.1)
    with c2:
        berat = st.number_input("Berat Badan (kg)", min_value=1.0, max_value=40.0,
                                value=12.0, step=0.1)
        tinggi = st.number_input("Tinggi Badan (cm)", min_value=30.0, max_value=130.0,
                                 value=90.0, step=0.5)

    if st.button("Prediksi Status Gizi", type="primary"):
        baris = pd.DataFrame([{
            "JK": MAP_JK[jk], "Usia": usia, "Berat": berat,
            "Tinggi": tinggi, "LiLA": lila,
        }])
        label, proba = prediksi(baris, model, scaler, le)
        hasil = label[0]

        st.success(f"### Prediksi: **{hasil}**")
        st.write(KETERANGAN_KELAS.get(hasil, ""))

        df_proba = (pd.DataFrame({"Kelas": KELAS, "Probabilitas": proba[0]})
                    .sort_values("Probabilitas", ascending=False)
                    .reset_index(drop=True))
        df_proba["Probabilitas"] = (df_proba["Probabilitas"] * 100).round(2)
        st.write("**Tingkat keyakinan model (%):**")
        st.bar_chart(df_proba.set_index("Kelas")["Probabilitas"])
        st.dataframe(df_proba, use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------
# TAB 2 — Prediksi massal (batch)
# --------------------------------------------------------------------------
with tab2:
    st.subheader("Unggah File (.xlsx / .csv)")
    st.write("File harus memuat kolom: **JK, Usia, Berat, Tinggi, LiLA** "
             "(kolom *Nama* opsional). JK boleh berisi L/P atau Laki-laki/Perempuan.")
    f = st.file_uploader("Pilih file", type=["xlsx", "csv"])

    if f is not None:
        df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
        wajib = set(FITUR)
        if not wajib.issubset(df.columns):
            st.error(f"Kolom kurang. Dibutuhkan: {FITUR}. Ditemukan: {list(df.columns)}")
        else:
            d = df.copy()
            # normalisasi nilai JK menjadi 0/1
            d["JK"] = (d["JK"].astype(str).str.strip().str.upper()
                       .map({"L": 1, "P": 0, "LAKI-LAKI": 1, "PEREMPUAN": 0}))
            for k in ["Usia", "Berat", "Tinggi", "LiLA"]:
                d[k] = pd.to_numeric(d[k], errors="coerce")
            valid = d.dropna(subset=FITUR)
            if len(valid) == 0:
                st.error("Tidak ada baris valid setelah pembersihan data.")
            else:
                label, proba = prediksi(valid, model, scaler, le)
                out = df.loc[valid.index].copy()
                out["Prediksi Status Gizi"] = label
                out["Keyakinan (%)"] = (proba.max(axis=1) * 100).round(2)
                st.success(f"{len(out)} baris berhasil diprediksi "
                           f"({len(df) - len(out)} baris dilewati karena tidak lengkap).")
                st.dataframe(out, use_container_width=True)
                st.download_button(
                    "⬇️ Unduh Hasil (CSV)",
                    out.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_klasifikasi_status_gizi.csv",
                    mime="text/csv",
                )

# --------------------------------------------------------------------------
# TAB 3 — Info model
# --------------------------------------------------------------------------
with tab3:
    st.subheader("Informasi Model")
    st.markdown(
        f"""
- **Algoritma**: Random Forest dengan hyperparameter tuning GridSearchCV
- **Praproses Skenario 2**: Normalisasi MinMaxScaler → SMOTE → pelatihan
- **Fitur input** (urut): {", ".join(FITUR)}
- **Encoding Jenis Kelamin**: Laki-laki = 1, Perempuan = 0
- **Satuan Usia**: tahun
- **Kelas keluaran**: {", ".join(KELAS)}
"""
    )
    if meta:
        st.write("**Metrik evaluasi final (data uji):**")
        st.json(meta.get("metrik_final", {}))
    st.warning(
        "Catatan: model dilatih pada data Kaggle dan diuji pada data Posyandu yang "
        "distribusinya berbeda (domain shift), sehingga akurasi pada data lapangan "
        "lebih rendah daripada hasil validasi. Gunakan hasil sebagai pendukung, "
        "bukan pengganti, penilaian tenaga kesehatan."
    )
