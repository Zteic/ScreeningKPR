# 🏠 Sistem Screening & Prediksi Kelayakan Kredit KPR (Hybrid)

Aplikasi web interaktif berbasis **Streamlit** untuk melakukan *screening* awal kelayakan pengajuan **KPR Pembelian Rumah** (Primary & Secondary). Sistem ini mengadopsi arsitektur **Hybrid** yang menggabungkan model *Machine Learning* (**Random Forest**) dengan lapisan aturan analisis finansial perbankan Indonesia (SLIK OJK, DBR, anuitas, *Join Income*, serta simulasi skema angsuran).

> **Catatan:** Proyek ini disusun sebagai **Mini Project End-to-End Machine Learning (Bab 14)** — Program Studi Informatika, Universitas Indraprasta PGRI (2026).

---

## 👤 Identitas Penyusun
* **Nama:** Rivaldi
* **NPM:** 202343501075
* **Dosen Pengampu:** Indra Sari Kusuma Wardhana, S.Kom., M.M., M.Kom.
* **Demo Aplikasi (Streamlit Cloud):** *(Ganti dengan tautan `.streamlit.app` milik kamu)*

---

## ✨ Fitur Utama Aplikasi

1. **Profil Debitur & *Join Income* Dinamis**
   * Mendukung penggabungan penghasilan bersih pasangan (*Join Income*) secara kondisional bagi pemohon yang sudah menikah.
   * Evaluasi khusus untuk status **Karyawan Tetap**, **Karyawan Kontrak**, dan **Wirausaha**.
   * Form khusus **Wirausaha**: input estimasi omzet kotor bulanan, pendapatan bersih (*nett profit*), serta pengecekan kelengkapan 6 dokumen usaha (NIB/SKU, SIUP, Akta Pendirian/Perubahan, TDP, Laporan Keuangan/Invoice, dan Rekening Koran 6 bulan terakhir).

2. **Analisis Riwayat Kredit (SLIK OJK) & Tunggakan**
   * Evaluasi **SLIK Kolektibilitas 1–5** untuk pemohon dan pasangan.
   * Aturan pemblokiran otomatis untuk **SLIK Kol 3–5** (kecuali sudah lunas > 6 bulan) serta **tunggakan aktif** (namun dapat langsung diproses apabila sudah terdapat bukti pelunasan).

3. **Perhitungan Finansial Perbankan Otomatis**
   * Kalkulator angsuran bulanan menggunakan **metode anuitas**.
   * Perhitungan **DBR (*Debt Burden Ratio*)** otomatis dengan batas DBR yang dapat dikonfigurasi (kewajiban cicilan bulanan eksisting bersifat opsional).
   * Perhitungan otomatis **Plafon KPR**, **Persentase DP**, dan **Rasio LTV** (opsional jika nilai *appraisal* tersedia).
   * Indikator kesiapan dana tunai biaya KPR (*Ready Cash* vs digabung ke cicilan) serta area properti (*Di Dalam Perumahan* vs *Di Luar Perumahan*; otomatis disembunyikan untuk *Apartemen*).

4. **Hasil Screening 3 Kategori & Simulasi Alternatif**
   * Menampilkan status kelayakan (**POTENSI LAYAK**, **PERLU ANALISIS LEBIH LANJUT**, atau **POTENSI TERKENDALA**) lengkap dengan indikasi probabilitas model Random Forest, faktor pendukung, faktor penghambat, dan rekomendasi tindak lanjut.
   * **3 Tab Simulasi Interaktif:** Perbandingan skema bunga (*Fix & Floating*, *Berjenjang/Tiered*, dan *Flat Sampai Lunas*), variasi DP (10%–30%), dan variasi tenor (10–25 tahun).

---

## 📊 Ringkasan Evaluasi Model Machine Learning

Dataset pelatihan menggunakan *Loan Prediction Problem Dataset* (`train.csv`, 614 baris) dengan metodologi **CRISP-DM**, *Stratified Train-Test Split* (80:20), *pipeline* prapemrosesan bebas *data leakage* (`ColumnTransformer`, `SimpleImputer`, `RobustScaler`, `OneHotEncoder`), serta *hyperparameter tuning* menggunakan `GridSearchCV` (5-fold *StratifiedKFold*).

| Model | CV F1-Score | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Terpilih)** | **0,8711** | **0,8699** | **0,8485** | 0,9882 | **0,9130** | **0,8749** |
| Gradient Boosting | 0,8684 | 0,8618 | 0,8400 | 0,9882 | 0,9081 | 0,8584 |
| SVM (`linear`) | 0,8703 | 0,8537 | 0,8317 | 0,9882 | 0,9032 | 0,8164 |

---

## 📁 Struktur Berkas Repositori

```text
ScreeningKPR/
├── app.py                    # Kode utama aplikasi web Streamlit (Hybrid)
├── model_terbaik.pkl         # Model Random Forest terbaik + pipeline (Joblib)
├── requirements.txt          # Daftar dependensi library Python
├── train.csv                 # Dataset pelatihan (Kaggle Loan Prediction)
├── Proyek_KPR_Rivaldi.ipynb  # Notebook EDA, preprocessing, tuning, dan evaluasi
├── buat_model_lokal.py       # Skrip ekspor ulang model sesuai versi scikit-learn lokal
└── perbandingan_model.png    # Grafik perbandingan F1-Score ketiga model
```

---

## 🚀 Cara Menjalankan Secara Lokal

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/Zteic/ScreeningKPR.git
   cd ScreeningKPR
   ```

2. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi Streamlit:**
   ```bash
   python -m streamlit run app.py
   ```

---

## ⚠️ Disclaimer
Hasil *screening*, skor probabilitas model, dan simulasi angsuran pada aplikasi ini bersifat **estimasi awal** untuk membantu proses analisis dan edukasi, bukan merupakan keputusan persetujuan atau penawaran resmi dari pihak bank.
