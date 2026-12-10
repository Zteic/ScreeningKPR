import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Sistem Screening dan Prediksi Kelayakan Kredit KPR Berbasis Machine Learning",
    page_icon="🏠",
    layout="wide"
)

MODEL_PATH = "model_terbaik.pkl"
DATA_PATH = "train.csv"

@st.cache_resource
def load_model(path):
    # 1. Coba muat file .pkl terlebih dahulu
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass

    # 2. Fallback: latih ulang otomatis dari train.csv jika versi scikit-learn berbeda
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH).drop(columns=["Loan_ID"])
        df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})
        df["Total_Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
        df["Loan_to_Income_Ratio"] = df["LoanAmount"] / (df["Total_Income"] + 1e-5)

        X = df.drop(columns=["Loan_Status"])
        y = df["Loan_Status"]
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        num_cols = [
            "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Total_Income", "Loan_to_Income_Ratio"
        ]
        bin_cols = ["Credit_History"]
        cat_cols = [
            "Gender", "Married", "Dependents",
            "Education", "Self_Employed", "Property_Area"
        ]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler())
                ]), num_cols),
                ("bin", SimpleImputer(strategy="most_frequent"), bin_cols),
                ("cat", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))
                ]), cat_cols)
            ]
        )

        model = Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=5,
                min_samples_split=10,
                random_state=42
            ))
        ])
        model.fit(X_train, y_train)
        return model

    return None

def format_rp(angka):
    return f"Rp {angka:,.0f}".replace(",", ".")

def hitung_anuitas(plafon, bunga_tahunan, tenor_tahun):
    if plafon <= 0 or tenor_tahun <= 0:
        return 0.0
    n = int(tenor_tahun * 12)
    r = (bunga_tahunan / 100.0) / 12.0
    if r == 0:
        return plafon / n
    return plafon * (r * (1 + r) ** n) / ((1 + r) ** n - 1)

def hitung_sisa_pokok(plafon, bunga_tahunan, total_tenor_tahun, bulan_berjalan):
    """Menghitung sisa pokok pinjaman setelah berjalan sejumlah bulan (metode anuitas)."""
    if plafon <= 0 or total_tenor_tahun <= 0:
        return 0.0
    n = int(total_tenor_tahun * 12)
    k = min(int(bulan_berjalan), n)
    r = (bunga_tahunan / 100.0) / 12.0
    if r == 0:
        return plafon * (1 - k / n)
    return plafon * (((1 + r) ** n) - ((1 + r) ** k)) / (((1 + r) ** n) - 1)

def cek_slik_bermasalah(status_slik, sudah_lunas_6bln):
    """Mengembalikan (is_auto_reject, is_warning, catatan)"""
    if status_slik in ["Kolektibilitas 3", "Kolektibilitas 4", "Kolektibilitas 5"]:
        if sudah_lunas_6bln == "Ya":
            return False, True, f"{status_slik} (sudah lunas > 6 bulan, perlu lampiran surat lunas & verifikasi bank)."
        return True, False, f"{status_slik} (belum lunas atau pelunasan ≤ 6 bulan — otomatis terkendala/ditolak)."
    elif status_slik == "Kolektibilitas 2":
        return False, True, "Kolektibilitas 2 (perlu pemeriksaan riwayat keterlambatan oleh bank)."
    elif status_slik == "Belum diketahui":
        return False, True, "Status SLIK belum diketahui (wajib pengecekan SLIK OJK terlebih dahulu)."
    return False, False, "Kolektibilitas 1 (Lancar)."

# ==========================================
# HEADER APLIKASI
# ==========================================
st.title("🏠 Sistem Screening dan Prediksi Kelayakan Kredit KPR Berbasis Machine Learning")
st.caption("KPR Pembelian Rumah (Hybrid: Machine Learning + Analisis Finansial Perbankan) — Rivaldi (202343501075)")

model = load_model(MODEL_PATH)
if model is None:
    st.error(f"File `{MODEL_PATH}` tidak ditemukan di folder aplikasi. Pastikan `model_terbaik.pkl` sudah tersedia.")

st.divider()

# ==========================================
# 1. PROFIL CALON DEBITUR & PENGHASILAN
# ==========================================
st.subheader("1. Profil Calon Debitur & Penghasilan")
col1, col2, col3 = st.columns(3)

with col1:
    status_nikah = st.selectbox("Status Pernikahan", ["Belum menikah", "Menikah"])
    tanggungan = st.number_input("Jumlah Tanggungan", min_value=0, max_value=15, value=0, step=1)
    pendidikan = st.selectbox("Pendidikan Terakhir (Info Tambahan)", ["Sarjana / Diploma (S1/D3/S2)", "SMA / Sederajat"])

with col2:
    pekerjaan = st.selectbox(
        "Status Pekerjaan",
        ["Karyawan Tetap", "Karyawan Kontrak", "Wiraswasta", "Profesional", "Lainnya"]
    )
    lama_kerja_thn = st.number_input("Lama Bekerja / Usaha (Tahun)", min_value=0, max_value=50, value=3, step=1)
    label_gaji = "Pendapatan Bersih / Nett Profit per Bulan (Rp)" if pekerjaan == "Wiraswasta" else "Penghasilan Bersih / Bulan (Rp)"
    gaji_pemohon = st.number_input(label_gaji, min_value=0, value=10_000_000, step=500_000)

with col3:
    join_income = "Tidak"
    gaji_pasangan = 0
    pekerjaan_pasangan = "-"
    if status_nikah == "Menikah":
        join_income = st.radio("Gunakan Join Income (Penggabungan Penghasilan)?", ["Tidak", "Ya"], horizontal=True)
        if join_income == "Ya":
            pekerjaan_pasangan = st.selectbox(
                "Status Pekerjaan Pasangan",
                ["Karyawan Tetap", "Karyawan Kontrak", "Wiraswasta", "Profesional", "Lainnya"]
            )
            gaji_pasangan = st.number_input("Penghasilan Bersih Pasangan / Bulan (Rp)", min_value=0, value=6_000_000, step=500_000)
        else:
            st.info("Penghasilan pasangan tidak dihitung dalam kemampuan bayar.")
    else:
        st.info("Opsi Join Income hanya berlaku bagi pemohon yang sudah menikah.")

# Form Kondisional Khusus Pengusaha / Wiraswasta
omzet_bulanan = 0
dokumen_usaha_list = [
    "Nomor Induk Berusaha (NIB) / Surat Keterangan Usaha (SKU)",
    "Surat Izin Usaha Perdagangan (SIUP)",
    "Akta Pendirian / Perubahan Perusahaan",
    "Tanda Daftar Perusahaan (TDP)",
    "Laporan Keuangan / Invoice Pembayaran",
    "Rekening Koran Transaksi Usaha 6 Bulan Terakhir"
]
dokumen_dimiliki = []
dokumen_kurang = []

if pekerjaan == "Wiraswasta":
    with st.container(border=True):
        st.markdown("#### 🏢 Detail Khusus Wirausaha / Pengusaha")
        omzet_bulanan = st.number_input(
            "Estimasi Omzet / Pendapatan Kotor per Bulan (Rp)",
            min_value=0,
            value=30_000_000,
            step=1_000_000,
            help="Perkiraan omzet kotor usaha per bulan sebelum dikurangi biaya operasional."
        )
        st.markdown("**Kelengkapan Dokumen Usaha (Centang dokumen yang sudah tersedia):**")
        d_col1, d_col2 = st.columns(2)
        for idx, dok in enumerate(dokumen_usaha_list):
            target_col = d_col1 if idx < 3 else d_col2
            with target_col:
                if st.checkbox(dok, key=f"dok_usaha_{idx}"):
                    dokumen_dimiliki.append(dok)
                else:
                    dokumen_kurang.append(dok)

total_penghasilan = gaji_pemohon + (gaji_pasangan if (status_nikah == "Menikah" and join_income == "Ya") else 0)
st.success(f"**Total Penghasilan Bersih Diperhitungkan:** {format_rp(total_penghasilan)} / bulan")

# ==========================================
# 2. RIWAYAT KREDIT (SLIK) & KEWAJIBAN CICILAN
# ==========================================
st.subheader("2. Riwayat Kredit (SLIK) & Kewajiban Cicilan")
c_slik1, c_slik2 = st.columns(2)

opsi_slik = ["Kolektibilitas 1", "Kolektibilitas 2", "Kolektibilitas 3", "Kolektibilitas 4", "Kolektibilitas 5", "Belum diketahui"]

with c_slik1:
    slik_pemohon = st.selectbox("Status SLIK Pemohon", opsi_slik)
    lunas_6bln_pemohon = "Tidak"
    if slik_pemohon in ["Kolektibilitas 3", "Kolektibilitas 4", "Kolektibilitas 5"]:
        lunas_6bln_pemohon = st.radio(
            "Apakah tunggakan SLIK Pemohon sudah dilunasi > 6 bulan lalu?",
            ["Tidak", "Ya"],
            horizontal=True,
            key="lunas_pemohon"
        )
    status_tunggakan = st.radio(
        "Apakah saat ini sedang memiliki tunggakan aktif?",
        ["Tidak ada", "Ya (Sedang menunggak)", "Sudah dilunasi"],
        horizontal=True
    )

with c_slik2:
    slik_pasangan = "Tidak berlaku"
    lunas_6bln_pasangan = "Tidak"
    if status_nikah == "Menikah":
        slik_pasangan = st.selectbox("Status SLIK Pasangan", opsi_slik + ["Tidak berlaku"])
        if slik_pasangan in ["Kolektibilitas 3", "Kolektibilitas 4", "Kolektibilitas 5"]:
            lunas_6bln_pasangan = st.radio(
                "Apakah tunggakan SLIK Pasangan sudah dilunasi > 6 bulan lalu?",
                ["Tidak", "Ya"],
                horizontal=True,
                key="lunas_pasangan"
            )
    restrukturisasi = st.radio("Pernah/sedang mengikuti restrukturisasi kredit?", ["Tidak", "Ya"], horizontal=True)

# Bagian Kewajiban Cicilan Opsional (Bisa di-hide)
ada_cicilan_eksisting = st.checkbox("Memiliki kewajiban cicilan bulanan saat ini? (Opsional — termasuk pasangan jika Join Income)")
if ada_cicilan_eksisting:
    cc1, cc2, cc3, cc4 = st.columns(4)
    with cc1:
        cicilan_kendaraan = st.number_input("Cicilan Kendaraan (Rp)", min_value=0, value=0, step=100_000)
    with cc2:
        cicilan_kk = st.number_input("Cicilan Kartu Kredit (Rp)", min_value=0, value=0, step=100_000)
    with cc3:
        cicilan_bank_lain = st.number_input("Pinjaman Bank Lain (Rp)", min_value=0, value=0, step=100_000)
    with cc4:
        cicilan_lainnya = st.number_input("Pinjol / Lainnya (Rp)", min_value=0, value=0, step=100_000)
    total_cicilan_eksisting = cicilan_kendaraan + cicilan_kk + cicilan_bank_lain + cicilan_lainnya
else:
    total_cicilan_eksisting = 0

# ==========================================
# 3. INFORMASI PROPERTI & PENGAJUAN KPR
# ==========================================
st.subheader("3. Informasi Properti & Pengajuan KPR Pembelian")
p1, p2, p3 = st.columns(3)

with p1:
    jenis_properti = st.selectbox("Jenis Properti", ["Rumah Tapak", "Apartemen"])
    if jenis_properti == "Rumah Tapak":
        area_properti = st.selectbox("Area Properti", ["Di Dalam Perumahan", "Di Luar Perumahan"])
    else:
        area_properti = None
    status_sertifikat = st.selectbox("Status Sertifikat", ["SHM", "HGB", "SHMSRS", "Belum tersedia / Proses"])
    kesiapan_biaya_kpr = st.radio(
        "Kesiapan Dana Biaya KPR (Provisi, Notaris, Asuransi, Pajak)",
        ["Siap dana tunai (Ready Cash)", "Ingin digabung ke cicilan / plafon"]
    )

with p2:
    harga_properti = st.number_input("Harga Transaksi Properti (Rp)", min_value=50_000_000, value=500_000_000, step=10_000_000)
    dp_nominal = st.number_input("Uang Muka / DP (Rp)", min_value=0, max_value=harga_properti, value=75_000_000, step=5_000_000)
    nilai_appraisal = st.number_input("Nilai Appraisal (Opsional, isi 0 jika belum ada)", min_value=0, value=0, step=10_000_000)

with p3:
    tenor_tahun = st.selectbox("Tenor KPR (Tahun)", [5, 10, 15, 20, 25, 30], index=2)
    bunga_tahunan = st.number_input("Estimasi Suku Bunga Awal / Fix (% per Tahun)", min_value=1.0, max_value=20.0, value=6.5, step=0.25)
    batas_dbr_maks = st.slider("Batas Maksimal DBR Bank (%)", min_value=30, max_value=60, value=45, step=5)

# Perhitungan Finansial Otomatis
plafon_kpr = max(0, harga_properti - dp_nominal)
persen_dp = (dp_nominal / harga_properti * 100) if harga_properti > 0 else 0.0
estimasi_angsuran = hitung_anuitas(plafon_kpr, bunga_tahunan, tenor_tahun)
total_kewajiban = total_cicilan_eksisting + estimasi_angsuran
dbr = (total_kewajiban / total_penghasilan * 100) if total_penghasilan > 0 else 100.0
ltv = (plafon_kpr / nilai_appraisal * 100) if nilai_appraisal > 0 else None

m1, m2, m3, m4 = st.columns(4)
m1.metric("Estimasi Plafon KPR", format_rp(plafon_kpr), f"DP {persen_dp:.1f}%")
m2.metric("Estimasi Angsuran Awal / Bln", format_rp(estimasi_angsuran), f"Bunga {bunga_tahunan}% | {tenor_tahun} thn")
m3.metric("Total Kewajiban / Bln", format_rp(total_kewajiban))
m4.metric("Rasio DBR Awal", f"{dbr:.2f}%", f"Batas {batas_dbr_maks}%")

st.divider()

# ==========================================
# TOMBOL ANALISIS KELAYAKAN
# ==========================================
if st.button("🔍 Jalankan Analisis Kelayakan KPR", type="primary", use_container_width=True):
    if total_penghasilan <= 0:
        st.error("Penghasilan bersih harus lebih dari Rp 0 untuk melakukan analisis.")
    elif plafon_kpr <= 0:
        st.error("Plafon KPR harus lebih dari Rp 0 (Harga Properti harus lebih besar dari DP).")
    else:
        pendukung = []
        perhatian = []
        kendala_serius = []
        rekomendasi = []

        # 1. Cek Tunggakan Aktif
        tunggakan_blokir = False
        if status_tunggakan == "Ya (Sedang menunggak)":
            tunggakan_blokir = True
            kendala_serius.append("Pemohon sedang memiliki tunggakan aktif — tidak dapat diproses sebelum dilunasi.")
            rekomendasi.append("Wajib melunasi seluruh tunggakan aktif terlebih dahulu. Setelah ada bukti pelunasan, pengajuan dapat langsung diproses saat ini juga tanpa perlu menunggu 6 bulan.")
        elif status_tunggakan == "Sudah dilunasi":
            pendukung.append("Tunggakan sebelumnya sudah dilunasi — pengajuan dapat langsung diproses saat ini juga tanpa menunggu 6 bulan.")
            rekomendasi.append("Lampirkan bukti/surat keterangan lunas saat pengajuan ke bank.")

        # 2. Cek SLIK Pemohon & Pasangan
        rej_p, warn_p, msg_p = cek_slik_bermasalah(slik_pemohon, lunas_6bln_pemohon)
        if rej_p:
            kendala_serius.append(f"SLIK Pemohon: {msg_p}")
            rekomendasi.append("Selesaikan pelunasan fasilitas SLIK bermasalah (Kol 3–5) dan tunggu minimal > 6 bulan pasca pelunasan.")
        elif warn_p:
            perhatian.append(f"SLIK Pemohon: {msg_p}")
            rekomendasi.append("Siapkan surat keterangan lunas / hasil pengecekan SLIK OJK terbaru.")
        else:
            pendukung.append("Status SLIK pemohon Kolektibilitas 1 (Lancar).")

        if status_nikah == "Menikah" and slik_pasangan != "Tidak berlaku":
            rej_ps, warn_ps, msg_ps = cek_slik_bermasalah(slik_pasangan, lunas_6bln_pasangan)
            if rej_ps:
                kendala_serius.append(f"SLIK Pasangan: {msg_ps}")
                rekomendasi.append("Kendala SLIK pada pasangan memengaruhi persetujuan bank; selesaikan pelunasan terlebih dahulu.")
            elif warn_ps:
                perhatian.append(f"SLIK Pasangan: {msg_ps}")
            else:
                pendukung.append("Status SLIK pasangan Kolektibilitas 1 (Lancar).")

        if restrukturisasi == "Ya":
            perhatian.append("Terdapat riwayat/program restrukturisasi kredit (perlu klarifikasi ke bank).")

        # 3. Cek DBR
        if dbr <= (batas_dbr_maks - 10):
            pendukung.append(f"Rasio DBR awal sehat ({dbr:.2f}%, kategori risiko rendah).")
        elif dbr <= batas_dbr_maks:
            perhatian.append(f"Rasio DBR awal di level menengah ({dbr:.2f}%, mendekati batas {batas_dbr_maks}%).")
            rekomendasi.append("Pertimbangkan menambah DP atau memperpanjang tenor agar aman saat masuk bunga floating.")
        else:
            kendala_serius.append(f"Rasio DBR awal melebihi batas ({dbr:.2f}% > {batas_dbr_maks}%, risiko tinggi).")
            rekomendasi.append("Perbesar DP, perpanjang tenor, kurangi cicilan aktif, atau gunakan Join Income untuk menurunkan DBR.")

        # 4. Cek Status Pekerjaan, Karyawan Kontrak, & Wirausaha
        if pekerjaan == "Karyawan Tetap":
            if lama_kerja_thn >= 2:
                pendukung.append(f"Karyawan Tetap (masa kerja {lama_kerja_thn} tahun) — hampir semua bank dapat memproses selama penghasilan mencukupi.")
            else:
                perhatian.append(f"Karyawan Tetap dengan masa kerja {lama_kerja_thn} tahun (sebagian bank mensyaratkan minimal 1–2 tahun).")
        elif pekerjaan == "Karyawan Kontrak":
            if gaji_pemohon >= 15_000_000:
                pendukung.append(f"Meskipun berstatus Karyawan Kontrak, penghasilan sangat besar ({format_rp(gaji_pemohon)}/bln) sehingga peluang diproses di banyak bank tetap terbuka.")
            else:
                perhatian.append("Status Karyawan Kontrak — pilihan bank yang dapat memproses lebih terbatas dibanding Karyawan Tetap.")
                rekomendasi.append("Arahkan pengajuan ke bank yang menerima status karyawan kontrak atau pertimbangkan Join Income dengan pasangan berstatus karyawan tetap.")
        elif pekerjaan == "Wiraswasta":
            pendukung.append(f"Profil Wirausaha (lama usaha {lama_kerja_thn} tahun, estimasi omzet {format_rp(omzet_bulanan)}/bln, nett profit {format_rp(gaji_pemohon)}/bln).")
            if omzet_bulanan > 0 and gaji_pemohon > omzet_bulanan:
                perhatian.append("Pendapatan bersih (nett profit) tercatat lebih besar dari omzet kotor — mohon verifikasi ulang data keuangan usaha.")
            if len(dokumen_kurang) == 0:
                pendukung.append("Seluruh 6 dokumen legalitas & keuangan usaha lengkap.")
            else:
                daftar_kurang = ", ".join(dokumen_kurang)
                if len(dokumen_kurang) >= 3:
                    perhatian.append(f"Dokumen usaha belum lengkap ({len(dokumen_dimiliki)}/6 tersedia) — berpotensi sulit diproses bank. Belum tersedia: {daftar_kurang}.")
                else:
                    perhatian.append(f"Sebagian dokumen usaha belum lengkap ({len(dokumen_dimiliki)}/6 tersedia). Belum tersedia: {daftar_kurang}.")
                rekomendasi.append("Lengkapi dokumen usaha yang belum tersedia (terutama NIB/SKU dan Rekening Koran 6 bulan terakhir) sebelum pengajuan ke bank.")
        else:
            pendukung.append(f"Status pekerjaan {pekerjaan} dengan masa kerja {lama_kerja_thn} tahun.")

        # 5. Cek Kesiapan Dana Biaya KPR
        if kesiapan_biaya_kpr == "Siap dana tunai (Ready Cash)":
            pendukung.append("Nasabah siap dana tunai untuk biaya-biaya KPR — potensi pilihan bank yang mau memproses lebih banyak.")
        else:
            perhatian.append("Biaya KPR ingin digabung ke cicilan/plafon — opsi bank yang dapat memproses lebih terbatas dibanding nasabah yang siap dana tunai.")
            rekomendasi.append("Siapkan dana tunai terpisah untuk biaya akad/KPR (umumnya 5%–8% dari plafon) agar pilihan bank lebih luas.")

        # 6. Cek Jenis & Area Properti
        if jenis_properti == "Rumah Tapak":
            if area_properti == "Di Dalam Perumahan":
                pendukung.append("Lokasi properti Di Dalam Perumahan — hampir semua bank dapat memproses pengajuan.")
            else:
                perhatian.append("Lokasi properti Di Luar Perumahan — opsi bank yang dapat memproses mungkin terbatas.")
                rekomendasi.append("Pilih bank yang memiliki kebijakan pembiayaan untuk properti di luar perumahan.")
        else:
            pendukung.append("Jenis properti Apartemen (pastikan gedung/developer masuk daftar rekanan bank terkait).")

        # 7. Cek DP, Sertifikat, & LTV
        if persen_dp >= 15:
            pendukung.append(f"Besaran DP cukup kuat ({persen_dp:.1f}%).")
        elif persen_dp < 10:
            perhatian.append(f"DP relatif rendah ({persen_dp:.1f}%); beberapa bank mensyaratkan DP minimal 10%–15%.")
            rekomendasi.append("Evaluasi kemungkinan penambahan uang muka (DP) minimal 10%–15%.")

        if status_sertifikat == "Belum tersedia / Proses":
            perhatian.append("Status sertifikat belum tersedia/dalam proses (wajib verifikasi legalitas & developer oleh bank).")
        else:
            pendukung.append(f"Dokumen sertifikat {status_sertifikat} (tetap memerlukan verifikasi legal bank).")

        if ltv is not None and ltv > 90:
            perhatian.append(f"Rasio LTV terhadap nilai appraisal tinggi ({ltv:.1f}%).")

        # ==========================================
        # PREDIKSI MODEL MACHINE LEARNING (model_terbaik.pkl)
        # ==========================================
        ml_label = "Tidak tersedia"
        ml_prob = None
        if model is not None:
            app_inc_scaled = gaji_pemohon / 1500.0
            coapp_inc_scaled = (gaji_pasangan / 1500.0) if (status_nikah == "Menikah" and join_income == "Ya") else 0.0
            loan_scaled = plafon_kpr / 2_500_000.0
            tot_inc_scaled = app_inc_scaled + coapp_inc_scaled
            ratio_scaled = loan_scaled / (tot_inc_scaled + 1e-5)

            credit_hist_ml = 0.0 if (rej_p or tunggakan_blokir) else 1.0
            dep_ml = "3+" if tanggungan >= 3 else str(tanggungan)
            edu_ml = "Graduate" if "Sarjana" in pendidikan else "Not Graduate"
            self_emp_ml = "Yes" if pekerjaan in ["Wiraswasta", "Profesional"] else "No"
            area_ml = "Urban" if (jenis_properti == "Apartemen" or area_properti == "Di Dalam Perumahan") else "Rural"

            input_ml = pd.DataFrame([{
                "Gender": "Male",
                "Married": "Yes" if status_nikah == "Menikah" else "No",
                "Dependents": dep_ml,
                "Education": edu_ml,
                "Self_Employed": self_emp_ml,
                "ApplicantIncome": app_inc_scaled,
                "CoapplicantIncome": coapp_inc_scaled,
                "LoanAmount": loan_scaled,
                "Loan_Amount_Term": float(tenor_tahun * 12),
                "Credit_History": credit_hist_ml,
                "Property_Area": area_ml,
                "Total_Income": tot_inc_scaled,
                "Loan_to_Income_Ratio": ratio_scaled
            }])

            pred_ml = model.predict(input_ml)[0]
            ml_prob = model.predict_proba(input_ml)[0][1] * 100
            ml_label = "Layak (Approved)" if pred_ml == 1 else "Berisiko (Rejected)"

        # ==========================================
        # PENENTUAN STATUS AKHIR
        # ==========================================
        if tunggakan_blokir:
            status_akhir = "TIDAK DAPAT DIPROSES (TUNGGAKAN AKTIF)"
            warna_box = "error"
            ringkasan_status = "Pengajuan tidak dapat diproses karena masih terdapat tunggakan aktif. Lunasi tunggakan terlebih dahulu agar pengajuan bisa langsung diproses."
        elif len(kendala_serius) > 0:
            status_akhir = "POTENSI TERKENDALA"
            warna_box = "error"
            ringkasan_status = "Terdapat faktor risiko serius (seperti SLIK Kol 3–5 belum lunas > 6 bulan atau DBR melebihi batas) yang dapat menghambat pengajuan KPR."
        elif len(perhatian) > 0 or (ml_prob is not None and ml_prob < 55):
            status_akhir = "PERLU ANALISIS LEBIH LANJUT"
            warna_box = "warning"
            ringkasan_status = "Profil calon debitur cukup memadai, namun terdapat beberapa faktor yang masih membutuhkan pemeriksaan atau penyesuaian sebelum diteruskan ke bank."
        else:
            status_akhir = "POTENSI LAYAK"
            warna_box = "success"
            ringkasan_status = "Profil calon debitur secara awal memenuhi sebagian besar parameter perbankan dan siap diteruskan ke tahap pengajuan bank."

        st.subheader("Hasil Screening Kelayakan KPR")
        if warna_box == "success":
            st.success(f"### ✅ STATUS: {status_akhir}\n{ringkasan_status}")
        elif warna_box == "warning":
            st.warning(f"### ⚠️ STATUS: {status_akhir}\n{ringkasan_status}")
        else:
            st.error(f"### ❌ STATUS: {status_akhir}\n{ringkasan_status}")

        if ml_prob is not None:
            st.info(f"**Indikasi Model Machine Learning (Random Forest):** {ml_label} (Skor Probabilitas Model: **{ml_prob:.2f}%**) — *Catatan: hasil akhir screening tetap memprioritaskan aturan SLIK, tunggakan, & DBR perbankan Indonesia.*")

        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.markdown("#### Faktor Pendukung")
            if pendukung:
                for p in pendukung:
                    st.write(f"- {p}")
            else:
                st.write("- Belum ada faktor pendukung dominan.")

        with col_res2:
            st.markdown("#### Faktor Penghambat / Perlu Diperhatikan")
            gabungan_isu = [f"**[Kendala Serius]** {k}" for k in kendala_serius] + perhatian
            if gabungan_isu:
                for isu in gabungan_isu:
                    st.write(f"- {isu}")
            else:
                st.write("- Tidak ditemukan kendala signifikan pada screening awal.")

        if rekomendasi:
            st.markdown("#### Rekomendasi Tindak Lanjut")
            for r in list(dict.fromkeys(rekomendasi)):
                st.write(f"- {r}")

        # ==========================================
        # 4. SIMULASI SKEMA ANGSURAN & ALTERNATIF
        # ==========================================
        st.divider()
        st.subheader("📊 Simulasi Skema Angsuran & Alternatif Pengajuan")
        tab_skema, tab_dp, tab_tenor = st.tabs([
            "Skema Bunga (Fix & Floating / Berjenjang / Flat)",
            "Simulasi Variasi DP",
            "Simulasi Variasi Tenor"
        ])

        with tab_skema:
            st.caption("Perbandingan estimasi angsuran bulanan untuk plafon dan tenor yang diajukan (ilustrasi, bukan penawaran resmi bank).")
            bunga_fix = bunga_tahunan
            bunga_float = max(bunga_fix + 4.5, 11.5)
            masa_fix = min(3, tenor_tahun)

            # 1. Fix & Floating
            ang_fix = hitung_anuitas(plafon_kpr, bunga_fix, tenor_tahun)
            if tenor_tahun > masa_fix:
                sisa_pokok_fix = hitung_sisa_pokok(plafon_kpr, bunga_fix, tenor_tahun, masa_fix * 12)
                ang_float = hitung_anuitas(sisa_pokok_fix, bunga_float, tenor_tahun - masa_fix)
                ket_ff = f"Thn 1–{masa_fix}: {format_rp(ang_fix)} ({bunga_fix}%) → Thn {masa_fix+1}–{tenor_tahun}: {format_rp(ang_float)} ({bunga_float:.2f}%)"
                dbr_ff_max = ((total_cicilan_eksisting + ang_float) / total_penghasilan) * 100
            else:
                ang_float = ang_fix
                ket_ff = f"Thn 1–{tenor_tahun}: {format_rp(ang_fix)} ({bunga_fix}%)"
                dbr_ff_max = ((total_cicilan_eksisting + ang_fix) / total_penghasilan) * 100

            # 2. Berjenjang (Tiered: naik bertahap setiap 3 tahun)
            t1 = min(3, tenor_tahun)
            ang_b1 = hitung_anuitas(plafon_kpr, bunga_fix, tenor_tahun)
            if tenor_tahun > 3:
                sisa_b1 = hitung_sisa_pokok(plafon_kpr, bunga_fix, tenor_tahun, 36)
                bunga_t2 = bunga_fix + 2.0
                ang_b2 = hitung_anuitas(sisa_b1, bunga_t2, tenor_tahun - 3)
                if tenor_tahun > 6:
                    sisa_b2 = hitung_sisa_pokok(sisa_b1, bunga_t2, tenor_tahun - 3, 36)
                    bunga_t3 = bunga_fix + 3.5
                    ang_b3 = hitung_anuitas(sisa_b2, bunga_t3, tenor_tahun - 6)
                    ket_berjenjang = f"Thn 1–3: {format_rp(ang_b1)} ({bunga_fix}%) | Thn 4–6: {format_rp(ang_b2)} ({bunga_t2:.1f}%) | Thn 7+: {format_rp(ang_b3)} ({bunga_t3:.1f}%)"
                    dbr_bj_max = ((total_cicilan_eksisting + ang_b3) / total_penghasilan) * 100
                else:
                    ket_berjenjang = f"Thn 1–3: {format_rp(ang_b1)} ({bunga_fix}%) | Thn 4–{tenor_tahun}: {format_rp(ang_b2)} ({bunga_t2:.1f}%)"
                    dbr_bj_max = ((total_cicilan_eksisting + ang_b2) / total_penghasilan) * 100
            else:
                ket_berjenjang = f"Thn 1–{tenor_tahun}: {format_rp(ang_b1)} ({bunga_fix}%)"
                dbr_bj_max = ((total_cicilan_eksisting + ang_b1) / total_penghasilan) * 100

            # 3. Flat Sampai Lunas (umumnya margin/bunga tetap setara ~9.5% - 10.5% efektif)
            bunga_flat_lunas = max(bunga_fix + 2.5, 9.5)
            ang_flat = hitung_anuitas(plafon_kpr, bunga_flat_lunas, tenor_tahun)
            dbr_flat = ((total_cicilan_eksisting + ang_flat) / total_penghasilan) * 100

            df_skema = pd.DataFrame([
                {
                    "Skema Angsuran": "Fix & Floating",
                    "Rincian Estimasi Cicilan / Bulan": ket_ff,
                    "DBR Maksimal": f"{dbr_ff_max:.2f}%",
                    "Keterangan": "Cicilan awal ringan, namun melonjak saat masuk masa floating."
                },
                {
                    "Skema Angsuran": "Berjenjang (Tiered)",
                    "Rincian Estimasi Cicilan / Bulan": ket_berjenjang,
                    "DBR Maksimal": f"{dbr_bj_max:.2f}%",
                    "Keterangan": "Kenaikan cicilan lebih terukur secara bertahap tiap beberapa tahun."
                },
                {
                    "Skema Angsuran": "Flat Sampai Lunas",
                    "Rincian Estimasi Cicilan / Bulan": f"Tetap {format_rp(ang_flat)} / bln selama {tenor_tahun} tahun (setara {bunga_flat_lunas:.2f}%)",
                    "DBR Maksimal": f"{dbr_flat:.2f}%",
                    "Keterangan": "Cicilan pasti dari awal hingga lunas (umumnya pada skema KPR Syariah)."
                }
            ])
            st.dataframe(df_skema, use_container_width=True, hide_index=True)

        with tab_dp:
            rows_dp = []
            for p_dp in [10, 15, 20, 30]:
                dp_sim = harga_properti * (p_dp / 100.0)
                plafon_sim = harga_properti - dp_sim
                ang_sim = hitung_anuitas(plafon_sim, bunga_tahunan, tenor_tahun)
                tot_cic_sim = total_cicilan_eksisting + ang_sim
                dbr_sim = (tot_cic_sim / total_penghasilan) * 100
                ket = "Aman" if dbr_sim <= batas_dbr_maks else "Melebihi Batas DBR"
                rows_dp.append({
                    "DP (%)": f"{p_dp}%",
                    "Nominal DP": format_rp(dp_sim),
                    "Plafon KPR": format_rp(plafon_sim),
                    "Estimasi Angsuran/Bln": format_rp(ang_sim),
                    "DBR (%)": f"{dbr_sim:.2f}%",
                    "Indikator DBR": ket
                })
            st.dataframe(pd.DataFrame(rows_dp), use_container_width=True, hide_index=True)

        with tab_tenor:
            rows_tenor = []
            for t_sim in [10, 15, 20, 25]:
                ang_sim = hitung_anuitas(plafon_kpr, bunga_tahunan, t_sim)
                tot_cic_sim = total_cicilan_eksisting + ang_sim
                dbr_sim = (tot_cic_sim / total_penghasilan) * 100
                ket = "Aman" if dbr_sim <= batas_dbr_maks else "Melebihi Batas DBR"
                rows_tenor.append({
                    "Tenor": f"{t_sim} Tahun",
                    "Plafon KPR": format_rp(plafon_kpr),
                    "Estimasi Angsuran/Bln": format_rp(ang_sim),
                    "Total Kewajiban/Bln": format_rp(tot_cic_sim),
                    "DBR (%)": f"{dbr_sim:.2f}%",
                    "Indikator DBR": ket
                })
            st.dataframe(pd.DataFrame(rows_tenor), use_container_width=True, hide_index=True)
