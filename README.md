# Data Kemiskinan Jatim (Streamlit)

Dashboard dari notebook `analisis_kemiskinan_jawa_timur.ipynb`: EDA, OLS, Stepwise (AIC), Ridge,
evaluasi LOOCV, diagnostik asumsi, tiga skenario outlier, dan simulator estimasi.

## Struktur
```
app.py            # aplikasi Streamlit (5 halaman)
model_utils.py    # fungsi analisis dari notebook
train.py          # opsional: simpan model final ke model.joblib
data/             # dataset CSV (file .csv pertama di folder ini dipakai)
requirements.txt
```

## Jalankan lokal (VS Code)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Browser terbuka otomatis di http://localhost:8501.

## Deploy (Streamlit Community Cloud)
1. Pastikan repositori GitHub berisi `app.py`, `model_utils.py`, `requirements.txt`, dan `data/*.csv`.
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repositori, branch `main`, main file `app.py`; isi **Custom subdomain** (6-63 karakter), lalu **Deploy**.

## Catatan
- Kolom wajib CSV: `Kabupaten_Kota, Miskin, TPT, RLS, UHH, PDRB_perkapita, Kota` (`ln_PDRB` dihitung otomatis jika tidak ada).
- Daftar daerah "pilihan peneliti" ada di `model_utils.py` (`EXCLUDE_PILIHAN`).
- n = 38, data lintas daerah: hasil menjelaskan hubungan, bukan prediksi presisi.
