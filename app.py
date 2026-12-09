"""Dashboard Kemiskinan Jawa Timur (Streamlit).  Jalankan: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import model_utils as mu
from model_utils import NAMA_DAERAH, X_ALL, Y

st.set_page_config(page_title="Data Kemiskinan Jatim", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")
MODELS = ["OLS", "Stepwise", "Ridge"]


# ---------- Data & model ----------
@st.cache_data
def muat(src):
    return mu.load_data(src)


@st.cache_data(show_spinner="Menghitung model (OLS, Stepwise, Ridge, LOOCV)...")
def hitung(df):
    skenario, ex_cook = mu.get_scenarios(df)
    return {k: mu.fit_scenario(d) for k, d in skenario.items()}, ex_cook


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


path = mu.find_csv()
if path is None:
    path = st.file_uploader("Dataset tidak ditemukan di folder data/. Unggah file CSV:", type="csv")
    if path is None:
        st.stop()
try:
    df = muat(path)
except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()
fits, ex_cook = hitung(df)

# ---------- Sidebar ----------
st.sidebar.title("📊 Data Kemiskinan Jatim")
halaman = st.sidebar.radio("Halaman", ["Ringkasan data", "Hasil model", "Diagnostik asumsi", "Simulator", "Tentang"])
skenario = st.sidebar.selectbox(
    "Skenario data", list(fits),
    help="Data penuh, tanpa 5 daerah pilihan peneliti, atau tanpa daerah dengan Cook's D > 4/n")
fit = fits[skenario]
st.sidebar.caption(f"n = {len(fit['d'])} daerah")

# ---------- 1. Ringkasan ----------
if halaman == "Ringkasan data":
    st.title("Faktor yang Memengaruhi Persentase Penduduk Miskin di Jawa Timur")
    top, low = df.loc[df[Y].idxmax()], df.loc[df[Y].idxmin()]
    c = st.columns(4)
    c[0].metric("Jumlah daerah", len(df))
    c[1].metric("Rata-rata % miskin", f"{df[Y].mean():.2f}")
    c[2].metric("Tertinggi", f"{top[Y]:.2f}%"); c[2].caption(top[NAMA_DAERAH])
    c[3].metric("Terendah", f"{low[Y]:.2f}%"); c[3].caption(low[NAMA_DAERAH])

    st.subheader("Data")
    f1, f2 = st.columns(2)
    tipe = f1.radio("Wilayah", ["Semua", "Kabupaten", "Kota"], horizontal=True)
    cari = f2.text_input("Cari daerah")
    dv = df if tipe == "Semua" else df[df["Kota"] == (1 if tipe == "Kota" else 0)]
    if cari:
        dv = dv[dv[NAMA_DAERAH].str.contains(cari, case=False)]
    st.dataframe(dv, hide_index=True)
    st.download_button("Unduh data (CSV)", dv.to_csv(index=False).encode(), "data_kemiskinan_jatim.csv", "text/csv")

    cols = [Y, "TPT", "RLS", "UHH", "PDRB_perkapita", "ln_PDRB"]
    st.subheader("Statistik deskriptif")
    st.dataframe(df[cols + ["Kota"]].describe().round(3))

    st.subheader("Deteksi outlier (aturan IQR)")
    rows = []
    for col in cols:
        q1, q3 = df[col].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = df.loc[(df[col] < lo) | (df[col] > hi), NAMA_DAERAH].tolist()
        rows.append({"variabel": col, "batas_bawah": round(lo, 2), "batas_atas": round(hi, 2),
                     "n_outlier": len(out), "daerah": ", ".join(out)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.subheader("Distribusi variabel")
    v = st.selectbox("Variabel", cols)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    sns.histplot(df[v], kde=True, ax=ax[0]); sns.boxplot(y=df[v], ax=ax[1])
    fig.tight_layout(); show(fig)

    st.subheader("Hubungan dengan persentase miskin")
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.8))
    for a, col in zip(ax, X_ALL):
        sns.scatterplot(data=df, x=col, y=Y, hue="Kota", palette={0: "tab:blue", 1: "tab:orange"},
                        ax=a, legend=(col == "Kota"))
        a.set_title(f"{Y} vs {col}")
    fig.tight_layout(); show(fig)

    st.subheader("Korelasi Pearson")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(df[[Y] + X_ALL].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax)
    show(fig)

    a, b = st.columns(2)
    a.subheader("5 daerah termiskin"); a.dataframe(df.nlargest(5, Y)[[NAMA_DAERAH, Y]], hide_index=True)
    b.subheader("5 daerah terendah"); b.dataframe(df.nsmallest(5, Y)[[NAMA_DAERAH, Y]], hide_index=True)

# ---------- 2. Hasil model ----------
elif halaman == "Hasil model":
    st.title("Hasil pemodelan")
    st.caption(f"Skenario: {skenario} (n = {len(fit['d'])})")
    pilih = st.radio("Model", MODELS, horizontal=True)
    if pilih == "OLS":
        m = fit["ols"]
        st.write(f"R² = {m['r2']:.4f} | Adj R² = {m['adj_r2']:.4f} | AIC = {m['aic']:.2f} | "
                 f"F = {m['F']:.2f} (p = {m['F_p']:.2e})")
        st.dataframe(m["table"].round(4))
    elif pilih == "Stepwise":
        m = fit["step"]
        st.write(f"Variabel terpilih: **{', '.join(fit['sel']) or '(hanya intersep)'}**")
        st.write(f"R² = {m['r2']:.4f} | Adj R² = {m['adj_r2']:.4f} | AIC = {m['aic']:.2f}")
        st.dataframe(m["table"].round(4))
        st.caption("Langkah stepwise")
        st.dataframe(fit["step_log"].round(3), hide_index=True)
    else:
        st.write(f"λ terpilih (CV) = {fit['lam']:.4f}")
        st.dataframe(fit["ridge_coef"].round(4))
        Z = StandardScaler().fit_transform(fit["d"][X_ALL])
        paths = np.array([Ridge(alpha=a).fit(Z, fit["y"]).coef_ for a in mu.ALPHAS])
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for j, col in enumerate(X_ALL):
            ax.plot(mu.ALPHAS, paths[:, j], label=col)
        ax.set_xscale("log"); ax.axvline(fit["lam"], color="k", ls="--", label=f"λ CV = {fit['lam']:.2f}")
        ax.set_xlabel("λ (log)"); ax.set_ylabel("Koefisien (terstandarisasi)")
        ax.set_title("Jejak koefisien Ridge"); ax.legend()
        show(fig)

    st.subheader("Perbandingan model (LOOCV)")
    k = fit["kinerja"]
    st.dataframe(k.round(4))
    st.success(f"Model terbaik menurut RMSE LOOCV: **{k['RMSE_LOOCV'].idxmin()}**")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    k[["RMSE_LOOCV", "MAE_LOOCV"]].plot(kind="bar", rot=0, ax=ax)
    ax.set_title("Lebih kecil lebih baik"); show(fig)

    st.subheader("Perbandingan antar skenario")
    tab = pd.concat({s: f["kinerja"][["RMSE_LOOCV", "MAE_LOOCV", "R2_LOOCV"]] for s, f in fits.items()},
                    names=["skenario", "model"])
    st.dataframe(tab.round(4))
    st.download_button("Unduh perbandingan (CSV)", tab.to_csv().encode(), "perbandingan_model.csv", "text/csv")
    st.caption(f"Daerah dikeluarkan — pilihan peneliti: {', '.join(mu.EXCLUDE_PILIHAN)}. "
               f"Cook's D > 4/n: {', '.join(ex_cook)}. RMSE antar skenario tidak sepenuhnya sebanding "
               "karena jumlah daerahnya berbeda.")

# ---------- 3. Diagnostik ----------
elif halaman == "Diagnostik asumsi":
    st.title("Diagnostik asumsi")
    st.caption(f"Skenario: {skenario} (n = {len(fit['d'])})")
    for nama, a in [("OLS penuh", fit["asumsi_ols"]), ("Stepwise", fit["asumsi_step"])]:
        st.markdown(f"**{nama}**")
        st.write(f"- Shapiro-Wilk: W = {a['shapiro_W']:.4f}, p = {a['shapiro_p']:.4f} → "
                 f"{'normal' if a['shapiro_p'] > .05 else 'TIDAK normal'} (α = 0,05)")
        st.write(f"- Breusch-Pagan: LM = {a['bp_LM']:.4f}, p = {a['bp_p']:.4f} → "
                 f"{'homoskedastis' if a['bp_p'] > .05 else 'HETEROSKEDASTIS'} (α = 0,05)")
    st.markdown("**VIF (OLS penuh)**")
    st.dataframe(fit["vif"].round(2).to_frame())

    d, nn = fit["d"], len(fit["d"]); thr = 4 / nn
    infl = (pd.DataFrame({"daerah": d[NAMA_DAERAH], "cook_D": fit["cook"]})
            .query("cook_D > @thr").sort_values("cook_D", ascending=False))
    st.markdown(f"**Pengamatan berpengaruh (Cook's D > 4/n = {thr:.4f})**")
    st.dataframe(infl.round(4), hide_index=True)

    m = fit["ols"]; fitted = fit["y"] - m["resid"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].stem(range(nn), fit["cook"]); ax[0].axhline(thr, color="r", ls="--"); ax[0].set_title("Cook's distance")
    ax[1].scatter(fitted, m["resid"]); ax[1].axhline(0, color="k"); ax[1].set_title("Residual vs fitted")
    stats.probplot(m["resid"], plot=ax[2]); ax[2].set_title("Q-Q plot residual")
    fig.tight_layout(); show(fig)

    stud = m["resid"] / (np.sqrt(m["s2"]) * np.sqrt(1 - m["hat"]))
    dg = pd.DataFrame({"daerah": d[NAMA_DAERAH], "resid_terstudentisasi": stud, "cook_D": fit["cook"]})
    dg["|resid|>2"] = dg["resid_terstudentisasi"].abs() > 2
    st.markdown("**Daerah dengan residual besar atau Cook's D tinggi**")
    st.dataframe(dg[dg["|resid|>2"] | (dg["cook_D"] > thr)].sort_values("cook_D", ascending=False).round(3),
                 hide_index=True)

# ---------- 4. Simulator ----------
elif halaman == "Simulator":
    st.title("Simulator estimasi % penduduk miskin")
    st.caption(f"Model dilatih pada skenario: {skenario} (n = {len(fit['d'])})")
    c1, c2 = st.columns(2)
    with c1:
        tpt = st.slider("TPT (%)", float(df.TPT.min()), float(df.TPT.max()), float(df.TPT.mean()), 0.05)
        rls = st.slider("RLS (tahun)", float(df.RLS.min()), float(df.RLS.max()), float(df.RLS.mean()), 0.05)
        uhh = st.slider("UHH (tahun)", float(df.UHH.min()), float(df.UHH.max()), float(df.UHH.mean()), 0.05)
    with c2:
        pdrb = st.number_input("PDRB per kapita (sesuai satuan di dataset)", min_value=1.0,
                               value=float(df.PDRB_perkapita.median()), step=1000.0)
        tipe = st.radio("Jenis wilayah", ["Kabupaten", "Kota"], horizontal=True)
    x = {"TPT": tpt, "RLS": rls, "UHH": uhh, "ln_PDRB": float(np.log(pdrb)), "Kota": 1 if tipe == "Kota" else 0}
    cols = st.columns(3)
    for col, m in zip(cols, MODELS):
        col.metric(m, f"{mu.predict(fit, x, m):.2f}%")
    st.caption(f"Rata-rata Jawa Timur (data): {df[Y].mean():.2f}%. "
               f"Model terbaik (RMSE LOOCV): {fit['kinerja']['RMSE_LOOCV'].idxmin()}.")
    st.warning("Estimasi berasal dari 38 pengamatan lintas daerah (cross-sectional). Gunakan sebagai gambaran "
               "hubungan antarvariabel, bukan prediksi pasti. Nilai di luar rentang data tidak andal.")

    st.subheader("Bandingkan dengan daerah tertentu")
    dr = st.selectbox("Daerah", df[NAMA_DAERAH])
    r = df[df[NAMA_DAERAH] == dr].iloc[0]
    xr = {c: float(r[c]) for c in X_ALL}
    st.write(f"{dr}: % miskin aktual = **{r[Y]:.2f}%**; estimasi model → " +
             ", ".join(f"{m} {mu.predict(fit, xr, m):.2f}%" for m in MODELS))
    var = st.selectbox("Ubah variabel", ["TPT", "RLS", "UHH"])
    delta = st.slider(f"Perubahan {var}", -2.0, 2.0, 0.5, 0.1)
    x2 = dict(xr); x2[var] = xr[var] + delta
    st.write(f"Jika {var} berubah {delta:+.1f} → " + ", ".join(
        f"{m} {mu.predict(fit, x2, m):.2f}% ({mu.predict(fit, x2, m) - mu.predict(fit, xr, m):+.2f})" for m in MODELS))

# ---------- 5. Tentang ----------
else:
    st.title("Tentang")
    st.markdown("""
**Tujuan.** Menganalisis faktor yang memengaruhi persentase penduduk miskin di 38 kabupaten/kota Jawa Timur.

**Variabel.** `Miskin` (% penduduk miskin, respons), `TPT` (tingkat pengangguran terbuka), `RLS` (rata-rata lama sekolah),
`UHH` (umur harapan hidup), `PDRB_perkapita` (dimodelkan sebagai `ln_PDRB`), `Kota` (1 = kota, 0 = kabupaten).

**Metode.** OLS, Stepwise (AIC), dan Ridge (λ dipilih lewat cross-validation); evaluasi dengan LOOCV
(untuk Ridge, λ dipilih ulang di tiap fold). Asumsi dicek dengan Shapiro-Wilk, Breusch-Pagan, VIF, dan Cook's distance.
Tiga skenario data dibandingkan: data penuh, pilihan peneliti, dan Cook's D.

**Keterbatasan.** Data lintas daerah dengan n = 38, sehingga hasil menjelaskan hubungan (asosiasi),
bukan sebab-akibat maupun prediksi presisi. Pada data penuh terdapat heteroskedastisitas, sehingga p-value OLS
perlu ditafsirkan hati-hati.
""")
