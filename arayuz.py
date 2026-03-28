"""
arayuz.py
Streamlit tabanlı ses sınıflandırma arayüzü.
Soft pembe/beyaz, modern ve animasyonlu tasarım.
"""

import os
import numpy as np
import pandas as pd
import librosa
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import warnings
warnings.filterwarnings("ignore")

# ============================================================
DATASET_KLASORU = r"C:\Users\dicle\OneDrive\Masaüstü\SesAnalizi\Dataset"
ANALIZ_DOSYASI  = os.path.join(DATASET_KLASORU, "siniflandirma_sonuclari.xlsx")
CIKTI_KLASORU   = os.path.join(DATASET_KLASORU, "ciktilar")
# ============================================================

ORNEKLEME_HIZI = 22050
F0_MIN = 60
F0_MAX = 500
ERKEK_UST_ESIK = 165
COCUK_ALT_ESIK = 260

st.set_page_config(
    page_title="Ses Analizi & Cinsiyet Sınıflandırma",
    page_icon="🎀",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@300;400;600;700;800&family=Playfair+Display:wght@700&display=swap');

* { font-family: 'Nunito', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #fff0f5 0%, #fce4ec 40%, #f3e5f5 100%);
}

.hero-block {
    background: linear-gradient(120deg, #f48fb1, #ce93d8, #f48fb1);
    background-size: 200% 200%;
    animation: gradientShift 4s ease infinite;
    border-radius: 24px;
    padding: 2.5rem 2rem 2rem 2rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(244,143,177,0.25);
}
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    color: white;
    margin: 0;
    text-shadow: 0 2px 8px rgba(0,0,0,0.15);
}
.hero-sub {
    font-size: 1rem;
    color: rgba(255,255,255,0.88);
    margin-top: 0.4rem;
}

.result-big {
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    animation: popIn 0.5s cubic-bezier(.36,1.5,.64,1) both;
    box-shadow: 0 8px 32px rgba(0,0,0,0.10);
    margin-bottom: 1rem;
}
@keyframes popIn {
    from { opacity:0; transform: scale(0.8); }
    to   { opacity:1; transform: scale(1); }
}
@keyframes fadeUp {
    from { opacity:0; transform: translateY(18px); }
    to   { opacity:1; transform: translateY(0); }
}

.result-erkek      { background: linear-gradient(135deg, #42a5f5, #1565c0); color:white; }
.result-kadin      { background: linear-gradient(135deg, #f48fb1, #ad1457); color:white; }
.result-cocuk      { background: linear-gradient(135deg, #a5d6a7, #2e7d32); color:white; }
.result-bilinmiyor { background: linear-gradient(135deg, #bdbdbd, #616161); color:white; }

.result-emoji { font-size: 3.5rem; line-height: 1.2; }
.result-name  { font-family: 'Playfair Display', serif; font-size: 2.2rem; font-weight: 700; margin-top: 0.3rem; }
.result-hz    { font-size: 1rem; opacity: 0.85; margin-top: 0.2rem; }

.metric-row { display: flex; gap: 0.8rem; margin: 0.8rem 0; flex-wrap: wrap; }
.metric-pill {
    flex: 1;
    min-width: 80px;
    background: linear-gradient(135deg, #fce4ec, #f8bbd0);
    border-radius: 14px;
    padding: 0.9rem 0.5rem;
    text-align: center;
    border: 1.5px solid #f48fb1;
    animation: fadeUp 0.6s ease both;
}
.metric-val { font-size: 1.2rem; font-weight: 800; color: #ad1457; }
.metric-lbl { font-size: 0.72rem; color: #888; margin-top: 0.2rem; }

.sec-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.15rem;
    color: #ad1457;
    font-weight: 700;
    margin: 1.2rem 0 0.7rem 0;
}

.esik-band {
    display: flex;
    border-radius: 12px;
    overflow: hidden;
    margin: 0.8rem 0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    font-size: 0.82rem;
    font-weight: 700;
}
.esik-erkek { flex:1; background:#bbdefb; color:#0d47a1; padding:0.55rem; text-align:center; }
.esik-kadin { flex:1; background:#fce4ec; color:#880e4f; padding:0.55rem; text-align:center; }
.esik-cocuk { flex:1; background:#c8e6c9; color:#1b5e20; padding:0.55rem; text-align:center; }

.acc-block {
    background: linear-gradient(135deg, #f48fb1, #ce93d8);
    border-radius: 20px;
    padding: 1.5rem;
    text-align: center;
    color: white;
    box-shadow: 0 6px 20px rgba(244,143,177,0.3);
    animation: fadeUp 0.4s ease both;
    margin-bottom: 1rem;
}
.acc-num { font-family:'Playfair Display',serif; font-size:3rem; font-weight:700; }
.acc-lbl { font-size:0.9rem; opacity:0.88; }

.empty-hint {
    text-align:center;
    padding:3rem 1rem;
    color:#f48fb1;
    font-size:1rem;
    animation: fadeUp 0.5s ease both;
}
</style>
""", unsafe_allow_html=True)


# ── Analiz fonksiyonları ─────────────────────────────────────

def otokorelasyon_f0(sinyal, sr):
    tau_min = int(sr / F0_MAX)
    tau_max = int(sr / F0_MIN)
    if len(sinyal) < tau_max + 1:
        return None
    sinyal = sinyal - np.mean(sinyal)
    if np.max(np.abs(sinyal)) == 0:
        return None
    r = np.correlate(sinyal, sinyal, mode='full')
    r = r[len(r) // 2:]
    if tau_max >= len(r):
        return None
    aralik = r[tau_min:tau_max]
    if len(aralik) == 0:
        return None
    en_iyi_tau = np.argmax(aralik) + tau_min
    if r[0] == 0:
        return None
    if r[en_iyi_tau] / r[0] < 0.3:
        return None
    return round(sr / en_iyi_tau, 1), r, en_iyi_tau


def zcr_hesapla(p):
    return np.sum(np.abs(np.diff(np.sign(p)))) / 2 / len(p)

def enerji_hesapla(p):
    return np.sum(p ** 2) / len(p)

def siniflandir(f0):
    if f0 is None:
        return "Bilinmiyor", "result-bilinmiyor", "❓"
    if f0 < ERKEK_UST_ESIK:
        return "Erkek", "result-erkek", "👨"
    elif f0 > COCUK_ALT_ESIK:
        return "Çocuk", "result-cocuk", "👧"
    else:
        return "Kadın", "result-kadin", "👩"

@st.cache_data
def genel_istatistikleri_yukle():
    if not os.path.exists(ANALIZ_DOSYASI):
        return None
    try:
        return pd.read_excel(ANALIZ_DOSYASI, sheet_name="Özet")
    except Exception:
        return None

def wav_analiz_et(wav_bytes):
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_yolu = tmp.name
    try:
        sinyal, sr = librosa.load(tmp_yolu, sr=ORNEKLEME_HIZI, mono=True)
    except Exception as e:
        try: os.unlink(tmp_yolu)
        except: pass
        return None, str(e)
    try: os.unlink(tmp_yolu)
    except: pass

    PENCERE, ATLAMA = 661, 220
    pencereler, max_e = [], 0
    for i in range(0, len(sinyal) - PENCERE, ATLAMA):
        e = enerji_hesapla(sinyal[i:i+PENCERE])
        pencereler.append((i, e))
        if e > max_e: max_e = e

    sesli = [i for i, e in pencereler if e > max_e * 0.05]
    if not sesli:
        return None, "Sesli bölge bulunamadı"

    zcr_l, enerji_l, f0_l = [], [], []
    for bas in sesli:
        p = sinyal[bas:bas+PENCERE]
        zcr_l.append(zcr_hesapla(p))
        enerji_l.append(enerji_hesapla(p))
        sonuc = otokorelasyon_f0(sinyal[bas:min(bas+PENCERE*3, len(sinyal))], sr)
        if sonuc: f0_l.append(sonuc[0])

    f0_ort = round(float(np.mean(f0_l)), 1) if f0_l else None

    pencere_boy = min(int(sr*0.5), len(sinyal))
    parca = sinyal[sesli[len(sesli)//2]:sesli[len(sesli)//2]+pencere_boy]
    otok  = otokorelasyon_f0(parca, sr)

    n       = len(parca)
    fft_v   = np.abs(np.fft.rfft(parca * np.hanning(n)))
    freqler = np.fft.rfftfreq(n, d=1/sr)
    m       = (freqler >= F0_MIN) & (freqler <= F0_MAX)
    f0_fft  = round(float(freqler[m][np.argmax(fft_v[m])]), 1) if m.any() else None

    return {
        "f0_ort": f0_ort, "f0_fft": f0_fft,
        "zcr_ort": round(float(np.mean(zcr_l)), 6),
        "enerji_ort": round(float(np.mean(enerji_l)), 8),
        "sesli_pencere": len(sesli),
        "r_grafik": otok[1] if otok else None,
        "tau_grafik": otok[2] if otok else None,
        "freqler": freqler, "fft_vals": fft_v, "sr": sr,
    }, None


def grafik_ciz(sonuc, sinif):
    renk_map = {"Erkek":"#42a5f5","Kadın":"#f48fb1","Çocuk":"#a5d6a7","Bilinmiyor":"#bdbdbd"}
    renk = renk_map.get(sinif, "#bdbdbd")

    fig, axler = plt.subplots(1, 2, figsize=(12, 3.8))
    fig.patch.set_facecolor('white')

    for ax in axler:
        ax.set_facecolor('#fff8fb')
        for spine in ax.spines.values():
            spine.set_edgecolor('#fce4ec')

    ax1 = axler[0]
    if sonuc["r_grafik"] is not None:
        sr = sonuc["sr"]
        r  = sonuc["r_grafik"]
        r_norm = r / r[0] if r[0] != 0 else r
        tau_ms = np.arange(len(r)) / sr * 1000
        goster = int(sr * 0.03)
        ax1.plot(tau_ms[:goster], r_norm[:goster], color=renk, linewidth=2)
        if sonuc["tau_grafik"]:
            tm = sonuc["tau_grafik"] / sr * 1000
            ax1.axvline(x=tm, color='#ad1457', linestyle='--', linewidth=1.8,
                        label=f"F0 = {sonuc['f0_ort']} Hz")
        ax1.axhline(y=0, color='#f8bbd0', linewidth=0.8)
        ax1.legend(fontsize=9)
    ax1.set_xlabel("Gecikme τ (ms)", fontsize=9)
    ax1.set_ylabel("R(τ)", fontsize=9)
    ax1.set_title("Otokorelasyon", fontsize=11, fontweight='bold', color='#880e4f')
    ax1.grid(alpha=0.2, color='#fce4ec')

    ax2 = axler[1]
    maske = (sonuc["freqler"] >= 0) & (sonuc["freqler"] <= 1000)
    ax2.plot(sonuc["freqler"][maske], sonuc["fft_vals"][maske], color=renk, linewidth=1.8)
    if sonuc["f0_fft"]:
        ax2.axvline(x=sonuc["f0_fft"], color='#ad1457', linestyle='--', linewidth=1.8,
                    label=f"F0 = {sonuc['f0_fft']} Hz")
    ax2.axvspan(F0_MIN, F0_MAX, alpha=0.08, color='#f48fb1')
    ax2.legend(fontsize=9)
    ax2.set_xlabel("Frekans (Hz)", fontsize=9)
    ax2.set_ylabel("Genlik", fontsize=9)
    ax2.set_title("FFT Spektrumu", fontsize=11, fontweight='bold', color='#880e4f')
    ax2.grid(alpha=0.2, color='#fce4ec')

    plt.tight_layout()
    return fig


# ── ARAYÜZ ──────────────────────────────────────────────────

st.markdown("""
<div class="hero-block">
    <div class="hero-title">🎀 Ses Analizi & Cinsiyet Sınıflandırma</div>
    <div class="hero-sub">Otokorelasyon tabanlı F0 analizi · Erkek / Kadın / Çocuk tahmini · 2025-2026 Bahar Dönemi</div>
</div>
""", unsafe_allow_html=True)

sol, sag = st.columns([3, 2], gap="large")

with sol:
    st.markdown('<div class="sec-title">🎵 Ses Dosyası Yükle</div>', unsafe_allow_html=True)
    yuklenen = st.file_uploader("Bir .wav dosyası seçin", type=["wav"], label_visibility="collapsed")

    st.markdown("""
    <div class="esik-band">
        <div class="esik-erkek">👨 Erkek<br>F0 &lt; 165 Hz</div>
        <div class="esik-kadin">👩 Kadın<br>165 – 260 Hz</div>
        <div class="esik-cocuk">👧 Çocuk<br>F0 &gt; 260 Hz</div>
    </div>
    """, unsafe_allow_html=True)

    if yuklenen is not None:
        st.audio(yuklenen, format="audio/wav")
        with st.spinner("🌸 Analiz ediliyor..."):
            sonuc, hata = wav_analiz_et(yuklenen.read())

        if hata:
            st.error(f"❌ {hata}")
        else:
            sinif, css_sinif, emoji = siniflandir(sonuc["f0_ort"])
            st.markdown(f"""
            <div class="result-big {css_sinif}">
                <div class="result-emoji">{emoji}</div>
                <div class="result-name">{sinif}</div>
                <div class="result-hz">Ortalama F0: {sonuc['f0_ort']} Hz</div>
            </div>
            <div class="metric-row">
                <div class="metric-pill">
                    <div class="metric-val">{sonuc['f0_ort']} Hz</div>
                    <div class="metric-lbl">F0 Otokorelasyon</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-val">{sonuc['f0_fft']} Hz</div>
                    <div class="metric-lbl">F0 FFT</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-val">{sonuc['zcr_ort']:.4f}</div>
                    <div class="metric-lbl">ZCR Ortalaması</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-val">{sonuc['sesli_pencere']}</div>
                    <div class="metric-lbl">Sesli Pencere</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="sec-title">📊 Otokorelasyon & FFT Grafiği</div>', unsafe_allow_html=True)
            fig = grafik_ciz(sonuc, sinif)
            st.pyplot(fig)
            plt.close()
    else:
        st.markdown("""
        <div class="empty-hint">
            ☝️ Yukarıdan bir <b>.wav</b> dosyası yükleyerek başlayın
        </div>
        """, unsafe_allow_html=True)

with sag:
    df_ozet = genel_istatistikleri_yukle()
    if df_ozet is not None:
        genel = df_ozet[df_ozet["Cinsiyet"] == "GENEL"]
        if not genel.empty:
            acc    = genel.iloc[0]["Doğruluk (%)"]
            dogru  = int(genel.iloc[0]["Doğru Tahmin"])
            toplam = int(genel.iloc[0]["Toplam"])
            st.markdown(f"""
            <div class="acc-block">
                <div class="acc-num">%{acc}</div>
                <div class="acc-lbl">Genel Doğruluk · {dogru}/{toplam} dosya doğru tahmin</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="sec-title">📋 Cinsiyet Bazında Sonuçlar</div>', unsafe_allow_html=True)
        df_goster = df_ozet[df_ozet["Cinsiyet"] != "GENEL"][[
            "Cinsiyet","Toplam","Doğru Tahmin","Doğruluk (%)","F0 Ortalama (Hz)","F0 Std (Hz)"
        ]].reset_index(drop=True)
        st.dataframe(df_goster, use_container_width=True, hide_index=True)

        cm_yolu = os.path.join(CIKTI_KLASORU, "confusion_matrix.png")
        if os.path.exists(cm_yolu):
            st.markdown('<div class="sec-title">🟦 Confusion Matrix</div>', unsafe_allow_html=True)
            st.image(cm_yolu, use_container_width=True)

        f0_yolu = os.path.join(CIKTI_KLASORU, "f0_dagilim.png")
        if os.path.exists(f0_yolu):
            st.markdown('<div class="sec-title">📊 F0 Dağılım Grafiği</div>', unsafe_allow_html=True)
            st.image(f0_yolu, use_container_width=True)
    else:
        st.info("siniflandirma_sonuclari.xlsx bulunamadı.\nÖnce siniflandirici.py'yi çalıştırın.")

st.markdown("---")
st.markdown(
    "<center style='color:#f48fb1; font-size:0.82rem;'>🎀 2025-2026 Bahar Dönemi · Ses İşareti Analizi ve Cinsiyet Sınıflandırma</center>",
    unsafe_allow_html=True
)
