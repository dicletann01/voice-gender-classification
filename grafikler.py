"""
grafikler.py
Bir ses dosyası için Otokorelasyon ve FFT grafiklerini yan yana çizer.
F0 değerlerinin iki yöntemde de eşleştiğini görsel olarak gösterir.
"""

import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# BURAYA KENDİ DATASET KLASÖRÜNÜN YOLUNU YAZ
# ============================================================
DATASET_KLASORU = r"C:\Users\dicle\OneDrive\Masaüstü\SesAnalizi\Dataset"
CIKTI_KLASORU   = os.path.join(DATASET_KLASORU, "ciktilar")

# Her cinsiyet için örnek dosyalar (ilk bulunan kullanılır)
ORNEK_DOSYALAR = {
    "Erkek": None,   # Otomatik bulunacak
    "Kadın": None,
    "Çocuk": None,
}
# ============================================================

os.makedirs(CIKTI_KLASORU, exist_ok=True)

ORNEKLEME_HIZI = 22050
F0_MIN = 60
F0_MAX = 500


def ornek_dosya_bul(metadata_yolu, cinsiyet):
    """Verilen cinsiyet için analiz edilmiş bir örnek dosya bulur."""
    import pandas as pd
    df = pd.read_excel(metadata_yolu, sheet_name="Kullanılabilir")
    alt = df[df["Cinsiyet"] == cinsiyet]
    for _, row in alt.iterrows():
        yol = str(row.get("Dosya_Yolu", ""))
        if yol and os.path.exists(yol):
            return yol
    return None


def otokorelasyon_hesapla(sinyal, sr):
    """
    Otokorelasyon hesaplar ve F0 döndürür.
    R(τ) = Σ x[n] · x[n-τ]
    """
    tau_min = int(sr / F0_MAX)
    tau_max = int(sr / F0_MIN)

    sinyal = sinyal - np.mean(sinyal)
    r = np.correlate(sinyal, sinyal, mode='full')
    r = r[len(r) // 2:]
    r = r / r[0] if r[0] != 0 else r  # normalize

    if tau_max >= len(r):
        tau_max = len(r) - 1

    aralik = r[tau_min:tau_max]
    en_iyi_tau = np.argmax(aralik) + tau_min
    f0_otokarel = sr / en_iyi_tau

    return r, en_iyi_tau, round(f0_otokarel, 1)


def fft_hesapla(sinyal, sr):
    """FFT hesaplar ve F0 döndürür."""
    n = len(sinyal)
    fft_vals = np.abs(np.fft.rfft(sinyal * np.hanning(n)))
    freqler = np.fft.rfftfreq(n, d=1/sr)

    # Sadece F0 aralığında bak
    maske = (freqler >= F0_MIN) & (freqler <= F0_MAX)
    fft_aralik = fft_vals[maske]
    freq_aralik = freqler[maske]

    if len(fft_aralik) == 0:
        return fft_vals, freqler, None

    f0_fft = freq_aralik[np.argmax(fft_aralik)]
    return fft_vals, freqler, round(f0_fft, 1)


def tek_grafik_ciz(wav_yolu, cinsiyet, kaydet_yolu):
    """Tek bir dosya için Otokorelasyon + FFT grafiğini çizer."""
    # Sesi yükle - en sesli 0.5 saniyelik kısmı al
    sinyal_tam, sr = librosa.load(wav_yolu, sr=ORNEKLEME_HIZI, mono=True)

    # En yüksek enerjili pencereyi bul
    pencere_boy = int(sr * 0.5)
    max_enerji = 0
    en_iyi_baslangic = 0
    for i in range(0, len(sinyal_tam) - pencere_boy, int(sr * 0.1)):
        pencere = sinyal_tam[i:i + pencere_boy]
        e = np.sum(pencere ** 2)
        if e > max_enerji:
            max_enerji = e
            en_iyi_baslangic = i

    sinyal = sinyal_tam[en_iyi_baslangic:en_iyi_baslangic + pencere_boy]

    # Hesaplamalar
    r, en_iyi_tau, f0_otokarel = otokorelasyon_hesapla(sinyal, sr)
    fft_vals, freqler, f0_fft = fft_hesapla(sinyal, sr)

    dosya_adi = os.path.basename(wav_yolu)

    # ── Grafik ──────────────────────────────────────────────
    renkler = {"Erkek": "#2196F3", "Kadın": "#E91E63", "Çocuk": "#4CAF50"}
    renk = renkler.get(cinsiyet, "#607D8B")

    fig, axler = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"{cinsiyet} Sesi — {dosya_adi}\n"
        f"Otokorelasyon F0: {f0_otokarel} Hz  |  FFT F0: {f0_fft} Hz",
        fontsize=13, fontweight='bold'
    )

    # --- Sol: Otokorelasyon ---
    ax1 = axler[0]
    tau_eksen = np.arange(len(r)) / sr * 1000  # milisaniye
    goster_kadar = int(sr * 0.03)  # 30ms göster
    ax1.plot(tau_eksen[:goster_kadar], r[:goster_kadar], color=renk, linewidth=1.2)

    # F0 pikini işaretle
    tau_ms = en_iyi_tau / sr * 1000
    ax1.axvline(x=tau_ms, color='red', linestyle='--', linewidth=1.5,
                label=f"Pik τ = {tau_ms:.1f} ms → F0 = {f0_otokarel} Hz")
    ax1.axhline(y=0, color='gray', linewidth=0.5)

    ax1.set_xlabel("Gecikme τ (ms)", fontsize=11)
    ax1.set_ylabel("Normalize Otokorelasyon R(τ)", fontsize=11)
    ax1.set_title("Otokorelasyon", fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    # --- Sağ: FFT ---
    ax2 = axler[1]
    maske = (freqler >= 0) & (freqler <= 1000)
    ax2.plot(freqler[maske], fft_vals[maske], color=renk, linewidth=1.2)

    if f0_fft:
        ax2.axvline(x=f0_fft, color='red', linestyle='--', linewidth=1.5,
                    label=f"Temel frekans F0 = {f0_fft} Hz")

    # F0 bölgesini vurgula
    ax2.axvspan(F0_MIN, F0_MAX, alpha=0.08, color='orange', label=f"F0 arama aralığı ({F0_MIN}-{F0_MAX} Hz)")

    ax2.set_xlabel("Frekans (Hz)", fontsize=11)
    ax2.set_ylabel("Genlik", fontsize=11)
    ax2.set_title("FFT (Hızlı Fourier Dönüşümü)", fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(kaydet_yolu, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ {cinsiyet} grafiği kaydedildi → {os.path.basename(kaydet_yolu)}")
    print(f"     Otokorelasyon F0: {f0_otokarel} Hz | FFT F0: {f0_fft} Hz | Fark: {abs(f0_otokarel - f0_fft):.1f} Hz")


def uclu_karsilastirma(wav_yollar, kaydet_yolu):
    """3 cinsiyet için yan yana otokorelasyon karşılaştırması."""
    renkler = {"Erkek": "#2196F3", "Kadın": "#E91E63", "Çocuk": "#4CAF50"}

    fig, axler = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle("Cinsiyet Bazında Otokorelasyon Karşılaştırması", fontsize=14, fontweight='bold')

    for ax, (cinsiyet, wav_yolu) in zip(axler, wav_yollar.items()):
        if wav_yolu is None:
            ax.set_title(f"{cinsiyet}\n(Dosya yok)", fontsize=11)
            continue

        sinyal, sr = librosa.load(wav_yolu, sr=ORNEKLEME_HIZI, mono=True)
        pencere_boy = min(int(sr * 0.5), len(sinyal))
        sinyal = sinyal[:pencere_boy]

        r, en_iyi_tau, f0 = otokorelasyon_hesapla(sinyal, sr)

        tau_eksen = np.arange(len(r)) / sr * 1000
        goster = int(sr * 0.025)
        renk = renkler.get(cinsiyet, "gray")

        ax.plot(tau_eksen[:goster], r[:goster], color=renk, linewidth=1.5)
        tau_ms = en_iyi_tau / sr * 1000
        ax.axvline(x=tau_ms, color='red', linestyle='--', linewidth=1.5)
        ax.axhline(y=0, color='gray', linewidth=0.5)

        ax.set_title(f"{cinsiyet}\nF0 = {f0} Hz", fontsize=12, fontweight='bold', color=renk)
        ax.set_xlabel("Gecikme τ (ms)", fontsize=10)
        ax.set_ylabel("R(τ)", fontsize=10)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(kaydet_yolu, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Üçlü karşılaştırma grafiği kaydedildi → {os.path.basename(kaydet_yolu)}")


def main():
    print("\n" + "="*60)
    print("  GRAFİKLER OLUŞTURULUYOR")
    print("="*60)

    metadata_yolu = os.path.join(DATASET_KLASORU, "master_metadata.xlsx")

    if not os.path.exists(metadata_yolu):
        print(f"❌ master_metadata.xlsx bulunamadı!")
        return

    # Her cinsiyet için örnek dosya bul
    print("\n📁 Örnek dosyalar aranıyor...")
    for cinsiyet in ["Erkek", "Kadın", "Çocuk"]:
        yol = ornek_dosya_bul(metadata_yolu, cinsiyet)
        ORNEK_DOSYALAR[cinsiyet] = yol
        if yol:
            print(f"  ✅ {cinsiyet}: {os.path.basename(yol)}")
        else:
            print(f"  ❌ {cinsiyet}: Bulunamadı")

    print("\n📊 Grafikler çiziliyor...")

    # Her cinsiyet için ayrı Otokorelasyon + FFT grafiği
    for cinsiyet, wav_yolu in ORNEK_DOSYALAR.items():
        if wav_yolu is None:
            continue
        try:
            kaydet_yolu = os.path.join(CIKTI_KLASORU, f"otokarel_fft_{cinsiyet.lower()}.png")
            tek_grafik_ciz(wav_yolu, cinsiyet, kaydet_yolu)
        except Exception as e:
            print(f"  ❌ {cinsiyet} grafiği hatası: {e}")

    # 3'lü karşılaştırma grafiği
    try:
        uclu_karsilastirma(
            ORNEK_DOSYALAR,
            os.path.join(CIKTI_KLASORU, "uclu_karsilastirma.png")
        )
    except Exception as e:
        print(f"  ❌ Üçlü karşılaştırma hatası: {e}")

    print(f"\n📁 Tüm grafikler şuraya kaydedildi:")
    print(f"   {CIKTI_KLASORU}")
    print("\n🎉 Grafikler tamamlandı!")
    print("="*60)


if __name__ == "__main__":
    main()
