"""
ses_analizi.py
Her .wav dosyası için ZCR, Enerji ve F0 (Otokorelasyon) hesaplar.
Sonuçları analiz_sonuclari.xlsx dosyasına kaydeder.
"""

import os
import numpy as np
import pandas as pd
import librosa
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# BURAYA KENDİ DATASET KLASÖRÜNÜN YOLUNU YAZ
# ============================================================
DATASET_KLASORU = r"C:\Users\dicle\OneDrive\Masaüstü\SesAnalizi\Dataset"
METADATA_DOSYASI = os.path.join(DATASET_KLASORU, "master_metadata.xlsx")
# ============================================================

# Pencere boyutu ve örtüşme (30ms @ 22050Hz ≈ 661 örnek)
PENCERE_BOYUTU = 661
ATLAMA_BOYUTU = 220       # ~10ms atlama
ORNEKLEME_HIZI = 22050    # librosa varsayılanı

# F0 arama aralıkları (Hz)
F0_MIN = 60
F0_MAX = 500


# ============================================================
# TEMEL FONKSİYONLAR
# ============================================================

def zcr_hesapla(pencere):
    """Kısa Süreli Sıfır Geçiş Oranı (ZCR) hesaplar."""
    isaretler = np.sign(pencere)
    gecisler = np.sum(np.abs(np.diff(isaretler))) / 2
    return gecisler / len(pencere)


def enerji_hesapla(pencere):
    """Kısa Süreli Enerji (STE) hesaplar."""
    return np.sum(pencere ** 2) / len(pencere)


def sesli_bolgeleri_bul(sinyal, pencere_boy, atlama_boy, enerji_esik_oran=0.05):
    """
    Enerji eşiğine göre sesli (konuşulan) pencereleri bulur.
    Sessiz bölgeler (nefes arası) analize dahil edilmez.
    """
    max_enerji = 0
    pencereler = []

    # Önce tüm pencerelerin enerjisini hesapla
    for i in range(0, len(sinyal) - pencere_boy, atlama_boy):
        pencere = sinyal[i:i + pencere_boy]
        e = enerji_hesapla(pencere)
        pencereler.append((i, e))
        if e > max_enerji:
            max_enerji = e

    # Maksimum enerjinin belirli oranının üzerindeki pencereleri seç
    esik = max_enerji * enerji_esik_oran
    sesli = [i for i, e in pencereler if e > esik]
    return sesli


def otokorelasyon_f0(sinyal, sr, f0_min=F0_MIN, f0_max=F0_MAX):
    """
    Otokorelasyon yöntemiyle F0 (temel frekans / pitch) hesaplar.
    
    Formül: R(τ) = Σ x[n] · x[n-τ]
    
    Adımlar:
    1. Sinyali normalize et
    2. Her τ (gecikme) için otokorelasyon hesapla
    3. En güçlü piki bul → bu pik sinyalin periyodu
    4. Periyottan frekans hesapla: F0 = sr / τ
    """
    # F0 aralığına karşılık gelen örnekleme gecikmeleri
    tau_min = int(sr / f0_max)  # yüksek frekans = kısa periyot
    tau_max = int(sr / f0_min)  # düşük frekans = uzun periyot

    if len(sinyal) < tau_max + 1:
        return None

    # Normalize et
    sinyal = sinyal - np.mean(sinyal)
    if np.max(np.abs(sinyal)) == 0:
        return None

    # Otokorelasyon hesapla
    r = np.correlate(sinyal, sinyal, mode='full')
    r = r[len(r) // 2:]  # sadece pozitif gecikmeleri al

    if tau_max >= len(r):
        return None

    # Belirtilen aralıkta en güçlü piki bul
    aralik = r[tau_min:tau_max]
    if len(aralik) == 0:
        return None

    en_iyi_tau = np.argmax(aralik) + tau_min

    # Pik gücü kontrolü (çok zayıf pik = güvenilmez F0)
    if r[0] == 0:
        return None
    pik_gucu = r[en_iyi_tau] / r[0]
    if pik_gucu < 0.3:  # %30 altı güvenilmez
        return None

    f0 = sr / en_iyi_tau
    return round(f0, 2)


def dosya_analiz_et(wav_yolu):
    """
    Tek bir .wav dosyasını analiz eder.
    Döndürür: zcr_ort, enerji_ort, f0_ort, f0_std, sesli_pencere_sayisi
    """
    try:
        # Sesi yükle (mono, 22050 Hz)
        sinyal, sr = librosa.load(wav_yolu, sr=ORNEKLEME_HIZI, mono=True)

        if len(sinyal) < PENCERE_BOYUTU:
            return None, "Dosya çok kısa"

        # Sesli bölgeleri bul
        sesli_baslangiclari = sesli_bolgeleri_bul(sinyal, PENCERE_BOYUTU, ATLAMA_BOYUTU)

        if len(sesli_baslangiclari) == 0:
            return None, "Sesli bölge bulunamadı"

        # Her sesli pencere için ZCR, Enerji ve F0 hesapla
        zcr_listesi = []
        enerji_listesi = []
        f0_listesi = []

        for baslangic in sesli_baslangiclari:
            pencere = sinyal[baslangic:baslangic + PENCERE_BOYUTU]

            if len(pencere) < PENCERE_BOYUTU:
                continue

            # ZCR ve Enerji
            zcr_listesi.append(zcr_hesapla(pencere))
            enerji_listesi.append(enerji_hesapla(pencere))

            # F0 (otokorelasyon) - daha büyük pencereyle daha güvenilir
            # 3 pencere birleştirip F0 hesapla
            bitis = min(baslangic + PENCERE_BOYUTU * 3, len(sinyal))
            uzun_pencere = sinyal[baslangic:bitis]
            f0 = otokorelasyon_f0(uzun_pencere, sr)
            if f0 is not None:
                f0_listesi.append(f0)

        if not zcr_listesi:
            return None, "Hesaplanabilir pencere yok"

        sonuc = {
            "ZCR_Ort": round(float(np.mean(zcr_listesi)), 6),
            "Enerji_Ort": round(float(np.mean(enerji_listesi)), 8),
            "F0_Ort": round(float(np.mean(f0_listesi)), 2) if f0_listesi else None,
            "F0_Std": round(float(np.std(f0_listesi)), 2) if f0_listesi else None,
            "Sesli_Pencere": len(sesli_baslangiclari),
            "F0_Pencere": len(f0_listesi),
            "Hata": None
        }
        return sonuc, None

    except Exception as e:
        return None, str(e)


# ============================================================
# ANA PROGRAM
# ============================================================

def main():
    print("\n" + "="*60)
    print("  SES ANALİZİ BAŞLIYOR")
    print("="*60)

    # Metadata'yı yükle
    if not os.path.exists(METADATA_DOSYASI):
        print(f"\n❌ master_metadata.xlsx bulunamadı: {METADATA_DOSYASI}")
        return

    df = pd.read_excel(METADATA_DOSYASI, sheet_name="Kullanılabilir")
    print(f"\n📋 {len(df)} dosya analiz edilecek...\n")

    sonuclar = []
    basarili = 0
    basarisiz = 0

    for idx, row in df.iterrows():
        dosya_yolu = row.get("Dosya_Yolu", "")

        if not dosya_yolu or not os.path.exists(str(dosya_yolu)):
            basarisiz += 1
            continue

        sonuc, hata = dosya_analiz_et(str(dosya_yolu))

        kayit = {
            "No": row.get("No"),
            "Grup": row.get("Grup"),
            "Dosya_Adi": row.get("Dosya_Adi"),
            "Cinsiyet": row.get("Cinsiyet"),
            "Yas": row.get("Yas"),
        }

        if sonuc:
            kayit.update(sonuc)
            basarili += 1
        else:
            kayit.update({
                "ZCR_Ort": None,
                "Enerji_Ort": None,
                "F0_Ort": None,
                "F0_Std": None,
                "Sesli_Pencere": None,
                "F0_Pencere": None,
                "Hata": hata
            })
            basarisiz += 1

        sonuclar.append(kayit)

        # İlerleme göster
        tamamlanan = basarili + basarisiz
        if tamamlanan % 50 == 0:
            print(f"  ⏳ {tamamlanan}/{len(df)} tamamlandı... (✅{basarili} / ❌{basarisiz})")

    # DataFrame oluştur
    df_sonuc = pd.DataFrame(sonuclar)

    # Cinsiyet bazında F0 özeti
    print("\n" + "="*60)
    print("  SONUÇLAR")
    print("="*60)
    print(f"  ✅ Başarıyla analiz edilen : {basarili}")
    print(f"  ❌ Hatalı / atlanılan      : {basarisiz}")

    df_basarili = df_sonuc[df_sonuc["F0_Ort"].notna()]
    print(f"\n  F0 Ortalamaları (Cinsiyet Bazında):")
    for cinsiyet in ["Erkek", "Kadın", "Çocuk"]:
        alt = df_basarili[df_basarili["Cinsiyet"] == cinsiyet]["F0_Ort"]
        if len(alt) > 0:
            print(f"    {cinsiyet:<8}: Ort={alt.mean():.1f} Hz | "
                  f"Min={alt.min():.1f} | Maks={alt.max():.1f} | N={len(alt)}")

    # Excel'e kaydet
    cikti_yolu = os.path.join(DATASET_KLASORU, "analiz_sonuclari.xlsx")

    with pd.ExcelWriter(cikti_yolu, engine="openpyxl") as writer:
        df_sonuc.to_excel(writer, index=False, sheet_name="Tüm Sonuçlar")
        df_basarili.to_excel(writer, index=False, sheet_name="Başarılı")

        # Özet tablo
        ozet_satirlar = []
        for cinsiyet in ["Erkek", "Kadın", "Çocuk"]:
            alt = df_basarili[df_basarili["Cinsiyet"] == cinsiyet]["F0_Ort"]
            if len(alt) > 0:
                ozet_satirlar.append({
                    "Cinsiyet": cinsiyet,
                    "Kayıt Sayısı": len(alt),
                    "F0 Ortalama (Hz)": round(alt.mean(), 1),
                    "F0 Std (Hz)": round(alt.std(), 1),
                    "F0 Min (Hz)": round(alt.min(), 1),
                    "F0 Maks (Hz)": round(alt.max(), 1),
                    "ZCR Ortalama": round(df_basarili[df_basarili["Cinsiyet"] == cinsiyet]["ZCR_Ort"].mean(), 6),
                })
        pd.DataFrame(ozet_satirlar).to_excel(writer, index=False, sheet_name="Özet")

    print(f"\n💾 analiz_sonuclari.xlsx kaydedildi:")
    print(f"   {cikti_yolu}")
    print("\n🎉 Ses analizi tamamlandı!")
    print("   3 sheet var: 'Tüm Sonuçlar', 'Başarılı', 'Özet'")
    print("="*60)


if __name__ == "__main__":
    main()
