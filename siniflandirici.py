"""
siniflandirici.py
F0 değerine göre Erkek / Kadın / Çocuk tahmini yapar.
Accuracy, Confusion Matrix ve detaylı rapor üretir.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ============================================================
# BURAYA KENDİ DATASET KLASÖRÜNÜN YOLUNU YAZ
# ============================================================
DATASET_KLASORU = r"C:\Users\dicle\OneDrive\Masaüstü\SesAnalizi\Dataset"
ANALIZ_DOSYASI  = os.path.join(DATASET_KLASORU, "analiz_sonuclari.xlsx")
CIKTI_KLASORU   = os.path.join(DATASET_KLASORU, "ciktilar")
# ============================================================

os.makedirs(CIKTI_KLASORU, exist_ok=True)

# ============================================================
# SINIFLANDIRMA EŞİKLERİ
# (Ses analizi sonuçlarına göre ayarlanmış)
# ============================================================
ERKEK_UST_ESIK  = 165   # F0 < 165 Hz  → Erkek
COCUK_ALT_ESIK  = 260   # F0 > 260 Hz  → Çocuk
# 165 - 260 Hz arası → Kadın


def f0_ile_siniflandir(f0):
    """Tek bir F0 değerini Erkek/Kadın/Çocuk olarak sınıflandırır."""
    if f0 is None or np.isnan(f0):
        return "Bilinmiyor"
    if f0 < ERKEK_UST_ESIK:
        return "Erkek"
    elif f0 > COCUK_ALT_ESIK:
        return "Çocuk"
    else:
        return "Kadın"


def confusion_matrix_hesapla(gercek, tahmin, etiketler):
    """Manuel confusion matrix hesaplar."""
    n = len(etiketler)
    matrix = np.zeros((n, n), dtype=int)
    etiket_index = {e: i for i, e in enumerate(etiketler)}

    for g, t in zip(gercek, tahmin):
        if g in etiket_index and t in etiket_index:
            matrix[etiket_index[g]][etiket_index[t]] += 1

    return matrix


def confusion_matrix_goster(matrix, etiketler, kaydet_yolu):
    """Confusion matrix'i görselleştirir ve kaydeder."""
    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(matrix, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(etiketler)))
    ax.set_yticks(range(len(etiketler)))
    ax.set_xticklabels(etiketler, fontsize=12)
    ax.set_yticklabels(etiketler, fontsize=12)

    # Hücre değerlerini yaz
    toplam = matrix.sum()
    for i in range(len(etiketler)):
        for j in range(len(etiketler)):
            deger = matrix[i, j]
            yuzde = f"\n(%{100*deger/toplam:.1f})" if toplam > 0 else ""
            renk = "white" if deger > matrix.max() * 0.5 else "black"
            ax.text(j, i, f"{deger}{yuzde}",
                    ha="center", va="center", color=renk, fontsize=11)

    ax.set_ylabel("Gerçek Etiket", fontsize=12)
    ax.set_xlabel("Tahmin Edilen", fontsize=12)
    ax.set_title("Confusion Matrix (Karışıklık Matrisi)", fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(kaydet_yolu, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 Confusion matrix kaydedildi: {kaydet_yolu}")


def f0_dagilim_grafigi(df, kaydet_yolu):
    """Cinsiyet bazında F0 dağılım grafiği çizer."""
    fig, ax = plt.subplots(figsize=(10, 5))

    renkler = {"Erkek": "#2196F3", "Kadın": "#E91E63", "Çocuk": "#4CAF50"}
    
    for cinsiyet, renk in renkler.items():
        alt = df[df["Cinsiyet"] == cinsiyet]["F0_Ort"].dropna()
        if len(alt) > 0:
            ax.hist(alt, bins=30, alpha=0.6, color=renk, label=f"{cinsiyet} (n={len(alt)})", edgecolor='white')

    # Eşik çizgileri
    ax.axvline(x=ERKEK_UST_ESIK, color='gray', linestyle='--', linewidth=1.5,
               label=f"Erkek/Kadın eşiği ({ERKEK_UST_ESIK} Hz)")
    ax.axvline(x=COCUK_ALT_ESIK, color='black', linestyle='--', linewidth=1.5,
               label=f"Kadın/Çocuk eşiği ({COCUK_ALT_ESIK} Hz)")

    ax.set_xlabel("F0 (Hz)", fontsize=12)
    ax.set_ylabel("Dosya Sayısı", fontsize=12)
    ax.set_title("Cinsiyet Bazında F0 Dağılımı", fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(kaydet_yolu, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  📊 F0 dağılım grafiği kaydedildi: {kaydet_yolu}")


def main():
    print("\n" + "="*60)
    print("  KURAL TABANLI SINIFLANDIRICI")
    print("="*60)

    # Analiz sonuçlarını yükle
    if not os.path.exists(ANALIZ_DOSYASI):
        print(f"\n❌ analiz_sonuclari.xlsx bulunamadı: {ANALIZ_DOSYASI}")
        return

    df = pd.read_excel(ANALIZ_DOSYASI, sheet_name="Başarılı")
    print(f"\n📋 {len(df)} kayıt yüklendi.")

    # F0 değeri olmayanları çıkar
    df = df[df["F0_Ort"].notna()].copy()
    print(f"📋 F0 hesaplanmış kayıt: {len(df)}")

    # Tahmin yap
    df["Tahmin"] = df["F0_Ort"].apply(f0_ile_siniflandir)

    # Doğruluk hesapla
    dogru = (df["Cinsiyet"] == df["Tahmin"]).sum()
    toplam = len(df)
    accuracy = dogru / toplam * 100

    print(f"\n{'='*60}")
    print(f"  GENEL DOĞRULUK (ACCURACY): %{accuracy:.1f}  ({dogru}/{toplam})")
    print(f"{'='*60}")

    # Cinsiyet bazında doğruluk
    print(f"\n  Cinsiyet Bazında Doğruluk:")
    etiketler = ["Erkek", "Kadın", "Çocuk"]
    for cinsiyet in etiketler:
        alt = df[df["Cinsiyet"] == cinsiyet]
        dogru_alt = (alt["Cinsiyet"] == alt["Tahmin"]).sum()
        acc_alt = dogru_alt / len(alt) * 100 if len(alt) > 0 else 0
        print(f"    {cinsiyet:<8}: %{acc_alt:.1f}  ({dogru_alt}/{len(alt)})")

    # F0 istatistikleri
    print(f"\n  F0 Ortalamaları:")
    print(f"  {'Cinsiyet':<10} {'Ort (Hz)':<12} {'Std':<10} {'Min':<10} {'Maks':<10}")
    print(f"  {'-'*52}")
    for cinsiyet in etiketler:
        alt = df[df["Cinsiyet"] == cinsiyet]["F0_Ort"]
        print(f"  {cinsiyet:<10} {alt.mean():<12.1f} {alt.std():<10.1f} {alt.min():<10.1f} {alt.max():<10.1f}")

    # Eşik bilgisi
    print(f"\n  Kullanılan Eşikler:")
    print(f"    F0 < {ERKEK_UST_ESIK} Hz  → Erkek")
    print(f"    {ERKEK_UST_ESIK} - {COCUK_ALT_ESIK} Hz → Kadın")
    print(f"    F0 > {COCUK_ALT_ESIK} Hz  → Çocuk")

    # Confusion Matrix
    print(f"\n  Confusion Matrix:")
    matrix = confusion_matrix_hesapla(df["Cinsiyet"], df["Tahmin"], etiketler)
    print(f"  {'':12}", end="")
    for e in etiketler:
        print(f"  {e:<8}", end="")
    print()
    for i, e in enumerate(etiketler):
        print(f"  {e:<12}", end="")
        for j in range(len(etiketler)):
            print(f"  {matrix[i][j]:<8}", end="")
        print()

    # Grafikleri kaydet
    print(f"\n  Grafikler oluşturuluyor...")
    confusion_matrix_goster(
        matrix, etiketler,
        os.path.join(CIKTI_KLASORU, "confusion_matrix.png")
    )
    f0_dagilim_grafigi(
        df,
        os.path.join(CIKTI_KLASORU, "f0_dagilim.png")
    )

    # Sonuçları Excel'e kaydet
    cikti_yolu = os.path.join(DATASET_KLASORU, "siniflandirma_sonuclari.xlsx")
    with pd.ExcelWriter(cikti_yolu, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Tahminler")

        # Özet
        ozet = []
        for cinsiyet in etiketler:
            alt = df[df["Cinsiyet"] == cinsiyet]
            dogru_alt = (alt["Cinsiyet"] == alt["Tahmin"]).sum()
            ozet.append({
                "Cinsiyet": cinsiyet,
                "Toplam": len(alt),
                "Doğru Tahmin": int(dogru_alt),
                "Yanlış Tahmin": int(len(alt) - dogru_alt),
                "Doğruluk (%)": round(dogru_alt / len(alt) * 100, 1),
                "F0 Ortalama (Hz)": round(alt["F0_Ort"].mean(), 1),
                "F0 Std (Hz)": round(alt["F0_Ort"].std(), 1),
            })
        ozet.append({
            "Cinsiyet": "GENEL",
            "Toplam": toplam,
            "Doğru Tahmin": int(dogru),
            "Yanlış Tahmin": int(toplam - dogru),
            "Doğruluk (%)": round(accuracy, 1),
            "F0 Ortalama (Hz)": round(df["F0_Ort"].mean(), 1),
            "F0 Std (Hz)": round(df["F0_Ort"].std(), 1),
        })
        pd.DataFrame(ozet).to_excel(writer, index=False, sheet_name="Özet")

    print(f"\n💾 siniflandirma_sonuclari.xlsx kaydedildi!")
    print(f"📁 Grafikler: {CIKTI_KLASORU}")
    print(f"\n🎉 Sınıflandırma tamamlandı! Genel Accuracy: %{accuracy:.1f}")
    print("="*60)


if __name__ == "__main__":
    main()
