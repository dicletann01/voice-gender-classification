"""
master_metadata_olustur.py
Tüm grup klasörlerindeki Excel dosyalarını okuyup tek bir master_metadata.xlsx oluşturur.
"""

import os
import re
import pandas as pd

# ============================================================
# BURAYA KENDİ DATASET KLASÖRÜNÜN YOLUNU YAZ
# ============================================================
DATASET_KLASORU = r"C:\Users\dicle\OneDrive\Masaüstü\SesAnalizi\Dataset"
# ============================================================

# Olası dosya adı sütun isimleri (hem Türkçe hem İngilizce)
DOSYA_ADI_SECENEKLERI = [
    "dosya_adi", "dosya adı", "file name", "file_name", "filename",
    "ses_dosyasi", "ses dosyası", "audio", "audio_file"
]

# Olası cinsiyet sütun isimleri
CINSIYET_SECENEKLERI = [
    "cinsiyet", "gender", "sex", "cins"
]

# Olası yaş sütun isimleri
YAS_SECENEKLERI = [
    "yas", "yaş", "age", "yıl", "yil"
]

# Olası duygu sütun isimleri
DUYGU_SECENEKLERI = [
    "duygu", "emotion", "durum", "hisset", "feeling", "state"
]


def sutun_bul(df_columns, secenekler):
    """DataFrame sütunları içinde olası isimlerden birini bul."""
    cols_lower = {c.lower().strip(): c for c in df_columns}
    for s in secenekler:
        if s.lower() in cols_lower:
            return cols_lower[s.lower()]
    return None


def baslik_satirini_bul(excel_yolu):
    """
    Excel dosyasında başlık satırını otomatik tespit eder.
    Bazı gruplar ilk 5-10 satırı boş bırakmış olabilir.
    """
    try:
        for header_row in range(15):
            df_test = pd.read_excel(excel_yolu, header=header_row, nrows=3)
            cols_lower = [str(c).lower().strip() for c in df_test.columns]

            dosya_var = any(
                any(s in c for s in DOSYA_ADI_SECENEKLERI)
                for c in cols_lower
            )
            cinsiyet_var = any(
                any(s in c for s in CINSIYET_SECENEKLERI)
                for c in cols_lower
            )

            if dosya_var or cinsiyet_var:
                return header_row
    except Exception:
        pass
    return 0


def cinsiyet_normalize(deger):
    """Farklı yazılış biçimlerini standart hale getirir."""
    if pd.isna(deger):
        return "Bilinmiyor"
    d = str(deger).strip().lower()
    if d in ["erkek", "male", "m", "e", "bay"]:
        return "Erkek"
    elif d in ["kadın", "kadin", "female", "f", "k", "bayan", "woman"]:
        return "Kadın"
    elif d in ["çocuk", "cocuk", "child", "c", "kid", "çocuk"]:
        return "Çocuk"
    return str(deger).strip()


def wav_dosyasi_bul(klasor_yolu, dosya_adi):
    """Klasörde dosya adına göre .wav dosyasını bul (büyük-küçük harf duyarsız)."""
    if pd.isna(dosya_adi) or str(dosya_adi).strip() == "":
        return None

    aranan = str(dosya_adi).strip()

    # Uzantı ekle gerekiyorsa
    if not aranan.lower().endswith(".wav"):
        aranan_wav = aranan + ".wav"
    else:
        aranan_wav = aranan

    try:
        dosyalar = os.listdir(klasor_yolu)
    except Exception:
        return None

    dosyalar_lower = {d.lower(): d for d in dosyalar}

    if aranan_wav.lower() in dosyalar_lower:
        gercek_ad = dosyalar_lower[aranan_wav.lower()]
        return os.path.join(klasor_yolu, gercek_ad)

    return None


def excel_oku(excel_yolu, grup_adi, klasor_yolu):
    """Bir grubun Excel dosyasını okuyup standart formata çevirir."""
    try:
        header = baslik_satirini_bul(excel_yolu)
        df = pd.read_excel(excel_yolu, header=header)

        # Tamamen boş satırları sil
        df.dropna(how="all", inplace=True)
        df.reset_index(drop=True, inplace=True)

        if df.empty:
            return None, f"Boş DataFrame"

        # Sütunları bul
        col_dosya = sutun_bul(df.columns, DOSYA_ADI_SECENEKLERI)
        col_cinsiyet = sutun_bul(df.columns, CINSIYET_SECENEKLERI)
        col_yas = sutun_bul(df.columns, YAS_SECENEKLERI)
        col_duygu = sutun_bul(df.columns, DUYGU_SECENEKLERI)

        if col_dosya is None and col_cinsiyet is None:
            return None, "Dosya adı ve cinsiyet sütunu bulunamadı"

        kayitlar = []

        for _, row in df.iterrows():
            dosya_adi = row[col_dosya] if col_dosya else None
            cinsiyet = row[col_cinsiyet] if col_cinsiyet else "Bilinmiyor"
            yas = row[col_yas] if col_yas else None
            duygu = row[col_duygu] if col_duygu else None

            if pd.isna(dosya_adi) or str(dosya_adi).strip() == "":
                continue

            dosya_yolu = wav_dosyasi_bul(klasor_yolu, dosya_adi)

            kayit = {
                "No": None,  # Sonra numaralandırılacak
                "Grup": grup_adi,
                "Dosya_Adi": str(dosya_adi).strip(),
                "Dosya_Yolu": dosya_yolu if dosya_yolu else "",
                "Cinsiyet": cinsiyet_normalize(cinsiyet),
                "Yas": yas,
                "Duygu": str(duygu).strip() if duygu and not pd.isna(duygu) else "",
                "Dosya_Mevcut": "Evet" if dosya_yolu else "Hayır"
            }
            kayitlar.append(kayit)

        return kayitlar, None

    except Exception as e:
        return None, str(e)


def main():
    print("\n" + "="*60)
    print("  MASTER METADATA OLUŞTURULUYOR")
    print("="*60)

    if not os.path.exists(DATASET_KLASORU):
        print(f"\n❌ HATA: Klasör bulunamadı: {DATASET_KLASORU}")
        print("Lütfen DATASET_KLASORU değişkenini doğru ayarlayın.")
        return

    # Grup klasörlerini bul
    grup_pattern = re.compile(r'^(GRUP|GROUP|Grup|Group)_?\d+', re.IGNORECASE)
    tum_kayitlar = []
    bulunan_excel_sayisi = 0

    alt_klasorler = sorted([
        d for d in os.listdir(DATASET_KLASORU)
        if os.path.isdir(os.path.join(DATASET_KLASORU, d)) and grup_pattern.match(d)
    ])

    print(f"\n📁 {len(alt_klasorler)} grup klasörü tespit edildi.\n")

    for klasor_adi in alt_klasorler:
        klasor_yolu = os.path.join(DATASET_KLASORU, klasor_adi)

        # Excel dosyasını bul
        excel_dosyasi = None
        for f in os.listdir(klasor_yolu):
            if f.lower().endswith((".xlsx", ".xls")):
                excel_dosyasi = os.path.join(klasor_yolu, f)
                break

        if excel_dosyasi is None:
            print(f"  ⚠️  {klasor_adi}: Excel dosyası bulunamadı, atlandı")
            continue

        bulunan_excel_sayisi += 1
        kayitlar, hata = excel_oku(excel_dosyasi, klasor_adi, klasor_yolu)

        if hata:
            print(f"  ❌ {klasor_adi}: {hata}")
        elif kayitlar:
            tum_kayitlar.extend(kayitlar)
            mevcut = sum(1 for k in kayitlar if k["Dosya_Mevcut"] == "Evet")
            print(f"  ✅ {klasor_adi}: {len(kayitlar)} kayıt ({mevcut} dosya mevcut)")
        else:
            print(f"  ⚠️  {klasor_adi}: Kayıt bulunamadı")

    if not tum_kayitlar:
        print("\n❌ Hiç kayıt bulunamadı! Klasör yolunu kontrol edin.")
        return

    # DataFrame oluştur
    df_master = pd.DataFrame(tum_kayitlar)
    df_master.reset_index(drop=True, inplace=True)
    df_master["No"] = df_master.index + 1

    # Sütun sırasını düzenle
    sutun_sirasi = ["No", "Grup", "Dosya_Adi", "Dosya_Yolu",
                    "Cinsiyet", "Yas", "Duygu", "Dosya_Mevcut"]
    df_master = df_master[sutun_sirasi]

    # İstatistikler
    toplam = len(df_master)
    mevcut = (df_master["Dosya_Mevcut"] == "Evet").sum()
    eksik = (df_master["Dosya_Mevcut"] == "Hayır").sum()

    print("\n" + "="*60)
    print("  RAPOR")
    print("="*60)
    print(f"  📊 Excel okunan grup sayısı  : {bulunan_excel_sayisi}")
    print(f"  📋 Toplam kayıt             : {toplam}")
    print(f"  ✅ Dosya mevcut             : {mevcut}")
    print(f"  ❌ Dosya eksik              : {eksik} (Drive'a yüklenmemiş)")
    print(f"\n  Cinsiyet Dağılımı (mevcut dosyalar):")
    cinsiyet_df = df_master[df_master["Dosya_Mevcut"] == "Evet"]
    for cinsiyet, sayi in cinsiyet_df["Cinsiyet"].value_counts().items():
        print(f"    {cinsiyet:<10}: {sayi}")

    # Excel'e kaydet
    cikti_yolu = os.path.join(DATASET_KLASORU, "master_metadata.xlsx")

    with pd.ExcelWriter(cikti_yolu, engine="openpyxl") as writer:
        df_master.to_excel(writer, index=False, sheet_name="Tüm Kayıtlar")

        # Sadece mevcut dosyalar için ayrı sheet
        df_mevcut = df_master[df_master["Dosya_Mevcut"] == "Evet"].copy()
        df_mevcut.reset_index(drop=True, inplace=True)
        df_mevcut["No"] = df_mevcut.index + 1
        df_mevcut.to_excel(writer, index=False, sheet_name="Kullanılabilir")

        # Özet sheet
        ozet_data = {
            "Bilgi": ["Toplam Kayıt", "Mevcut Dosya", "Eksik Dosya",
                      "Erkek", "Kadın", "Çocuk", "Bilinmiyor"],
            "Sayı": [
                toplam, int(mevcut), int(eksik),
                int((cinsiyet_df["Cinsiyet"] == "Erkek").sum()),
                int((cinsiyet_df["Cinsiyet"] == "Kadın").sum()),
                int((cinsiyet_df["Cinsiyet"] == "Çocuk").sum()),
                int((cinsiyet_df["Cinsiyet"] == "Bilinmiyor").sum()),
            ]
        }
        df_ozet = pd.DataFrame(ozet_data)
        df_ozet.to_excel(writer, index=False, sheet_name="Özet")

    print(f"\n💾 master_metadata.xlsx kaydedildi:")
    print(f"   {cikti_yolu}")
    print("\n🎉 Tamamdır! master_metadata.xlsx hazır!")
    print("   3 sheet var: 'Tüm Kayıtlar', 'Kullanılabilir', 'Özet'")
    print("="*60)

    # İlk 5 kayıt önizleme
    print("\n📌 İlk 5 kayıt:")
    print(df_master[["No", "Grup", "Dosya_Adi", "Cinsiyet", "Yas", "Dosya_Mevcut"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
