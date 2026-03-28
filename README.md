#  Ses Sinyali Analizi ve Cinsiyet Sınıflandırma

Konuşmacının sesinden **Erkek, Kadın veya Çocuk** olduğunu tahmin eden, makine öğrenmesi kullanmayan, tamamen sinyal işleme tabanlı bir proje.

---

## Nasıl Çalışır?

1. Ses dosyası **30ms'lik pencerelere** bölünür
2. **ZCR ve Enerji** ile sesli bölgeler tespit edilir
3. **Otokorelasyon** yöntemiyle temel frekans (F0) hesaplanır → `R(τ) = Σ x[n]·x[n-τ]`
4. F0 değerine göre sınıflandırma yapılır:
   - F0 < 165 Hz → **Erkek**
   - 165–260 Hz → **Kadın**
   - F0 > 260 Hz → **Çocuk**

---

## Sonuçlar

| Sınıf | Örnek | Ort. F0 | Başarı |
|-------|-------|---------|--------|
| Erkek | 211 | 153 Hz | %71.1 |
| Kadın | 205 | 255 Hz | %60.5 |
| Çocuk | 186 | 324 Hz | %82.3 |
| **Toplam** | **602** | — | **%70.9** |

---

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt

python src/ses_analizi.py       # Özellik çıkarımı
python src/siniflandirici.py    # Sınıflandırma
streamlit run src/arayuz.py     # Arayüz
```



