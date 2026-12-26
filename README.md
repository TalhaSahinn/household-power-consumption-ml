# Household Power Consumption ML

UCI "Individual Household Electric Power Consumption" veri seti ile
4 kişilik üniversite makine öğrenmesi projesi.

## Dosyalar
- `temiz_saatlik_veri.csv`: temizlenmiş saatlik veri
- `veri_inceleme_on_isleme.ipynb`: ham veriden bu sonucu üreten kod
- `veri_inceleme_on_isleme_raporu.docx`: yapılanların raporu

## 1. Veri Ön İşleme

|                    | Önce                  | Sonra            |
|--------------------|-----------------------|------------------|
| Satır              | 2.075.259 (dakikalık) | 34.149 (saatlik) |
| Sütun              | 9                     | 8                |
| Sütun başına eksik | 25.979 (%1,252)       | 0                |

### Verilen kararlar
- **Neden her boşluk doldurulmadı?** 71 boşluğun 62'si en fazla 60 dakika.
  Bunlar zaman bazlı interpolasyonla dolduruldu (288 dakika). En uzun boşluk
  7.226 dakika (yaklaşık 5 gün), oraya düz çizgi çekmek veri uydurmak olurdu.
- **Hangi saatler çıkarıldı?** 60 geçerli dakikası olmayan 440 saat
  (421'i tamamen boş, 19'u kısmi). Kısmi saatlerde toplam tüketim
  olduğundan az görünürdü.
- **Ortalama mı, toplam mı?** Güç, voltaj ve akım için ortalama alındı.
  Sub_metering harcanan enerji (Wh) olduğu için toplandı.

60 dakika sınırı standart bir değer değil, bizim seçtiğimiz bir kural.
Notebook'taki `MAKS_BOSLUK` ile değiştirilebilir (rapordaki sayılar
kendiliğinden güncellenmez).

### Kullanım
Modelleme için hazır veri CSV dosyasında, başka bir şey indirmene gerek yok:

```python
import pandas as pd
df = pd.read_csv("temiz_saatlik_veri.csv", parse_dates=["Datetime"], index_col="Datetime")
```

### Temizleme adımlarını tekrar çalıştırmak istersen (isteğe bağlı)
Ham veri boyutu yüzünden repoda yok.
1. Ham veriyi [UCI](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) sayfasından indir.
2. `veri_inceleme_on_isleme.ipynb` dosyasını Colab'da aç.
3. `household_power_consumption.txt` (veya zip) dosyasını Dosyalar paneline sürükle.
4. Yükleme bitince "Tümünü çalıştır" de.

### Modelleme için not
Çıkarılan saatler yüzünden satırlar her yerde ardışık değil. "Bir önceki saat"
gibi bir özellik üretmeden önce `df = df.asfreq("h")` ile boş saatleri geri ekle.

## 2. Keşifsel Veri Analizi ve Özellik Çıkarımı
_Eklenecek_

## 3. Modelleme
_Eklenecek_

## 4. Değerlendirme ve Sonuçlar
_Eklenecek_

## Veri Kaynağı
Hebrail, G. & Berard, A. UCI Machine Learning Repository.
https://doi.org/10.24432/C58K54 (CC BY 4.0)
