# Household Power Consumption ML

UCI "Individual Household Electric Power Consumption" veri seti ile
4 kişilik üniversite makine öğrenmesi projesi.

## Dosyalar
- `temiz_saatlik_veri.csv`: temizlenmiş saatlik veri (mevcut ön işleme çıktısı — değiştirilmedi)
- `veri_inceleme_on_isleme.ipynb`: ham veriden bu sonucu üreten kod (değiştirilmedi)
- `veri_inceleme_on_isleme_raporu.docx`: ön işleme raporu (değiştirilmedi)
- `modelleme.ipynb`: EDA, nedensel özellik mühendisliği, regresyon, sınıflandırma ve kümeleme kodları
- `modelleme_raporu.docx`: tüm makine öğrenmesi aşamalarını, tabloları ve grafikleri içeren Türkçe akademik rapor
- `modelleme_ciktilari/tablolar/`: tüm analiz ve model karşılaştırma tabloları (CSV)
- `modelleme_ciktilari/grafikler/`: raporda kullanılan yüksek çözünürlüklü grafikler (PNG, 300 DPI)
- `modelleme_ciktilari/modeller/en_iyi_regresyon_modeli.joblib`: kaydedilmiş nihai en iyi regresyon modeli
- `modelleme_ciktilari/sonuclar.json`: tüm deney sonuçlarının makine tarafından okunabilir özeti
- `modelleme_ciktilari/veri/nedensel_saatlik_veri.csv`: iki yönlü interpolasyon sızıntısı riskini ortadan kaldıran nedensel (`ffill`) saatlik veri seti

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
- **İnterpolasyon Sızıntısı İncelemesi:** Ön işleme raporundaki iki yönlü interpolasyon (≤60 dk), UCI ham verisinden ayrı olarak üretilen nedensel (`ffill`) veri setiyle karşılaştırılmıştır. Toplam 34.149 saatin yalnızca **64’ü (%0,187)** etkilenmiş olup aktif güçteki ortalama mutlak fark tüm veri seti genelinde **0,000033 kW** (en yüksek fark **0,328 kW**) düzeyindedir. Sıfır gelecek sızıntısı için ana modelleme `nedensel_saatlik_veri.csv` üzerinde yürütülmüştür.
- **Korelasyon Bulgusu:** `Global_active_power` (kW, saatlik ortalama güç) ile `Global_intensity` (A) arasında **r = 0,999** korelasyon bulunduğundan çoklu doğrusal bağlantıyı önlemek için `Global_intensity` model girdilerinden çıkarılmıştır.
- **Özellik Mühendisliği:** `asfreq("h")` ile eksik **438 saat** geri eklenerek (toplam zaman ekseni **34.587 saat**) hedefi (`t+1`) ve mevcut saati (`t`) geçerli olan **34.139 satır** üzerinde yalnızca geçmişe dayalı **26 özellik** oluşturulmuştur (takvim, sin/cos döngüsel dönüşümler, mevcut saat ölçümleri, gecikmeler: `t-1`, `t-2`, `t-3`, `24s`, `168s` ve hareketli istatistikler: `6s`, `24s`, `168s`).

## 3. Modelleme
- **Bölme ve Doğrulama:** Kronolojik **%70 Eğitim** (23.897), **%15 Doğrulama** (5.120), **%15 Test** (5.122). Hiperparametre seçimi `TimeSeriesSplit` ile yapılmış; eksik veri doldurma (`SimpleImputer`) ve ölçeklendirme (`StandardScaler`) `Pipeline` içinde yalnızca eğitim verisine `fit` edilmiştir.
- **Regresyon (Ana Problem — `Global_active_power(t+1)` [kW]):** Baseline (Persistence), Linear Regression, Polynomial Regression (derece=2, 8 temel özellik), Decision Tree, Random Forest, KNN Regressor ve SVR (RBF, son 6.000 kronolojik eğitim örneği).
- **Sınıflandırma (Tamamlayıcı — Eğitim %75 eşiği: 1,5764 kW):** Logistic Regression, KNN, Decision Tree, Random Forest, SVC (RBF, son 6.000 eğitim örneği) ve Gaussian Naive Bayes.
- **Kümeleme (Denetimsiz — 1.416 tam 24 saatlik gün):** StandardScaler + K-Means (`k=2..10`, Elbow & Silhouette) ve Agglomerative Clustering (Ward dendrogram).

## 4. Değerlendirme ve Sonuçlar

### Regresyon — Doğrulama Seti (%15)
| Model | Doğrulama MAE (kW) | Doğrulama RMSE (kW) | Doğrulama R² |
|---|---:|---:|---:|
| **Random Forest** | **0,3535** | **0,5194** | **0,6601** |
| Polynomial Regression (deg=2) | 0,4038 | 0,5702 | 0,5904 |
| Decision Tree | 0,3859 | 0,5704 | 0,5901 |
| Linear Regression | 0,4145 | 0,5777 | 0,5795 |
| KNN Regressor | 0,4035 | 0,5783 | 0,5786 |
| SVR (RBF, son 6.000 örnek) | 0,3989 | 0,5807 | 0,5752 |
| Baseline (Persistence) | 0,4676 | 0,6959 | 0,3898 |

### Nihai Test Seti (%15) — En İyi Regresyon Modeli vs. Baseline
- **Random Forest (Eğitim+Doğrulama %85 ile yeniden eğitildi):** MAE = **0,3040 kW**, MSE = **0,1992 kW²**, RMSE = **0,4463 kW**, R² = **0,6045**
- **Baseline (Persistence):** MAE = **0,3861 kW**, MSE = **0,3410 kW²**, RMSE = **0,5839 kW**, R² = **0,3232**
- **İnterpolasyon Duyarlılık Testi (`temiz_saatlik_veri.csv`):** Test RMSE = **0,4466 kW** (nedensel veriyle fark yalnızca ~0,00023 kW)

### Tamamlayıcı Sınıflandırma (En İyi Model: Random Forest)
- **Doğrulama:** Accuracy = **0,8455**, F1 = **0,7461**, ROC-AUC = **0,9193**
- **Test:** Accuracy = **0,8715**, Precision = **0,7235**, Recall = **0,5206**, F1 = **0,6055**, ROC-AUC = **0,9079**

### Günlük Profil Kümeleme (`k=3`, 1.416 tam gün)
- K-Means Silhouette = **0,2357** | Agglomerative Silhouette = **0,2219** | ARI Uyumu = **0,5894**
- Kümeler: **Düşük** (400 gün, ort. 0,631 kW), **Orta/Normal** (757 gün, ort. 1,128 kW), **Yüksek** (259 gün, ort. 1,694 kW)

### Çalıştırma Talimatları
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('modelleme.ipynb', as_version=4); NotebookClient(nb, timeout=900, kernel_name='python3').execute(); nbformat.write(nb, 'modelleme.ipynb')"
```

## Veri Kaynağı
Hebrail, G. & Berard, A. UCI Machine Learning Repository.
https://doi.org/10.24432/C58K54 (CC BY 4.0)
