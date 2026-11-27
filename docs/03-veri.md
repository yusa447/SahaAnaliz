# Veri kaynağı ve sezon bölünmesi

Verilerin asıl sağlayıcısı Football-Data.co.uk. Kullanılan dosya adları Reymes/football-match-prediction deposundaki Türkiye arşivine göre düzenlenmiştir. Depo README’sindeki MIT lisansı proje yazılımı içindir. Sağlayıcı elle indirilen CSV’lerle akademik araştırmayı kullanım politikasında belirtir. Ham veri arşivini yerelde tut ve teslim deposunda edinme adımlarını kaynak bağlantısıyla paylaş.

[Sezon CSV arşivi](https://github.com/Reymes/football-match-prediction/tree/main/football-data/turkey) · [Kaynak deposunun lisans açıklaması](https://github.com/Reymes/football-match-prediction/blob/main/README.md#license) · [Sağlayıcının kullanım politikası](https://football-data.co.uk/contact.php)

## Veriyi edinme ve ortak tabloyu üretme

1. Yukarıdaki sezon CSV arşivinden 2008/09–2025/26 arasındaki **18 sezonun**
   ham CSV'lerini indir. GitHub dosya sayfasındaki ham dosyayı indirme seçeneğini
   kullan; HTML sayfasını CSV olarak kaydetme.
2. Dosyaları yerelde `data/raw/superlig/` altına koy. Beklenen özgün dosya adları
   [data/splits/seasons.json](../data/splits/seasons.json) içindedir. Klasörde
   eksik veya fazladan CSV olmamalı; ön işleme bu eşleşmeyi kontrol eder.
3. [Bağımlılıkları kurduktan](02-kurulum.md) sonra depo kökünden çalıştır:

   ```powershell
   python src/preprocess.py
   ```

   Ortak tablo `data/processed/matches.csv` yolunda üretilir. Ham ve işlenmiş
   CSV'ler Git'e eklenmez; her ekip üyesi tabloyu aynı kodla yerelde üretir.

Tüm modeller aynı tablonun **`split` sütununu** kullanır: `pretrain` yalnızca
Model B'nin 2008/09–2016/17 ön eğitimi, `train` 2017/18–2023/24 ortak eğitimi,
`validation` 2024/25 ayar seçimi ve `test` 2025/26 nihai değerlendirmesidir.
Model A ve baseline modelleri `pretrain` satırlarıyla eğitilmez. Test skorları
ayar seçiminde kullanılmaz.

| Aşama | Sezonlar | Ham etiketli maç |
|---|---|---:|
| B ön eğitimi | 2008/09–2016/17 | 2.720 |
| Ortak eğitim | 2017/18–2023/24 | 2.440 |
| Doğrulama | 2024/25 | 342 |
| Test | 2025/26 | 306 |

Doğrulamada H/D/A sayıları 166/80/96, testte 129/89/88. Bunlar arşivden sayılmış ham değerlerdir. Yönergenin yaklaşık 30 örnek/sınıf ölçüsünü temiz tablo için de kontrol et. Bölünmelerin ortak kaydı [seasons.json](../data/splits/seasons.json). CSV yoksa sezon arşivinden ilgili dosyayı elle indir ve özgün adıyla `data/raw/superlig/` dizinine koy. Her bölümün kullanılan maç kimliklerini tablo oluşturulunca kaydet. Yönerge resmî test kümesi varsa onu korumayı ister. Bu plan sezon bazlı test ayrımı kullanır.

[Tablo üretimi](04-on-isleme.md) · [Değerlendirme](07-degerlendirme.md) · [Harita](00-harita.md)
