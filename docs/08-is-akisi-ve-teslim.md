# Uygulama sırası ve ders teslimi

1. [Kuruluma](02-kurulum.md) göre 18 sezon CSV’sini yerelde birleştir. Dosya adlarını [sezon yapılandırması](../data/splits/seasons.json) ile karşılaştır.
2. [Ön işleme](04-on-isleme.md) kurallarından ortak tabloyu üret. Maç kimliklerini kaydet ve elle örnek kontrolü yap. Ekip aynı veri kodunu ve tablo şemasını kullansın.
3. Aynı bölünmelerle baseline’ları çalıştır. `model-a-sifirdan` dalında Model A’yı [ilk eğitim ayarlarıyla](06-hiperparametreler.md) çalıştır. B dalı eski sezon ön eğitimi ve ince ayarı yürütür.
4. Doğrulamada ayarları seç. Nihai test, grafik ve [hata analizini](07-degerlendirme.md) üret. Sonuçları gerçek deney çıktılarından al.
5. README’de ortam, veri ve ağırlık edinme/üretme, bölünmeler, komutlar ve not defteri sırası yer alsın. Temiz bir Colab oturumunda baştan sona çalıştır. 13. hafta kliniği için not defteri, eğriler ve değerlendirme planını hazırla.

Son rapor Word şablonundan PDF olarak hazırlanır. Ana metin kapak, kaynakça ve ekler hariç 8–10 sayfadır. Öğrenme eğrileri, karşılaştırma tablosu, hata analizi, IEEE kaynakça ve ekip katkıları bulunur. En fazla 10 dakikalık sunumun YouTube bağlantısı kapakta, video dosyası ders yönergesine göre depoda yer alır. Dosyaları öğrenci adları, numaraları, grup adı ve `FET312` ile başlayan yönerge şemasına göre adlandır. Örnek rapor son eki `_FET312_ProjectReport.pdf`.

[Proje ve roller](01-proje.md) · [Harita](00-harita.md)
