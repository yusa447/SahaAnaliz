# SahaAnaliz çalışma rehberi

Bu depo, FET312 finali için Süper Lig maç sonucunu maç öncesi bilgilerle tahmin eder. Bu başlangıç paketi **model-a-sifirdan** dalı için hazırlanmıştır. İlk çalışmada aktif dalı kontrol et.

| Bilgi | Okunacak dosya |
|---|---|
| Amaç, araştırma sorusu ve iş bölümü | [Proje](docs/01-proje.md) |
| Kurulum, paketler ve klasörler | [Kurulum](docs/02-kurulum.md) |
| CSV kaynağı, sezonlar ve veri bölünmesi | [Veri](docs/03-veri.md) |
| Form hesabı, eksik veri ve ortak şema | [Ön işleme](docs/04-on-isleme.md) |
| Baseline modelleri, MLP, embedding ve aktarım | [Modeller](docs/05-modeller.md) |
| Epoch, öğrenme oranı, batch ve tohumlar | [Hiperparametreler](docs/06-hiperparametreler.md) |
| Metrikler, grafikler, test ve hata analizi | [Değerlendirme](docs/07-degerlendirme.md) |
| Uygulama sırası ve rapor teslimi | [İş akışı](docs/08-is-akisi-ve-teslim.md) |
| Belgelerin bağlantı grafı | [Doküman haritası](docs/00-harita.md) |

Önce mevcut dosyaları ve ekipçe paylaşılan ön işleme kodunu kontrol et. Form ve bölünme mantığını model başına çoğaltma. Bu dalda öncelik ortak tablonun kontrolü ve Model A’dır. Baseline ve Model B kendi dallarında geliştirilir. Eğitim başlamadan önce [ön işleme](docs/04-on-isleme.md) ve [hiperparametreler](docs/06-hiperparametreler.md) sayfalarını oku. Ayar seçiminde 2024/25 doğrulamasını kullan. 2025/26 test skorlarını son değerlendirmeye sakla. CSV’leri ve ağırlıkları Git’e ekleme. Sonuçları çalıştırmadan üretildi diye yazma.
