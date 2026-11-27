# İlk deney hiperparametreleri

| Aşama                       | Optimizasyon | Öğrenme oranı | Batch |       Epoch | Erken durdurma      |
| --------------------------- | ------------ | ------------- | ----: | ----------: | ------------------- |
| B ön eğitimi, eski sezonlar | Adam         | 0.001         |    32 |      Tam 50 | 50. epoch aktarılır |
| A ortak eğitim              | Adam         | 0.001         |    32 | En fazla 50 | 10 epoch sabır      |
| B1 · Ortak dönem başlık     | Adam         | 0.001         |    32 |       Tam 5 | Aşama tamamlanır    |
| B2 · Ortak dönem ince ayar  | Adam         | 0.0001        |    32 | En fazla 45 | 10 epoch sabır      |

A ve B’nin tüm sınıflandırma eğitimlerinde `CrossEntropyLoss` kullan. Ortak dönemde iki model için üst sınır 50 epoch. B’nin 50 epoch ön eğitimi ayrı bütçedir. Her son koşuda geçen süreyi ve gerçekleşen epoch sayısını kaydet. B1 ve B2 aynı aktarım öğrenmesi modelinin aşamalarıdır. B2, B1’in beşinci epoch sonundaki ağırlıklarıyla devam eder. Geçişte yeni öğrenme oranı ve açılan parametrelerle optimizasyonu kur.

İlk koşuda doğrulama Macro F1 ana seçim ölçütü. İyileşme yoksa sabır dolduğunda en iyi doğrulama ağırlıklarına dön. B1’in beşinci epoch sonundaki doğrulama sonucunu ve B2’nin en iyi doğrulama sonucunu ayrı kaydet. Nihai test için B aşamasını yalnızca doğrulama Macro F1’e göre seç. Tüm ayar aramalarında kullanılan ayarları, arama yöntemini ve koşu sayısını kaydet. Son A ve B yapılandırmalarını aynı `0, 1, 2` tohumlarıyla çalıştır. B’nin ön eğitimini bu tohumlarla eşleştirerek yeniden çalıştır. Test skorları ayar seçiminde kullanılmaz.

[Model katmanları](05-modeller.md) · [Sonuç biçimi](07-degerlendirme.md) · [Harita](00-harita.md)
