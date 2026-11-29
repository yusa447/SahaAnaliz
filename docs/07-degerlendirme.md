# Deney ölçümleri ve grafikler

- **Macro F1** üç sonuca eşit ağırlık verir. Ana seçim metriği 2024/25 doğrulama Macro F1’dir.
- **Accuracy** doğru tahmin edilen maçların tüm maçlara oranıdır. İkinci metrik olarak raporlanır.
- 2025/26 testini ayar seçimi tamamlanınca nihai deneyde kullan. Aynı maç kimlikleri ve H/D/A sırasıyla çoğunluk baseline’ı, lojistik regresyon, A ve B’yi karşılaştır.
- A ve B’nin son koşularında üç tohum üzerinden ortalama ± standart sapma ver. Deterministik baseline için tek sonucu veya açıkça 0 sapmayı göster.
- A ve B’de her epoch için eğitim ve doğrulama kaybı, Macro F1 ve mümkünse Accuracy kaydet. Matplotlib ile eğrileri çiz. Aynı Model B’nin B1 başlık eğitimi ve B2 ince ayar aşamalarını doğrulama tablosunda ayrı satırlarda göster. Öğrenme eğrisinde B1’den B2’ye geçişi işaretle. Nihai testte yalnızca doğrulamaya göre seçilen B aşamasını değerlendir. Sınıf dağılımı grafiğini de hazırla.
- Karışıklık matrisi ile tipik yanlış tahminleri maç kimliği, gerçek sınıf ve tahmin edilen sınıfla göster. Ortak hata desenlerini ve sınırlılıkları tartış. Sonuçlar zayıfsa bunları olduğu gibi raporla.
- PyTorch değerlendirmesinde `model.eval()` ve `torch.no_grad()` kullan. B’nin ek eski verisini ve ayrı ön eğitim süresini raporla. Kullanılan donanımı ve bütçeyi kaydet.

[Hiperparametreler](06-hiperparametreler.md) · [Teslim çıktıları](08-is-akisi-ve-teslim.md) · [Harita](00-harita.md)
