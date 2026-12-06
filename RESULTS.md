# Model A sonuçları

## Deney düzeni

Süper Lig maç sonucu (H: ev sahibi galibiyeti, D: beraberlik, A: deplasman galibiyeti) tahmini için sıfırdan eğitilen PyTorch MLP modeli.

| Veri bölümü | Sezonlar | Maç |
|---|---|---:|
| Eğitim | 2017/18–2023/24 | 2.440 |
| Doğrulama | 2024/25 | 342 |
| Nihai test | 2025/26 | 306 |

12 sayısal form özelliği ve 4'er boyutlu takım embedding'leri, MLP 20 → 32 → 16 → 3 girişine verilir. Eğitimde Adam (0,001), batch 32, CrossEntropyLoss, en fazla 50 epoch ve 10 epoch erken durdurma sabrı kullanıldı. Öğrenilebilir parametre sayısı 1.379 (1.251 MLP + 128 takım embedding parametresi), 4 sabit UNK değeri vardır. Eğitim cihazı NVIDIA RTX 3050 Laptop GPU.

## Eğitim ve doğrulama sonuçları

Aşağıdaki değerler 20 Kasım 2026 tarihli yerel Model A eğitim raporundan alınmıştır. Her seed için doğrulama Macro F1 değeri en iyi olan epoch seçilmiştir.

| Seed | En iyi epoch | Çalışan epoch | Macro F1 | Accuracy | Süre (sn) |
|---:|---:|---:|---:|---:|---:|
| 0 | 13 | 23 | 0,434440 | %55,85 | 8,04 |
| 1 | 4 | 14 | 0,389169 | %55,26 | 4,66 |
| 2 | 3 | 13 | 0,398861 | %55,85 | 4,35 |
| **Ort. ± SS** | | | **0,407490 ± 0,023837** | **%55,65 ± 0,34 yüzde puan** | |

Standart sapma üç seed'in örneklem standart sapmasıdır (ddof=1).

### Doğrulama yorumu

- 342 doğrulama maçında seed başına 189–191 doğru tahmin elde edildi. Eğitimde çoğunluk sınıfı H olduğundan, her maçı H tahmin eden referans bu doğrulamada 166/342 = %48,54 Accuracy ve yaklaşık 0,21785 Macro F1 verir. Model A'nın ortalama doğruluğu bu referansın 7,11 yüzde puan üzerindedir. Lojistik regresyonla gerçek karşılaştırma ekip sonuçları üzerinden yapılacaktır.
- Seed 0 öğrenme eğrisinde 13. epoch sonrasında eğitim kaybı azalırken doğrulama Macro F1 gerilemiştir. Bu koşuda aşırı öğrenme belirtisi vardır. Erken durdurma ve en iyi checkpoint seçimi bu gözlemle uyumludur.
- Macro F1 ve Accuracy arasındaki farkın sınıflara göre dağılımı karışıklık matrisleri ve sınıf bazlı precision, recall ve F1 değerleriyle incelenecektir.

## Bağımsız test (2025/26)

Test kümesi 306 maçtan oluşur (H=129, D=89, A=88). Nihai test için her seed'in doğrulamada seçilmiş ağırlıkları kullanılır.

**Durum:** Nihai test skorları mevcut yerel checkpoint'ler üzerinden henüz doğrulanmadı. Bu bölüm gerçek test çıktıları üretildiğinde doldurulacaktır.

Yerel değerlendirme komutu:

```powershell
python src/evaluate_model_a.py --report RESULTS.md
```

Komut, ortak veri tablosunun ve mevcut üç checkpoint'in veri kimliği, özellik sırası, takım sözlüğü, eğitim ayarları ve seçilen epoch ile eşleşmesini kontrol eder. Test metriklerini, sınıf bazlı skorları, karışıklık matrislerini ve yanlış tahmin örneklerini üretir. Ayrıntılı dosyalar `outputs/model_a_test/` altında kaydedilir ve bu rapor ölçülen sonuçlarla güncellenir.

Eğitim ve doğrulama eğrileri `outputs/model_a/seed_0/`, `seed_1/` ve `seed_2/` altındaki `learning_curves.png` dosyalarındadır.

[Kurulum ve çalıştırma](README.md) · [Değerlendirme planı](docs/07-degerlendirme.md)
