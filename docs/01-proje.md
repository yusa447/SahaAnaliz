# Projenin amacı ve iş bölümü

Maç öncesinde bilinen bilgilerle Süper Lig maç sonucunu üç sınıfta tahmin ederiz. Hedef `FTR` sütunudur. Sınıf sırası **H → 0** (ev sahibi galibiyeti), **D → 1** (beraberlik), **A → 2** (deplasman galibiyeti) olarak önerilmiştir. Araştırma sorusu, eski Süper Lig sezonlarında ön eğitim almış bir MLP’nin aynı güncel eğitim verisiyle sıfırdan eğitilen MLP’ye göre Macro F1’i iyileştirip iyileştirmediğidir. Accuracy ikinci metriktir.

| Dal | Önerilen sorumlu ve kapsam |
|---|---|
| `model-a-sifirdan` | Yuşa. PyTorch ile sıfırdan MLP ve Model A’nın çıktıları. |
| `baseline` | Hogır. Ortak veri hazırlama ve iki temel model. |
| `model-b-aktarim` | Hamza. Eski sezonlarda ön eğitim ve yeni sezonda ağırlık aktarımı. |
| `main` | Ekip. Paylaşılan veri hazırlama, birleşik çalışma akışı ve teslim. |

[Girdi verisi](03-veri.md) · [Model ayrıntıları](05-modeller.md) · [Başarı ölçümü](07-degerlendirme.md) · [Harita](00-harita.md)
