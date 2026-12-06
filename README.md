# SahaAnaliz

SahaAnaliz, Süper Lig maçlarının sonucunu maç öncesi takım formundan
tahmin eden bir derin öğrenme projesidir. Üç sonuç sınıfı vardır:
ev sahibi galibiyeti, beraberlik ve deplasman galibiyeti.

Sıfırdan eğitilen MLP, eski sezonlardan aktarım öğrenmesi kullanan MLP
ve temel modeller aynı maçlarda Accuracy ve F1 skoru ile karşılaştırılır.

- [Kurulum ve bağımlılıklar](docs/02-kurulum.md)
- [Veri kaynağı ve sezon ayrımı](docs/03-veri.md)
- [Doküman haritası](docs/00-harita.md)
- [Codex çalışma rehberi](AGENTS.md)
- [Model A sonuçları ve bağımsız test](RESULTS.md)

## Model A: sıfırdan eğitim

Ortak tabloyu `python src/preprocess.py` ile üretip doğruladıktan sonra,
PyTorch, pandas, NumPy, scikit-learn ve Matplotlib bulunan Python ortamında:

```powershell
python -m unittest discover -s src -v
python src/train_model_a.py --mode smoke
python src/train_model_a.py --mode train
```

Python ortamı oluşturma ve `requirements.txt` bağımlılıklarını kurma adımları
[kurulum belgesindedir](docs/02-kurulum.md). Testleri çalıştırmadan önce
[18 sezonun CSV'lerini edinip ortak tabloyu üret](docs/03-veri.md);
Model A veri bütünlüğü testi bu yerel tabloyu kullanır.

İlk komutlar 1 epoch seed 0 denemesi ve ardından ayrı başlangıçlarla seed 0, 1, 2
eğitimini yürütür. Eğitim 2.440 `train`, doğrulama 342 `validation` maçı kullanır.
12 ortak form sütunu yeniden ölçeklenmez. Takım sözlüğü yalnızca eğitimden
üretilir; bilinmeyen takımın dört boyutlu vektörü sabit sıfırdır.
Model, Adam (0.001), batch 32 ve CrossEntropyLoss ile en fazla 50 epoch eğitilir;
doğrulama F1 skorunda 10 epoch iyileşme olmadığında durur ve en iyi ağırlığı
geri yükler. Eşitlikte önceki en iyi epoch korunur.

Çıktılar `outputs/model_a/` altındadır:

- `smoke_seed_0/`: deneme checkpoint'i, kayıtlar ve denetimler.
- `seed_0/`, `seed_1/`, `seed_2/`: `best.pt`, `epochs.csv`,
  `learning_curves.png`, `result.json`, doğrulama tahminleri ve karışıklık matrisi.
- `summary.json`, `summary.csv`, `report.md`: gerçek sonuçlar, süreler,
  parametre sayıları ve üç seed için ortalama ± örneklem standart sapması (ddof=1).
- `data_manifest.json`, `team_vocabulary.json`, `feature_order.json`,
  `environment_*.json`: veri kimlikleri, özellik sırası, sözlük ve çalışma ortamı.

Her checkpoint sözlüğü, özellik sırasını, sınıf eşlemesini, yapılandırmayı ve
veri SHA256 değerini içerir. Epoch eğitim metrikleri güncel modelin `eval()` ve
`no_grad()` değerlendirmesidir; `optimization_loss` ayrıca güncelleme sırasındaki
kaybı gösterir. Süreler değerlendirme ve checkpoint yazımı dahil epoch döngüsünü
kapsar, grafik üretimini kapsamaz.

Mevcut koşu klasörleri üzerine yazılmaz. Yeni deney için her iki eğitim komutuna
aynı yeni `--output outputs/model_a_run2` yolunu ekle. Bu akışta `pretrain`
satırlarıyla eğitim ve 2025/26 test değerlendirmesi yapılmaz. CSV'ler, ağırlıklar
ve deney çıktıları Git dışında tutulur.
