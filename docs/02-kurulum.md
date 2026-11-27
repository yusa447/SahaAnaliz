# Yerel kurulum ve klasörler

Model A dalını klonla ve Python 3.11 ile yerel bir ortam oluştur. PowerShell'de:

```powershell
git clone --branch model-a-sifirdan --single-branch https://github.com/yusa447/SahaAnaliz.git
cd SahaAnaliz
git branch --show-current
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dal çıktısı `model-a-sifirdan` olmalı. Aşağıdaki komutlarda `python`, kurduğun
ortamın yorumlayıcısını ifade eder; PowerShell'de doğrudan
`.\.venv\Scripts\python.exe` kullanılabilir. CPU ile de çalışılabilir.
[Veri edinme adımlarına](03-veri.md) göre 18 sezon CSV'sini yerelde
`data/raw/superlig/` içine koy; ardından depo kökünden çalıştır:

```powershell
.\.venv\Scripts\python.exe src/preprocess.py
.\.venv\Scripts\python.exe -m unittest discover -s src -v
```

Ön işleme `data/processed/matches.csv` ve denetim dosyalarını üretir.
Model A'nın veri bütünlüğü testi bu dosyaları gerektirir. Eğitim komutları
[README](../README.md) içindedir.

| Yol | İşlev |
|---|---|
| `AGENTS.md`, `docs/` | Codex giriş dosyası ve karar belgeleri |
| `data/raw/superlig/` | Yerelde saklanan orijinal sezon CSV’leri |
| `data/splits/seasons.json` | Aşamaların sezon ve dosya listeleri |
| `data/processed/` | Ortak tablo ve maç kimlikleri gibi üretilen yerel dosyalar |
| `src/` | Paylaşılan Python modülleri ve model kodu |
| `notebooks/` | Kullanım ve ders teslimi için Colab not defterleri |
| `outputs/` | Yerel ağırlıklar, deney metrikleri ve grafikler |

| Paket | Kullanım | Windows terminalinde görülen sürüm |
|---|---|---|
| Python | Çalıştırma ortamı | 3.11 serisi |
| PyTorch | MLP, eğitim ve CUDA | 2.11.0+cu128 |
| pandas | CSV ve form hesapları | 3.1.1 |
| NumPy | Sayısal diziler | 2.4.4 |
| scikit-learn | Baseline, one-hot ve metrikler | 1.8.0 |
| Matplotlib | Eğriler ve hata analizi | 3.10.8 |

Yukarıdaki sürümler kullanıcının Windows çıktılarıdır. GPU’da RTX 3050 ve `CUDA: True` görülmüştür. Paketleri ve seçilen yorumlayıcıyı aynı VS Code terminalinde şöyle kontrol et:

```powershell
python -c "import sys, torch, pandas, numpy, sklearn, matplotlib; print(sys.executable); print(torch.__version__, pandas.__version__, numpy.__version__, sklearn.__version__, matplotlib.__version__); print('CUDA:', torch.cuda.is_available())"
git status --short
```

`requirements.txt` proje bağımlılıklarını listeler. CUDA kurulumu platforma göre değiştiği için çalışan Windows PyTorch kurulumunu sırf bu listeyi uygulamak için değiştirmek gerekmez. Nihai Colab kurulumu temiz bir oturumda ayrıca doğrulanır.

[Veri edinme](03-veri.md) · [İş akışı](08-is-akisi-ve-teslim.md) · [Harita](00-harita.md)
