# Ortak maç tablosu ve form hesabı

Sezon CSV’lerini pandas ile oku. BOM’u, gün/ay/yıl biçimini ve varsa iki/dört basamaklı yılı ele al. Özgün takım etiketlerini denetlenebilir bir ad eşlemesiyle ortak kimliğe bağla. Eksik tarih, takım adı, skor veya geçerli `FTR` etiketi ile yinelenen maçları raporla. Aynı maç için çelişkili satırları incele. Önerilen maç kimliği sezon + tarih + standart ev sahibi + standart deplasman takımıdır. Satırları kronolojik sıraya koy ve bölümü [sezon yapılandırmasından](../data/splits/seasons.json) ata.

Her satırda maç kimliği, tarih, sezon, bölüm, `HomeTeam`, `AwayTeam`, `FTR` ve 12 sayısal özellik bulunur. Aşağıdaki her ön ekte `_gf`, `_ga`, `_ppg` kullanmayı öneriyoruz. Bunlar sırasıyla atılan gol, yenilen gol ve maç başına puan ortalamalarıdır.

| Ön ek | Geçmiş maç seçimi |
|---|---|
| `home_overall` | Ev sahibi takımın iç saha ve deplasman dahil son en fazla 5 maçı |
| `away_overall` | Deplasman takımının iç saha ve deplasman dahil son en fazla 5 maçı |
| `home_venue` | Ev sahibi takımın son en fazla 5 iç saha maçı |
| `away_venue` | Deplasman takımının son en fazla 5 deplasman maçı |

Galibiyet, beraberlik ve mağlubiyet 3, 1 ve 0 puan getirir. Gol değerlerini takımın bakış açısından `FTHG` ve `FTAG` ile hesapla. Her geçmiş maç tamamlanmış ve tahmin anında sonucu biliniyor olmalı. Sezon sınırlarında geçmiş taşınır. Aynı gün için bitiş veya sonuç erişim saati doğrulanamıyorsa o günün tüm maçlarının özelliklerini hesapladıktan sonra geçmişi güncelle. Tahmin edilen maçın skoru, sonucu, korneri, oranı ve diğer ham istatistikleri girdi listesine girmez. `FTR` yalnızca etiket olarak kullanılır.

- **1–4 uygun maç** varsa mevcut maçları ortala.
- **0 uygun maç** varsa geçmiş lig ortalamasını kullan. Genel form için iki rol bir arada, iç saha/deplasman formu için ilgili rol kullanılır.
- **Arşivin ilk gününde lig geçmişi de yoksa** ilk günün maçları geçmişi başlatır. Bu maçlar özellik satırı olarak kullanılmaz.
- Atılan ve yenilen gol ortalamaları ayrı ve gol/maç biriminde kalır. Puan ortalamasını 3’e böl. Bu sabit dönüşüm tüm aşamalarda ve lojistik regresyonda aynıdır.
- Doğrulama ve testte daha önce tamamlanmış maçların sonuçları sonraki maçların formuna girebilir. Bu sırada model ağırlıkları ve takım sözlüğü sabit kalır.

İlk kontrol için eğitim döneminden normal bir maç, sezonun ilk haftasından bir maç ve sıfır geçmişli bir takım seç. Dört grubun geçmiş maç kimliklerini ve 12 sayıyı manuel hesapla. Çıktıdaki maç kimliklerini, sınıf sayılarını ve tablo sırasını kaydet.

## Ortak kodun çalıştırılması

Tek üretim noktası [`src/preprocess.py`](../src/preprocess.py) dosyasıdır. Depo kökünde:

```powershell
python src/preprocess.py
python -m unittest discover -s src -v
```

Bu oturumda kurulan yerel yorumlayıcıyla komutun başındaki `python` yerine
`.\.python-runtime\python.exe` kullanılabilir. Kod yalnızca pandas ve NumPy kullanır.

Çıktı [`data/processed/matches.csv`](../data/processed/matches.csv) dosyasıdır.
`Date` ISO tarih, `season` kaynak dosyadaki `YYYY-YYYY`, `split` yapılandırmadaki
bölüm adıdır. `*_ppg` sütunları zaten 3'e bölünmüştür; tüketen modeller tekrar
bölmemelidir. Skorlar ve diğer ham istatistikler çıktı girdilerine eklenmez.

Aynı klasörde `verification.md` sezon/bölüm sayılarını, elenen kaynak satırlarını
ve üç örneğin dört form grubunu geçmiş maç kimlikleri ve aritmetiğiyle gösterir.
`feature_provenance.jsonl` tüm özellik satırlarının geçmişini, `examples.json`
örneklerdeki lig ortalamasına giren maç kimliklerini, `*_match_ids.json`
bölüm üyeliklerini kaydeder. `audit.json` kaynak/çıktı özetlerini, SHA256
değerlerini, takım eşlemelerini ve bağımsız hesap kontrolünü içerir.

Takım adları [`team_aliases.json`](../data/splits/team_aliases.json) üzerinden
eşlenir; listelenmeyen etiketler boşlukları temizlenerek korunur. Osmanlispor ve
Ankaraspor aynı kimliği kullanır ([kulüp tarihçesi](https://ankaraspor2020.com/tr/kulup/tarihce)).
Gaziantep ve Gaziantepspor ayrı kimliklerdir. Mevcut sezon üyelikleri dosya
listesinden alınır: 2019/20 arşivindeki Temmuz 2020 maçları korunur.
Çelişkili yinelenen maçlarda üretim durur ve inceleme istenir.

CSV'ler ve üretilen denetim dosyaları yereldir; `.gitignore` kapsamındadır.

[Sezonlar](03-veri.md) · [Girdileri tüketen modeller](05-modeller.md) · [Harita](00-harita.md)
