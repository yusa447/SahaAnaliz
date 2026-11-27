# Baseline ve derin öğrenme modelleri

Tüm yaklaşımlar aynı ortak eğitim, doğrulama ve test satırlarını kullanır. Girdi kullanan yaklaşımlar aynı 12 form özelliğini ve iki takım kimliği alanını kullanır.

| Yaklaşım | Mimari ve veri |
| -------- | -------------- |
| Çoğunluk baseline’ı | Ortak eğitimde en sık görülen sınıfı her maçta tahmin eder. Girdi sütunu kullanmaz. |
| Lojistik regresyon | Çok sınıflı lojistik regresyon. 12 form özelliği ile ev sahibi ve deplasman için ayrı one-hot alanları. Kodlayıcı yalnızca ortak eğitimde öğrenilir. Bilinmeyen takımın ilgili bloğu sıfır olur. |
| Model A | Takım başına 4 boyutlu embedding. Birleştirilmiş giriş `12+4+4=20`. MLP `20 → 32 → 16 → 3`, iki gizli katmanda ReLU, çıkışta üç logit. Rastgele ağırlıklarla başlar. |
| Model B | A ile aynı mimari. 2008/09–2016/17 döneminde gözetimli `FTR` ön eğitimi. 50. epoch’taki gövde ve eşleşen takım embedding satırları aktarılır. Son katman yeniden başlatılır. |

B1 ve B2, aynı Model B’nin ortak eğitim dönemindeki ardışık aktarım aşamalarıdır. Eski sezonlardaki ön eğitim, bu iki aşamaya aktarılan başlangıç ağırlıklarını üretir.

Bir ortak takım embedding tablosu öneriyoruz. Aynı takımın vektörünü ev sahibi ve deplasman konumlarında farklı giriş dilimlerine koy. Sözlüğü ilgili eğitim döneminden türet. B’de eski ve ortak dönem sözlükleri arasında takım adına göre eşleştir. Yalnızca ortak eğitimde görülen takımın satırına yeni başlangıç değerleri ver. B1’de tüm embedding tablosunu ve gövdeyi dondurup yalnızca yeni çıkış katmanını eğit. B2’ye B1’in beşinci epoch sonundaki ağırlıklarıyla devam et. İnce ayarda gövdeyi ve embedding tablosunu aç, çıkış katmanını da eğitilebilir tut. Ortak eğitimde görülmeyen takım için A ve B’de sabit `UNK = [0, 0, 0, 0]` kullan. Bu değer sabit kalırken maç öncesi form güncellenebilir.

MLP doğrusal katmanlarında bias dahil **1.251** parametre vardır. Tek paylaşılan tabloda bilinen her takım için **4** eğitilebilir embedding parametresi eklenir. Sabit UNK vektörünü ayrı sakla veya parametre sayımında sabit satırı ayrıca belirt. B’nin başlık aşamasında **51** parametre eğitilir. Gerçek çalıştırmada her aşamanın eğitilebilir ve toplam parametre sayısını raporla.

[Veri şeması](04-on-isleme.md) · [Eğitim ayarları](06-hiperparametreler.md) · [Harita](00-harita.md)
