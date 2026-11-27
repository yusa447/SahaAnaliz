# SahaAnaliz doküman haritası

Başlangıç noktası kökteki [AGENTS.md](../AGENTS.md). Aşağıdaki sıra, proje kararından nihai değerlendirmeye kadar okunacak belgeleri gösterir.

```mermaid
flowchart TD
    R["AGENTS.md"] --> P["01 Proje"]
    R --> K["02 Kurulum"]
    P --> V["03 Veri"]
    V --> O["04 Ön işleme"]
    O --> M["05 Modeller"]
    M --> H["06 Hiperparametreler"]
    H --> D["07 Değerlendirme"]
    D --> T["08 İş akışı ve teslim"]
```

[Proje](01-proje.md) · [Kurulum](02-kurulum.md) · [Veri](03-veri.md) · [Ön işleme](04-on-isleme.md) · [Modeller](05-modeller.md) · [Hiperparametreler](06-hiperparametreler.md) · [Değerlendirme](07-degerlendirme.md) · [İş akışı ve teslim](08-is-akisi-ve-teslim.md)
