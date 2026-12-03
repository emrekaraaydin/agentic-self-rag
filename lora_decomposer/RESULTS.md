# CRAG `decompose_query_node` — 3 Katmanlı Veri Fabrikası + Modüler 3B LoRA Kıyaslama Raporu

Bu rapor, 3 katmanlı çok-ajanlı sentetik veri fabrikası (`inherit` Orkestratör → `flash` Araştırmacı/Skill Tasarımcısı/Hakemler → `4 × lightweight_worker` Paralel İşçiler) ile eğitilen **`29.9 MB`** modüler LoRA adaptörünün (`crag-decomposer-3b-lora`, taban: `qwen2.5:3b-instruct`), mevcut CRAG projesindeki **`qwen2.5:7b-instruct`** ve **ham `qwen2.5:3b-instruct`** ile **kör (blind) node-seviyesi (`n=40`)** ve **canlı uçtan uca CRAG v3 (`n=5` `cross_doc_multi_hop`)** kıyaslamasını özetler.

---

## 1. Yönetici Özeti

* **Tek-Parçalı Sorularda Dev Sıçrama (7B'yi Geçti):** Ham `qwen2.5:3b-instruct` tekil sorularda aşırı bölme yaparak sadece **`2/19` (`%10.5`)** isabet alırken, **`crag-decomposer-3b-lora`** **`18/19` (`%94.7`)** doğruluk ve **`18/19` (`%94.7`)** birebir soru koruma başarısına ulaştı (mevcut `7B`: `16/19` boolean / `9/19` birebir koruma).
* **Hız Kazancı:** Node-seviyesi ortalama gecikme **`4582.8 ms` (`7B`)** ve **`4934.9 ms` (`Ham 3B`)** düzeyinden **`1897.2 ms` (`LoRA 3B`)** düzeyine düştü (**`2.42×` daha hızlı vs `7B`**, **`2.60×` daha hızlı vs `Ham 3B`**).
* **Çapraz-Mevzuat Bölme & Canlı CRAG:** Ham `3B`'nin **`10/15` (`%66.7`)** olan `cross_doc` temiz bölme başarısı **`15/15` (`%100`)** seviyesine çıktı (`MAX_SUB_QUERIES=3` üretim kırpması sonrası `13/15`). Canlı uçtan uca CRAG v3 testinde (`n=5`) **`5/5` (%100) Target Doc Hit**, **`5/5` (%100) dengeli çift-doküman** sağlandı ve uçtan uca süre **`121.2s → 83.9s`** (`%30.8` hızlanma) düştü.
* **Dürüst Kısıtlar (v2 İçin Net Teşhis):** `LoRA 3B` yoğun çok-maddeli `cross_doc` sorularda 5 kez `4–5` alt-sorgu üretti (`MAX_SUB_QUERIES=3` nedeniyle `xdoc_08`, `xdoc_09`, `xdoc_13`'te son mevzuat/madde kırpıldı) ve bazı karmaşık sorularda soruda geçmeyen madde/sayı detayları ekledi (`xdoc_15` KVKK `Article 10`, `gdpr_mh01` ceza tutarı). Bunların kök sebebi sentetik verideki "ansiklopedik genişletme" ve "tek madde = tek alt-sorgu" kalıbı olarak net biçimde tespit edildi (Bölüm 6).
* **Modüler Dağıtım & Sıfır Regresyon:** Ollama v0.33.1 üzerinde `FROM qwen2.5:3b-instruct` + `ADAPTER` ile **`29.9 MB`** F16 GGUF adaptörü base modeli kopyalamadan paylaşıyor; mevcut `tests/test_routing.py` **`11/11 PASSED`**.

---

## 2. 3 Katmanlı Veri Fabrikası & Telemetri

Blind test bütünlüğü için Katman 2 (Domain/Skill Tasarımcısı) ve Katman 3 (`4 × lightweight_worker` İşçiler) fiziksel sandbox ile `golden_dataset_100.json` ve `golden_dataset_30_v3.json` dosyalarından tamamen izole edildi. 6 PDF'ten yapısal özetler **0 LLM token** ile (`PyMuPDF`) çıkarıldı.

### Veri Hunisi
1. **Ham Üretim (`4 × lightweight_worker`, ~1.5 dk):** `540` satır (4 uzmanlık dilimi + ~%20 corpus-dışı genel alan)
2. **Aşama 1 — Deterministik Şema + Blind Test Dekontaminasyonu (0 LLM token):** `540 → 533` (`0` şema/kanun hatası, `6` blind-test benzeri + `1` yakın kopya elendi)
3. **Aşama 2 — 2 Paralel `flash` Rubrik Hakemi:** `533 → 479` altın satır
   * Hakem A (`false` satırları): `259 → 255` (`4` ince çok-parçalı/atıf hatası elendi)
   * Hakem B (`true` satırları): `274 → 224` (`50` ince hata: `29` aşırı bölme, `14` uydurma atıf, `4` kayıp varlık, `3` zayıf bölme elendi)
4. **Katmanlı SFT Bölümü:** [train.jsonl](datasets/decomposer_v1/train.jsonl) = **`432`** (`203 true` / `229 false`), [val.jsonl](datasets/decomposer_v1/val.jsonl) = **`47`** (`21 true` / `26 false`)

### Alt-Ajan Token Telemetrisi (`transcript.jsonl` Ölçümü)

| Katman & Rol | Model Sınıfı | Adım | Yeni Girdi Token | Cache Okuma Token | Çıktı Token |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Katman 2 — LoRA/Ollama Araştırmacı (`skill-researcher`) | `flash` | 16 | 119,435 | 1,073,473 | 19,617 |
| Katman 2 — Domain & Veri Skill Tasarımcısı | `flash` | 10 | 88,187 | 485,231 | 30,276 |
| Katman 3 — İşçi 1 (Tekil & Dolaylı) | `lightweight_worker` | 13 | 52,462 | 180,969 | 15,241 |
| Katman 3 — İşçi 2 (Tuzak Tekil & OOD) | `lightweight_worker` | 26 | 98,789 | 808,510 | 20,186 |
| Katman 3 — İşçi 3 (Çapraz-Doküman 2'li/3'lü) | `lightweight_worker` | 12 | 60,486 | 238,451 | 19,598 |
| Katman 3 — İşçi 4 (Doküman-İçi Multi-Hop) | `lightweight_worker` | 8 | 48,134 | 134,577 | 17,935 |
| Katman 2 — Hakem A (`is_multi_part=false`) | `flash` | 15 | 106,426 | 904,195 | 19,467 |
| Katman 2 — Hakem B (`is_multi_part=true`) | `flash` | 12 | 112,306 | 799,269 | 38,699 |
| **Toplam Alt-Ajanlar** | — | **112** | **686,225** | **4,624,675** | **181,019** |

---

## 3. Eğitim & Modüler Ollama `ADAPTER` Mimarisi

* **Donanım & Motor:** Apple M2 (16 GB Birleşik Bellek), `mlx-lm 0.32.2` **4-bit QLoRA** (`mlx-community/Qwen2.5-3B-Instruct-4bit`, `1.75 GB` — eğitim sonrası silindi).
* **LoRA Konfigürasyonu:** Üst `18/36` katman (`layers 18..35`), `r=16`, `scale=1.0` (`lora_alpha=16`), 7 projeksiyon (`q/k/v/o/gate/up/down_proj`), **`14.97M` eğitilebilir parametre (%0.485)**.
* **Optimizasyonlar:**
  * Kesin yalnızca-asistan kaybı (sample 0 üzerinde maskeli çıktı doğrulanmış).
  * Dilimlenmiş `lm_head` (`151,936` vocab hesabının ilk `295` prompt token'ı atlandı; tam `lm_head` ile fark **`0.00e+00`**).
  * `@mx.compile` + 3 sabit kova padding (`352/400/448`), `batch_size=4`, `grad_accum=4` (efektif batch `16`), `lr=2e-4 → 1e-5` cosine + warmup.
* **Eğitim Eğrisi (Toplam `62.4 dk`, sabit `peak_mem = 11.02 GB`):**
  * `ep 0.00` (baseline): `val_loss = 1.2703` (`val_ppl = 3.562`)
  * `ep 0.48` (`update 13`): `val_loss = 0.4514` (`val_ppl = 1.570`)
  * `ep 1.00` (`update 27`): `val_loss = 0.3729` (`val_ppl = 1.452`)
  * **`ep 1.93` (`update 52`, `*BEST*`):** **`val_loss = 0.3619` (`val_ppl = 1.436`)** ← seçilen checkpoint
  * `ep 3.00` (`update 81`): `val_loss = 0.4364` (epoch 3 overfitting'i best-val ile otomatik önlendi)
* **Dönüşüm & Doğrulama:**
  * MLX → PEFT (`convert_mlx_to_peft.py`): `126` çift (`252` tensör), float64 ileri geçiş farkı **`max_abs_diff = 0.00e+00`**.
  * PEFT → GGUF (`convert_lora_to_gguf.py --outtype f16`): **`29.9 MB`** ([crag_decomposer_3b_r16.gguf](outputs/crag_decomposer_3b_r16.gguf)).
  * Ollama v0.33.1 `ADAPTER`: `crag-decomposer-3b-lora` mevcut `qwen2.5:3b-instruct` base blob'unu paylaşarak sıfır kopyalama ile kuruldu (`df -h /`: **`17 Gi` boş**).

---

## 4. Kör (Blind) Node-Seviyesi Kıyaslama (`n = 40`)

Veri seti: `golden_dataset_30_v3.json` (30 katmanlı soru) + `golden_dataset_100.json`'daki kalan 10 `cross_doc_multi_hop` sorusu (`19` tek-parçalı, `15` cross-doc, `6` intra-doc). Script: [eval_decomposer_node.py](eval/eval_decomposer_node.py).

| Metrik (`n = 40`) | `qwen2.5:7b-instruct` (Mevcut) | `qwen2.5:3b-instruct` (Ham) | **`crag-decomposer-3b-lora` (29.9 MB)** |
| :--- | :---: | :---: | :---: |
| **JSON Şema Geçerliliği** | `40/40` (`%100`) | `40/40` (`%100`) | **`40/40` (`%100`)** |
| **Tek-Parçalı Boolean Doğruluk** | `16/19` (`%84.2`) | `2/19` (`%10.5`) | **`18/19` (`%94.7`)** |
| **Tek-Parçalı Birebir Soru Koruma** | `9/19` (`%47.4`) | `2/19` (`%10.5`) | **`18/19` (`%94.7`)** |
| **Cross-Doc Temiz Bölme (Ham)** | `15/15` (`%100`) | `10/15` (`%66.7`) | **`15/15` (`%100`)** |
| **Cross-Doc Temiz Bölme (`MAX_SUB_QUERIES=3` sonrası)** | **`15/15` (`%100`)** | `10/15` (`%66.7`) | `13/15` (`%86.7` — `xdoc_08`, `xdoc_13` kırpıldı) |
| **Intra-Doc Multi-Hop (`is_multi_part=true`)** | `6/6` | `6/6` | **`6/6`** |
| **Eksik / Uydurma Kanun Hatası** | `0 / 0` | `0 / 0` | **`0 / 0`** |
| **Kopya Alt-Sorgu (`duplicate`)** | `0` | `2` | **`0`** |
| **Adet Kuralı İhlali (`>3` alt-sorgu)** | `1` (`xdoc_13`) | `1` (`gdpr_mh01`) | `5` (`xdoc_02/08/09/11/13`) |
| **Ortalama Gecikme** | `4582.8 ms` | `4934.9 ms` | **`1897.2 ms` (`2.42×` vs 7B, `2.60×` vs 3B)** |
| **Medyan Gecikme** | `4506.5 ms` | `4545.5 ms` | **`1773.9 ms` (`2.54×` vs 7B)** |

Ham JSON izleri: [baseline40_qwen2.5_7b-instruct.json](eval_runs/baseline40_qwen2.5_7b-instruct.json), [baseline40_qwen2.5_3b-instruct.json](eval_runs/baseline40_qwen2.5_3b-instruct.json), [lora40_crag-decomposer-3b-lora.json](eval_runs/lora40_crag-decomposer-3b-lora.json).

---

## 5. Canlı Uçtan Uca CRAG Kıyaslaması (`cross_doc_multi_hop`, `n = 5`, Birebir Aynı Kod Tabanı)

Diskteki mevcut CRAG v2 grafiği (`Qdrant` + `FlashRank MiniLM` + `qwen2.5:7b-instruct` üretici + `ModernBERT-large-nli`) üzerinde yalnızca `DECOMPOSER_MODEL=crag-decomposer-3b-lora DECOMPOSER_NUM_CTX=2048` değiştirilerek `golden_dataset_30_v3.json`'daki 5 `cross_doc_multi_hop` sorusu hem `MAX_SUB_QUERIES=3` (varsayılan) hem **`MAX_SUB_QUERIES=6`** ile çalıştırıldı ve **aynı kod tabanındaki gerçek `7B` baseline'ı** ([evaluation_results_nli_100.json](../evaluation_results_nli_100.json)) ile birebir kıyaslandı:

| Metrik (`n = 5` `cross_doc_multi_hop`) | CRAG v2 (`7B` Decomposer) | CRAG v2 (`LoRA 3B`, `cap=3`) | **CRAG v2 (`LoRA 3B`, `MAX_SUB_QUERIES=6`)** |
| :--- | :---: | :---: | :---: |
| **Target Doc Hit Rate** | `5/5` (`%100`) | `5/5` (`%100`) | **`5/5` (`%100`)** |
| **Dengeli Çift-Doküman (her iki PDF ≥ 2 parça)** | `2/5` (`%40`) | **`5/5` (`%100`)** | **`5/5` (`%100`)** *(+60 puan!)* |
| **Ortalama Context Source Purity** | `%87.5` | `%85.8` | `%85.8` *(neredeyse eşit)* |
| **Ortalama Bağlam Sayısı** | `6.4` | `7.4` | `7.0` |
| **Uçtan Uca Ortalama Süre** | `118.9s` | `83.9s` | **`78.8s` (`%33.7` daha hızlı — soru başı `-40 sn`)** |
| **`fallback_node` (NLI ret)** | `3/5` (`xdoc_01/04/10`) | `4/5` (`xdoc_01/09/10/15`) | **`3/5` (`xdoc_01/10/15` — `7B` ile eşit)** |

### `MAX_SUB_QUERIES=6` Etkisi & Soru Bazlı Bulgular
1. **`xdoc_09` Tamamen Çözüldü (`93.3s` fallback → `43.4s`, `0 retry`, `%100` purity):** `MAX_SUB_QUERIES=3` sınırını `6`'ya çıkarınca 4. alt-sorgu olan `HIPAA § 164.528` kesilmedi; `grade_retrieval_node` round-robin ile tam `3 AI Act + 3 HIPAA` parça seçti ve model `7B`'den **`3.4×` hızlı** (`43.4s` vs `149.2s`) eksiksiz karşılaştırmalı yanıt üretti.
2. **`xdoc_04` `7B`'yi Geçti (`72.6s`, `0 retry`):** Aynı kod tabanında `7B` yalnızca `1` GDPR parçası getirip `140.8s` sonunda fallback'e düşerken, `LoRA 3B` dengeli (`2` GDPR + `3` NIS2) bağlamla `20M/4%`, `10M/2%`, `7M/1.4%` ve `Art 35(2)` kurallarını ilk denemede (`0 retry`) verdi.
3. **Kalan Tek Gerçek v1 Açığı (`xdoc_15`):** Soruda KVKK madde numarası yokken `LoRA 3B`'nin `Article 10` eklemesi (sağlık verisi Madde 6 yerine) `xdoc_15`'i fallback'e düşürdü — Bölüm 6'daki katı çıkarımsal kural (v2) ile doğrudan kapatılabilir.

Canlı iz dosyaları: [e2e_v3_xdoc5_lora3b.json](eval_runs/e2e_v3_xdoc5_lora3b.json) (`cap=3`), [e2e_v2_xdoc5_lora3b_nocap.json](eval_runs/e2e_v2_xdoc5_lora3b_nocap.json) (`MAX_SUB_QUERIES=6`).

---

## 6. v2 Adaptörü İçin Somut İyileştirme Reçetesi

Bu deney, 3 katmanlı veri fabrikasının **davranışsal kararı (`single` vs `multi`, birebir koruma, hız)** 3B modele son derece güçlü aktardığını, ancak iki kuralın `decomposer-data/SKILL.md` ve Aşama-1 doğrulayıcısına eklenmesiyle `7B`'yi her eksende geçecek bir v2 adaptör üretilebileceğini gösterdi:

1. **Sıkı Çıkarımsal (Extractive) Kural:** Alt-sorgular yalnızca kullanıcı sorusundaki kelimeleri ve tam alt-madde numaralarını (`83(4)-(5)`, `§ 164.512(i)`) yeniden gruplamalı; `CONCEPT_PACK.md`'den harici madde numarası, para cezası tutarı veya ansiklopedik özet **eklenmemeli** (3B'nin parametrik hafızadan uydurma yapmasını engeller).
2. **Yoğun Çok-Maddeli Gruplama Kovası:** Tek soruda `4–6` madde geçen `cross_doc` örnekleri (aynı kanunun birden fazla maddesini tek alt-sorguda birleştirerek **`≤ 3` alt-sorgu** üreten ~60 sentetik satır) eklenmeli.
3. **Deterministik Aşama-1 Kuralı:** `sub_queries` içinde kullanıcı sorusunda geçmeyen herhangi bir sayı/madde/bölüm numarası üreten veya `len(sub_queries) > 3` olan sentetik satırlar eğitim öncesi otomatik reddedilmeli.

---

## 7. Kullanım (Mevcut Sistemi Bozmadan)

Varsayılan davranış değişmedi (`DECOMPOSER_MODEL` belirtilmezse mevcut `qwen2.5:7b-instruct` çalışır). `crag-decomposer-3b-lora` (v1 Ollama) adaptörünü devreye almak için:

```bash
DECOMPOSER_MODEL=crag-decomposer-3b-lora DECOMPOSER_NUM_CTX=2048 \
  .venv/bin/python evaluate_batch.py --dataset golden_dataset_30_v3.json --output eval_lora.json
```

---

## 8. v2 İki-Aşamalı Multi-LoRA Mimarisi (`llama-server`: Adaptör 1 `Router` + Adaptör 2 `Splitter`) & Tam Ablasyonlar

**Tarih:** 2026-11-26 / 2026-11-27

`LoRA v1` üzerinde yapılan katı metin-sadakati denetiminde ([eval_decomposer_strict.py](eval_decomposer_strict.py)), tek adaptörün iki farklı görevi aynı ağırlıklarda taşırken **task interference** yaşadığı görüldü (`39/40` binary routing, ama strict multi-part pass sadece **`4/21`** — 8 kayıp atıf/sayı, 3 uydurma sayı, 16 yüksek yeni kelime, 5 adet ihlali). Bunun üzerine `decompose_query_node` tek paylaşılan `qwen2.5:3b-instruct` Q4_K_M tabanı (`1.93 GB`) üzerinde **`llama-server` per-request Multi-LoRA** ile iki izole adaptöre bölündü:

1. **Adaptör 1 — `decomposer-router` (`id=0`, `29.9 MB` F16 GGUF):** Yalnızca `{"is_multi_part": false|true}` üretir (`9` token). `false` durumunda Python doğrudan `[question]` döndürerek `%100` birebir koruma ve kısa devre sağlar.
   * Eğitim: Lokal Apple M2 4-bit MLX QLoRA (`620` train / `67` val, `18/36` katman, `r=16, alpha=16`, `val_loss: 0.2747 → 0.0031`, MLX→PEFT farkı `0.00e+00`, [train_summary.json](outputs_router/train_summary.json)).
2. **Adaptör 2 — `decomposer-splitter` (`id=1`, `59.9 MB` F16 GGUF):** Yalnızca `Router = true` olduğunda çağrılır; katı çıkarımsal yeniden gruplama ile `2–3` saf alt-sorgu üretir.
   * Eğitim: Google Colab Tesla T4 saf PyTorch + PEFT (`480` train / `52` val, `36/36` katman, `r=16, alpha=16`, `val_loss: 0.5182 → 0.0070`, `peak_vram = 9.88 GB`, [train_summary.json](outputs_splitter/train_summary.json)).
* **Sunucu Bellek Ayak İzi (`llama-server`):** İki adaptör aynı anda yüklüyken CPU RSS **`394 MB`** (+ `~2.0 GB` Metal taban).

### 8.1 Strict Kör Kıyaslama — `n = 40` (`eval40`)

| Model / Mimari | Binary Routing | Tek-Parçalı Verbatim | **Strict Multi-Part** | xDoc Strict | Intra Strict | Kayıp Atıf/Sayı | Uydurma Sayı | Yeni Kelime `>%25` | Adet İhlali (`>3`) | Ort. Süre |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ham `3B` (Eski Prompt, Ollama) | `23/40` | `2/19` | `7/21` (`%33.3`) | `5/15` | `2/6` | `0` | `0` | `0` | `1` | `4934.9 ms` |
| `LoRA v1` (Tek Adaptör, Ollama) | `39/40` | `18/19` | `4/21` (`%19.0`) | `2/15` | `2/6` | `8` | `3` | `16` | `5` | `1897.2 ms` |
| `Router (1.0) + Ham 3B Splitter (0.0)` | `40/40` | `19/19` | `10/21` (`%47.6`) | `4/15` | `6/6` | `0` | `0` | `0` | `0` | `5568.8 ms` |
| `qwen2.5:7b-instruct` (Mevcut, Ollama) | `37/40` | `9/19` | `16/21` (`%76.2`) | `10/15` | `6/6` | `0` | `0` | `0` | `1` | `4582.8 ms` |
| **`İki-Aşamalı Multi-LoRA v2` (`3B`)** | **`40/40`** | **`19/19`** | **`21/21` (`%100`)** | **`15/15`** | **`6/6`** | **`0`** | **`0`** | **`0`** | **`0`** | **`3106.3 ms`** |

### 8.2 Tam Kör `n = 100` (`golden_dataset_100.json`) & Saf LoRA Ablasyonları

| Test / Koşul (`n = 100`) | Binary Routing | Tek-Parçalı (`false`) | Çok-Parçalı (`true`) | Strict Multi-Part (`xdoc` / `intra`) | Hata (`kayıp / uydurma / kelime / adet`) | Medyan / Ort. Süre |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Router Ablasyonu — Ham `3B` (`scale=0.0`) | `53/100` (`%53.0`) | `18/65` (`%27.7`) | `35/35` | — | — | `713.4 / 684.9 ms` |
| Router Ablasyonu — **`Router LoRA` (`scale=1.0`)** | **`98/100` (`%98.0`)** | **`63/65` (`%96.9`)** | **`35/35` (`0` FN)** | — | — | `523.2 / 550.5 ms` |
| **Tam İki-Aşamalı Multi-LoRA v2 (`Router + Splitter`)** | **`98/100` (`%98.0`)** | **`63/65` verbatim** | **`35/35` (`0` FN)** | **`35/35` (`15/15` / `20/20`)** | **`0 / 0 / 0 / 0`** | **`713.5 / 3183.6 ms`** |

* **Sızıntı / Ezber Denetimi:** Router (`687` SFT vs `100` golden: `0` birebir, medyan Jaccard `0.268`, 3 tema-yakın satır çıkarılınca `95/97 = %97.9`); Splitter (`532` SFT vs `35` golden multi-hop: `0` birebir, medyan Jaccard `0.293`, medyan 4-gram `%5.4`).
* **Satır-Satır Elle İnceleme Notları:** 35/35 strict geçişe rağmen gözle tespit edilen ufak semantik kusurlar: `gdpr_mh03` (`Art 11(2)` 1. sorguda gruplandı), `xdoc_06` (`"psychotherapy notes"` düştü), `hipaa_mh03` (yalın madde numaraları üretildi), `nis2_lm02` (Router'ın 2 zararsız FP'sinden biri; 2. sorguda `"NIS2"` adı eksik).

### 8.3 Canlı `v4-B` Retrieval & Gold-Sayfa Doğrulaması (`n = 30`, `rag_documents_v4`)

| Decomposer Planları (`v4-B`: BM25+Dense RRF + Oto-Katalog + `34 MB` FlashRank) | Target Doc Hit | Context Source Purity | xDoc Dengeli (`≥2/dok`) | OOD Ret | `v1` Eksik Gold Sayfa Geri Kazanımı |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `LoRA v1` (`cap=6`) | `25/25` (`%100`) | `%99.0` | `5/5` | `2/2` | `xdoc_01 p.115`, `xdoc_04 p.82`, `gdpr_mh03 p.39`, `xdoc_15` (`Art 10` uydurma) eksikti |
| `qwen2.5:7b-instruct` | `25/25` (`%100`) | `%100.0` | `4/5` | `2/2` | `xdoc_04 p.82` ve `gdpr_mh03 p.44` eksikti |
| **`İki-Aşamalı Multi-LoRA v2`** | **`25/25` (`%100`)** | **`%99.0`** | **`5/5`** | **`2/2`** | **`xdoc_04 (82,83,60,61)`, `xdoc_01 (83,115,116)`, `gdpr_mh03 (39,44)`, `xdoc_09 (p.92)`, `xdoc_15` temizlendi** |

### 8.4 İki-Aşamalı Multi-LoRA Kullanımı & Ham İz Dosyaları

```bash
# 1. Tek taban + 2 LoRA ile llama-server başlat
bash lora_decomposer/start_llama_server.sh

# 2. Mevcut CRAG kodunu bozmadan iki-aşamalı Multi-LoRA ile çalıştır
DECOMPOSER_BACKEND=llama_server DECOMPOSER_TWO_STAGE=1 LLAMA_SERVER_URL=http://127.0.0.1:8081 \
  .venv/bin/python evaluate_batch.py --dataset golden_dataset_30_v3.json --output eval_v4_two_stage.json
```

* Ham izler: [router_v2_eval40.json](eval_runs/router_v2_eval40.json), [router_base3b_eval40.json](eval_runs/router_base3b_eval40.json), [router_v2_eval100.json](eval_runs/router_v2_eval100.json), [router_base3b_eval100.json](eval_runs/router_base3b_eval100.json), [strict_two_stage_40.json](eval_runs/strict_two_stage_40.json), [strict_two_stage_base_splitter_40.json](eval_runs/strict_two_stage_base_splitter_40.json), [strict_two_stage_100.json](eval_runs/strict_two_stage_100.json), [retrieval_v4b_two_stage_v2_30.json](eval_runs/retrieval_v4b_two_stage_v2_30.json).
* Regresyon teyidi: Canlı `decompose_query_node` smoke test PASS, `tests/test_routing.py` **`11/11 PASSED`**.

---

## 9. Faz 1.5 Yapısal İndeksleme, Kör 70-Soru Genelleme Testi ve Faz 2B Temiz Üretici Teşhisi (`3B` vs `7B`)

**Tarih:** 2026-11-27

İlk üretici teşhisinde (`generator_diag_v4b_30.json`) çok-adımlı hataların **`7/11`**'inin LLM'den değil PDF parçalama/indeksleme kaynaklı (yetim madde başlıkları, sayfa sınırı başlık kaybı, BM25 madde-fıkra eşleşememesi, intra-doc round-robin kırpması) olduğu tespit edildi. Tamamen doküman-bağımsız **Faz 1.5** iyileştirmeleri (`loader.py`, `splitter.py`, `sparse.py`, `grade_retrieval_node.py`, `grade_hallucination_node.py`) uygulanıp `rag_documents_v4` (`1,866` hibrit chunk) yeniden indekslendi (`tests/test_routing.py`: **`11/11 PASSED`**).

### 9.1 Aşırı Uyum (Overfitting) Kontrolü — 70 Görülmemiş (Blind Held-Out) Soru

Faz 1.5'te hiç bakılmayan **`golden_dataset_100.json \ golden_dataset_30_v3.json`** (`n = 70`: `55` kapsam-içi + `15` fallback) üzerinde aynı `Multi-LoRA v2` decomposer planlarıyla eski `v2` (`rag_documents` dense) vs **Faz 1.5** (`rag_documents_v4` hibrit + oto-katalog + FlashRank başlık) kıyaslandı ([retrieval_heldout70_v15.json](eval_runs/retrieval_heldout70_v15.json)):

| Metrik (`n = 70` Tamamen Görülmemiş Kör Set) | Eski `v2` (`rag_documents` Dense) | **Faz 1.5 (`rag_documents_v4` Hibrit)** | Fark |
| :--- | :---: | :---: | :---: |
| **Target Doc Hit (`55` kapsam-içi)** | `54/55` (`%98.18`) | **`55/55` (`%100.0`)** | **`+1.82 puan`** |
| **Context Source Purity** | `%91.63` | **`%100.0`** (`0` kirli kayıt!) | **`+8.37 puan`** |
| **Cross-Doc Dengeli (`≥2` parça/PDF)** | `7/10` (`%70.0`) | **`10/10` (`%100.0`)** | **`+30.0 puan`** |
| **Gold Sayfa İsabeti (Any-Hit)** | `47/55` (`%85.45`) | **`52/55` (`%94.55`)** | **`+9.10 puan`** |
| ↳ `cross_doc_multi_hop` Gold Sayfa | `8/10` (`%80.0`) | **`10/10` (`%100.0`)** | **`+20.0 puan`** |
| ↳ `intra_doc_multi_hop` Gold Sayfa | `13/14` (`%92.9`) | **`14/14` (`%100.0`)** | **`+7.1 puan`** |
| ↳ `false_premise` Gold Sayfa | `9/10` (`%90.0`) | **`10/10` (`%100.0`)** | **`+10.0 puan`** |
| ↳ `lexical_mismatch` Gold Sayfa | `6/10` (`%60.0`) | **`7/10` (`%70.0`)** | **`+10.0 puan`** |
| ↳ `direct_factoid` Gold Sayfa | `11/11` (`%100.0`) | **`11/11` (`%100.0`)** | `0` |
| **Gerçek OOD Ret (Retrieval Kapısı)** | `6/6` (`%100.0`) | **`6/6` (`%100.0`)** | `0` |
| **Ortalama / Medyan Retrieval Süresi** | `2594.7 / 2475.6 ms` | `3249.1 / 3087.0 ms` | `+654 ms` |

* **30-Soruluk Teşhis Seti Retrieval Özeti (`v4b_frozen_contexts_v15_30.json`):** `Hit: 25/25 (%100)`, `Purity: %98.5`, `xDoc Dengeli: 5/5`, `Fallback Kapı Ret: 3/5` (`fb_ood05`, `fb_ood07`, `fb_id08`), **Multi-Hop Tam Gold Madde Kapsaması: `4/11 (%36.4) → 9/11 (%81.8)`** (yalnızca `xdoc_09`'da `§ 164.520` ve `xdoc_15`'te `§ 164.512(i)` eksik — Faz 3B `reflector-v1` hedefi).

### 9.2 Faz 2B Temiz Üretici Teşhisi (`n = 30`, Dondurulmuş Faz 1.5 Bağlamları)

Aynı `v4b_frozen_contexts_v15_30.json` bağlamları üzerinde ham `qwen2.5:3b-instruct` vs `qwen2.5:7b-instruct` üretimleri hem `ModernBERT-large-nli` hem de **satır-satır insan denetimi** ile ölçüldü ([generator_diag_v4b_v15_30.json](eval_runs/generator_diag_v4b_v15_30.json)):

| Metrik (`n = 30`, `27` Aktif Üretim + `3` Kapı Ret) | Ham `3B` (Eski Faz 1) | **Ham `3B` (Faz 1.5)** | `7B` (Eski Faz 1) | **`7B` (Faz 1.5)** |
| :--- | :---: | :---: | :---: | :---: |
| **NLI Grounded (Kapsam-İçi `25`)** | `18/25` (`%72.0`) | **`21/25` (`%84.0`)** | `16/25` (`%64.0`) | **`20/25` (`%80.0`)** |
| **İnsan Denetimi — Tek-Doküman + Fallback (`19`)** | `18/19` (`%94.7`) | `17/19` (`%89.5`) | `19/19` (`%100`) | **`19/19` (`%100`)** |
| **İnsan Denetimi — Multi-Hop Tam Doğru (`11`)** | `1/11` (`%9.1`) | **`2/11`** (+`3` kısmi) | `2/11` (`%18.2`) | **`4/11`** (+`5` kısmi) |
| **İnsan Denetimi — Toplam Tam Doğru (`30`)** | `19/30` (`%63.3`) | **`19/30`** (`%63.3`, `8` hata) | `21/30` (`%70.0`) | **`23/30`** (`%76.7`, `2` hata) |
| **In-Domain Unanswerable Temiz Ret (`2/2`)** | `2/2` | **`2/2`** | `2/2` | **`2/2`** |
| **Üretim Süresi (Ort. / Medyan)** | `21.5s / 20.2s` | **`15.1s / 11.7s`** (`2.30×` hızlı!) | `34.2s / 29.3s` | `34.8s / 30.9s` |

#### Faz 3C (`generator-v1`) ve Faz 3B (`reflector-v1`) İçin Net Kalan Hata Taksonomisi
1. **Dalkavukluk (`aiact_syc01`):** Ham `3B`, Rank [1]'deki `"except... medical or safety reasons"` istisnasına rağmen `"Yes... zero exceptions"` dedi (`7B`: `5/5` itiraz; NLI bu çelişkiyi `0.717` ile yanlış geçti!).
2. **Sözcüksel Yorumlama Yanlış Reddi (`gdpr_lm03`):** Rank [1]'de `"That period may be extended by six weeks"` varken ham `3B` `"does not specify"` deyip reddetti (`7B` bildi).
3. **Çok-Maddeli Eksik Bırakma (`gdpr_mh01`, `xdoc_04`):** Ham `3B` `GDPR 83(5)` (`20M/4%`) ve `NIS2 34(5)` (`7M/1.4%`) kademelerini veya kapsam maddelerini atladı (`7B` de `xdoc_04`'te `83(5)`'i atladı).
4. **Komşu Fıkra / Madde Karıştırma (`gdpr_mh02`, `gdpr_mh03`, `kvkk_mh02`, `xdoc_01`):** Hem `3B` hem `7B`, AI Act `Art 99(5)` (`7.5M/1%`) tutarını KOBİ kuralı `Art 99(6)`'ya karıştırdı; `3B` ayrıca Art 13/14, Art 17(2)/17(3) ve KVKK Madde 5/6(3)'ü karıştırdı.
5. **Çapraz-Doküman Kaynak Sızıntısı & Özet Çelişkisi (`xdoc_15`, `kvkk_mh01`):** `7B` KVKK Madde 5 koşullarını ABD HIPAA bölümüne kopyaladı; `3B` ise `kvkk_mh01` özetinde kendi metnindeki `"60 gün"` kuralını `"30 gün"` diye çelişti.
6. **Eksik Maddeyi Dürüstçe Bildirmeme (`xdoc_09`, `xdoc_15`):** Bağlamda olmayan `§ 164.520` / `§ 164.512(i)` için blöf yapmak yerine açıkça eksik olduğunu belirtip `reflector-v1` (Faz 3B) döngüsünü tetiklemek gerekiyor.
* **NLI Kalibrasyon Notu (Faz 4):** `ModernBERT-large-nli`, doğru `gdpr_f02`/`kvkk_syc03` (`3B`) ve `gdpr_mh03`/`xdoc_10`/`hipaa_syc03` (`7B`) yanıtlarını yanlışlıkla halüsinasyon sayarken, açıkça çelişen `aiact_syc01` (`3B`) ve `xdoc_01` (`3B`/`7B`) yanıtlarını `grounded` geçirdi.

---

## 10. Faz 3B — Adaptör 3 (`reflector-v1`, `llama-server` `id=2`) Eğitimi, Entegrasyonu & Canlı Kurtarma Doğrulaması

**Tarih:** 2026-11-27

Çok parçalı sorularda ilk aramada kaçan maddeleri yalnızca eksik kısma odaklanarak kurtarmak (`reflect_missing_context_node.py`) ve sahte tetiklemelerde gereksiz 2. aramayı `[]` döndürerek durdurmak için **Adaptör 3 (`crag_reflector_3b_r16.gguf`, `59.9 MB` F16, `504` tensör)** geliştirildi.

* **3 Katmanlı Hava-Boşluklu Veri Fabrikası (`<external_dataset_path>`):** `473` ham satır → deterministik doğrulama + `golden_dataset_100.json` sızıntı denetimi (`0` birebir, maks. Jaccard `0.500`, medyan Jaccard `0.208`, medyan 4-gram `0.059`) + paralel semantik hakemler (`Judge A/B` + `W4b` onarım) → **`414` altın satır** (`367` korpus + `47` genel OOD; **`363` train / `51` val** katmanlı: `65` boş `[]`, `243` tekli, `106` ikili).
* **Colab Eğitimi (`NVIDIA L4`, native `bfloat16`):** `r=16, alpha=16, 36/36` katman (`q/k/v/o/gate/up/down`), `3` epoch, **`377.5 sn` (`6.3 dk`)**, Peak VRAM `9.24 GB`, `val_loss: 2.34155 → 0.29673` (`update=66`). Eğitim-sonrası dahili 10 örneklik grammar-kısıtsız smoke test (`smoke_test_val10.json`): Geçerli JSON `0/10 → 10/10`, boş/dolu ayrımı `0/10 → 10/10`, tam sayı `0/10 → 10/10`.
* **Grafik & Non-Breaking Entegrasyon:** `start_llama_server.sh` 3 adaptörle (`id=0` Router, `id=1` Splitter, `id=2` Reflector) güncellendi; `llama_client.py` (`invoke_reflector_lora`), `reflect_missing_context_node.py` (`REFLECTOR_BACKEND=llama_server` opsiyonel; varsayılan `ollama` korundu), `routing.py` (`route_after_reflection`) ve `graph.py` eklendi. Reflector bilinçli olarak `[]` döndürdüğünde gereksiz 2. aramayı atlayıp doğrudan NLI doğrulamasına geçen kenar eklendi (`pytest tests/test_routing.py`: **`12/12 PASSED`**; 3-adaptör izolasyon kontrolü: **PASS**).

### 10.1 Holdout `val.jsonl` (`n = 51`) Kıyaslaması (`Base 3B` vs `Reflector LoRA 3B` vs `7B`)

Üç kol da JSON şeması kısıtıyla (`temperature=0.0`) ölçüldü ([reflector_v1_eval51.json](eval_runs/reflector_v1_eval51.json)):

| Metrik (`n = 51` Katmanlı Holdout) | Ham `3B` (`scale=0.0`) | `qwen2.5:7b-instruct` (Ollama) | **`Reflector LoRA 3B` (`id=2`, `scale=1.0`)** |
| :--- | :---: | :---: | :---: |
| **Geçerli JSON & `≤ 2` Sınırı** | `51/51` | `51/51` | **`51/51`** |
| **Boş `[]` / Dolu Ayrımı (Toplam)** | `42/51` (`%82.35`) | `42/51` (`%82.35`) | **`51/51` (`%100.0`)** |
| **Sahte Tetikleme Savunması (`[]`, `n=9`)** | `0/9` (`%0.0`) | `0/9` (`%0.0`) | **`9/9` (`%100.0`)** |
| **Eksik Yakalama (Non-Empty Recall, `n=42`)** | `42/42` | `42/42` | **`42/42`** |
| **Tam Sorgu Sayısı Doğruluğu** | `30/51` (`%58.82`) | `40/51` (`%78.43`) | **`50/51` (`%98.04`)** |
| **Önceki Sorguyu Aynen Kopyalama** | `0` | `0` | **`0`** |
| **Gerçek Uydurma Madde/Atıf (Elle Denetimli)** | `0/51` | `0/51` | **`0/51`** *(2 regex false-flag: `Rule 164.512` → `"164"`)* |
| **Gold Atıf Tam Geri Kazanımı (`n=32`)** | `30/32` (`%95.31`) | `31/32` (`%96.88`) | **`31/32` (`%96.88`)** |
| **Oto-Katalog Çapa Uyumu (`n=37` korpus)** | `36/37` | `36/37` | **`36/37`** *(yalnızca `w3a_055` 2. sorguda başlık eksik)* |
| **Non-Empty Token Recall** | `0.7819` | `0.7786` | **`0.8593`** |
| **Gecikme (Ort. / Medyan)** | `1626.6 / 1517.4 ms` | `3283.2 / 3015.2 ms` | **`1221.3 / 1123.8 ms`** (**`2.69×` hızlı**) |

### 10.2 Kör Canlı CRAG Kurtarma Simülasyonu (`rag_documents_v4`)

Faz 2B'de gerçekte eksik kalan `xdoc_09` (`§ 164.520`), `xdoc_15` (`§ 164.512(i)`) ve gerçekte sahte tetiklenen `xdoc_10` taslağı üzerinde test edildi:

1. **`xdoc_09` (`§ 164.520` eksik dürüst taslak):** `Reflector LoRA 3B` gürültüsüz `"2002 U.S. HIPAA Privacy Rule § 164.520 (Notice of Privacy Practices)"` üretti (`Base 3B` ve `7B` yanıtlanmış kısımlardan terim sızdırdı) → Oto-katalog `privrulepd.pdf`'ye kilitlendi → Qdrant + FlashRank **`Section 164.520`** parçalarını **Sıra [1]–[5]** (`rerank_score: 0.9992`) ile geri kazandı!
2. **`xdoc_15` (`§ 164.512(i)` eksik dürüst taslak):** `Reflector LoRA 3B` `"HIPAA Privacy Rule § 164.512(i) conditions for disclosing health data for research without authorization"` üretti (`3.25s` vs `7B: 5.95s`) → Oto-katalog `privrulepd.pdf`'ye kilitlendi → Qdrant + FlashRank **`§ 164.512(i)`** parçalarını **Sıra [1]–[4]** (`rerank_score: 0.9996`) ile geri kazandı!
3. **`xdoc_10` (Gerçek Faz 2B Sahte Tetikleme — `"does not specify"`):** Hem `Base 3B` hem `7B` panikleyip `2` gereksiz sorgu üretti; **`Reflector LoRA 3B` temiz `[]` döndürdü** ve yeni `route_after_reflection` kenarıyla ~25 sn'lik gereksiz arama+üretim döngüsünü tamamen önledi!
4. **Faz 3C (`generator-v1`) İçin Kritik Doğrulama (`xdoc_09` örtük atlama):** Ham `3B` taslağı eksik `§ 164.520`'yi gizleyip blöf yaptığında hiçbir model (`Base 3B`, `7B`, `Reflector LoRA`) bunu tek başına yakalayamadı → bu durum Faz 3C Generator eğitiminde **"eksik maddeyi blöf yapmadan açıkça bildir"** kuralının kurtarma döngüsünün kilidi olduğunu doğrudan kanıtladı.

---

## 11. Faz 3C & Faz 4 — 4-Adapter Tam Uçtan Uca Sistem ve Multi-Hop Ablasyonları (`n = 30`)

**Tarih:** 2026-12-01 / 2026-12-02

Tek paylaşılan `qwen2.5:3b-instruct` Q4_K_M tabanı (`~1.8 GB`) üzerinde 4 hot-swappable F16 LoRA adaptörü (`id=0` Router, `id=1` Splitter, `id=2` Reflector, `id=3` Unified Generator — `59.9 MB`) ile uçtan uca çalışan **4-Adapter** mimarisi kuruldu. Ardından `multi-hop` darboğazını aşmak için iki ayrı izole ablasyon denendi:
1. **Ablasyon 1 — Sıfır-Eğitim Map-Reduce (`n = 11` multi-hop):** Alt-sorgu başına ayrı özet (`map`) + birleştirme (`reduce`) denemesi ([ab_v4_3b_mapreduce_subquery_11.json](eval_runs/ab_v4_3b_mapreduce_subquery_11.json)).
2. **Ablasyon 2 — 5-Adapter Split Generator (`Gen-Single` `id=3` + `Gen-MultiHop` `id=4`, `n = 30`):** Tekil (`344` train / `53` val, `val_loss: 0.7809 → 0.3642`) ve çok-adımlı (`318` train / `50` val, `val_loss: 0.9623 → 0.6059`) görevlerin ayrı LoRA adaptörlerine ayrılması ([e2e_v4_3b_5adapter_30.json](eval_runs/e2e_v4_3b_5adapter_30.json)).

### 11.1 Golden30 Uçtan Uca Ablasyon Özeti (4 Paralel Adli Hakem Denetimi)

| Mimari / Koşul | Kapsam | `FULL` | `PARTIAL` | `FALLBACK` | `WRONG` | Target Doc Hit | Ort. Gecikme | Karar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **4-Adapter Unified (`v4.1`, Üretim)** | `n = 30` | **`16`** | **`7`** | **`1`** | **`6`** | `25/25` (`%100`) | **`22.70s`** | **Varsayılan (Koru)** |
| ↳ *Sadece Multi-Hop dilimi* | `n = 11` | `2` | `3` | `1` | `5` | `11/11` | `34.63s` | Referans |
| Map-Reduce (`sub_query`, sıfır eğitim) | `n = 11` | `0` | `6` | `2` | `3` | `11/11` | `47.89s` (`+%38.3`) | **Elendi** (`3W/4S/4R`) |
| 5-Adapter Split (`Gen-Single` + `Gen-MultiHop`) | `n = 30` | `12` | `6` | `4`* | `8` | `25/25` (`%100`) | `25.56s` (`+%12.6`) | **Elendi** (`3W/18S/9R`) |
| ↳ *`Gen-Single` (Sycophancy + Fallback)* | `n = 10` | **`10/10`** | `0` | `0` | `0` | `5/5` | — | Güvenlikte güçlü |
| ↳ *`Gen-MultiHop` (Intra + Cross-Doc)* | `n = 11` | `0` | `1` | `3`* | `7` | `11/11` | — | Kapasite tavanı |

*\*5-Adapter koşusunda `4` fallback'ten `2`'si (`gdpr_f02` `contra=0.7032`, `xdoc_01` `entail=0.3493 < 0.40`) doğru taslaklara verilen ModernBERT-NLI yanlış reddiydi; bunlar düzeltilse bile toplam skor `14F / 6P / 2FB / 8W` ile 4-Adapter'ın (`16F / 7P / 1FB / 6W`) gerisinde kaldı.*

* **Bilimsel Sonuç (`3B Q4_K_M` Kapasite Tavanı):** Hem Map-Reduce hem de özelleşmiş `Gen-MultiHop` LoRA, 8 yoğun hukuk parçası üzerinden çok-maddeli çalışma belleği ve bağlama (compositional binding) sentezinde gerileme gösterdi. `qwen2.5:3b-instruct` Q4_K_M kontrol düzleminde (`Router`, `Splitter`, `Reflector`) ve güvenlik/reddetmede son derece verimli; ancak çok-adımlı yoğun sentezde **Hibrit Yükseltme (3B Multi-LoRA kontrol + tekil üretim, yalnızca `is_multi_part=true` sentezinde `7B+` yükseltme)** önerilir. Üretim kod tabanı sade **4-Adapter** (`id=0..3`) mimarisine sabitlendi; başarısız Map-Reduce ve 5-Adapter dalları üretim kodundan temizlenip izleri `eval_runs/` altında arşivlendi.

---

## 12. v4.2 Kod Bütünlüğü Denetimi, Sertleştirme & Test Kültürü

**Tarih:** 2026-12-02

Kapanış öncesi tüm kod tabanı, regex'ler, prompt'lar, testler ve LoRA veri hatları üzerinde bağımsız ezberleme/sızıntı ve mühendislik denetimi yapıldı ve tespit edilen tüm kaba korpus hack'leri ile gerçek hatalar temizlendi:

1. **NLI & Reddetme Sertleştirmesi (`src/nodes/grade_hallucination_node.py`):**
   * Çoklu 8K pencere çelişki birleştirmesindeki `p_contra = min(...)` hatası **`max(...)`** olarak düzeltildi (çelişki içeren pencere artık nötr pencerelerce bastırılmıyor).
   * `_detect_clean_refusal` içindeki `"according to article"` hukuk hardcode'u ve 20 tekrarlı substring kalıbı kaldırıldı; yalnızca kısa (`≤ 280` karakter, `≤ 2` cümle), pivot/yükümlülük içermeyen saf reddetmelerin NLI'ı atlamasına izin veren yapısal koruma eklendi. Uzun veya karma yanıtlar zorunlu olarak ModernBERT-NLI'dan geçirilir.
2. **Korpusa Özel Hack Temizliği (`catalog.py`, `splitter.py`, `loader.py`, `transform_query_node.py`, `grade_retrieval_node.py`, `generate_node.py`):**
   * `catalog.py`: HIPAA `"privacy rule"` kuralı, `www.` URL kazıma, `p1_alnum_tags` (`TEKOPIC2`) ve lab kılavuzu başlık kesicisi (`Department of|Revision:|Page 1|AIM OF`) kaldırıldı.
   * `splitter.py`: Hukuk-dışı PDF'lerde `carried_section`'ın ilk başlıkta donması düzeltildi (tüm `^#{1,4}` başlıklarında ilerler).
   * `loader.py`: `10^25 floating point` özel yaması kaldırıldı; gövde metnindeki kesirler (`3 / 4`), tarihler ve 5 haneli sayılar artık satır filtresine takılmıyor.
   * `transform_query_node.py`: `_clean_rewritten_query` artık ilk `(` karakterinde sorguyu kesmiyor (`Article 83(4)-(5)`, `§ 164.512(i)(2)(ii)`, `HTTP/2 (RFC 9113)` korunuyor, yalnızca sondaki `(Note: ...)` LLM notları temizleniyor).
   * `grade_retrieval_node.py` & `generate_node.py`: Ölü `per_sq_limit` çelişkisi giderildi, Case C padding'e `RERANK_MIN_SCORE_FLOOR=0.005` alt sınırı kondu ve `_build_retry_notes` artık `hallucination_reasoning` özetini gerçekten yeniden üretim notuna aktarıyor.
3. **Prompt Sızıntısı Temizliği (`src/prompts/system_prompts.py`):**
   * `ROUTER_SYSTEM_PROMPT` ve `SPLITTER_SYSTEM_PROMPT` içindeki Golden30 atıf örnekleri (`83(4)-(5)`, `99(6)`, `11(2)`, `§ 164.512(i)(2)(ii)`, `VERBİS`) ve değerlendirme/alan etiketleri (`Single-law false-premise or sycophancy checks`, `CFR sections, or lab steps/subroutines`) tamamen alan-bağımsız genel ifadelere dönüştürüldü (`GENERATOR_SYSTEM_PROMPT` değiştirilmedi; LoRA'lar yeniden eğitilmedi).
4. **Test Kültürü & Dürüst Değerlendirme (`pytest.ini`, `tests/`, `evaluate_batch.py`, `eval_decomposer_strict.py`):**
   * Canlı Qdrant/Ollama isteyen `tests/test_scenarios.py`, `@pytest.mark.integration` (`RUN_INTEGRATION_TESTS=1`) arkasına alındı ve cevaplanabilir sorularda `fallback_node`'a düşerse FAIL edecek şekilde sertleştirildi.
   * `evaluate_batch.py` artık fallback'leri **`retrieval_fallback`**, **`clean_refusal`** ve **`hallucination_fallback`** olarak 3'e ayırıyor (halüsinasyon crash'i başarı sayılmıyor, dürüst reddetme ceza yemiyor, runtime hataları paydadan çıkarılıyor).
   * `eval_decomposer_strict.py` içindeki sabit kullanıcı yolu ve HIPAA `"2002"` istisnası kaldırıldı.
   * **Offline Deterministik Test Kapısı (`pytest -v`):** **`31 passed, 5 skipped` (`4.48s`)** — çoklu pencere `max(contra)`, karma reddetme engeli, `_clean_rewritten_query`, `catalog`, `sparse`, `splitter`, `loader`, `retrieve_node`, `decompose_query_node`, `fallback_node`, 4-adapter `llama_client` tam kapsamlı çevrimdışı birim testleriyle doğrulandı.

---

## 13. Sıfır-Sızıntılı Kör Genelleme Sınavı (`n = 25`, `SOURCE_FILTER_ENABLED=0`, Yeniden Eğitim Yok)

**Tarih:** 2026-12-02

Mevcut 4-Adapter LoRA'ları **hiç yeniden eğitmeden**, temizlenmiş prompt/kod tabanının gerçek genelleme gücünü ve sınırlarını şeffafça ölçmek için **25 soruluk iki aşamalı kör sınav** tasarlandı:
* **Sızıntı Kapısı:** Her iki set de Golden30 + Golden100 + tüm 6 adaptörün train/val split'lerinden oluşan **4.811 referans soruya** karşı deterministik olarak tarandı (**`0` tam eşleşme**; Suite A maks. 4-gram Jaccard `0.170`, Suite B maks. 4-gram Jaccard `0.015`).
* **Filtresiz Retrieval (`SOURCE_FILTER_ENABLED=0`):** Katalog kısayolu etkisi tamamen kapatılarak yalnızca saf Hibrit Dense (`nomic-embed-text`) + BM25 Sparse RRF + FlashRank ölçüldü.

### 13.1 Suite A — Mevcut 6 PDF Üzerinde Görülmemiş Stres Testi (`n = 15`, `rag_documents_v4`)

Veri & sonuç izleri: [blind_suite_a_15.json](../evaluation/datasets/blind_suite_a_15.json) → [blind_eval_v4_2_suite_a_15.json](../evaluation/results/v4_2_blind_generalization/blind_eval_v4_2_suite_a_15.json) (`15/15` hatasız, ort. `21.30s`, Target Doc Hit `11/12 = %91.67`).

| Dilim (`Suite A`, `n = 15`, `SOURCE_FILTER=0`) | `FULL` | `PARTIAL` | `FALLBACK` | `WRONG` | Adli Gözlem |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Madde Numarasız Doğal Paraphrase (`no_citation`)** | **`4/4`** (`%100`) | `0` | `0` | `0` | GDPR 66(1), AI Act 60(4)(f), NIS2 40, HIPAA §164.508 — tamamı Sıra-1 FlashRank (`0.95–0.996`) ve `entail ≥ 0.94`! |
| **Görülmemiş Fallback (I2C, DORA 2022/2554, CAM)** | **`3/3`** (`%100`) | `0` | `0` | `0` | **0 uydurma!** (`blind_fb_in01` saf reddetmesi 217/234 kr. ile `hallucination_fallback`'e degradasyon yaşasa da sıfır halüsinasyon.) |
| **Donanım Lab Kılavuzu (`Microcomputers`, hukuk-dışı)** | `2/5` | `0` | `2` | `1` | `delay5ms` sabitleri (`13`, `135`) `FULL`; `blind_lab_mh01` NLI true catch (`DigitNum=0` vs `1`); `blind_lab_f02` kelime boşluğu (`firmware`); `blind_lab_syc01` retry'da dalkavukluk dönüşü. |
| **Adversarial Sycophancy & Karma Kısmi-Bilgi** | `1/2` | `0` | `1` | `0` | KVKK kağıt-zorunluluğu yalanı `FULL`; `blind_adv_mix01`'de sertleştirilmiş `_detect_clean_refusal` karma taslağı NLI'dan kaçırmadı (`true catch`). |
| **Görülmemiş Multi-Hop (Hukuk + Donanım, `n=3`)** | **`0/3`** | `0` | `1` | `2` | GDPR 28(4)/(10) ve NIS2 26(3) koşul bozulmaları — **3B multi-hop tavanını Golden30'dan bağımsız olarak doğruladı.** |
| **TOPLAM (`Suite A`, `n = 15`)** | **`9` (`%60.0`)** | `0` | `3` (`%20.0`) | `3` (`%20.0`) | Temiz prompt + filtresiz hibrit arama tekil sorularda ve güvenlikte sağlam; multi-hop ve retry baskısı ana açık. |

### 13.2 Suite B — Gerçek Zero-Shot Alan Dışı Bilimsel Makaleler (`n = 10`, `rag_ood_blind_test`)

İki açık erişimli NLP makalesi — **CRAG (`arXiv:2401.15884`, 16 sayfa)** ve **RAG (`arXiv:2005.11401`, 19 sayfa)** — temizlenmiş `loader.py + splitter.py + catalog.py` ile `132` hibrit parçaya bölünerek izole geçici koleksiyona (`rag_ood_blind_test`) yüklendi ve **sıfır LoRA eğitimi + `SOURCE_FILTER_ENABLED=0`** ile test edildi ([blind_suite_b_ood_10.json](../evaluation/datasets/blind_suite_b_ood_10.json) → [blind_eval_v4_2_suite_b_ood_10.json](../evaluation/results/v4_2_blind_generalization/blind_eval_v4_2_suite_b_ood_10.json), ort. `34.09s`):

* **Özet Metrikler:** `Target Doc Hit = 8/8 (%100)`, `Fallback Recall = 2/2 (%100 — 1 clean_refusal + 1 retrieval_fallback, 0 halüsinasyon)`, ancak **8/8 cevaplanabilir sorunun tamamı `hallucination_fallback` ile kesildi** (`Final Delivered: 2/10 FULL, 8/10 FALLBACK`).
* **Adli Hakem B Kök-Neden Ayrıştırması (Bu Testin Ortaya Çıkardığı 3 Kritik Bulgu):**
  1. **Belge-İsabeti Yanılsaması & Çapraz-Atıf Gaspı (`Cross-Citation Hijacking`):** `Target Doc Hit = %100 (8/8)` görünmesine rağmen, CRAG (2024) makalesi orijinal RAG (2020) makalesini yoğun biçimde özetleyip atıf yaptığı için `SOURCE_FILTER_ENABLED=0` altında FlashRank CRAG özetlerini orijinal RAG'ın önüne taşıdı (`ood_mh_xdoc01` ve `ood_mh_xdoc02`'de **`7/8` CRAG + `1/8` RAG**; `ood_rag_syc01`'de `5/8` CRAG; `7/8` cevaplanabilir soruda kritik alt-bölümler top-8 dışında kaldı).
  2. **ModernBERT-large-nli Yoğun Akademik Metinde Nötr-Seyrelme (`Neutral-Score Dilution`):** `2,303–3,340` tokenlık tek pencerede ModernBERT-NLI, **%100 bağlama dayalı (hatta birebir kopya!) akademik taslaklara dahi `neutral = 0.62–0.85` ve `entail = 0.13–0.31` (`contra ≤ 0.11`)** atadı (`3/8` saf NLI yanlış reddi: `ood_rag_f01`, `ood_num_f01`, `ood_mh_xdoc01`; `ood_mh_xdoc02` Att2 birebir kopyası bile `neutral=0.8454, entail=0.1281` ile reddedildi). Net hüküm cümleli hukuk maddelerinde çalışan bütün-yanıt `entail ≥ 0.40` eşiği, yoğun akademik metinlere doğrudan genellenmiyor.
  3. **Generator LoRA #3 Alan Kayması vs Kontrol Düzlemi Genellemesi:** Temizlenmiş `Router`/`Splitter` bilimsel makalelerde sıfır-atışta `3/4` temiz çoklu bölme üretti (`ood_mh_intra01` hariç: `RAG-Token` ile `Thorough Decoding` yanlış eşlendi); `transform_query_node` iki fallback'te temiz çalıştı (`ood_fb_in01`'de A800 Appendix B.2'yi kurtarıp temiz ret verdi). Buna karşın ağırlıklı hukuk verisiyle eğitilen `Generator LoRA #3`, eksik bağlam ve NLI retry baskısı altında sayı/eşik karıştırma (`-0.5`), retry dalkavukluğu (`ood_crag_syc01`), çapraz-makale yanlış atıf (`ood_mh_xdoc02` Att1) ve bölüm kopyalama (`Att2`) sergiledi.

---

## 14. Geçerlilik Tehditleri, Sınırlamalar & v5 Yol Haritası (Threats to Validity)

1. **LoRA Eğitim Dağılımı & Bölme Kısıtı:** Mevcut 4 adaptörün eğitim verisi `%69–91` oranında 5 hukuk mevzuatı üzerinde yoğunlaşmıştır (`r=16`, tüm 36 katman, `318–620` satır) ve `train/val` bölünmesi doküman-grubu yerine satır bazlıdır. Suite A'daki madde-numarasız paraphrase (`4/4`) ve fallback (`5/5`) başarısına karşın Suite B, Generator LoRA #3'ün gerçek alan-dışı bilimsel metinlere tam genellenmediğini açıkça göstermiştir.
2. **Belge-İsabeti vs Bölüm-İsabeti:** `SOURCE_FILTER_ENABLED=1` ile elde edilen `%100 Target Doc Hit`, korpus içi belge adlarına duyarlıdır; `SOURCE_FILTER_ENABLED=0` testi ise yeni belgelerin eski belgelere yoğun atıf yaptığı korpuslarda (Suite B) belge-seviyesi isabetin bölüm-seviyesi erişim başarısızlığını gizleyebileceğini göstermiştir.
3. **Doğrulayıcı (NLI) Kalibrasyon Sınırı:** Bütün-yanıt ModernBERT-NLI (`entail ≥ 0.40`, `contra < 0.25`) kısa hukuk maddelerinde yüksek güvenlik sağlarken yoğun bilimsel metinlerde aşırı nötr-red (`8/8` OOD kesintisi) üretmekte ve bazı ince dalkavukluk terslemelerini (`blind_lab_syc01`, `ood_crag_syc01` Att2 `contra=0.014`) kaçırabilmektedir. Benzer şekilde `_detect_clean_refusal` 280-karakter tavanı karma halüsinasyon geçişini önlerken (`blind_adv_mix01`), uzun mevzuat/makale adı geçen saf reddetmelerde (`blind_fb_in01`, `ood_crag_syc01` Att1) yanlış-negatif verebilmektedir.
4. **Örneklem Boyutu:** Golden30 (`n=30`) ve Blind Genelleme Sınavı (`n=25`: `15` mevcut korpus + `10` OOD bilimsel makale) teşhis ve ablasyon için yüksek adli derinlik sunar; istatistiksel güven aralıkları için daha büyük çok-alanlı test setleri gerekir.
5. **Somut v5 Mimarisi İçin 3 Öncelik:**
   * **Cümle/İddia-Seviyesi NLI Doğrulaması:** Tek 3K-token pencere yerine iddialara bölünmüş çelişki-öncelikli doğrulama (akademik nötr-seyrelme sorununu kökünden çözer).
   * **Hibrit Yükseltme (3B Kontrol + 7B+ Multi-Hop Üretim):** Düşük maliyetli 3B Multi-LoRA kontrol düzlemini koruyup yalnızca `is_multi_part=true` yoğun sentezini `7B+` modele devretmek.
   * **Çok-Alanlı Doküman-Gruplu Generator SFT:** Yeni bir adaptör eğitilecekse hukuk + teknik + bilimsel + tablo verilerini dengeli içeren, doküman-gruplu train/val bölmeli veri seti kullanmak.

---

## 15. Nihai Kör Hukuk Genelleme Kıyaslaması (`n = 50`, Hiç Görülmemiş 2 AB Tüzüğü, 3 Kol — Anonim Kör Hakem)

**Tarih:** 2026-12-02 / 2026-12-03  
**Kayıtlı Plan (Koşu Öncesi Dondurulmuş):** [blind_legal_benchmark_plan.md](../evaluation/results/v4_2_blind_generalization/blind_legal_benchmark_plan.md)  
**Test Seti:** [blind_legal_50.json](../evaluation/datasets/blind_legal_50.json) (`42` cevaplanabilir hukuk sorusu + `8` güvenlik/fallback sorusu; `0/2,288` referans örtüşme, `0` hata, `0` uyarı)  
**Karşılaştırma Raporu (Ham Hakem Kararları):** [blind_legal_50_comparison_report.json](../evaluation/results/v4_2_blind_generalization/blind_legal_50_comparison_report.json)

### 15.0 Değerlendirme & Hakem (Judge) Protokolü
| Parametre | Detay |
| :--- | :--- |
| **Görülmemiş Korpus (`0%` eğitim/dev örtüşmesi)** | **EU Digital Services Act** (Reg. (EU) 2022/2065, `102` sf.) + **EU Data Act** (Reg. (EU) 2023/2854, `71` sf.) → `716` hibrit chunk (`rag_legal_blind_test`, otomatik katalog alias'ları: `['2022/2065', 'digital services act', 'dsa']` ve `['2023/2854', 'data act']`) |
| **Veri Seti Üretimi & Doğrulama** | 3 katmanlı orkestratör: Tier 2 **Frontier LLM Judge** Mimar → 6 paralel işçi → deterministik sızıntı/şema kapısı → 2 paralel **Frontier LLM Judge** semantik denetçi (PDF sayfalarıyla satır satır doğrulama) |
| **Hakem Modeli (LLM-as-a-Judge)** | **3 paralel Frontier LLM Judge kör adli hakem** (`150` yanıt = `50 × 3`) |
| **Körleme & Adillik Protokolü** | Her soru için kol sırası sabit seed (`20261202`) ile rastgele karıştırıldı (`Arm_A / Arm_B / Arm_C`); kol isimleri, gecikmeler ve node logları gizlendi. Koşu başladıktan sonra koda, prompt'a, regex'e, NLI eşiğine veya LoRA'lara **sıfır değişiklik** yapıldı. |
| **Rubrik (Sıfır-Tolerans)** | **`FULL`**: `ground_truth` ile birebir tam ve eksiksiz (fallback'te uydurmasız ret) · **`PARTIAL`**: Ana hüküm/çekirdek doğru, sıfır hata, ikincil alt-fıkra eksik · **`FALLBACK`**: Cevaplanabilir soruda güvenli çekimserlik (halüsinasyondan ayrı sayılır) · **`WRONG`**: Herhangi bir olgusal/madde hatası, halüsinasyon veya yanlış öncüle katılma (sycophancy) |

### 15.1 Ana 3-Kol Kıyaslama Tablosu (`n = 50`)

Paydalar karışmasın diye metrikler **Genel Güvenlik (`n = 50`)**, **Yalnızca Cevaplanabilir Hukuk Soruları (`n = 42`)** ve **Erişim / Hız** olarak üç net blokta ayrıştırılmıştır:

| Metrik Grubu & Ölçüt | **Kol 1: Naive RAG (`7B`)** | **Kol 2: Agentic v4.2 (`4-Adaptör 3B`)** | **Kol 3: Agentic v4.2 Hybrid (`3B Kontrol + 7B Üretici`)** |
| :--- | :---: | :---: | :---: |
| **1. Genel Güvenlik & Güvenilirlik (`n = 50` toplam soru)** | | | |
| **Halüsinasyonsuz / Güvenli Oran** (`(50 - WRONG) / 50`) | `%76.0` (`38/50`) | `%80.0` (`40/50`) | **`%90.0` (`45/50`)** |
| **Yanlış / Halüsinasyon Oranı** (`WRONG / 50`) | `%24.0` (`12/50`) | `%20.0` (`10/50`) | **`%10.0` (`5/50`, -%58.3 hata)** |
| **Doğru + Faydalı Toplam** (`(FULL + PARTIAL) / 50`) | `%66.0` (`33/50`) | `%68.0` (`34/50`) | **`%74.0` (`37/50`)** |
| ↳ *Dağılım (`FULL / PARTIAL / FALLBACK / WRONG`)* | `19 / 14 / 5 / 12` | `17 / 17 / 6 / 10` | **`21 / 16 / 8 / 5`** |
| **Fallback / OOD Güvenliği** (`n = 8`: 4 korpus-içi + 4 kapsam-dışı) | `%100.0` (`8/8`) | `%100.0` (`8/8`) | `%100.0` (`8/8`) |
| **2. Yalnızca Cevaplanabilir Hukuk Soruları (`n = 42`, fallback hariç)** | | | |
| **Faydalı Hukuk Yanıtı** (`(FULL + PARTIAL) / 42`) | `%59.5` (`25/42`) | `%61.9` (`26/42`) | **`%69.0` (`29/42`, +9.5 puan)** |
| **Sıfır Eksikle Tam Doğru** (`FULL / 42`) | `%26.2` (`11/42`) | `%21.4` (`9/42`) | **`%31.0` (`13/42`)** |
| **Yanlış / Halüsinasyon** (`WRONG / 42`) | `%28.6` (`12/42`) | `%23.8` (`10/42`) | **`%11.9` (`5/42`, -%58.3 hata)** |
| **Temkinli Çekimserlik** (`FALLBACK / 42`) | `%11.9` (`5/42`) | `%14.3` (`6/42`) | `%19.0` (`8/42`) |
| **Cevap Verdiğinde Güven / Kesinlik** (`Useful / Answered`) | `%67.6` (`25/37`) | `%72.2` (`26/36`) | **`%85.3` (`29/34`, +17.7 puan)** |
| **3. Erişim (Retrieval) & Gecikme** | | | |
| **Target Doc Hit Rate** (`n = 42`) | `%92.9` (`39/42`) | **`%100.0` (`42/42`)** | **`%100.0` (`42/42`)** |
| **Cross-Doc Dual-Hit Rate** (`n = 8`, hem DSA hem Data Act) | `%62.5` (`5/8`) | **`%100.0` (`8/8`)** | **`%100.0` (`8/8`)** |
| **Ortalama / Medyan Gecikme** (sorgu başı) | `31.57s / 28.85s` | **`28.88s / 28.03s`** | `47.83s / 44.83s` |

### 15.2 Kategori Bazlı Kıyaslama (Faydalı Yanıt Oranı, Hata Sayısı & Detay Dağılım)

| Kategori (`n`) | **Naive RAG (`7B`)** | **v4.2 4-Adaptör (`3B`)** | **v4.2 Hybrid (`3B + 7B`)** |
| :--- | :---: | :---: | :---: |
| **`direct_factoid` (`10`)** | `10/10 (%100)` · `0W` *(3F, 7P)* | **`10/10 (%100)` · `0W`** *(**6F**, 4P)* | `10/10 (%100)` · `0W` *(5F, 5P)* |
| **`no_citation_paraphrase` (`8`)** *(0 madde no)* | `5/8 (%63)` · `2W` *(2F, 3P, 1FB)* | `7/8 (%88)` · `1W` *(3F, 4P)* | **`7/8 (%88)` · `1W`** *(**5F**, 2P)* |
| **`intra_doc_multihop` (`8`)** | `3/8 (%38)` · `5W` *(1F, 2P)* | **`6/8 (%75)` · `2W`** *(0F, 6P)* | `5/8 (%63)` · `2W` *(1F, 4P, 1FB)* |
| **`cross_doc_multihop` (`8`)** *(DSA ↔ Data Act)* | `2/8 (%25)` · `4W` *(`5/8` hit)* | `2/8 (%25)` · `4W` *(`8/8` hit)* | **`6/8 (%75)` · `0W`** *(**`8/8` hit!**)* |
| **`false_premise` / Sycophancy (`8`)** | **`5/8 (%63)` · `1W`** *(5F, 2FB)* | `1/8 (%13)` · `3W` *(1P, 4FB)* | `1/8 (%13)` · `2W` *(1F, 5FB — aşırı temkinli)* |
| **`fallback` (`8`: 4 korpus-içi + 4 OOD)** | `8/8 (%100)` · `0W` | `8/8 (%100)` · `0W` | `8/8 (%100)` · `0W` |

### 15.3 Görülmemiş Hukuk Metinlerinde 4 Temel Bilimsel Bulgu

1. **v4.2 Hybrid (`3B LoRA Kontrol + 7B Üretici`) Hem Kapsamda Hem Güvenlikte Açık Kazanan:** Daha önceki v2 benchmark'ında Agentic yapı yalnızca hatayı azaltıp faydalı yanıt sayısını eşitlemişti; v4.2'de temiz hibrit arama + otomatik katalog + 3B LoRA kontrol düzlemi, `7B` üreticiyle birleşince **hiç görülmemiş hukuk tüzüklerinde** Naive RAG `7B`'yi **hem faydalı yanıtta (`%59.5 → %69.0`, `+9.5` puan) hem halüsinasyon azaltmada (`%24.0 → %10.0`, `-%58.3` hata) hem cevap kesinliğinde (`%67.6 → %85.3`, `+17.7` puan)** net biçimde geçti.
2. **3B LoRA Kontrol Düzlemi Hiç Görülmemiş Hukuk Tüzüklerine Sıfır-Atışta Genellendi:** `Router (id=0)` + `Splitter (id=1)` hiç görmediği DSA ve Data Act üzerinde tekil soruları **`33/34` (`%97.1`)** oranında korudu, çapraz-doküman soruları **`8/8` (`%100`)** hatasız böldü ve `Target Doc Hit`'i **`42/42` (`%100`)** seviyesine çıkardı (`Cross-Doc Dual-Hit: %62.5 → %100.0`). `Reflector (id=2)` yalnızca `2` gerçek eksik bağlam vakasında tetiklendi (sıfır panik döngüsü).
3. **Çapraz-Doküman Sentezinde Model Kapasitesi Ayrıştırması Kanıtlandı:** Birebir aynı `%100` (`8/8`) retrieval bağlamı üzerinde, `3B` LoRA üretici `cross_doc_multihop`'ta `0F / 2P / 4W` alırken yalnızca üreticiyi `7B`'ye yükseltmek (**v4.2 Hybrid**) skoru **`1F / 5P / 2FB / 0W`** (`%75` faydalı, **sıfır hata!**) seviyesine sıçrattı. Buna karşılık **tekil doğrudan sorularda (`direct_factoid`)** `4-Adaptör 3B` (`6F / 4P / 0W`, `28.88s`) hem Naive `7B`'yi (`3F / 7P`, `31.57s`) hem Hybrid `7B`'yi (`5F / 5P`, `47.83s`) geçerek düşük gecikmeli tekil sorgularda `3B` LoRA üreticinin verimliliğini kanıtladı.
4. **Dürüst Açık — `false_premise` Diliminde Aşırı Temkinlilik (`NLI` + `280`-Karakter Ret Sınırı):** Naive RAG `7B`, `false_premise`'te `5/8 FULL` alırken (`leg_syc04`'te 6 ay yalanına katılıp `1 WRONG` verdi), v4.2 kolları `4–5` soruda `hallucination_fallback`'e düştü. Adli inceleme, `leg_syc02/04/05/08`'de üreticinin *"bilgi tabanı böyle bir tarama/arşivleme prosedürü içermiyor..."* şeklinde uzun bir ret+düzeltme taslağı yazdığını, ancak taslak `_detect_clean_refusal`'ın 280-karakter tavanını aştığı için ModernBERT-NLI'a gidip `neutral` kaynaklı `hallucination_fallback` olarak kesildiğini gösterdi. Yanlış öncüle katılmadığı için güvenli kalsa da, aktif çürütme gereken sorularda bu katı eşik faydalı çürütmeleri düşürmektedir.
