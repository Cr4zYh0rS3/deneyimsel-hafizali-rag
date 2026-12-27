# Kod haritası: hangi iş nerede?

Projenin tamamı bu klasörde (`system/`); her iş ayrı ve kısa bir dosyada. Her parçayı `demo.py` ile tek başına
çalıştırıp çıktısını gösterebilirsin. Her terminalde önce:

```
cd system                        # bu klasör
source ../.venv/bin/activate     # projenin Python ortamı (kurulum: README.md)
```

Anahtarlar `.env`'den okunur; önbellekler `.cache/` içinde kalır (bkz. `README.md`).

## 1. Final akış ve dosyaları

```
LEARNING PHASE (bir kez; memory pool, doğru cevaplar biliniyor)          memory.py
  solver soruyu hint'siz çözer                       solve.solve()
  program cevabı kontrol eder                        solve.is_correct()
  yanlışsa curator hint yazar (Claude Haiku)         curator.write_hint()
  reliability gate: empty / reject / merge / add     memory.reliability_gate()
  → data/hints.jsonl (271 hint)
  bütün sorular için döngü (havuz sırasıyla)        learn.py: learn_all()   python run.py learn-all
  → ChromaDB koleksiyonu final_hints                 memory.build_collection()

SOLVING PHASE (her yeni soru; memory donmuş, curator yok)               pipeline.py: answer()
  1. solver hint'siz çözer → cevap A                 solve.solve()
  2. "emin mi?" kapısı: 4 tekrar, ≥3'ü farklıysa     gate.check()
     emin değil; eminse A döner
  3. solver soruyu tek cümleyle tarif eder           retrieve.describe()
     ChromaDB'den en yakın 10 hint                   retrieve.search()
  4. decision model 1 hint seçer                     selection.choose()
  5. solver o hint'le yeniden çözer → cevap B        solve.solve(hint=...)

FINAL EVALUATION (test kümesi, 1.172 soru, bir kez)                     evaluate.py
  base: her soru, solver tek başına                  python run.py evaluate base
  system: bütün akış, base cevapları 1. adım olarak  python run.py evaluate system
  sonuç: doğruluk, düzelen / bozulan, McNemar p      python run.py evaluate report
```

## 2. Hangi iş nerede?

| İş | Dosya ve fonksiyon | Çalıştırma |
|---|---|---|
| Bütün ayarlar (modeller, yollar, sayılar) | `config.py` | – |
| Sorular (veri seti) | `data/questions/memory_pool.jsonl` (öğrenme), `data/questions/test.jsonl` (son ölçüm) | `python demo.py solve train-02288` |
| Solver'ın prompt'u | `prompts/solver_system_v1.txt`, `prompts/solver_user_v1.txt`; mesajları kuran: `solve.py` → `messages()` | `python demo.py solve <soru>` |
| Solver'ı çağırma | `solve.py` → `solve()`, `ask()` | `python demo.py solve <soru>` |
| Cevabı okuma (answer extractor) | `answers.py` → `extract_answer()` | – |
| Curator'ın hint yazması | `curator.py` → `write_hint()`, `build_prompt()`, `parse()`; prompt: `prompts/curator_error_aware_v2.txt` | `python demo.py learn train-02280` |
| Sızıntı kontrolü ve reliability gate | `memory.py` → `reliability_gate()`, `leak_flags()` | `python demo.py learn <soru>` |
| 271 hint'in kendisi | `data/hints.jsonl` | `python demo.py hints`, `python demo.py hint e01-0005` |
| Embedding (metin → 1.024 sayı) | `embedding.py` → `load_model()`, `embed()` | – |
| Veritabanına yazma, güncelleme, silme | `memory.py` → `build_collection()`, `add_hints()`, `update_hint()`, `delete_hint()` | `python demo.py build-db` |
| Veritabanının içi | `db/` (ChromaDB dosyaları); açan: `database.py` | `python demo.py db` |
| **Veritabanından hint getirme** | `retrieve.py` → `search()` (ChromaDB `query`) ve `describe()` | `python demo.py retrieve <soru>` |
| Hint'in solver'ın prompt'una konması | `solve.py` → `build_context()`; şablon: `prompts/context_hints_v1.txt` | `python demo.py solve <soru> --hint e01-0005` |
| Decision model'in seçimi | `selection.py` → `choose()`, `ask_decision_model()`; talimat: `prompts/decision_instruction_v1.txt` | `python demo.py select <soru>` |
| "Emin mi?" kapısı | `gate.py` → `check()`, `decide()` | `python demo.py gate <soru>` |
| Bütün akış | `pipeline.py` → `answer()` | `python demo.py run <soru>` |
| Öğrenme aşamasının tamamı (bütün sorular) | `learn.py` → `learn_all()`, `step_solve()`, `step_curator()`, `step_gate()`; sonuçlar `results/learning/` | `python run.py learn-all --limit 1000` |
| Test kümesinde son ölçüm | `evaluate.py` → `run_base()`, `run_system()`, `report()`; sonuçlar `results/test/` | `python run.py evaluate report` |
| Testler | `tests/` | `python -m pytest tests` |

`<soru>`: memory pool'dan bir soru id'si (ör. `train-02288`) veya tırnak içinde soru metni. Test soruları kilitli;
demo bunları kabul etmez (son ölçüm için).

## 3. Hocanın sorabileceği sorular

**"Veritabanından modele hint'i getiren kodu göster."**
`retrieve.py`, `search()` fonksiyonu. Tarif `embed()` ile vektöre çevriliyor, `collection().query(...)` ile
ChromaDB'den en yakın 10 kayıt alınıyor. Kayıtların metni (`documents`) hint'in kendisi. Seçilen hint
`solve.py` → `build_context()` ile prompt'a konuyor.
Çalıştır: `python demo.py retrieve train-02288` ve `python demo.py solve train-02288 --hint e01-0183`.

**"Bir hint göster."**
`python demo.py hint e01-0005`. Üç parçası, kaynak sorusu, curator'ın teşhisi ve veritabanındaki kaydı görünür.

**"Veritabanında ne var?"**
`python demo.py db`. Koleksiyon ve örnek bir kayıt görünür: id, document (hint metni), metadata, vektörün ilk sayıları.

**"Hint nasıl üretiliyor?"**
`python demo.py learn train-02280`. Solver'ın çözümü, curator'ın çıktısı ve gate kararı görünür. Kayıtlı memory değişmez.

**"Sistem bir soruyu baştan sona nasıl çözüyor?"**
`python demo.py run train-02288`. Beş adımın hepsi sırayla görünür.

## 4. Örnek çıktılar (gerçek)

`python demo.py db` (kısaltılmış):
```
  koleksiyon final_hints: 271 kayıt  ← final sistemin koleksiyonu
  id: e01-0000
  document (solver'ın okuduğu metin): Sabit iş, birden çok işçi ve süre içeren problemler. — İşçi sayısı ×
    süre çarpımını sabit tut; iş miktarına göre orantıla. — Dikkat: Grup süresini tek kişinin süresi sanma; ...
  metadata: {'destek': 1, 'guven': 'yüksek', 'konu': 'iş-işçi, ters-oran, oran', 'kaynak': 'train-03279', 'sema': ...}
  embedding (arama anahtarı): 1024 sayı → [-0.0256, +0.0226, -0.0747, +0.0279, -0.0166, ...]
```

`python demo.py run train-02288` (kısaltılmış; 2026-12-24):
```
  soru: Brittany, Alex ve Jamy 600 bilyeyi aralarında 3:5:7 oranında paylaşmaktadır. Brittany bilyelerinin
    yarısını Alex'e verirse, Alex'in sahip olduğu toplam bilye sayısı kaçtır?   (doğru cevap: 260)
  cevap A: 200.0  ✗ yanlış
  4 tekrar (temperature 0.7): 260.0, 260.0, 520.0, 253.85
  ilk cevaptan farklı olan: 4 / 4   (eşik: en az 3)
  karar: EMİN DEĞİL → hint ile yeniden çözülecek
  tarif: Bu, oran ve bölüm problemlerinden bir örnektir; verilen oranlar arasında bir dağılım vardır ...
   7. e01-0183  benzerlik 0.752: Toplam ile parçalar arasında oran verilen problemler.
  e01-0183  0.805  ████████████████████████████████   ← seçilen   (ChromaDB'de 7. sıradaydı)
  cevap B: 260.0  ✓ doğru
```

Not: solver her çalıştırmada birebir aynı metni üretmeyebilir; tekrar sayıları ve bazen cevaplar değişebilir.

## 5. Klasör düzeni

```
config.py ... pipeline.py   her iş ayrı dosyada (yukarıdaki tablo)
learn.py                    öğrenme aşamasının tamamı (bütün havuz soruları)
evaluate.py                 test kümesinde son ölçüm
demo.py                     her parçayı terminalden okunur çıktıyla çalıştırma
run.py, __main__.py         komut satırı: python run.py build-db | answer | learn | evaluate
prompts/                    bütün prompt'lar (düz metin)
data/                       hints.jsonl (271 hint) ve questions/ (soru grupları)
db/                         vektör veritabanı (git'e girmez; python demo.py build-db ile yeniden kurulur)
results/                    son ölçümün çıktıları (results/test/)
figures/                    grafikler; sistem_mimarisi.png: sistemin akış şekli
tests/                      testler
README.md                   kurulum ve çalıştırma
```
