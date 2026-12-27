# Deneyimsel Hafızalı RAG: final sistem

Projenin tamamı bu klasörde. Klasör tek başına çalışır; deposunun geri kalanına (deneyler, sunumlar) ihtiyaç duymaz.

Sistem, küçük bir modelin (gemma-3-4b-it) Türkçe GSM8K'deki doğruluğunu, kendi hatalarından yazılmış
ipuçlarıyla artırır. Yöntem seçilirken kullanılan dev kümesinde: %63,7 → %69,3.

## Kurulum

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                      # anahtarları doldur
```

Bütün önbellekler ve indirmeler `system/.cache` içinde kalır. Embedding modeli (BGE-M3) orada yoksa ilk
çalıştırmada indirilir (yaklaşık 2 GB).

## Çalıştırma

Komutlar bu klasörün içinden çalıştırılır:

```
python run.py build-db                    # ChromaDB'yi data/hints.jsonl'den kurar (271 kayıt)
python run.py answer train-02288          # bütün sistem, tek soru (id ya da tırnak içinde soru metni)
python run.py learn train-02280           # learning phase, tek soru (kayıtlı hafıza değişmez)
python run.py learn-all --limit 1000      # learning phase, bütün sorular sırayla → results/learning/ (learn.py)
python run.py evaluate base|system|report # test kümesinde son ölçüm (evaluate.py)
python demo.py --help                     # her parçayı okunur çıktıyla gösterme (KOD_HARITASI.md)
python -m pytest tests                    # 75 test (model çağrısı yok)
```

## Akış ve dosyalar

```
LEARNING PHASE (bir kez; doğru cevaplar biliniyor)
  çözücü soruyu ipucusuz çözer                        solve.py      solve()
  program cevabı kontrol eder                         solve.py      is_correct()   (answers.py)
  yanlışsa küratör tek bir ipucu yazar                curator.py    write_hint()
  güvenilirlik kontrolü: boş / ret / birleştir / ekle memory.py     reliability_gate()
  → data/hints.jsonl (271 ipucu) → ChromaDB           memory.py     build_collection()

SOLVING PHASE (her yeni soru; hafıza donmuş, küratör yok)   pipeline.py answer()
  1. çözücü ipucusuz çözer → ilk cevap                solve.py      solve()
  2. "emin mi?" kapısı: 4 tekrar, en az 3'ü farklıysa gate.py       check(), decide()
     emin değil; eminse ilk cevap döner
  3. çözücü soruyu tek cümleyle tarif eder            retrieve.py   describe()
     ChromaDB'den en yakın 10 ipucu                   retrieve.py   search()
  4. karar modeli 1 ipucu seçer                       selection.py  choose()
  5. çözücü o ipucuyla yeniden çözer → nihai cevap    solve.py      solve(hint=...)
```

| Dosya / klasör | İçerik |
|---|---|
| `config.py` | Bütün ayarlar: modeller, yollar, sayılar; `.env`'i okur |
| `answers.py` | Çözücünün çıktısından sayısal cevabı okur (`Cevap:` satırı) |
| `embedding.py` | BGE-M3: metin → 1.024 sayı |
| `database.py` | ChromaDB'yi açar (`db/`) |
| `curator.py` | Küratörün prompt'u, çağrısı ve JSON çıktısının okunması |
| `memory.py` | Güvenilirlik kontrolü, hint dosyası, ChromaDB kayıtları (ekle / güncelle / sil) |
| `solve.py` | Tek çözücü çağrısı; hint'in prompt'a konması (`build_context`) |
| `retrieve.py` | Tarif ve ChromaDB araması (**veritabanından modele**: `search()`) |
| `selection.py` | Karar modelinin seçimi |
| `gate.py` | "Emin mi?" kapısı |
| `pipeline.py` | Bütün akış: `answer(soru)` |
| `learn.py` | Learning phase'in tamamı: hafıza havuzundaki soruları sırayla dolaşır (çöz, küratör, kontrol) |
| `evaluate.py` | Test kümesinde son ölçüm: base ve bütün akış |
| `demo.py` | Her parçayı terminalden okunur çıktıyla çalıştırma (bkz. `KOD_HARITASI.md`) |
| `run.py`, `__main__.py` | Komut satırı (`python run.py ...`) |
| `prompts/` | Bütün prompt'lar (düz metin) |
| `data/hints.jsonl` | 271 final ipucu |
| `data/questions/` | Soru grupları: memory_pool 6.100 (öğrenme), test 1.172 (son ölçüm); dondurulmuş, sha256 `manifest.json`'da |
| `db/` | ChromaDB dosyaları (git'e girmez; `build-db` ile yeniden kurulur) |
| `results/` | Son ölçümün çıktıları (`results/test/`) |
| `figures/` | Grafikler; `sistem_mimarisi.png`: sistemin akış şekli |
| `tests/` | Testler |
| `KOD_HARITASI.md` | Hangi iş hangi dosyada, hangi komutla gösterilir |
| `.env.example` | Gerekli anahtarlar: HF_TOKEN, ANTHROPIC_API_KEY, TYPESAFE_API_KEY |
