"""Run any part of the final system from the terminal and see its real output. From inside system/:

    python demo.py db                              # what is in the vector database (ChromaDB)
    python demo.py build-db                        # (re)build the final collection from data/hints.jsonl
    python demo.py hints [--n 10]                  # list hints (id + "ne zaman geçerli")
    python demo.py hint e01-0005                   # one hint: its parts, where it came from, its database record
    python demo.py learn train-02280               # LEARNING PHASE for one memory-pool question
    python demo.py solve <soru> [--hint e01-0005]  # one solver call (the exact prompt and the full solution)
    python demo.py retrieve <soru>                 # the solver's description + the 10 hints ChromaDB returns
    python demo.py select <soru>                   # + the decision model's probabilities for the 10 hints
    python demo.py gate <soru>                     # the "emin mi?" gate: first answer + 4 more, sure or not
    python demo.py run <soru>                      # SOLVING PHASE: the whole system, step by step

<soru> is either a question id from the memory pool (e.g. train-02288) or the question text in quotes.
The test questions are locked and cannot be used here (they are for the final evaluation).
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # the folder that contains system/

from system import config  # noqa: E402

W = 100


def line(title: str = "") -> None:
    print(f"\n{'─' * 3} {title} {'─' * max(3, W - len(title) - 5)}" if title else "─" * W)


def show(label: str, text, indent: int = 2) -> None:
    text = str(text)
    first, *rest = textwrap.wrap(f"{label}: {text}" if label else text, W - indent) or [""]
    print(" " * indent + first)
    for r in rest:
        print(" " * (indent + 2) + r)


def block(text: str, indent: int = 4, last: int | None = None) -> None:
    lines = text.strip().splitlines()
    if last and len(lines) > last:
        print(" " * indent + f"... ({len(lines) - last} satır atlandı)")
        lines = lines[-last:]
    for ln in lines:
        for part in textwrap.wrap(ln, W - indent) or [""]:
            print(" " * indent + part)


def find_question(arg: str) -> dict:
    """An id from the memory pool → the dataset row; any other text → a question without a known answer."""
    for split in ("memory_pool",):
        for row in map(json.loads, (config.SPLITS / f"{split}.jsonl").open(encoding="utf-8")):
            if row["id"] == arg:
                return {**row, "split": split}
    for split in ("test",):
        if any(json.loads(l)["id"] == arg for l in (config.SPLITS / f"{split}.jsonl").open(encoding="utf-8")):
            sys.exit(f"{arg} is in the locked {split} set; use a memory-pool question.")
    if arg.startswith(("train-", "test-")):
        sys.exit(f"No question {arg!r} in the memory pool.")
    return {"id": None, "question_tr": arg, "gold": None, "split": "yazılan soru"}


def show_question(q: dict) -> None:
    line("SORU")
    show("id", f"{q['id'] or '-'} ({q['split']})")
    show("soru", q["question_tr"])
    if q["gold"] is not None:
        show("doğru cevap", f"{q['gold']:g}")


def verdict(answer, gold) -> str:
    if gold is None:
        return ""
    return "  ✓ doğru" if answer is not None and abs(answer - gold) < 1e-6 else "  ✗ yanlış"


# ---------------------------------------------------------------------------------------------------- commands

def cmd_db(args) -> None:
    from system.database import DB_PATH, open_db
    from system.memory import collection
    client = open_db()
    line("VEKTÖR VERİTABANI (ChromaDB)")
    show("klasör", DB_PATH)
    for c in client.list_collections():
        mark = "  ← final sistemin koleksiyonu" if c.name == config.COLLECTION else ""
        show(f"koleksiyon {c.name}", f"{c.count()} kayıt{mark}")
    col = collection()
    r = col.get(limit=1, include=["documents", "metadatas", "embeddings"])
    line(f"ÖRNEK KAYIT ({config.COLLECTION})")
    show("id", r["ids"][0])
    show("document (solver'ın okuduğu metin)", r["documents"][0])
    show("metadata", r["metadatas"][0])
    v = r["embeddings"][0]
    show("embedding (arama anahtarı)", f"{len(v)} sayı → [{', '.join(f'{x:+.4f}' for x in v[:5])}, ...]  "
                                      f"(\"ne zaman geçerli\" cümlesinin vektörü)")


def cmd_build_db(args) -> None:
    from system.memory import build_collection
    line("VERİTABANI KURULUYOR")
    show("kaynak", f"{config.MEMORY_FILE.relative_to(config.ROOT)} (learning phase'in çıktısı)")
    show("vektör", "her hint'in \"ne zaman geçerli\" cümlesi → BGE-M3 → 1,024 sayı")
    n = build_collection()
    show("sonuç", f"koleksiyon {config.COLLECTION}: {n} kayıt yazıldı")


def cmd_hints(args) -> None:
    from system.memory import load_hints
    hints = load_hints()
    line(f"MEMORY: {len(hints)} hint ({config.MEMORY_FILE.relative_to(config.ROOT)})")
    for h in hints[: args.n]:
        show(h["id"], h["sema"])
    if args.n < len(hints):
        print(f"  ... ({len(hints) - args.n} hint daha; hepsi için --n {len(hints)})")


def cmd_hint(args) -> None:
    from system.memory import collection, load_hints
    hints = {h["id"]: h for h in load_hints()}
    if args.id not in hints:
        sys.exit(f"No hint {args.id!r}. Try: python demo.py hints")
    h = hints[args.id]
    pool = {r["id"]: r for r in map(json.loads, (config.SPLITS / "memory_pool.jsonl").open(encoding="utf-8"))}
    line(f"HINT {h['id']}")
    show("ne zaman geçerli (sema)", h["sema"])
    show("ne yapmalı (ipucu)", h["ipucu"])
    show("neye dikkat (dikkat)", h["dikkat"])
    show("konu etiketleri", ", ".join(h["konu"]))
    line("NEREDEN GELDİ (learning phase)")
    show("kaynak soru", f"{h['source']}: {pool[h['source']]['question_tr']}")
    show("curator'ın teşhisi (hata)", h.get("hata") or "-")
    show("destek (kaç yanlış denemeden)", h["support"])
    r = collection().get(ids=[h["id"]], include=["documents", "embeddings"])
    v = r["embeddings"][0]
    line("VERİTABANINDAKİ KAYDI")
    show("document", r["documents"][0])
    show("embedding", f"{len(v)} sayı → [{', '.join(f'{x:+.4f}' for x in v[:5])}, ...]")


def cmd_learn(args) -> None:
    from system.memory import learn_one
    q = find_question(args.question)
    if q["split"] != "memory_pool":
        sys.exit("The learning phase uses memory-pool questions only (e.g. train-02280).")
    show_question(q)
    t = learn_one(q)
    line("1. SOLVER HİNT'SİZ ÇÖZÜYOR")
    block(t["attempt"]["solution"], last=args.last)
    show("cevap", f"{t['attempt']['answer']}{verdict(t['attempt']['answer'], q['gold'])}")
    if t["correct"]:
        line("SONUÇ")
        show("", "Solver doğru çözdü: öğrenilecek bir hata yok, curator çalışmaz.")
        return
    h = t["hint"]
    line("2. CURATOR HİNT YAZIYOR (Claude Haiku)")
    for k, label in (("karar", "karar"), ("hata", "teşhis (hata)"), ("sema", "ne zaman geçerli"),
                     ("ipucu", "ne yapmalı"), ("dikkat", "neye dikkat"), ("guven", "güven")):
        show(label, h.get(k, "-"))
    line("3. RELIABILITY GATE")
    show("karar", json.dumps(t["gate"], ensure_ascii=False))
    print("\n  (Gösterim amaçlı: kayıtlı memory değiştirilmedi.)")


def cmd_solve(args) -> None:
    from system.memory import load_hints
    from system.solve import solve
    q = find_question(args.question)
    show_question(q)
    hint = None
    if args.hint:
        hint = {h["id"]: h for h in load_hints()}[args.hint]["text"]
    r = solve(q["question_tr"], hint=hint)
    line("SOLVER'A GİDEN PROMPT (user kısmı)")
    block(r["prompt"])
    line("SOLVER'IN ÇÖZÜMÜ")
    block(r["solution"], last=args.last)
    line("CEVAP (answer extractor)")
    show("cevap", f"{r['answer']}{verdict(r['answer'], q['gold'])}   (bulunduğu yer: {r['found_by']})")


def print_retrieval(r: dict) -> None:
    line("1. SOLVER SORUYU TARİF EDİYOR")
    show("tarif", r["description"])
    line(f"2. CHROMADB'DEN GELEN {len(r['candidates'])} HİNT (tarif ile \"ne zaman geçerli\" vektörleri)")
    for i, c in enumerate(r["candidates"], 1):
        show(f"{i:2}. {c['id']}  benzerlik {c['similarity']:.3f}", c["sema"])


def cmd_retrieve(args) -> None:
    from system.retrieve import candidates
    q = find_question(args.question)
    show_question(q)
    print_retrieval(candidates(q["question_tr"]))


def print_selection(s: dict) -> None:
    line("3. DECISION MODEL SEÇİYOR (iki sırayla sorulup ortalandı)")
    for i, (cid, p) in enumerate(s["probabilities"].items(), 1):
        bar = "█" * round(p * 40)
        print(f"  {cid}  {p:5.3f}  {bar}{'   ← seçilen' if cid == s['best'] else ''}")
    print(f"  hiçbiri    {s['p_none']:5.3f}")
    show("seçilen hint", s["best_hint"])


def cmd_select(args) -> None:
    from system.retrieve import candidates
    from system.selection import choose
    q = find_question(args.question)
    show_question(q)
    r = candidates(q["question_tr"])
    print_retrieval(r)
    print_selection(choose(q["question_tr"], r["candidates"]))


def print_gate(g: dict, gold) -> None:
    line("“EMİN Mİ?” KAPISI")
    show("ilk cevap (hint'siz)", f"{g['first_answer']}{verdict(g['first_answer'], gold)}")
    show(f"{config.GATE_SAMPLES} tekrar (temperature {config.GATE_TEMPERATURE})", ", ".join(str(s) for s in g["samples"]))
    show("ilk cevaptan farklı olan", f"{g['different']} / {config.GATE_SAMPLES}   (eşik: en az {config.GATE_MIN_DIFFERENT})")
    show("karar", "EMİN → hint verilmez" if g["sure"] else "EMİN DEĞİL → hint ile yeniden çözülecek")


def cmd_gate(args) -> None:
    from system.gate import check
    from system.solve import solve
    q = find_question(args.question)
    show_question(q)
    first = solve(q["question_tr"])
    print_gate(check(q["question_tr"], first["answer"]), q["gold"])


def cmd_run(args) -> None:
    from system.pipeline import answer
    q = find_question(args.question)
    show_question(q)
    t = answer(q["question_tr"])
    line("ADIM 1: SOLVER HİNT'SİZ ÇÖZÜYOR")
    block(t["first"]["solution"], last=args.last)
    show("cevap A", f"{t['first']['answer']}{verdict(t['first']['answer'], q['gold'])}")
    print_gate(t["gate"], q["gold"])
    if "retrieval" in t:
        print_retrieval(t["retrieval"])
        print_selection(t["selection"])
        line("ADIM 5: SOLVER SEÇİLEN HİNT'LE YENİDEN ÇÖZÜYOR")
        block(t["hinted"]["solution"], last=args.last)
        show("cevap B", f"{t['hinted']['answer']}{verdict(t['hinted']['answer'], q['gold'])}")
    line("SONUÇ")
    show("yol", t["path"])
    show("final cevap", f"{t['final_answer']}{verdict(t['final_answer'], q['gold'])}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run any part of the final system.", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("db", help="what is in ChromaDB").set_defaults(func=cmd_db)
    sub.add_parser("build-db", help="rebuild the final ChromaDB collection").set_defaults(func=cmd_build_db)
    s = sub.add_parser("hints", help="list hints"); s.add_argument("--n", type=int, default=10); s.set_defaults(func=cmd_hints)
    s = sub.add_parser("hint", help="one hint in detail"); s.add_argument("id"); s.set_defaults(func=cmd_hint)
    for name, func, help_ in (("learn", cmd_learn, "learning phase for one memory-pool question"),
                              ("solve", cmd_solve, "one solver call"), ("retrieve", cmd_retrieve, "description + 10 hints"),
                              ("select", cmd_select, "+ decision model"), ("gate", cmd_gate, "the 'emin mi?' gate"),
                              ("run", cmd_run, "the whole system")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("question", help="question id (e.g. train-02288) or the question text in quotes")
        s.add_argument("--last", type=int, default=12, help="show only the last N lines of long solutions")
        if name == "solve":
            s.add_argument("--hint", help="give this hint (id, e.g. e01-0005)")
        s.set_defaults(func=func)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
