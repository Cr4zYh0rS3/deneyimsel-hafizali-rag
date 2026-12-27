"""LEARNING PHASE: how the memory is made, and the ChromaDB collection that holds it.

For a memory-pool question (its correct answer is known):
  1. the solver solves it without a hint                                      → solve.solve
  2. a program checks the answer against the correct one                       → solve.is_correct
  3. if wrong, the curator writes ONE error-aware hint                         → curator.write_hint
  4. the reliability gate decides: empty / reject (leak) / merge / add        → reliability_gate
The final memory is the 271 hints in data/hints.jsonl (made from the solver's first 1,000 memory-pool attempts).

In ChromaDB (collection "final_hints"), each hint is one record:
  id        e01-0005
  document  the full hint text (what the solver reads)
  embedding the BGE-M3 vector of its "ne zaman geçerli" sentence ONLY (what the search compares with)
  metadata  sema, kaynak (source question), konu, güven, destek
"""
from __future__ import annotations

import json
import re
import threading

import numpy as np

from system import config, curator
from system.database import get_collection, open_db
from system.embedding import embed, load_model
from system.solve import is_correct, solve

_embedder = None
_collection = None
_lock = threading.Lock()       # several questions run at the same time: load the model / open the DB only once


def embedder():
    """BGE-M3, loaded once."""
    global _embedder
    with _lock:
        if _embedder is None:
            _embedder = load_model()
    return _embedder


# ------------------------------------------------------------------------------------------ the memory file

def load_hints() -> list[dict]:
    """The 271 final hints (learning-phase output)."""
    return [json.loads(line) for line in config.MEMORY_FILE.open(encoding="utf-8")]


# ------------------------------------------------------------------------------- the ChromaDB collection

def collection():
    """The final ChromaDB collection (created by build_collection), opened once and then reused."""
    global _collection
    with _lock:
        if _collection is None:
            _collection = get_collection(open_db(), config.COLLECTION)
    return _collection


def _metadata(h: dict) -> dict:
    return {"sema": h["sema"], "kaynak": h["source"], "konu": ", ".join(h["konu"]),
            "guven": h["guven"] or "", "destek": h["support"]}


def add_hints(col, hints: list[dict]) -> None:
    """Add records: text = the full hint, vector = its "ne zaman geçerli" sentence."""
    vectors = embed(embedder(), [h["sema"] for h in hints])
    col.add(ids=[h["id"] for h in hints], documents=[h["text"] for h in hints],
            embeddings=[[float(x) for x in v] for v in vectors], metadatas=[_metadata(h) for h in hints])


def update_hint(col, h: dict) -> None:
    """Replace one record (same id) with a changed hint; its vector is recomputed."""
    vector = embed(embedder(), [h["sema"]])[0]
    col.update(ids=[h["id"]], documents=[h["text"]], embeddings=[[float(x) for x in vector]],
               metadatas=[_metadata(h)])


def delete_hint(col, hint_id: str) -> None:
    """Remove one record."""
    col.delete(ids=[hint_id])


def build_collection() -> int:
    """(Re)create the ChromaDB collection from data/hints.jsonl. Returns the number of records."""
    global _collection
    _collection = None                         # the old collection object is no longer valid
    client = open_db()
    if config.COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION)
    col = get_collection(client, config.COLLECTION, create=True)
    add_hints(col, load_hints())
    return col.count()


# ---------------------------------------------------------------------------------- the reliability gate

def proper_names(text: str) -> set[str]:
    """Capitalized words that are names: they appear inside a sentence, or carry an apostrophe suffix ("Bob'un").
    Sentence-initial common words ("İlk", "Son", "Hafta") are not names."""
    cap = r"[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ]+"
    return set(re.findall(rf"(?<=[a-zçğıöşü0-9,;:%)$] )({cap})", text)) | set(re.findall(rf"({cap})'", text))


def leak_flags(h: dict, q: dict) -> list[str]:
    """Does the hint text contain a number or a capitalized name from the question, or the correct answer?"""
    text = " ".join(str(h.get(k, "")) for k in ("sema", "ipucu", "dikkat"))
    flags = []
    q_numbers = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", q["question_tr"])}
    found = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", text)} & q_numbers
    if found:
        flags.append(f"sorudaki sayı: {sorted(found)}")
    if re.search(rf"(?<![\d.,]){q['gold']}(?![\d.,]*\d)", text):
        flags.append("gold cevap geçiyor")
    hit = sorted(w for w in proper_names(q["question_tr"]) if re.search(rf"\b{w}", text))
    if hit:
        flags.append(f"sorudaki isim/kelime: {hit}")
    return flags


def reliability_gate(h: dict, q: dict, memory: list[dict] | None = None, vectors=None) -> dict:
    """What happens to a new hint: empty (no hint / low confidence), reject (leaks a number or name of its question),
    merge (≥ 0.93 similar to a stored hint), or add (a new record).
    memory: the hints stored so far (default: data/hints.jsonl); vectors: their text vectors, if already computed."""
    if h.get("karar") != "HINT" or h.get("guven") in ("düşük", "dusuk"):
        return {"decision": "empty", "reason": "curator: hint yok (BOS) ya da düşük güven"}
    flags = leak_flags(h, q)
    if flags:
        return {"decision": "reject", "reason": "; ".join(flags)}
    hints = load_hints() if memory is None else memory
    if not hints:                                        # the very first hint: nothing to compare with
        return {"decision": "add", "nearest": None, "similarity": 0.0}
    v = embed(embedder(), [curator.hint_text(h)])[0]
    if vectors is None:
        vectors = embed(embedder(), [x["text"] for x in hints])
    sims = vectors @ v
    j = int(np.argmax(sims))
    if sims[j] >= config.MERGE_AT:
        return {"decision": "merge", "into": hints[j]["id"], "similarity": round(float(sims[j]), 3)}
    return {"decision": "add", "nearest": hints[j]["id"], "similarity": round(float(sims[j]), 3)}


def learn_one(q: dict) -> dict:
    """The learning phase for ONE question, step by step (for showing; the stored memory is not changed)."""
    attempt = solve(q["question_tr"])
    trace = {"question": q, "attempt": attempt, "correct": is_correct(attempt["answer"], q["gold"])}
    if trace["correct"]:
        return trace                           # right answer: nothing to learn
    trace["hint"] = curator.write_hint(q, attempt)
    trace["gate"] = reliability_gate(trace["hint"], q)
    return trace
