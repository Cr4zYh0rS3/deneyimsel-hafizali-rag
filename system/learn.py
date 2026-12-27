"""LEARNING PHASE over the memory pool: every training question, one by one, the way the memory was built.

    python run.py learn-all [--limit 1000]

  1. solve     the solver answers every question without a hint                 → results/learning/attempts.jsonl
  2. curator   for every WRONG answer the curator writes one hint                → results/learning/curator.jsonl
  3. gate      in pool order, every hint goes through the reliability gate:
               empty / reject / merge (the stored hint gets support +1) / add   → results/learning/gate_decisions.jsonl
  4. memory    the hints that were added                                         → results/learning/hints.jsonl

Steps 1 and 2 run in parallel and continue where they stopped. Step 3 runs strictly in pool order, because whether
a hint is merged depends on the hints accepted before it.

The project's memory (data/hints.jsonl, 271 hints) was made this way from the first 1,000 questions of the pool.
This does not overwrite it. To use a new memory: copy results/learning/hints.jsonl to data/hints.jsonl, then build-db.
"""
from __future__ import annotations

import json

import numpy as np

from system import config, curator
from system.embedding import embed
from system.evaluate import read_jsonl, run_parallel
from system.memory import embedder, reliability_gate
from system.solve import is_correct, solve

OUT = config.ROOT / "results" / "learning"


def pool(limit: int | None) -> list[dict]:
    """The memory-pool questions in their fixed (shuffled) order; the first `limit` of them, or all 6,100."""
    rows = sorted(read_jsonl(config.SPLITS / "memory_pool.jsonl"), key=lambda q: q["pool_rank"])
    return rows[:limit] if limit else rows


def step_solve(qs: list[dict]) -> None:
    """1. Every question, solver alone (no hint, temperature 0)."""
    path = OUT / "attempts.jsonl"
    done = {r["id"] for r in read_jsonl(path)}

    def work(q: dict) -> dict:
        s = solve(q["question_tr"])
        return {"id": q["id"], "pool_rank": q["pool_rank"], "gold": q["gold"], "answer": s["answer"],
                "correct": is_correct(s["answer"], q["gold"]), "solution": s["solution"]}

    run_parallel([q for q in qs if q["id"] not in done], work, path, workers=8)


def step_curator(qs: list[dict]) -> None:
    """2. The curator writes one hint for every wrong attempt (right answers: nothing to learn)."""
    attempts = {r["id"]: r for r in read_jsonl(OUT / "attempts.jsonl")}
    path = OUT / "curator.jsonl"
    done = {r["id"] for r in read_jsonl(path)}

    def work(q: dict) -> dict:
        a = attempts[q["id"]]
        return {"id": q["id"], "hint": curator.write_hint(q, {"answer": a["answer"], "solution": a["solution"]})}

    wrong = [q for q in qs if q["id"] in attempts and not attempts[q["id"]]["correct"] and q["id"] not in done]
    run_parallel(wrong, work, path, workers=6)


def step_gate(qs: list[dict]) -> dict:
    """3–4. The reliability gate, in pool order; the memory grows as hints are added."""
    attempts = {r["id"]: r for r in read_jsonl(OUT / "attempts.jsonl")}
    hints = {r["id"]: r["hint"] for r in read_jsonl(OUT / "curator.jsonl")}
    missing = [q["id"] for q in qs if q["id"] not in attempts
               or (not attempts[q["id"]]["correct"] and q["id"] not in hints)]
    if missing:
        raise SystemExit(f"{len(missing)} questions are not solved / curated yet: run learn-all again.")
    memory, vectors, decisions = [], None, []
    for q in qs:                                                  # pool order
        if attempts[q["id"]]["correct"]:
            continue
        h = hints[q["id"]]
        d = reliability_gate(h, q, memory=memory, vectors=vectors)
        if d["decision"] == "add":
            text = curator.hint_text(h)
            record = {"id": f"h-{len(memory):04d}", "text": text, "sema": h.get("sema", ""), "ipucu": h.get("ipucu", ""),
                      "dikkat": h.get("dikkat", ""), "konu": h.get("konu", []), "guven": h.get("guven"),
                      "hata": h.get("hata", ""), "source": q["id"], "sources": [q["id"]], "support": 1,
                      "solver_dogru": False}
            memory.append(record)
            v = embed(embedder(), [text])
            vectors = v if vectors is None else np.vstack([vectors, v])
            d["record"] = record["id"]
        elif d["decision"] == "merge":
            stored = next(m for m in memory if m["id"] == d["into"])
            stored["support"] += 1
            stored["sources"].append(q["id"])
        decisions.append({"id": q["id"], **d})
    for name, rows in (("gate_decisions.jsonl", decisions), ("hints.jsonl", memory)):
        (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts = {k: sum(d["decision"] == k for d in decisions) for k in ("empty", "reject", "merge", "add")}
    return {"questions": len(qs), "solver_correct": sum(attempts[q["id"]]["correct"] for q in qs),
            "solver_wrong": sum(not attempts[q["id"]]["correct"] for q in qs), "gate": counts, "memory_size": len(memory)}


def learn_all(limit: int | None = None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    qs = pool(limit)
    step_solve(qs)
    step_curator(qs)
    summary = step_gate(qs)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
