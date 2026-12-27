"""FINAL EVALUATION on the test set (1,172 questions): the solver alone (base) against the whole system, once.

    python run.py evaluate base       # 1. every question, solver alone: no hint, no memory, temperature 0
    python run.py evaluate system     # 2. the whole flow on top of the base answers: gate → retrieve → select → re-solve
    python run.py evaluate report     # 3. accuracy, helped / hurt, McNemar p → results/test/summary.json

The base answer IS the system's first answer (step 1 of the flow), so both are compared on exactly the same first
answers: any difference comes only from the gate, the retrieval, the selection and the re-solve with a hint.
Every answer is saved the moment it arrives (results/test/*.jsonl); a stopped run continues where it stopped.
--split / --limit run the same thing on other questions (e.g. a small check on the memory pool).
"""
from __future__ import annotations

import json
import math
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from system import config
from system.solve import is_correct, solve

RESULTS = config.ROOT / "results"


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def questions(split: str, limit: int | None) -> list[dict]:
    rows = read_jsonl(config.SPLITS / f"{split}.jsonl")
    return rows[:limit] if limit else rows


def folder(split: str, limit: int | None):
    return RESULTS / (split if not limit else f"{split}_first{limit}")


def run_parallel(todo: list[dict], work, path, workers: int) -> None:
    """Call work(q) for every question in parallel; append each returned row to the file at once."""
    lock = Lock()
    print(f"{len(todo)} questions to run → {path.relative_to(config.ROOT)}", flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, q): q["id"] for q in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as e:                                   # network etc.: skipped, run again to retry
                failed += 1
                print(f"  {futures[fut]} failed ({type(e).__name__}: {str(e)[:150]}); run again to retry", flush=True)
                with lock, (path.parent / "failures.log").open("a", encoding="utf-8") as f:
                    f.write(f"--- {futures[fut]}\n{''.join(traceback.format_exception(e))}\n")
                continue
            with lock, path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", flush=True)
    if failed:
        print(f"{failed} questions failed; run the same command again to finish them.")


def run_base(split: str, limit: int | None) -> None:
    out = folder(split, limit); out.mkdir(parents=True, exist_ok=True)
    path = out / "base.jsonl"
    done = {r["id"] for r in read_jsonl(path)}

    def work(q: dict) -> dict:
        s = solve(q["question_tr"])
        return {"id": q["id"], "gold": q["gold"], "answer": s["answer"], "found_by": s["found_by"],
                "correct": is_correct(s["answer"], q["gold"]), "solution": s["solution"]}

    run_parallel([q for q in questions(split, limit) if q["id"] not in done], work, path, workers=8)


def run_system(split: str, limit: int | None) -> None:
    from system.pipeline import answer
    out = folder(split, limit)
    base = {r["id"]: r for r in read_jsonl(out / "base.jsonl")}
    qs = questions(split, limit)
    missing = [q["id"] for q in qs if q["id"] not in base]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no base answer yet: run `evaluate base` first.")
    path = out / "system.jsonl"
    done = {r["id"] for r in read_jsonl(path)}

    def work(q: dict) -> dict:
        b = base[q["id"]]
        t = answer(q["question_tr"], first={"answer": b["answer"], "solution": b["solution"]})
        row = {"id": q["id"], "gold": q["gold"], "first": b["answer"], "gate": t["gate"], "path": t["path"],
               "final": t["final_answer"], "correct": is_correct(t["final_answer"], q["gold"])}
        if not t["gate"]["sure"]:
            s = t["selection"]
            row.update({"description": t["retrieval"]["description"],
                        "candidates": [c["id"] for c in t["retrieval"]["candidates"]],
                        "selected": s["best"], "selected_probability": round(s["probabilities"][s["best"]], 4),
                        "p_none": s["p_none"], "hinted_solution": t["hinted"]["solution"]})
        return row

    run_parallel([q for q in qs if q["id"] not in done], work, path, workers=8)


def mcnemar_p(helped: int, hurt: int) -> float:
    """Two-sided exact McNemar test on the questions whose result changed."""
    n, k = helped + hurt, min(helped, hurt)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def report(split: str, limit: int | None) -> dict:
    out = folder(split, limit)
    base = {r["id"]: r for r in read_jsonl(out / "base.jsonl")}
    system = {r["id"]: r for r in read_jsonl(out / "system.jsonl")}
    n = len(questions(split, limit))
    s = {"questions": n, "base_answers": len(base), "system_answers": len(system)}
    if len(base) == n:
        s["base_accuracy_%"] = round(100 * sum(r["correct"] for r in base.values()) / n, 1)
        s["base_correct"] = sum(r["correct"] for r in base.values())
        s["base_no_answer"] = sum(r["answer"] is None for r in base.values())
    if len(base) == n and len(system) == n:
        helped = sum(not base[i]["correct"] and system[i]["correct"] for i in base)
        hurt = sum(base[i]["correct"] and not system[i]["correct"] for i in base)
        hint_path = [i for i in system if not system[i]["gate"]["sure"]]
        s.update({"system_accuracy_%": round(100 * sum(r["correct"] for r in system.values()) / n, 1),
                  "system_correct": sum(r["correct"] for r in system.values()),
                  "gain_points": round(100 * (helped - hurt) / n, 1),
                  "helped": helped, "hurt": hurt, "mcnemar_p": float(f"{mcnemar_p(helped, hurt):.3g}"),
                  "hint_path_questions": len(hint_path),
                  "hint_path_base_wrong": sum(not base[i]["correct"] for i in hint_path),
                  "hint_path_base_right": sum(base[i]["correct"] for i in hint_path)})
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return s
