"""Command line of the final system. From inside system/:  python run.py <command>
(or from the folder that contains system/:  python -m system <command>)

    build-db                  (re)build the ChromaDB collection from data/hints.jsonl
    answer <soru>             SOLVING PHASE: the whole system for one question
    learn <soru id>           LEARNING PHASE for one memory-pool question (memory is not changed)
    learn-all [--limit N]     LEARNING PHASE for every memory-pool question → results/learning/ (see learn.py)
    evaluate base|system|report [--split test] [--limit N]
                              FINAL EVALUATION: solver alone vs the whole system (see evaluate.py)

<soru> is a question id from the memory pool (e.g. train-02288) or the question text in quotes.
The test questions are locked here (they are for the final evaluation).
"""
from __future__ import annotations

import argparse
import json

from system import config


def find_question(arg: str) -> dict:
    """A question by id (memory pool), or free text."""
    for split in ("memory_pool",):
        for line in (config.SPLITS / f"{split}.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            if row["id"] == arg:
                return row
    for split in ("test",):
        if any(json.loads(line)["id"] == arg for line in (config.SPLITS / f"{split}.jsonl").open(encoding="utf-8")):
            raise SystemExit(f"{arg} is a {split} question: locked (used once, at the end).")
    return {"id": None, "question_tr": arg, "gold": None}


def cmd_build_db(args) -> None:
    from system.memory import build_collection
    print(f"{config.COLLECTION}: {build_collection()} records in {config.DB_PATH}")


def cmd_answer(args) -> None:
    from system.pipeline import answer
    q = find_question(args.soru)
    t = answer(q["question_tr"])
    print("soru:", q["question_tr"])
    print("ilk cevap:", t["first"]["answer"])
    g = t["gate"]
    print(f"kapı: {g['samples']} → {g['different']}/{config.GATE_SAMPLES} farklı → {'emin' if g['sure'] else 'emin değil'}")
    if not g["sure"]:
        print("tarif:", t["retrieval"]["description"])
        s = t["selection"]
        print(f"seçilen hint: {s['best']} ({s['probabilities'][s['best']]:.3f}) {s['best_hint']}")
    print("nihai cevap:", t["final_answer"], "| yol:", t["path"])
    if q["gold"] is not None:
        print("doğru cevap:", q["gold"])


def cmd_learn(args) -> None:
    from system.memory import learn_one
    q = find_question(args.soru)
    if q["gold"] is None:
        raise SystemExit("learn needs a memory-pool question id (its correct answer must be known).")
    t = learn_one(q)
    print("soru:", q["question_tr"])
    print("çözücünün cevabı:", t["attempt"]["answer"], "| doğru cevap:", q["gold"], "| doğru mu:", t["correct"])
    if not t["correct"]:
        print("küratörün çıktısı:", json.dumps(t["hint"], ensure_ascii=False))
        print("güvenilirlik kontrolü:", t["gate"])


def cmd_learn_all(args) -> None:
    from system import learn
    print(json.dumps(learn.learn_all(args.limit), indent=2, ensure_ascii=False))


def cmd_evaluate(args) -> None:
    from system import evaluate
    if args.part == "base":
        evaluate.run_base(args.split, args.limit)
    elif args.part == "system":
        evaluate.run_system(args.split, args.limit)
    print(json.dumps(evaluate.report(args.split, args.limit), indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python run.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-db").set_defaults(func=cmd_build_db)
    for name, func in (("answer", cmd_answer), ("learn", cmd_learn)):
        p = sub.add_parser(name)
        p.add_argument("soru")
        p.set_defaults(func=func)
    p = sub.add_parser("learn-all")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_learn_all)
    p = sub.add_parser("evaluate")
    p.add_argument("part", choices=["base", "system", "report"])
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_evaluate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
