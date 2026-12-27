"""The final system (frozen 2026-12-23): error-aware memory + description retrieval + decision model + "emin mi?" gate.

This folder is the whole project and works on its own (see README.md). One job per file:
    config.py     every setting (models, paths, numbers); loads .env; keeps caches in this folder
    answers.py    reads the final number from a solver output (the "Cevap:" line)
    embedding.py  BGE-M3: text → 1,024 numbers
    database.py   ChromaDB on disk (db/)
    curator.py    the curator (Claude Haiku) writes one hint from a wrong attempt
    memory.py     LEARNING PHASE: reliability gate, the hint file, the ChromaDB collection (add / update / delete)
    solve.py      one solver call (with or without a hint) + answer extraction
    retrieve.py   the solver describes the question; ChromaDB returns the 10 nearest hints
    selection.py  the decision model picks one hint from the 10
    gate.py       "emin mi?": 4 extra hint-less solves decide whether a hint is needed
    pipeline.py   SOLVING PHASE: answer(question) = all steps together, with a step-by-step trace
    learn.py      LEARNING PHASE over every memory-pool question (the loop around memory.py)
    evaluate.py   FINAL EVALUATION on the test set: base vs the whole system
    demo.py       every part from the terminal, with readable output (KOD_HARITASI.md)
    run.py        command line from inside this folder: python run.py build-db | answer | learn | evaluate
"""
from system import config  # noqa: F401  (first: loads .env and points every cache into this folder)
