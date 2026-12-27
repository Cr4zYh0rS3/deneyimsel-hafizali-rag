"""SOLVING PHASE: the whole final system for one question, with a step-by-step trace.

  1. solve      the solver answers without a hint → answer A
  2. gate       "emin mi?": 4 extra hint-less solves; if the solver is sure → return A (done)
  3. retrieve   the solver describes the question; ChromaDB returns the 10 nearest hints
  4. selection  the decision model picks one of them
  5. solve      the solver solves again with that hint → answer B (returned)
The memory is frozen; the curator does not run here.
"""
from __future__ import annotations

from system import gate, retrieve, selection
from system.solve import solve


def answer(question: str, first: dict | None = None) -> dict:
    """first: an already computed hint-less solve of this question (step 1), e.g. the base run's answer."""
    trace = {"question": question}
    first = first or solve(question)                         # step 1
    trace["first"] = first
    trace["gate"] = gate.check(question, first["answer"])    # step 2
    if trace["gate"]["sure"]:
        trace["final_answer"], trace["path"] = first["answer"], "emin: hint verilmedi"
        return trace
    trace["retrieval"] = retrieve.candidates(question)        # step 3
    trace["selection"] = selection.choose(question, trace["retrieval"]["candidates"])   # step 4
    trace["hinted"] = solve(question, hint=trace["selection"]["best_hint"])          # step 5
    trace["final_answer"], trace["path"] = trace["hinted"]["answer"], "emin değil: hint ile yeniden çözüldü"
    return trace
