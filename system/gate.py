"""THE "EMİN Mİ?" GATE: is the solver sure of its hint-less answer? If not, the question gets a hint.

A hint can break an answer the solver already gets right. So the hint is used only when the solver is unsure:
  1. the first answer A is the normal hint-less solve (temperature 0)
  2. the solver solves the same question 4 more times without a hint, sampled (temperature 0.7)
  3. if at least 3 of the 4 answers differ from A (or A has no number) → unsure → hint path
     otherwise → sure → A is returned, no hint
On dev: the solver is this consistent on 66% of the questions it gets right, but on only 11% of those it gets wrong.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from system import config
from system.solve import solve


def same(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) < 1e-6


def decide(first_answer, samples: list) -> dict:
    """The rule itself: unsure if at least GATE_MIN_DIFFERENT samples differ from the first answer (or it has none)."""
    different = sum(not same(s, first_answer) for s in samples)
    sure = first_answer is not None and different < config.GATE_MIN_DIFFERENT
    return {"first_answer": first_answer, "samples": samples, "different": different, "sure": sure}


def check(question: str, first_answer) -> dict:
    """Run the extra samples (in parallel) and apply the rule."""
    with ThreadPoolExecutor(max_workers=config.GATE_SAMPLES) as pool:
        samples = list(pool.map(lambda _: solve(question, temperature=config.GATE_TEMPERATURE)["answer"],
                                range(config.GATE_SAMPLES)))
    return decide(first_answer, samples)
