"""SELECTION: the decision model ("System One", TypeSafe Jev) picks ONE hint from the 10 candidates.

The decision model does not write text. It gets the question (the "state") and one typed "choice" question whose
options are the 10 hints plus "hiçbiri", and returns a probability for every option. To cancel position bias it is
asked twice (candidates in the original and in reversed order) and the probabilities are averaged.
The most probable hint is used. ("hiçbiri" is reported but not used: the "emin mi?" gate already decided that this
question needs a hint.)
"""
from __future__ import annotations

import os
import time

import httpx

from system import config

LETTERS = "ABCDEFGHIJ"
NONE = "hicbiri"
INSTRUCTION = config.DECISION_PROMPT.read_text(encoding="utf-8").strip()   # prompts/decision_instruction_v1.txt


def ask_decision_model(question: str, hints: list[str]) -> tuple[list[float], float]:
    """One call: probabilities for hints A, B, C, ... (same order as given) and for "hiçbiri"."""
    body = {"model": config.DECISION_MODEL, "state": question, "questions": {"ipucu": {
        "type": "choice", "instructions": INSTRUCTION,
        "criteria": {**{LETTERS[i]: h for i, h in enumerate(hints)}, NONE: "Hiçbir ipucu bu probleme uymuyor."}}}}
    headers = {"Authorization": f"Bearer {os.environ['TYPESAFE_API_KEY']}"}
    for attempt in range(6):
        try:
            r = httpx.post(config.DECISION_URL, json=body, headers=headers, timeout=120)
            r.raise_for_status()
            p = r.json()["answers"]["ipucu"]["probabilities"]
            return [p.get(LETTERS[i], 0.0) for i in range(len(hints))], p.get(NONE, 0.0)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def choose(question: str, candidates: list[dict]) -> dict:
    """Ask twice (original order, reversed order), average, return the most probable hint."""
    probs = {c["id"]: 0.0 for c in candidates}
    p_none = 0.0
    for order in (candidates, candidates[::-1]):
        p, n = ask_decision_model(question, [c["hint"] for c in order])
        for c, x in zip(order, p):
            probs[c["id"]] += x / 2
        p_none += n / 2
    best = max(probs, key=probs.get)
    return {"best": best, "best_hint": next(c["hint"] for c in candidates if c["id"] == best),
            "probabilities": dict(sorted(probs.items(), key=lambda kv: -kv[1])), "p_none": round(p_none, 3)}
