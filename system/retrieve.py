"""RETRIEVAL: from the database to the model. The solver describes the question; ChromaDB returns the nearest hints.

  1. describe(question)  the solver writes ONE sentence about the question's type, without names or numbers
                         (prompts/solver_describe_v1.txt), e.g. "Oran problemi: bir miktarın oranı verilmiş..."
  2. search(text, k)     BGE-M3 turns that sentence into 1,024 numbers; ChromaDB compares it with the stored
                         "ne zaman geçerli" vectors of the 271 hints and returns the k closest records
  3. candidates(q)       both steps together → the 10 candidate hints the decision model will choose from
"""
from __future__ import annotations

from system import config
from system.memory import collection, embedder
from system.embedding import embed
from system.solve import ask

DESCRIBE = config.DESCRIBE_PROMPT.read_text(encoding="utf-8")


def describe(question: str) -> str:
    """The solver's one-sentence description of the question (no solving)."""
    return ask([{"role": "user", "content": DESCRIBE.format(question=question)}], max_tokens=150).strip()


def search(text: str, k: int = config.TOP_K) -> list[dict]:
    """The k hints whose "ne zaman geçerli" sentence is closest to the text. similarity = 1 − cosine distance."""
    vector = embed(embedder(), [text])[0]
    res = collection().query(query_embeddings=[[float(x) for x in vector]], n_results=k,
                             include=["documents", "metadatas", "distances"])
    return [{"id": i, "hint": doc, "sema": meta["sema"], "similarity": round(1 - dist, 4)}
            for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]


def candidates(question: str, k: int = config.TOP_K) -> dict:
    """Description + the k nearest hints."""
    description = describe(question)
    return {"description": description, "candidates": search(description, k)}
