"""One solver call: the question (and optionally ONE hint) goes to the solver, the answer comes back.

The prompt is the same in every case: prompts/solver_system_v1.txt (system) + prompts/solver_user_v1.txt (user).
With a hint, the hint is placed in the {context} slot of the user prompt (prompts/context_hints_v1.txt).
The answer is read by the answer extractor (answers.py: the last number on the "Cevap:" line).
"""
from __future__ import annotations

import os
import time

from huggingface_hub import InferenceClient

from system import config
from system.answers import extract_answer

SYSTEM = config.SOLVER_SYSTEM_PROMPT.read_text(encoding="utf-8").strip()
USER = config.SOLVER_USER_PROMPT.read_text(encoding="utf-8")
CONTEXT = config.CONTEXT_PROMPT.read_text(encoding="utf-8")
_client = None


def messages(question: str, context: str = "") -> list[dict]:
    """The two messages the solver gets: its role (system) and the question, with the hint text if any (user)."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(context=context, question=question)}]


def client() -> InferenceClient:
    global _client
    if _client is None:
        # timeout: a request the provider never answers is cut after 2 minutes and retried by ask()
        _client = InferenceClient(provider=config.SOLVER_PROVIDER, api_key=os.environ["HF_TOKEN"], timeout=120)
    return _client


def ask(prompt_messages: list[dict], max_tokens: int, temperature: float = 0.0) -> str:
    """Send messages to the solver model and return its text (retries on network errors / rate limits)."""
    for attempt in range(6):
        try:
            r = client().chat_completion(messages=prompt_messages, model=config.SOLVER_MODEL,
                                         max_tokens=max_tokens, temperature=temperature)
            return r.choices[0].message.content or ""
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def build_context(hint: str | None) -> str:
    """The text that goes into the prompt before the question: empty, or the hint in the memory template."""
    return CONTEXT.format(hints=f"- {hint}\n") if hint else ""


def solve(question: str, hint: str | None = None, temperature: float = 0.0) -> dict:
    """Solve one question. Returns the answer (a number or None), the full solution text and the prompt used."""
    msgs = messages(question, build_context(hint))
    text = ask(msgs, config.SOLVER_MAX_TOKENS, temperature)
    e = extract_answer(text)
    return {"answer": e.value, "found_by": e.source, "solution": text, "prompt": msgs[1]["content"], "hint": hint}


def is_correct(answer, gold) -> bool:
    return answer is not None and abs(answer - gold) < 1e-6
