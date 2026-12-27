"""THE CURATOR (learning phase only): Claude Haiku writes ONE error-aware hint from a wrong solver attempt.

It reads the question, the solver's wrong solution, the correct answer and the reference solution
(prompts/curator_error_aware_v2.txt) and answers with JSON:
    karar   HINT, or BOS (empty: nothing general to learn)
    hata    the solver's mistake, in general words
    sema    when the hint applies ("ne zaman geçerli")
    ipucu   what to do ("ne yapmalı")
    dikkat  what not to do ("dikkat")
    konu    up to 3 topic tags
    guven   yüksek / orta / düşük
"""
from __future__ import annotations

import json
import re

import anthropic

from system import config


def clean_reference(answer_tr: str) -> str:
    """The Turkish reference solution without calculator tags; '#### x' → 'Cevap: x'."""
    s = re.sub(r"<<[^>]*>>", "", answer_tr)
    return re.sub(r"####\s*(.+)$", r"Cevap: \1", s.strip())


def build_prompt(template: str, q: dict, attempt: dict) -> str:
    """The curator's prompt for one wrong attempt. attempt = {"pred": number or None, "output": solution text}."""
    if attempt["pred"] is None:
        verdict = f"Öğrenci cevap veremedi (çözümü yarıda kesildi). Doğru cevap: {q['gold']}"
    else:
        pred = int(attempt["pred"]) if float(attempt["pred"]).is_integer() else attempt["pred"]
        verdict = f"Öğrencinin cevabı: {pred} (YANLIŞ). Doğru cevap: {q['gold']}"
    return template.format(question=q["question_tr"], solver_output=attempt["output"], verdict_line=verdict,
                           reference=clean_reference(q["answer_tr"]))


def parse(text: str) -> dict:
    """The JSON object in the curator's answer ({} if there is none)."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def hint_text(h: dict) -> str:
    """The text stored in memory and shown to the solver: ne zaman geçerli — ne yapmalı — Dikkat: ..."""
    return f"{h.get('sema', '').strip()} — {h.get('ipucu', '').strip()} — Dikkat: {h.get('dikkat', '').strip()}"


def write_hint(q: dict, attempt: dict) -> dict:
    """One curator call for one wrong attempt. q = dataset row, attempt = {"answer", "solution"} from solve()."""
    prompt = build_prompt(config.CURATOR_PROMPT.read_text(encoding="utf-8"), q,
                          {"pred": attempt["answer"], "output": attempt["solution"]})
    msg = anthropic.Anthropic(max_retries=8).messages.create(
        model=config.CURATOR_MODEL, max_tokens=4096, output_config={"effort": "medium"},
        messages=[{"role": "user", "content": prompt}])
    text = next((b.text for b in msg.content if b.type == "text"), "")
    return parse(text)
