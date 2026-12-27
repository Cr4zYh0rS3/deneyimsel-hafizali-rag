"""Answer extractor: find the final answer in a solver's output, read the number, compare it with the gold answer.

Used for every solver answer: in the learning phase (was the train question solved?) and for accuracy on
dev / confirmation / test.

Steps:
  1. find the final answer: the LAST "Cevap:" line (also "Nihai cevap:", "Yanıt:", "Answer:"); else the last
     "#### x" or "\\boxed{x}"; else no answer (strict, the default). Lenient mode would take the last number.
  2. take the LAST number (or fraction) on that line
  3. read it: Turkish and English formats (rule checked on 38,747 real model outputs)
  4. compare with the gold answer (all GSM8K gold answers are whole numbers)

Tests: python -m pytest system/tests
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# A number token: optional minus, digits, optional groups separated by '.' or ','.
NUMBER = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)*")
ANSWER_LINE = re.compile(r"(?<!\w)(?:nihai\s+cevap|son\s+cevap|cevap|yanıt|final\s+answer|answer)\W{0,3}?[:：=]\s*(.*)",
                         re.IGNORECASE)
HASHES = re.compile(r"####\s*(.*)")
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


@dataclass(frozen=True)
class Extraction:
    value: float | None      # the number read, or None if no answer was found
    token: str | None        # the raw text of that number, e.g. "1.500"
    format: str              # plain / decimal / ambiguous / multi_group / both_marks / none
    source: str              # answer_line / hashes / boxed / last_number / none


def number_format(token: str) -> str:
    """Which writing format a number token has."""
    s = token.lstrip("-")
    if s.isdigit():
        return "plain"
    if "." in s and "," in s:
        return "both_marks"
    parts = s.split("." if "." in s else ",")
    if len(parts) > 2:
        return "multi_group"
    head, tail = parts
    if len(tail) == 3 and 1 <= len(head) <= 3 and not head.startswith("0"):
        return "ambiguous"
    return "decimal"


def read_number(token: str) -> float | None:
    """'1.500' → 1500, '2,5' → 2.5, '1,234.56' → 1234.56, '-3' → -3. None if it is not a number token."""
    token = token.strip()
    if not NUMBER.fullmatch(token):
        return None
    sign = -1.0 if token.startswith("-") else 1.0
    s = token.lstrip("-")
    fmt = number_format(token)
    if fmt == "plain":
        value = s
    elif fmt == "both_marks":                      # the mark that comes last is the decimal mark
        dec = "." if s.rfind(".") > s.rfind(",") else ","
        value = s.replace("," if dec == "." else ".", "").replace(dec, ".")
    elif fmt in ("multi_group", "ambiguous"):      # thousands groups
        value = s.replace(".", "").replace(",", "")
    else:                                          # decimal
        value = s.replace(",", ".")
    return sign * float(value)


# A number, or a fraction "a/b" read as ONE value ("Cevap: 5/3" is 1.67, not 5 or 3).
ITEM = re.compile(r"(?<![\w.,])(-?\d+(?:[.,]\d+)*)(?:\s*/\s*(\d+(?:[.,]\d+)*))?")


def _items(text: str) -> list[tuple[float | None, str, str]]:
    """Every number or fraction in a text, in order, as (value, raw token, format)."""
    out = []
    for m in ITEM.finditer(text.replace("\u2212", "-")):       # U+2212 is the typographic minus sign
        a, b = m.group(1), m.group(2)
        if b is None:
            out.append((read_number(a), a, number_format(a)))
        else:
            num, den = read_number(a), read_number(b)
            out.append((num / den if den else None, f"{a}/{b}", "fraction"))
    return out


def extract_answer(text: str, *, strict: bool = True, pick: str = "last") -> Extraction:
    """Find and read the final answer of a solver output.

    strict: True (decided 2026-12-13): an output without an answer line counts as no answer. False = lenient:
            fall back to the last number in the text.
    pick:   which number to take when the answer line has several. "last" (decided 2026-12-13): in
            "Cevap: 22 + 39 + 28 = 89" the result is the last number.
    """
    text = text or ""
    for source, pattern in (("answer_line", ANSWER_LINE), ("hashes", HASHES), ("boxed", BOXED)):
        for match in reversed(list(pattern.finditer(text))):
            items = _items(match.group(1))          # (.*) is one line: the text after the marker
            if items:
                value, token, fmt = items[0] if pick == "first" else items[-1]
                return Extraction(value, token, fmt, source)
    if not strict:
        items = _items(text)
        if items:
            value, token, fmt = items[-1]
            return Extraction(value, token, fmt, "last_number")
    return Extraction(None, None, "none", "none")


def is_correct(value: float | None, gold: int | float) -> bool:
    """Correct if the value read equals the gold answer (12.00 equals 12)."""
    return value is not None and abs(value - gold) < 1e-6
