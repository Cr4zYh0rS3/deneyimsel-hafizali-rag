"""Offline tests of the final system (no model calls, no network). Run from the folder that contains system/:
    python -m pytest system/tests -v
"""
import hashlib
import json

import pytest

from system import config, curator, gate
from system.memory import leak_flags, load_hints, proper_names
from system.solve import build_context, messages


def test_every_file_the_system_needs_is_inside_the_folder():
    paths = [config.MEMORY_FILE, config.SOLVER_SYSTEM_PROMPT, config.SOLVER_USER_PROMPT, config.CONTEXT_PROMPT,
             config.DESCRIBE_PROMPT, config.CURATOR_PROMPT, config.DECISION_PROMPT]
    paths += [config.SPLITS / f"{s}.jsonl" for s in ("memory_pool", "test")]
    for p in paths:
        assert p.exists(), p
        assert config.ROOT in p.parents, p


def test_question_files_are_the_frozen_splits():
    manifest = json.loads((config.SPLITS / "manifest.json").read_text(encoding="utf-8"))
    for name, sha in manifest["sha256"].items():
        assert hashlib.sha256((config.SPLITS / name).read_bytes()).hexdigest() == sha, name
    for split, n in manifest["counts"].items():
        assert sum(1 for _ in (config.SPLITS / f"{split}.jsonl").open(encoding="utf-8")) == n


def test_memory_has_271_hints_with_all_parts():
    hints = load_hints()
    assert len(hints) == 271 and len({h["id"] for h in hints}) == 271
    for h in hints:
        assert h["sema"] and h["ipucu"] and h["text"].startswith(h["sema"])


def test_solver_prompt_with_and_without_a_hint():
    plain = messages("Soru metni")
    hinted = messages("Soru metni", build_context("Bir hint."))
    assert plain[0] == hinted[0] and plain[0]["role"] == "system"
    assert "Soru: Soru metni" in plain[1]["content"]
    assert "Benzer problemlerden öğrenilmiş ipuçları:\n- Bir hint." in hinted[1]["content"]
    assert build_context(None) == ""


@pytest.mark.parametrize("first,samples,different,sure", [
    (17, [17, 17, 17, 17], 0, True),
    (17, [17, 5, 17, 9], 2, True),            # 2 of 4 differ: still sure
    (17, [3, 5, 17, 9], 3, False),            # 3 of 4 differ: unsure → hint path
    (30000, [100, 5625, 10000, 10000], 4, False),
    (None, [17, 17, 17, 17], 4, False),       # no first answer: unsure
])
def test_gate_rule(first, samples, different, sure):
    d = gate.decide(first, samples)
    assert d["different"] == different and d["sure"] is sure


def test_curator_output_parsing_and_hint_text():
    raw = 'Açıklama...\n```json\n{"karar": "HINT", "sema": "A", "ipucu": "B", "dikkat": "C"}\n```'
    h = curator.parse(raw)
    assert h["karar"] == "HINT"
    assert curator.hint_text(h) == "A — B — Dikkat: C"
    assert curator.parse("JSON yok") == {}


def test_leak_check_finds_numbers_names_and_the_answer():
    q = {"question_tr": "Ali'nin 12 elması var. Sonra Ayşe 5 elma verdi. Kaç elması oldu?", "gold": 17}
    assert proper_names(q["question_tr"]) == {"Ali", "Ayşe"}
    assert leak_flags({"sema": "Toplama", "ipucu": "Miktarları topla.", "dikkat": "Eksiği atlama."}, q) == []
    assert leak_flags({"sema": "Toplama", "ipucu": "12 ile 5'i topla.", "dikkat": ""}, q)
    assert leak_flags({"sema": "Toplama", "ipucu": "Ali'nin elmalarını say.", "dikkat": ""}, q)
    assert leak_flags({"sema": "Toplama", "ipucu": "Sonuç 17 olur.", "dikkat": ""}, q)


def test_gate_first_hint_into_an_empty_memory_is_added():
    from system.memory import reliability_gate
    q = {"question_tr": "Ali'nin 12 elması var. Sonra Ayşe 5 elma verdi. Kaç elması oldu?", "gold": 17}
    h = {"karar": "HINT", "guven": "yüksek", "sema": "Toplama", "ipucu": "Miktarları topla.", "dikkat": "Eksiği atlama."}
    assert reliability_gate(h, q, memory=[])["decision"] == "add"
    assert reliability_gate({**h, "karar": "BOS"}, q, memory=[])["decision"] == "empty"
    assert reliability_gate({**h, "ipucu": "12 ile 5'i topla."}, q, memory=[])["decision"] == "reject"
