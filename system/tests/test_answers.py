"""Tests for the answer extractor (system/answers.py). Run from the folder that contains system/:
    python -m pytest system/tests -v"""
import pytest

from system.answers import extract_answer, is_correct, number_format, read_number


@pytest.mark.parametrize("token,expected,fmt", [
    ("312", 312, "plain"), ("0", 0, "plain"), ("-3", -3, "plain"),
    # decimals: 1–2 digits after the mark, or starting with 0 (gemma-3-4b uses both marks)
    ("2,5", 2.5, "decimal"), ("2.5", 2.5, "decimal"), ("12,00", 12, "decimal"), ("187,96", 187.96, "decimal"),
    ("0,375", 0.375, "decimal"), ("0.125", 0.125, "decimal"), ("1500,000", 1500, "decimal"),
    # ambiguous: one mark + exactly 3 digits → thousands
    ("1.500", 1500, "ambiguous"), ("1,500", 1500, "ambiguous"), ("20.000", 20000, "ambiguous"),
    ("375.000", 375000, "ambiguous"), ("-1.500", -1500, "ambiguous"),
    ("1.234.567", 1234567, "multi_group"), ("1,234,567", 1234567, "multi_group"),
    ("1.234,56", 1234.56, "both_marks"), ("1,234.56", 1234.56, "both_marks"),
])
def test_read_number(token, expected, fmt):
    assert read_number(token) == pytest.approx(expected)
    assert number_format(token) == fmt


@pytest.mark.parametrize("token", ["", "abc", "1.", ".5", "1..5"])
def test_read_number_rejects_non_numbers(token):
    assert read_number(token) is None


def test_real_gemma_output_train_00026():
    """Real gemma-3-4b output (old project): decimals in the steps must not matter, only the final answer."""
    text = ("* Kovadaki su %20 tuzluysa, bu, 2 litre sudaki 2 * 0,20 = 0,4 litre tuz olduğu anlamına gelir.\n"
            "* Bu nedenle, 0,4 litre = 0,4 * 1000 = 400 mililitre.\n\n"
            "* Tüm su buharlaştığında Jack 400 ml tuz elde edecektir.\n\nCevap: 400")
    e = extract_answer(text)
    assert (e.value, e.token, e.format, e.source) == (400, "400", "plain", "answer_line")
    assert is_correct(e.value, 400)


@pytest.mark.parametrize("text,expected", [
    ("Cevap: 1.500 $", 1500),                   # audit case: Turkish thousands
    ("Cevap: 2,125 bardak", 2125),              # audit case: one mark + 3 digits → thousands
    ("Cevap: 12,00", 12),
    ("Cevap: 400.", 400),                       # sentence-final period is not a decimal mark
    ("**Cevap:** 18", 18), ("**Cevap**: 18", 18), ("Cevap = 18", 18),
    ("Nihai cevap: 2,5 saat", 2.5), ("Yanıt: 7", 7), ("Final answer: 9", 9),
    ("Cevap: $1,234.50", 1234.5), ("Cevap: %35", 35),
    ("Cevap: −3", -3),                          # typographic minus sign (U+2212)
    ("Cevap:\n\n400", 400),                     # number on the next line
    ("Cevap: 10\nHayır, düzeltelim: 6 + 6 = 12\nCevap: 12", 12),   # the LAST answer line wins
    ("... #### 1.250", 1250), ("Sonuç olarak \\boxed{42} bulunur.", 42),
])
def test_extract_answer(text, expected):
    assert extract_answer(text).value == pytest.approx(expected)


def test_cevaplayalim_is_not_an_answer_marker():
    e = extract_answer("Şimdi cevaplayalım: önce 5 elma, sonra 7 elma.", strict=False)
    assert e.source == "last_number" and e.value == 7


def test_no_answer_line_lenient_vs_strict():
    text = "Toplam 3 + 4 = 7 elma."
    assert extract_answer(text, strict=False).value == 7 and extract_answer(text, strict=False).source == "last_number"
    assert extract_answer(text).value is None                      # strict is the default
    assert extract_answer("Cevap: bulduk.\nAyrıntı: 5").value is None
    assert extract_answer("Cevap: bulduk.\nAyrıntı: 5", strict=False).value == 5


@pytest.mark.parametrize("text", ["Sayı yok", "", None])
def test_no_number_at_all(text):
    e = extract_answer(text)
    assert e.value is None and e.source == "none"


def test_first_or_last_number_on_the_answer_line():
    assert extract_answer("Cevap: 2 * 9 = 18", pick="first").value == 2
    assert extract_answer("Cevap: 2 * 9 = 18", pick="last").value == 18


@pytest.mark.parametrize("text,pick,expected", [
    # real cases from earlier model outputs
    ("Cevap: 5/3", "first", 5 / 3),                         # test-00051, gold 5: must NOT count as 5
    ("Cevap: 2/3 saat", "first", 2 / 3),                    # test-00328, gold 2
    ("Cevap: 1/3", "last", 1 / 3),                          # train-00262, gold 3: must NOT count as 3
    ("Cevap: 490.000 / 245 = 2000", "last", 2000),          # train-06488, gold 2000
    ("Cevap: 490.000 / 245 = 2000", "first", 2000),
    ("Cevap: 352,00$ / 8,00$ = 44", "last", 44),            # test-00215 ('$' breaks the fraction; fine)
    ("Cevap: 48/2", "first", 24),
])
def test_fractions_are_one_value(text, pick, expected):
    assert extract_answer(text, pick=pick).value == pytest.approx(expected)


def test_fraction_with_zero_denominator_is_no_value():
    assert extract_answer("Cevap: 5/0").value is None


def test_audit_case_train_00929_is_scored_wrong():
    """The model meant 375 thousand (125.000 $ + 250.000 $ = 375.000 $); gold is 375. It must count as wrong."""
    e = extract_answer("125.000 $ + 250.000 $ = 375.000 $\n\nCevap: 375.000")
    assert e.value == 375000 and e.format == "ambiguous"
    assert not is_correct(e.value, 375)


@pytest.mark.parametrize("value,gold,ok", [(12.0, 12, True), (18, 18, True), (33.33, 33, False), (None, 5, False),
                                           (-3, -3, True), (1500, 1.5, False)])
def test_is_correct(value, gold, ok):
    assert is_correct(value, gold) is ok


def test_decided_defaults_strict_and_last():
    """Decisions of 2026-12-13: strict + last number."""
    assert extract_answer("Cevap: 22 + 39 + 28 = 89").value == 89              # train-02294, gold 89
    assert extract_answer("Cevap: 3 saat 20 dakika").value == 20                # test-00242: not read as 3
    cut_off = "Hazel'in yaptığı toplam limonata miktarını x olarak adlandıralım.\n* İnşaat ekibine: x/2"
    assert extract_answer(cut_off).value is None                                 # train-02005, cut off by the limit
