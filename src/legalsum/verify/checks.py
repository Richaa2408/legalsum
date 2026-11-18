"""Deterministic evidence-consistency checks for a summary sentence against its cited evidence.

They target perturbations NLI models are known to miss on legal text (CLAUSE, Choudhury et
al. 2025): changed numbers / durations, introduced negation, and a changed modal force
("shall" -> "may" and back). Each check returns a flag name or nothing; flags are reasons, not
scores. They are heuristics: their own false-positive rate is measured with the NLI checker.
"""

from __future__ import annotations

import re

_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
)
_WORD_NUMBERS = {w: str(i) for i, w in enumerate(_SMALL.split())} | {
    "thirty": "30",
    "forty": "40",
    "forty-five": "45",
    "fifty": "50",
    "sixty": "60",
    "ninety": "90",
    "hundred": "100",
}
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORDS = re.compile(r"[a-z]+(?:-[a-z]+)?")
_NEGATION = re.compile(
    r"\b(not|no|never|nor|neither|without|cannot|can't|won't|shall\s+not|may\s+not|"
    r"prohibited|forbidden|except)\b|n't\b",
    re.I,
)
_OBLIGATION = re.compile(
    r"\b(shall(?!\s+not)|must|required|requires|obligated|obliged|will(?!\s+not))\b", re.I
)
_PERMISSION = re.compile(
    r"\b(may(?!\s+not)|can(?!not)|permitted|allowed|option|discretion)\b", re.I
)


def numbers(text: str) -> set[str]:
    """Numbers as digit strings (commas removed), including small number words."""
    low = text.lower()
    out = {m.group(0).replace(",", "").rstrip(".") for m in _NUM.finditer(low)}
    out |= {_WORD_NUMBERS[w] for w in _WORDS.findall(low) if w in _WORD_NUMBERS}
    return out


def check_numbers(sentence: str, evidence: str) -> str | None:
    missing = numbers(sentence) - numbers(evidence)
    return f"number_not_in_evidence:{','.join(sorted(missing))}" if missing else None


def check_negation(sentence: str, evidence: str) -> str | None:
    if _NEGATION.search(sentence) and not _NEGATION.search(evidence):
        return "negation_not_in_evidence"
    return None


def check_modality(sentence: str, evidence: str) -> str | None:
    s_obl, s_perm = bool(_OBLIGATION.search(sentence)), bool(_PERMISSION.search(sentence))
    e_obl, e_perm = bool(_OBLIGATION.search(evidence)), bool(_PERMISSION.search(evidence))
    if s_obl and not s_perm and e_perm and not e_obl:
        return "obligation_not_in_evidence"
    if s_perm and not s_obl and e_obl and not e_perm:
        return "permission_not_in_evidence"
    return None


CHECKS = (check_numbers, check_negation, check_modality)


def run_checks(sentence: str, evidence: str) -> list[str]:
    return [flag for check in CHECKS if (flag := check(sentence, evidence))]
