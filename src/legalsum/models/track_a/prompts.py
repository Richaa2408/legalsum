"""Track A prompt, target format and output parsing.

The model answers with a fixed JSON object ``{"quotes": [...]}`` whose items must be copied
verbatim from the excerpt (FR-6). Generation is prefilled with ``ANSWER_PREFIX`` so the output
always starts in the schema; parsing never trusts the model: quotes that cannot be found in the
excerpt are dropped and counted (they are unsupported by construction).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

SYSTEM = (
    "You locate clauses in commercial contracts. Copy passages exactly as they appear in the "
    "excerpt; never paraphrase or invent text. Answer with JSON only."
)
ANSWER_PREFIX = '{"quotes": ['
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')


def category_definition(question: str) -> str:
    return question.split("Details:", 1)[-1].strip()


def user_prompt(category: str, definition: str, excerpt: str) -> str:
    return (
        f"Clause category: {category}\n"
        f"Definition: {definition}\n\n"
        f"<excerpt>\n{excerpt}\n</excerpt>\n\n"
        "List every passage inside <excerpt> that belongs to this category, copied exactly, as "
        '{"quotes": ["..."]}. If there is none, answer {"quotes": []}.'
    )


def messages(category: str, definition: str, excerpt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(category, definition, excerpt)},
    ]


def target(quotes: list[str]) -> str:
    return json.dumps({"quotes": quotes}, ensure_ascii=False)


@dataclass(frozen=True)
class Parsed:
    quotes: list[str]
    status: str  # "ok" | "recovered" | "failed"


def parse(generated_after_prefix: str) -> Parsed:
    """Parse the model's continuation of ``ANSWER_PREFIX``."""
    text = ANSWER_PREFIX + generated_after_prefix
    end = text.find("]}")
    candidate = text[: end + 2] if end >= 0 else text
    try:
        obj = json.loads(candidate)
        quotes = obj.get("quotes", []) if isinstance(obj, dict) else []
        if isinstance(quotes, list) and all(isinstance(q, str) for q in quotes):
            return Parsed([q for q in quotes if q.strip()], "ok")
    except json.JSONDecodeError:
        pass
    # Truncated or malformed: keep complete string literals only.
    recovered = []
    for m in _STRING.finditer(text[len(ANSWER_PREFIX) :]):
        try:
            s = json.loads(f'"{m.group(1)}"')
        except json.JSONDecodeError:
            continue
        if s.strip():
            recovered.append(s)
    return Parsed(recovered, "recovered" if recovered else "failed")


_WS = re.compile(r"\s+")


def locate(quote: str, excerpt: str, taken: set[tuple[int, int]]) -> tuple[int, int] | None:
    """Offsets of ``quote`` in ``excerpt``: exact match first, then whitespace-insensitive.

    Returns the first occurrence not already in ``taken``; ``None`` if the quote is not in the
    excerpt (an unsupported quote, which is dropped by the caller).
    """
    start = 0
    while (i := excerpt.find(quote, start)) >= 0:
        if (i, i + len(quote)) not in taken:
            return i, i + len(quote)
        start = i + 1
    # whitespace-insensitive: compare with all whitespace removed, mapping back to excerpt
    keep = [i for i, ch in enumerate(excerpt) if not ch.isspace()]
    squeezed = "".join(excerpt[i] for i in keep)
    q = _WS.sub("", quote)
    if not q:
        return None
    start = 0
    while (j := squeezed.find(q, start)) >= 0:
        span = (keep[j], keep[j + len(q) - 1] + 1)
        if span not in taken:
            return span
        start = j + 1
    return None
