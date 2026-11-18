"""Split normalised contract text into retrieval units (lines, then sentences)."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Sentence end: . ; or : followed by whitespace and an uppercase letter, digit or "(".
# Deliberately simple; abbreviations ("Inc. Company") occasionally split, which BM25 tolerates.
_SENT_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z0-9(\"])")
_HAS_WORD = re.compile(r"\w")


@dataclass(frozen=True)
class Segment:
    start: int  # offsets into NORMALISED text
    end: int
    text: str


def segments(norm_text: str, max_chars: int = 1500) -> list[Segment]:
    out: list[Segment] = []
    line_start = 0
    for line in norm_text.split("\n"):
        pieces_start = line_start
        for piece in _SENT_END.split(line):
            idx = norm_text.index(piece, pieces_start) if piece else pieces_start
            pieces_start = idx + len(piece)
            # hard cap very long run-on "sentences" (tables, schedules)
            for s in range(0, len(piece), max_chars):
                chunk = piece[s : s + max_chars]
                lead = len(chunk) - len(chunk.lstrip())
                chunk = chunk.strip()
                if _HAS_WORD.search(chunk):
                    begin = idx + s + lead
                    out.append(Segment(begin, begin + len(chunk), chunk))
        line_start += len(line) + 1
    return out
