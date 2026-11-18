"""Offset-preserving text normalisation.

The original contract string is split into *clusters*, each normalised on its own:

- a run of whitespace and/or invisible format characters (Unicode category ``Cf``: zero-width
  space, soft hyphen, ...) becomes ``"\\n"`` if it contains a line break, ``" "`` if it contains
  any other whitespace, and ``""`` if it is only format characters;
- any other character, together with the combining marks that follow it, becomes its NFKC form
  (which may be longer, e.g. ``"…"`` -> ``"..."``), unless NFKC would introduce whitespace or
  format characters, in which case the cluster is kept as-is.

Every normalised character records the ``[start, end)`` span of the original cluster it came
from, so a span in normalised text maps back to an exact original span and vice versa. Because
normalisation is cluster-local, a model can work entirely on normalised text and every offset it
emits is still a character offset into the untouched original.
"""

from __future__ import annotations

import bisect
import unicodedata
from dataclasses import dataclass

NORMALISER_VERSION = "1"
_LINE_BREAKS = frozenset("\n\r\f\v\x1c\x1d\x1e\x85  ")


def _is_format(ch: str) -> bool:
    return unicodedata.category(ch) == "Cf"


def _is_gap(ch: str) -> bool:
    return ch.isspace() or _is_format(ch)


def _clusters(text: str) -> list[tuple[int, int, str]]:
    """Split ``text`` into ``(start, end, normalised)`` clusters covering it exactly."""
    out: list[tuple[int, int, str]] = []
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        if _is_gap(text[i]):
            while j < n and _is_gap(text[j]):
                j += 1
            run = text[i:j]
            if any(ch in _LINE_BREAKS for ch in run):
                norm = "\n"
            elif any(ch.isspace() for ch in run):
                norm = " "
            else:
                norm = ""
        else:
            while j < n and unicodedata.combining(text[j]) and not _is_gap(text[j]):
                j += 1
            norm = unicodedata.normalize("NFKC", text[i:j])
            if any(_is_gap(ch) for ch in norm):
                # e.g. U+00AF MACRON -> " ̄": keeping the original avoids injecting
                # whitespace that the gap rule above would otherwise have collapsed.
                norm = text[i:j]
        out.append((i, j, norm))
        i = j
    return out


@dataclass(frozen=True)
class NormalisedText:
    """Normalised text plus a per-character map back to the original string."""

    original: str
    text: str
    starts: tuple[int, ...]  # starts[k]: original start of the cluster that produced text[k]
    ends: tuple[int, ...]  # ends[k]: original end (exclusive) of that cluster
    boundaries: frozenset[int]  # normalised offsets at which some cluster begins (plus len)

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Map a normalised span to the smallest original span that produced it."""
        if not 0 <= start <= end <= len(self.text):
            raise ValueError(f"span ({start}, {end}) outside normalised text")
        if start == end:
            pos = self.starts[start] if start < len(self.text) else len(self.original)
            return pos, pos
        return self.starts[start], self.ends[end - 1]

    def to_normalised(self, start: int, end: int) -> tuple[int, int]:
        """Map an original span to the normalised characters whose clusters overlap it."""
        if not 0 <= start <= end <= len(self.original):
            raise ValueError(f"span ({start}, {end}) outside original text")
        first = bisect.bisect_right(self.ends, start)
        last = bisect.bisect_left(self.starts, end)
        return (first, last) if first < last else (first, first)


def normalise(text: str) -> NormalisedText:
    parts: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    boundaries: set[int] = set()
    offset = 0
    for s, e, norm in _clusters(text):
        boundaries.add(offset)
        parts.append(norm)
        starts.extend([s] * len(norm))
        ends.extend([e] * len(norm))
        offset += len(norm)
    boundaries.add(offset)
    return NormalisedText(
        original=text,
        text="".join(parts),
        starts=tuple(starts),
        ends=tuple(ends),
        boundaries=frozenset(boundaries),
    )
