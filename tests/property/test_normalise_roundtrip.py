"""Property-based tests for offset preservation (FR-1). A silent remap bug here would invalidate
every downstream metric, so these run on every build."""

import unicodedata

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from legalsum.data.normalise import normalise

# Bias generation towards the characters that actually stress the mapping in CUAD.
TRICKY = [
    chr(c)
    for c in (
        0x20,
        0x09,
        0x0A,
        0x0D,
        0x0C,
        0xA0,
        0x2002,
        0x2003,
        0x200A,
        0x202F,  # spaces
        0x200B,
        0x00AD,
        0xFEFF,  # zero-width space, soft hyphen, BOM (format chars)
        0x2026,
        0xFB01,
        0x00A8,
        0x00AF,
        0x2122,
        0x00BD,
        0x3000,
        0x2011,  # NFKC changes
        0x65,
        0x0301,
        0x61,
        0x0308,  # base letters + combining marks
    )
]
texts = st.text(
    alphabet=st.one_of(st.sampled_from(TRICKY), st.characters(codec="utf-8")), max_size=200
)
settings.register_profile("default", max_examples=300, deadline=None)
settings.load_profile("default")


@given(texts)
def test_map_shape_and_monotonicity(text: str) -> None:
    n = normalise(text)
    assert len(n.starts) == len(n.ends) == len(n.text)
    assert all(s < e for s, e in zip(n.starts, n.ends, strict=True))
    assert list(n.starts) == sorted(n.starts) and list(n.ends) == sorted(n.ends)
    assert 0 in n.boundaries and len(n.text) in n.boundaries


@given(texts)
def test_each_char_derives_from_its_source_slice(text: str) -> None:
    n = normalise(text)
    for k, ch in enumerate(n.text):
        assert ch in normalise(text[n.starts[k] : n.ends[k]]).text


@given(texts)
def test_whitespace_is_collapsed_and_format_chars_removed(text: str) -> None:
    out = normalise(text).text
    assert "  " not in out and "\n\n" not in out and " \n" not in out and "\n " not in out
    assert not any(unicodedata.category(c) == "Cf" for c in out)
    assert not any(c.isspace() and c not in " \n" for c in out)


@given(texts)
def test_idempotent(text: str) -> None:
    once = normalise(text).text
    assert normalise(once).text == once


@given(texts, st.data())
def test_normalised_span_roundtrip_is_exact_on_boundaries(text: str, data) -> None:
    n = normalise(text)
    bounds = sorted(n.boundaries)
    a = data.draw(st.sampled_from(bounds))
    b = data.draw(st.sampled_from([x for x in bounds if x >= a]))
    assert n.to_normalised(*n.to_original(a, b)) == (a, b)


@given(texts, st.data())
def test_normalised_span_roundtrip_covers_arbitrary_spans(text: str, data) -> None:
    n = normalise(text)
    assume(n.text)
    a = data.draw(st.integers(0, len(n.text) - 1))
    b = data.draw(st.integers(a + 1, len(n.text)))
    s, e = n.to_original(a, b)
    a2, b2 = n.to_normalised(s, e)
    assert a2 <= a and b <= b2
    # The original slice re-normalises to text that contains the predicted normalised text.
    assert n.text[a:b] in normalise(text[s:e]).text


@given(texts, st.data())
def test_original_span_maps_to_text_it_produced(text: str, data) -> None:
    n = normalise(text)
    s = data.draw(st.integers(0, len(text)))
    e = data.draw(st.integers(s, len(text)))
    a, b = n.to_normalised(s, e)
    s2, e2 = n.to_original(a, b)
    if a < b:
        # The mapped-back span overlaps the query and never exceeds the touched clusters.
        assert s2 < e and e2 > s
        assert n.to_normalised(s2, e2) == (a, b)


def test_known_examples() -> None:
    raw = "Fee  is … $5​.\n\n Se­ction"
    n = normalise(raw)
    assert n.text == "Fee is ... $5.\nSection"
    a = n.text.index("...")
    assert n.to_original(a, a + 3) == (raw.index("…"), raw.index("…") + 1)
    a = n.text.index("Section")
    s, e = n.to_original(a, a + len("Section"))
    assert raw[s:e] == "Se­ction"
    s = raw.index("Fee")
    assert n.to_normalised(s, s + 3) == (0, 3)
