from hypothesis import given
from hypothesis import strategies as st

from legalsum.data.windows import containing_windows, make_windows


@st.composite
def window_params(draw):
    size = draw(st.integers(1, 300))
    stride = draw(st.integers(1, size))
    length = draw(st.integers(0, 3000))
    return length, size, stride


@given(window_params())
def test_windows_cover_text_and_respect_size(params) -> None:
    length, size, stride = params
    windows = make_windows(length, size, stride)
    assert windows[0][0] == 0 and windows[-1][1] == length
    for (s1, e1), (s2, e2) in zip(windows, windows[1:], strict=False):
        assert s1 < s2 <= e1  # ordered, overlapping or touching: no gaps
        assert e1 - s1 == size and e2 - s2 == size
    assert all(0 <= s < e <= length or (s == e == 0 == length) for s, e in windows)


@given(window_params(), st.data())
def test_short_spans_fit_in_some_window(params, data) -> None:
    length, size, stride = params
    windows = make_windows(length, size, stride)
    max_len = min(size - stride, length)
    start = data.draw(st.integers(0, length))
    end = data.draw(st.integers(start, min(length, start + max_len)))
    assert containing_windows(windows, start, end)
