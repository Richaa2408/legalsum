"""Overlapping fixed-size windows over normalised text.

Guarantee (tested): any span of length <= ``size - stride`` lies entirely inside at least one
window, so no short clause is cut by every window that sees it.
"""

from __future__ import annotations


def make_windows(length: int, size: int, stride: int) -> list[tuple[int, int]]:
    if size <= 0 or not 0 < stride <= size:
        raise ValueError("require size > 0 and 0 < stride <= size")
    if length <= size:
        return [(0, length)]
    windows = [(s, s + size) for s in range(0, length - size + 1, stride)]
    if windows[-1][1] < length:
        windows.append((length - size, length))
    return windows


def containing_windows(windows: list[tuple[int, int]], start: int, end: int) -> list[int]:
    """Indices of windows that fully contain ``[start, end)``."""
    return [i for i, (ws, we) in enumerate(windows) if ws <= start and end <= we]
