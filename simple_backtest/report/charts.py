"""Charts as plain SVG paths with HTML labels.

The drawing stretches to any width while strokes and text keep their size, so the same
file is readable on a phone, on a desk, and on paper, without a chart library.
"""

from html import escape
from math import ceil, floor, log10
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

WIDTH, HEIGHT = 1000, 400
MAX_POINTS = 700


def thin(values: np.ndarray, limit: int = MAX_POINTS) -> np.ndarray:
    """Return the rows to draw: the lowest and highest of each stretch, plus both ends."""
    if len(values) <= limit:
        return np.arange(len(values))
    keep = {0, len(values) - 1}
    for part in np.array_split(np.arange(len(values)), limit // 2):
        keep.add(int(part[values[part].argmin()]))
        keep.add(int(part[values[part].argmax()]))
    return np.array(sorted(keep))


def positions(index: pd.DatetimeIndex) -> np.ndarray:
    """Return every timestamp as a fraction of the whole period."""
    ticks = index.asi8.astype(float)
    return (ticks - ticks[0]) / max(ticks[-1] - ticks[0], 1)


class Scale:
    """Map values to a height between 0 (bottom) and 1 (top)."""

    def __init__(self, low: float, high: float, log: bool = False):
        self.log = log
        self.low, self.high = (log10(low), log10(high)) if log else (low, high)
        if self.high - self.low < 1e-12:
            self.low, self.high = self.low - 0.5, self.high + 0.5

    def __call__(self, values: np.ndarray | float) -> np.ndarray:
        numbers = np.log10(values) if self.log else np.asarray(values, dtype=float)
        return (numbers - self.low) / (self.high - self.low)

    def ticks(self, wanted: int = 5) -> list[float]:
        """Return round values inside the scale."""
        if self.log:
            decades = range(floor(self.low), ceil(self.high) + 1)
            for steps in ((1, 2, 5), (1, 3), (1,)):
                found = [
                    step * 10.0**decade
                    for decade in decades
                    for step in steps
                    if self.low - 1e-9 <= log10(step * 10.0**decade) <= self.high + 1e-9
                ]
                if len(found) <= wanted + 1:
                    break
            if len(found) >= 2:
                return found
            low, high = 10**self.low, 10**self.high
            return [t for t in Scale(low, high).ticks(wanted) if low <= t <= high]
        rough = (self.high - self.low) / wanted
        size = 10.0 ** floor(log10(rough))
        step = next(size * m for m in (1, 2, 2.5, 5, 10) if size * m >= rough)
        first = ceil(self.low / step - 1e-9)
        return [n * step for n in range(first, floor(self.high / step + 1e-9) + 1)]


def path(xs: np.ndarray, heights: np.ndarray) -> str:
    """Return an SVG path through points given as fractions, as steps to keep the file small."""
    points = np.rint(np.column_stack([xs * WIDTH, (1 - heights) * HEIGHT]) * 10).astype(int)
    # The middle of a flat stretch adds nothing to the line.
    level = points[:, 1]
    keep = np.ones(len(points), dtype=bool)
    keep[1:-1] = (level[1:-1] != level[:-2]) | (level[1:-1] != level[2:])
    points = points[keep]
    steps = np.diff(points, axis=0)
    first = f"M{points[0, 0] / 10:g} {points[0, 1] / 10:g}"
    return first + "".join(f"l{x / 10:g} {y / 10:g}" for x, y in steps).replace(" -", "-")


def time_ticks(index: pd.DatetimeIndex, wanted: int = 8) -> list[tuple[float, str]]:
    """Return positions and labels for whole years, months, or days."""
    start, end = index[0], index[-1]
    days = max((end - start).days, 1)
    span = max(end.value - start.value, 1)
    options = [(365 * years, f"{years}YS", "%Y") for years in (1, 2, 5, 10, 20)]
    options = [(30, "MS", "%b %Y"), (91, "QS", "%b %Y"), (182, "2QS", "%b %Y"), *options]
    if days < 60:
        options = [(1, "D", "%d %b"), (7, "7D", "%d %b"), (14, "14D", "%d %b")]
    _, rule, pattern = next((o for o in options if days / o[0] <= wanted), options[-1])
    marks = pd.date_range(start.normalize(), end, freq=rule)
    return [
        ((mark.value - start.value) / span, mark.strftime(pattern))
        for mark in marks
        if 0 <= (mark.value - start.value) / span <= 0.96
    ]


def frame(
    drawing: str,
    *,
    label: str,
    rows: Sequence[tuple[float, str]] = (),
    columns: Iterable[tuple[float, str]] = (),
    overlay: str = "",
    kind: str = "",
) -> str:
    """Wrap a drawing with its grid, axis labels, and a text alternative."""
    grid = "".join(f'<path class="grid" d="M0 {(1 - at) * HEIGHT:.1f}H{WIDTH}"/>' for at, _ in rows)
    side = "".join(f'<span style="bottom:{at:.2%}">{escape(text)}</span>' for at, text in rows)
    # The last label stays inside the chart on a phone.
    foot = "".join(
        f'<span style="left:min({at:.2%},100% - 1.75rem)">{escape(text)}</span>'
        for at, text in columns
    )
    return (
        f'<div class="chart {kind}"><div class="chart-side" aria-hidden="true">{side}</div>'
        f'<div class="chart-plot"><svg viewBox="0 0 {WIDTH} {HEIGHT}" preserveAspectRatio="none" '
        f'role="img" aria-label="{escape(label)}">{grid}{drawing}</svg>{overlay}</div>'
        f'<div class="chart-foot" aria-hidden="true">{foot}</div></div>'
    )


def scale_rows(scale: Scale, text: Callable[[float], str]) -> list[tuple[float, str]]:
    """Return axis positions and labels for a scale."""
    return [(float(scale(tick)), text(tick)) for tick in scale.ticks()]


def bands(flags: np.ndarray, xs: np.ndarray, kind: str) -> str:
    """Shade every stretch where ``flags`` is true."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(int), [0]])))
    shapes = []
    for first, last in zip(edges[::2], edges[1::2]):
        left, right = xs[first] * WIDTH, xs[min(last, len(xs) - 1)] * WIDTH
        shapes.append(f"M{left:.1f} 0H{max(right, left + 0.6):.1f}V{HEIGHT}H{left:.1f}Z")
    return f'<path class="{kind}" d="{"".join(shapes)}"/>' if shapes else ""
