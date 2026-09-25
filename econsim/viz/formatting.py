from __future__ import annotations

import math

from matplotlib.ticker import FuncFormatter

_SUFFIXES = ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K"))


def compact(value: float | None, digits: int = 3) -> str:
    """1284 -> '1.28K', 4_200_000 -> '4.2M', None/NaN -> '—'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    for threshold, suffix in _SUFFIXES:
        if magnitude >= threshold:
            return f"{sign}{_trim(magnitude / threshold, digits)}{suffix}"
    if magnitude >= 100 or magnitude == int(magnitude):
        return f"{sign}{magnitude:,.0f}"
    if magnitude < 0.005:
        return "≈0"
    if magnitude < 1:
        return f"{sign}{magnitude:.2g}"
    return f"{sign}{_trim(magnitude, digits)}"


def _trim(number: float, digits: int) -> str:
    decimals = max(0, digits - len(str(int(number))))
    text = f"{number:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def signed(value: float | None) -> str:
    if value is None:
        return "—"
    return ("+" if value >= 0 else "") + compact(value)


def percent_change(current: float, previous: float) -> float | None:
    if previous == 0 or math.isnan(previous) or math.isnan(current):
        return None
    return (current - previous) / abs(previous) * 100


def _tick(value: float, _pos=None) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return compact(value, 2)
    return f"{value:.3g}"


COMPACT_TICKS = FuncFormatter(_tick)
