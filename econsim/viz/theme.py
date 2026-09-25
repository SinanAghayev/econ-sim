"""Colour tokens and matplotlib styling for the dashboard.

The categorical order was checked with a colour-vision-deficiency validator
(adjacent pairs pass in both modes). In light mode, slots 3 and 4 are below 3:1
contrast against the surface. That is why every multi-series chart also gets
direct end labels and a legend.
"""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.axes import Axes


@dataclass(frozen=True)
class Theme:
    name: str
    page: str  # window background
    surface: str  # chart background
    raised: str  # tooltip background
    ink: str  # primary text
    ink_secondary: str
    muted: str  # axis labels, de-emphasised series
    grid: str
    baseline: str
    border: str
    accent: str  # the AI seller (emphasis colour)
    good: str  # text for favourable deltas
    bad: str  # text for unfavourable deltas
    meter_track: str
    categorical: tuple[str, ...]

    def series(self, index: int) -> str:
        """Colour for the entity at ``index``; fixed order, never cycled."""
        if index >= len(self.categorical):
            return self.muted  # Past the palette: fold into grey "other"
        return self.categorical[index]


LIGHT = Theme(
    name="light",
    page="#f9f9f7",
    surface="#fcfcfb",
    raised="#ffffff",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    muted="#898781",
    grid="#e1e0d9",
    baseline="#c3c2b7",
    border="#dcdbd5",
    accent="#4a3aa7",
    good="#006300",
    bad="#d03b3b",
    meter_track="#cde2fb",
    categorical=(
        "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
        "#e87ba4", "#008300", "#4a3aa7", "#e34948",
    ),
)  # fmt: skip

DARK = Theme(
    name="dark",
    page="#0d0d0d",
    surface="#1a1a19",
    raised="#262624",
    ink="#ffffff",
    ink_secondary="#c3c2b7",
    muted="#898781",
    grid="#2c2c2a",
    baseline="#383835",
    border="#3a3a37",
    accent="#9085e9",
    good="#0ca30c",
    bad="#e66767",
    meter_track="#184f95",
    categorical=(
        "#3987e5", "#d95926", "#199e70", "#c98500",
        "#d55181", "#008300", "#9085e9", "#e66767",
    ),
)  # fmt: skip

THEMES = {"light": LIGHT, "dark": DARK}

FONT_STACK = ["Segoe UI", "Helvetica Neue", "Inter", "Arial", "DejaVu Sans"]


def style_axes(ax: Axes, theme: Theme) -> None:
    """Quiet chrome: hairline horizontal grid, baseline only, muted ticks."""
    ax.set_facecolor(theme.surface)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme.baseline)
    ax.spines["bottom"].set_linewidth(1)
    ax.grid(axis="y", color=theme.grid, linewidth=1, linestyle="-")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=theme.muted, labelsize=8, length=0, pad=4)
    ax.tick_params(axis="x", length=3, color=theme.baseline)
