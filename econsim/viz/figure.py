"""Draws a ``DashboardModel`` onto one matplotlib Figure.

Works with any canvas: the Tk window embeds it, and headless runs render
it with Agg for PNG snapshots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import LogLocator, MaxNLocator

from econsim.viz.formatting import COMPACT_TICKS, compact
from econsim.viz.model import ACCENT, MUTED, ColorRole, DashboardModel, PanelSpec
from econsim.viz.theme import FONT_STACK, Theme, style_axes

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = FONT_STACK + list(
    matplotlib.rcParams["font.sans-serif"]
)
matplotlib.rcParams["axes.unicode_minus"] = False

LINE_WIDTH = 2.0
DOT_SIZE = 8  # points (diameter)
RING = 2.0
MIN_LABEL_GAP_PX = 12
LABEL_ROOM = 0.16  # Share of the x-range kept free on the right for end labels
MOVING_AVERAGE = 10


@dataclass
class _PanelArtists:
    spec: PanelSpec
    ax: Axes
    lines: dict[str, Line2D] = field(default_factory=dict)
    end_dots: dict[str, Line2D] = field(default_factory=dict)
    end_labels: dict[str, Text] = field(default_factory=dict)
    hover_dots: dict[str, Line2D] = field(default_factory=dict)
    band = None
    crosshair: Line2D | None = None
    tooltip: Text | None = None


@dataclass
class _KpiArtists:
    label: Text
    value: Text
    delta: Text
    meter_track: Rectangle
    meter_fill: Rectangle


class DashboardFigure:
    def __init__(self, model: DashboardModel, theme: Theme, figsize=(15, 9.4)) -> None:
        self.model = model
        self.theme = theme
        self.figure = Figure(figsize=figsize, dpi=100)
        self.panels: list[_PanelArtists] = []
        self.kpis: list[_KpiArtists] = []
        self.learning_ax: Axes | None = None
        self.hover_day: int | None = None
        self.hover_ax: Axes | None = None
        self.hover_episode: int | None = None
        self._layout_key = None
        # What the main area shows: the chart grid, one chart, or one object.
        self.mode = "grid"
        self.focus_key: str | None = None
        self.inspect_key: tuple[str, int] | None = None
        self._line_series: dict[Line2D, str] = {}  # For click-to-inspect
        self._empty_text: Text | None = None

    # --- Construction ---------------------------------------------------------------

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self._layout_key = None  # Force a rebuild

    def _color(self, role: ColorRole) -> str:
        if role == ACCENT:
            return self.theme.accent
        if role == MUTED:
            return self.theme.muted
        return self.theme.series(int(role))

    # --- What to show ---------------------------------------------------------------

    def show_grid(self) -> None:
        self.mode, self.focus_key, self.inspect_key = "grid", None, None

    def show_focus(self, key: str) -> None:
        self.mode, self.focus_key = "focus", key

    def show_inspect(self, entity_key: tuple[str, int]) -> None:
        self.mode, self.inspect_key = "inspect", entity_key

    def panel_key_at(self, ax: Axes) -> str | None:
        if ax is self.learning_ax:
            return "learning"
        return next((p.spec.key for p in self.panels if p.ax is ax), None)

    def series_at(self, artist) -> str | None:
        """The series name of a clicked line, if it is one."""
        return self._line_series.get(artist)

    def _current_specs(self) -> list[PanelSpec]:
        model = self.model
        tracker = model.tracker
        if self.mode == "inspect" and tracker and self.inspect_key in tracker.entities:
            return model.inspect_specs(self.inspect_key)
        if self.mode == "focus" and self.focus_key in model.catalog:
            return [model.catalog[self.focus_key]]
        self.mode = "grid"
        return model.panels

    def _signature(self, specs: list[PanelSpec]) -> tuple:
        return (
            self.theme.name,
            self.mode,
            tuple((s.key, tuple(s.series)) for s in specs),
            self.model.has_agent,
        )

    # --- Construction ---------------------------------------------------------------

    def build(self, specs: list[PanelSpec] | None = None) -> None:
        t, fig = self.theme, self.figure
        specs = self._current_specs() if specs is None else specs
        fig.clear()
        fig.set_facecolor(t.page)
        self.panels, self.kpis = [], []
        self._line_series = {}
        self.learning_ax = None
        self.hover_day = self.hover_episode = self.hover_ax = None

        placements, cols = _place(specs)
        rows = placements[-1][0] + 1 if placements else 1
        grid = fig.add_gridspec(
            rows + 1, cols, height_ratios=[0.155 * rows + 0.01] + [1] * rows,
            left=0.045, right=0.985, top=0.975, bottom=0.05 if rows > 1 else 0.08,
            hspace=0.6 if rows > 1 else 0.35, wspace=0.2,
        )  # fmt: skip
        self._build_kpis(fig.add_subplot(grid[0, :]))

        self._empty_text = None
        if not specs:
            self._empty_text = fig.text(
                0.5, 0.45, "No charts selected. Pick some in the Charts tab.",
                ha="center", va="center", color=t.muted, fontsize=12,
            )  # fmt: skip

        anchor = None
        bottom_row = {}
        for row, col, span in placements:
            for c in range(col, col + span):
                bottom_row[c] = max(bottom_row.get(c, 0), row)
        for spec, (row, col, span) in zip(specs, placements):
            cell = grid[row + 1, col : col + span]
            if spec.kind == "episodes":
                self.learning_ax = fig.add_subplot(cell)
                self._build_learning(self.learning_ax)
                continue
            ax = fig.add_subplot(cell, sharex=anchor)
            anchor = anchor or ax
            panel = self._build_panel(spec, ax)
            self.panels.append(panel)
            is_bottom = all(bottom_row[c] == row for c in range(col, col + span))
            ax.tick_params(axis="x", labelbottom=is_bottom)
            if is_bottom:
                ax.set_xlabel("Day", color=t.muted, fontsize=8, labelpad=2)

        self._layout_key = self._signature(specs)

    def _title(self, ax: Axes, text: str) -> None:
        ax.set_title(
            text, loc="left", fontsize=10.5, fontweight="bold",
            color=self.theme.ink, pad=20,
        )  # fmt: skip

    def _legend(self, ax: Axes, handles: list, labels: list[str]) -> None:
        crowded = sum(len(label) for label in labels) > 40
        ax.legend(
            handles, labels, loc="lower left", bbox_to_anchor=(0, 1.0),
            ncol=len(labels), frameon=False, fontsize=7 if crowded else 8,
            handlelength=0.9 if crowded else 1.1, handletextpad=0.3 if crowded else 0.4,
            columnspacing=0.6 if crowded else 1.0, borderaxespad=0.15,
            borderpad=0, labelcolor=self.theme.ink_secondary,
        )  # fmt: skip

    def _build_panel(self, spec: PanelSpec, ax: Axes) -> _PanelArtists:
        t = self.theme
        style_axes(ax, t)
        self._title(ax, spec.title)
        artists = _PanelArtists(spec, ax)

        if spec.log_scale:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(numticks=5))
            ax.yaxis.set_minor_locator(LogLocator(subs="auto", numticks=5))
            ax.tick_params(axis="y", which="minor", length=0, labelleft=False)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(COMPACT_TICKS)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))

        drawn = spec.series
        if spec.kind == "balance":
            drawn = spec.series[:2]  # emphasis line + median; p10/p90 become a band
        for name, role in zip(drawn, spec.colors):
            color = self._color(role)
            emphasis = spec.kind == "balance" and role == ACCENT
            (line,) = ax.plot(
                [], [], color=color, linewidth=LINE_WIDTH if emphasis or spec.kind != "balance" else 1.5,
                solid_capstyle="round", solid_joinstyle="round", zorder=3 if emphasis else 2,
            )  # fmt: skip
            artists.lines[name] = line
            line.set_picker(True)
            line.set_pickradius(6)
            self._line_series[line] = name
            (dot,) = ax.plot(
                [], [], "o", markersize=DOT_SIZE, color=color,
                markeredgecolor=t.surface, markeredgewidth=RING, zorder=4,
            )  # fmt: skip
            artists.end_dots[name] = dot
            artists.end_labels[name] = ax.annotate(
                "", xy=(0, 0), xytext=(7, 0), textcoords="offset points",
                va="center", ha="left", fontsize=8, color=t.ink_secondary,
                annotation_clip=False,
            )  # fmt: skip
            (hover,) = ax.plot(
                [], [], "o", markersize=DOT_SIZE, color=color,
                markeredgecolor=t.surface, markeredgewidth=RING, zorder=5, visible=False,
            )  # fmt: skip
            artists.hover_dots[name] = hover

        handles = [
            Line2D([], [], color=self._color(r), linewidth=2.5)
            for r in spec.colors[: len(drawn)]
        ]
        labels = list(drawn)
        if spec.kind == "balance":
            handles.append(Patch(facecolor=t.muted, alpha=0.22, linewidth=0))
            labels.append("10th–90th percentile")
        if 2 <= len(labels) <= 5:  # More than that: the tooltip names them
            self._legend(ax, handles, labels)

        artists.crosshair = ax.axvline(
            0, color=t.muted, linewidth=1, visible=False, zorder=1
        )
        artists.tooltip = self._make_tooltip(ax)
        return artists

    def _make_tooltip(self, ax: Axes) -> Text:
        t = self.theme
        return ax.annotate(
            "", xy=(0, 1), xycoords=("data", "axes fraction"), xytext=(10, -6),
            textcoords="offset points", va="top", ha="left", ma="left", fontsize=8,
            color=t.ink, zorder=10, visible=False, annotation_clip=False,
            linespacing=1.5,
            bbox={"boxstyle": "round,pad=0.5,rounding_size=0.4", "facecolor": t.raised,
                  "edgecolor": t.border, "linewidth": 1},
        )  # fmt: skip

    def _build_learning(self, ax: Axes) -> None:
        """AI profit per firm-day against its rivals', across episodes."""
        t = self.theme
        style_axes(ax, t)
        self._title(ax, "AI profit vs rivals (days of wages per firm-day)")
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(COMPACT_TICKS)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_xlabel("Episode", color=t.muted, fontsize=8, labelpad=2)
        ax.axhline(0, color=t.baseline, linewidth=1, zorder=1)
        line = {"linewidth": LINE_WIDTH, "solid_capstyle": "round"}
        dot = {
            "markersize": DOT_SIZE,
            "markeredgecolor": t.surface,
            "markeredgewidth": RING,
        }
        (self._rival_line,) = ax.plot([], [], color=t.muted, zorder=2, **line)
        (self._ai_line,) = ax.plot([], [], color=t.accent, zorder=3, **line)
        (self._eval_dots,) = ax.plot([], [], "o", color=t.accent, zorder=5, **dot)
        (self._rival_end,) = ax.plot([], [], "o", color=t.muted, zorder=4, **dot)
        self._learning_labels = [
            ax.annotate(
                "", xy=(0, 0), xytext=(7, 0), textcoords="offset points", va="center",
                fontsize=8, color=t.ink_secondary, annotation_clip=False,
            )
            for _ in range(2)
        ]  # fmt: skip
        self._learning_empty = ax.text(
            0.5, 0.5, "Appears after the first episode", transform=ax.transAxes,
            ha="center", va="center", color=t.muted, fontsize=9,
        )  # fmt: skip
        self._learning_tooltip = self._make_tooltip(ax)
        self._learning_tooltip.xycoords = ("data", "axes fraction")
        self._legend(
            ax,
            [
                Line2D([], [], color=t.accent, linewidth=2.5),
                Line2D([], [], color=t.accent, linewidth=0, marker="o", markersize=6),
                Line2D([], [], color=t.muted, linewidth=2.5),
            ],
            [f"AI training ({MOVING_AVERAGE}-ep avg)", "AI evaluation", "Rivals"],
        )

    def _build_kpis(self, ax: Axes) -> None:
        t = self.theme
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        count = len(self.model.kpis())
        gap = 0.008
        width = (1 - gap * (count - 1)) / count
        for i in range(count):
            x = i * (width + gap)
            ax.add_patch(
                FancyBboxPatch(
                    (x, 0.02), width, 0.96, boxstyle="round,pad=0,rounding_size=0.012",
                    facecolor=t.surface, edgecolor=t.border, linewidth=1,
                    transform=ax.transAxes, mutation_aspect=8,
                )
            )  # fmt: skip
            pad = 0.012
            label = ax.text(
                x + pad, 0.80, "", fontsize=9, color=t.ink_secondary, va="center"
            )
            value = ax.text(
                x + pad,
                0.52,
                "",
                fontsize=19,
                fontweight="bold",
                color=t.ink,
                va="center",
            )
            delta = ax.text(
                x + pad, 0.2, "", fontsize=8.5, color=t.ink_secondary, va="center"
            )
            track = Rectangle((x + pad, 0.1), width - 2 * pad, 0.06, facecolor=t.meter_track,
                              linewidth=0, visible=False)  # fmt: skip
            fill = Rectangle((x + pad, 0.1), 0, 0.06, facecolor=t.series(0),
                             linewidth=0, visible=False)  # fmt: skip
            ax.add_patch(track)
            ax.add_patch(fill)
            self.kpis.append(_KpiArtists(label, value, delta, track, fill))

    # --- Updating -----------------------------------------------------------------------

    def render(self) -> None:
        """Push the model's current data into the artists (does not draw the canvas)."""
        specs = self._current_specs()
        if self._signature(specs) != self._layout_key:
            self.build(specs)
        self._update_kpis()
        days = list(self.model.days)
        if days and self.panels:
            span = max(days[-1] - days[0], 10)
            self.panels[0].ax.set_xlim(days[0], days[-1] + span * LABEL_ROOM)
        for panel in self.panels:
            self._update_panel(panel, days)
        if self.learning_ax is not None:
            self._update_learning()

    def _update_kpis(self) -> None:
        t = self.theme
        for artists, kpi in zip(self.kpis, self.model.kpis()):
            artists.label.set_text(kpi.label)
            artists.value.set_text(kpi.value)
            artists.delta.set_text(kpi.delta or kpi.caption)
            if kpi.delta_good is None:
                artists.delta.set_color(t.ink_secondary)
            else:
                artists.delta.set_color(t.good if kpi.delta_good else t.bad)
            has_meter = kpi.meter is not None
            artists.meter_track.set_visible(has_meter)
            artists.meter_fill.set_visible(has_meter)
            if has_meter:
                artists.meter_fill.set_width(
                    artists.meter_track.get_width() * kpi.meter
                )
                artists.delta.set_y(0.27)
            else:
                artists.delta.set_y(0.2)

    def _update_panel(self, panel: _PanelArtists, days: list[int]) -> None:
        ax, spec, model = panel.ax, panel.spec, self.model
        low, high = math.inf, -math.inf
        for name, line in panel.lines.items():
            values = model.series(spec.key, name)
            line.set_data(days, values)
            finite = [v for v in values if _is_plottable(v, spec.log_scale)]
            if finite:
                low, high = min(low, *finite), max(high, *finite)

        if spec.kind == "balance":
            if panel.band is not None:
                panel.band.remove()
            p10 = np.array(model.series(spec.key, "p10"), dtype=float)
            p90 = np.array(model.series(spec.key, "p90"), dtype=float)
            panel.band = ax.fill_between(
                days,
                p10,
                p90,
                color=self.theme.muted,
                alpha=0.18,
                linewidth=0,
                zorder=1,
            )
            finite = [v for v in np.concatenate([p10, p90]) if _is_plottable(v, True)]
            if finite:
                low, high = min(low, *finite), max(high, *finite)

        if low <= high:
            if spec.log_scale:
                ax.set_ylim(low / 1.6, high * 1.6)
            else:
                pad = (high - low) * 0.08 or max(abs(high) * 0.1, 1)
                # Non-negative quantities keep a zero baseline.
                bottom = max(low - pad, 0) if low >= 0 else low - pad
                ax.set_ylim(bottom, high + pad)

        self._update_end_labels(panel, days)
        self._update_hover(panel, days)

    def _update_end_labels(self, panel: _PanelArtists, days: list[int]) -> None:
        spec, ax = panel.spec, panel.ax
        placed: list[float] = []
        # Sort by importance: emphasis first, then by series order.
        for name in panel.lines:
            dot, label = panel.end_dots[name], panel.end_labels[name]
            values = self.model.series(spec.key, name)
            if not days or not _is_plottable(values[-1], spec.log_scale):
                dot.set_data([], [])
                label.set_visible(False)
                continue
            x, y = days[-1], values[-1]
            dot.set_data([x], [y])
            show_label = len(panel.lines) <= 4
            if show_label:
                y_px = ax.transData.transform((x, y))[1]
                show_label = all(
                    abs(y_px - other) >= MIN_LABEL_GAP_PX for other in placed
                )
                if show_label:
                    placed.append(y_px)
            label.set_visible(show_label)
            label.xy = (x, y)
            label.set_text(compact(y))

    def _update_hover(self, panel: _PanelArtists, days: list[int]) -> None:
        day = self.hover_day
        active = day is not None and day in days
        panel.crosshair.set_visible(active)
        panel.tooltip.set_visible(active and panel.ax is self.hover_ax)
        for dot in panel.hover_dots.values():
            dot.set_visible(active)
        if not active:
            return
        index = days.index(day)
        panel.crosshair.set_xdata([day, day])
        rows = [f"Day {day}"]
        spec = panel.spec
        names = list(panel.lines)
        if spec.kind == "balance":
            names = names + ["p90", "p10"]
        for name in names:
            value = self.model.series(spec.key, name)[index]
            if name in panel.hover_dots:
                panel.hover_dots[name].set_data([day], [value])
            label = {"p10": "10th percentile", "p90": "90th percentile"}.get(name, name)
            rows.append(f"{label}:  {compact(value)}")
        if panel.tooltip.get_visible():
            self._place_tooltip(panel.tooltip, panel.ax, day, "\n".join(rows))

    def _place_tooltip(self, tooltip: Text, ax: Axes, x: float, text: str) -> None:
        tooltip.set_text(text)
        tooltip.xy = (x, 1)
        left, right = ax.get_xlim()
        flip = (x - left) / max(right - left, 1e-9) > 0.55
        tooltip.set_position((-10, -6) if flip else (10, -6))
        tooltip.set_horizontalalignment("right" if flip else "left")

    def _update_learning(self) -> None:
        ax = self.learning_ax
        history = self.model.history
        self._learning_empty.set_visible(not history)
        train = [
            (i, h["ai_profit"]) for i, h in enumerate(history) if not h["evaluation"]
        ]
        evals = [(i, h["ai_profit"]) for i, h in enumerate(history) if h["evaluation"]]
        rival = _moving_average([h["rival_profit"] for h in history], MOVING_AVERAGE)
        ai_avg = _moving_average([p for _, p in train], MOVING_AVERAGE)

        self._ai_line.set_data([i for i, _ in train], ai_avg)
        self._eval_dots.set_data([i for i, _ in evals], [p for _, p in evals])
        self._rival_line.set_data(range(len(history)), rival)
        for label in self._learning_labels:
            label.set_visible(False)
        if not history:
            self._rival_end.set_data([], [])
            return

        last = len(history) - 1
        self._rival_end.set_data([last], [rival[-1]])
        ends = [(last, rival[-1])]
        if train:
            ends.append((train[-1][0], ai_avg[-1]))
        for label, (x, y) in zip(self._learning_labels, ends):
            label.xy = (x, y)
            label.set_text(compact(y))
            label.set_visible(True)

        right = max(last, 4)
        ax.set_xlim(-0.5, right + max(right * LABEL_ROOM, 1.5))
        values = rival + ai_avg + [p for _, p in evals]
        low, high = min(min(values), 0), max(max(values), 0)
        pad = (high - low) * 0.1 or 1
        ax.set_ylim(low - pad, high + pad)

        episode = self.hover_episode
        show = episode is not None and 0 <= episode < len(history)
        self._learning_tooltip.set_visible(show)
        if show:
            h = history[episode]
            kind = "evaluation" if h["evaluation"] else "training"
            status = ", bankrupt" if h.get("bankrupt") else ""
            self._place_tooltip(
                self._learning_tooltip, ax, episode,
                f"Episode {episode} ({kind}{status})\n"
                f"AI profit:  {h['ai_profit']:.2f}\n"
                f"Rivals' profit:  {h['rival_profit']:.2f}\n"
                f"AI market share:  {100 * h['ai_share']:.0f}%",
            )  # fmt: skip

    # --- Hover --------------------------------------------------------------------------

    def hover(self, ax: Axes | None, xdata: float | None) -> bool:
        """Point the crosshair at ``xdata`` in ``ax``. Returns True if anything changed."""
        previous = (self.hover_day, self.hover_ax, self.hover_episode)
        self.hover_day = self.hover_ax = self.hover_episode = None
        if ax is not None and xdata is not None:
            if ax is self.learning_ax:
                self.hover_ax = ax
                self.hover_episode = int(round(xdata))
            elif any(ax is p.ax for p in self.panels) and self.model.days:
                days = list(self.model.days)
                self.hover_ax = ax
                self.hover_day = min(days, key=lambda d: abs(d - xdata))
        return previous != (self.hover_day, self.hover_ax, self.hover_episode)

    # --- Export -------------------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        hover = (self.hover_day, self.hover_ax, self.hover_episode)
        self.hover(None, None)
        self.render()
        self.figure.savefig(path, dpi=110, facecolor=self.theme.page)
        self.hover_day, self.hover_ax, self.hover_episode = hover


def _is_plottable(value: float, log_scale: bool) -> bool:
    return math.isfinite(value) and (value > 0 or not log_scale)


def _moving_average(values: list[float], window: int) -> list[float]:
    out, total = [], 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def _place(specs: list[PanelSpec]) -> tuple[list[tuple[int, int, int]], int]:
    """Grid positions (row, column, span) for the charts, row by row.
    Wide charts span two columns when there are three."""
    count = len(specs)
    cols = 1 if count <= 1 else 2 if count <= 4 else 3
    placements = []
    row = col = 0
    for spec in specs:
        span = 2 if spec.wide and cols == 3 else 1
        if col + span > cols:
            row, col = row + 1, 0
        placements.append((row, col, span))
        col += span
        if col >= cols:
            row, col = row + 1, 0
    return placements, cols
