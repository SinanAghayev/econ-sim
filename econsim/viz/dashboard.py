"""Live dashboard window.

Layout: a sidebar (chart picker, object explorer and inspector) next to the
dashboard figure, with a status bar underneath. The figure shows the chart
grid, one enlarged chart, or the history of a selected object.
"""

from __future__ import annotations

import csv
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import TYPE_CHECKING

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from econsim.controls import HELP, RunControls
from econsim.viz.figure import DashboardFigure
from econsim.viz.model import DashboardModel
from econsim.viz.sidebar import ChartPicker, Explorer, apply_ttk_theme, pick_font_family
from econsim.viz.theme import THEMES, Theme

if TYPE_CHECKING:
    from econsim.agents.ai_seller import AISeller
    from econsim.world import World

MAX_FPS = 12


class Dashboard:
    def __init__(
        self,
        controls: RunControls,
        window: int = 50,
        theme: str = "light",
        export_dir: Path = Path("exports"),
    ) -> None:
        self.controls = controls
        self.export_dir = export_dir
        self.model = DashboardModel(window)
        self.figure = DashboardFigure(self.model, THEMES[theme])
        self._last_draw = 0.0
        self._draw_cost = 0.0
        self._message = ""
        self._message_until = 0.0

        self.root = tk.Tk()
        self.root.title("EconSim")
        screen_w, screen_h = (
            self.root.winfo_screenwidth(),
            self.root.winfo_screenheight(),
        )
        width, height = min(1780, int(screen_w * 0.96)), min(1000, int(screen_h * 0.9))
        self.root.geometry(f"{width}x{height}+20+20")
        self.root.minsize(1100, 680)
        self.family = pick_font_family(self.root)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Key>", self._on_key)

        self.status_bar = tk.Frame(self.root, padx=14, pady=6)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.status = tk.Label(self.status_bar, anchor="w", font=(self.family, 10))
        self.status.pack(side=tk.LEFT)
        self.help = tk.Label(
            self.status_bar,
            text=HELP + "   Esc: back",
            anchor="e",
            font=(self.family, 9),
        )
        self.help.pack(side=tk.RIGHT)

        panes = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True)
        self.sidebar = ttk.Notebook(panes, width=360)
        self.picker = ChartPicker(self.sidebar, self.model, self._charts_changed)
        self.explorer = Explorer(
            self.sidebar, self.model, self._entity_selected, self.family
        )
        self.sidebar.add(self.explorer, text="Explore")
        self.sidebar.add(self.picker, text="Charts")
        panes.add(self.sidebar, weight=0)

        figure_frame = ttk.Frame(panes)
        panes.add(figure_frame, weight=1)
        self.canvas = FigureCanvasTkAgg(self.figure.figure, master=figure_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("figure_leave_event", lambda _e: self._on_motion(None))
        self.canvas.mpl_connect("pick_event", self._on_pick)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._apply_tk_theme(self.figure.theme)

    # --- Simulation hooks -------------------------------------------------------------

    def reset(
        self,
        world: World,
        seller: AISeller | None,
        episode: int,
        days_per_episode: int,
        history: list[dict] | None = None,
        eco=None,
    ) -> None:
        self.model.reset(world, seller, episode, days_per_episode, history, eco)
        self.root.title(f"EconSim — episode {episode}")
        self.picker.rebuild()
        self.explorer.populate()
        if self.figure.mode == "inspect":
            self.explorer.refresh_details(rebuild=True)
        self._draw(force=True)

    def update(self, day: int) -> None:
        """Record today's data, redraw (throttled) if graphs are on, handle input."""
        if self.controls.quit:
            return
        self.model.record(day)
        last_day = day == self.model.days_per_episode - 1
        if self.controls.visualize:
            self._draw(force=last_day or self.controls.slow)
        self._update_status()
        self.root.update()

    def refresh(self) -> None:
        """Redraw now (e.g. after the learning curve got a new episode)."""
        if not self.controls.quit:
            self._draw(force=True)
            self.root.update()

    def idle(self) -> None:
        """Keep the window responsive while the simulation is paused."""
        self._update_status()
        self.root.update()
        time.sleep(0.03)

    def save_snapshot(self, path: Path) -> None:
        self.figure.save(path)
        self._draw(force=True)

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass  # Already closed

    # --- Drawing ----------------------------------------------------------------------

    def _draw(self, force: bool = False) -> None:
        # Adaptive throttle: never spend more than about a third of the time
        # drawing, so large worlds keep simulating at a good pace.
        now = time.monotonic()
        min_gap = max(1 / MAX_FPS, 2 * self._draw_cost)
        if not force and now - self._last_draw < min_gap:
            return
        self.figure.render()
        self.canvas.draw()
        if self.explorer.selected is not None:
            self.explorer.refresh_details()
        self._last_draw = time.monotonic()
        self._draw_cost = self._last_draw - now

    def _apply_tk_theme(self, theme: Theme) -> None:
        apply_ttk_theme(self.root, theme, self.family)
        self.picker.set_background(theme.page)
        self.explorer.style_links(theme)
        self.root.configure(bg=theme.page)
        self.canvas.get_tk_widget().configure(bg=theme.page, highlightthickness=0)
        self.status_bar.configure(bg=theme.page)
        self.status.configure(bg=theme.page, fg=theme.ink)
        self.help.configure(bg=theme.page, fg=theme.muted)

    def _update_status(self) -> None:
        text = self.controls.status
        if self._message and time.monotonic() < self._message_until:
            text = f"{text}   ·   {self._message}"
        if self.status.cget("text") != text:
            self.status.configure(text=text)

    def _flash(self, message: str) -> None:
        self._message = message
        self._message_until = time.monotonic() + 6
        self._update_status()

    # --- Input --------------------------------------------------------------------------

    def _on_key(self, event: tk.Event) -> None:
        if isinstance(event.widget, tk.Entry | ttk.Entry):
            return  # Typing in the search box
        key = event.keysym.lower()
        if key == "escape":
            self.explorer.select(None)
            self._show_grid()
        elif key == "t":
            theme = THEMES["dark" if self.figure.theme.name == "light" else "light"]
            self.figure.set_theme(theme)
            self._apply_tk_theme(theme)
            self._draw(force=True)
        elif key == "e":
            self.export()
        elif self.controls.handle_key(key):
            if self.controls.visualize:
                self._draw(force=True)
        self._update_status()

    def _on_motion(self, event) -> None:
        ax = getattr(event, "inaxes", None)
        xdata = getattr(event, "xdata", None)
        if self.figure.hover(ax, xdata) and self.controls.visualize:
            # Redraw immediately so the crosshair follows the mouse, even when paused.
            self._draw(force=True)

    def _on_close(self) -> None:
        self.controls.quit = True

    # --- Navigation -------------------------------------------------------------------

    def _show_grid(self) -> None:
        self.figure.show_grid()
        self._draw(force=True)

    def _charts_changed(self) -> None:
        """The chart selection changed: show the grid with the new charts."""
        self.explorer.select(None)
        self._show_grid()

    def _entity_selected(self, key) -> None:
        """The explorer selected an object (or nothing)."""
        if key is None:
            if self.figure.mode == "inspect":
                self.figure.show_grid()
        else:
            self.figure.show_inspect(key)
        self._draw(force=True)

    def _on_pick(self, event) -> None:
        """Clicking a line opens the object it stands for (a country, firm...)."""
        if event.mouseevent.dblclick or event.mouseevent.button != 1:
            return
        name = self.figure.series_at(event.artist)
        key = self.model.entity_for_series(name) if name else None
        if key is not None:
            self.sidebar.select(self.explorer)
            self.explorer.select(key)

    def _on_click(self, event) -> None:
        """Double-click a chart to enlarge it; double-click again to go back."""
        if not event.dblclick or event.inaxes is None:
            return
        if self.figure.mode == "focus":
            self._show_grid()
            return
        if self.figure.mode == "inspect":
            return
        key = self.figure.panel_key_at(event.inaxes)
        if key is not None:
            self.figure.show_focus(key)
            self._draw(force=True)

    # --- Export -------------------------------------------------------------------------

    def export(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = (
            self.export_dir / f"episode{self.model.episode}_day{self.model.day}_{stamp}"
        )
        self.figure.save(base.with_suffix(".png"))
        header, rows = self.model.table()
        with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        self._draw(force=True)
        self._flash(f"Exported {base.name}.png/.csv to {self.export_dir}")
