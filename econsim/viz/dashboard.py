"""Live dashboard window: the dashboard figure embedded in Tk, plus key controls."""

from __future__ import annotations

import csv
import time
import tkinter as tk
from pathlib import Path
from typing import TYPE_CHECKING

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from econsim.controls import HELP, RunControls
from econsim.viz.figure import DashboardFigure
from econsim.viz.model import DashboardModel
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
        width, height = min(1500, int(screen_w * 0.94)), min(980, int(screen_h * 0.88))
        self.root.geometry(f"{width}x{height}+20+20")
        self.root.minsize(1000, 680)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Key>", self._on_key)

        self.status_bar = tk.Frame(self.root, padx=14, pady=6)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.status = tk.Label(self.status_bar, anchor="w", font=("Segoe UI", 10))
        self.status.pack(side=tk.LEFT)
        self.help = tk.Label(
            self.status_bar, text=HELP, anchor="e", font=("Segoe UI", 9)
        )
        self.help.pack(side=tk.RIGHT)

        self.canvas = FigureCanvasTkAgg(self.figure.figure, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("figure_leave_event", lambda _e: self._on_motion(None))
        self._apply_tk_theme(self.figure.theme)

    # --- Simulation hooks -------------------------------------------------------------

    def reset(
        self,
        world: World,
        seller: AISeller | None,
        episode: int,
        days_per_episode: int,
        episode_rewards: list[float] | None = None,
    ) -> None:
        self.model.reset(world, seller, episode, days_per_episode, episode_rewards)
        self.root.title(f"EconSim — episode {episode}")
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
        self._last_draw = time.monotonic()
        self._draw_cost = self._last_draw - now

    def _apply_tk_theme(self, theme: Theme) -> None:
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
        key = event.keysym.lower()
        if key == "t":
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
