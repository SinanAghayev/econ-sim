"""Live dashboard: one Tk window with a grid of charts.

Replaces the old setup of one ``tk.Tk()`` root per chart. The window stays
open across episodes, and key presses in it drive ``RunControls``.
"""

from __future__ import annotations

import tkinter as tk
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from econsim.controls import HELP, RunControls

if TYPE_CHECKING:
    from econsim.agents.ai_seller import AISeller
    from econsim.world import World


class _Panel:
    """One chart: a named series-sampling function plus a rolling history."""

    def __init__(
        self, ax, title: str, sample: Callable[[], dict[str, float]], window: int
    ):
        self.ax = ax
        self.title = title
        self.sample = sample
        self.days: deque[int] = deque(maxlen=window)
        self.history: deque[dict[str, float]] = deque(maxlen=window)

    def record(self, day: int) -> None:
        self.days.append(day)
        self.history.append(self.sample())

    def draw(self) -> None:
        ax = self.ax
        ax.clear()
        ax.set_title(self.title, fontsize=10)
        if not self.history:
            return
        days = list(self.days)
        for label in self.history[-1]:
            ax.plot(days, [h.get(label, np.nan) for h in self.history], label=label)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=8)


class Dashboard:
    def __init__(self, controls: RunControls, window: int = 50) -> None:
        self.controls = controls
        self.window = window

        self.root = tk.Tk()
        self.root.title("EconSim")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Key>", lambda event: controls.handle_key(event.keysym))

        self.figure = Figure(figsize=(13, 7), layout="constrained")
        self.axes = self.figure.subplots(2, 3).flatten()
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tk.Label(self.root, text=HELP).pack(fill=tk.X)

        self.panels: list[_Panel] = []

    def reset(self, world: World, seller: AISeller | None, episode: int) -> None:
        """Start charting a new episode's world."""
        self.figure.suptitle(f"Episode {episode}")
        watched = world.people[0]
        services = watched.provided_services
        home = watched.country.currency

        def in_home_currency(amount: float, currency) -> float:
            rate = home.exchange_rate[currency]
            return amount / rate if rate > 0 else np.nan

        def balances() -> dict[str, float]:
            values = np.array(
                [in_home_currency(p.balance, p.country.currency) for p in world.people]
            )
            if np.isnan(values).all():
                return {watched.name: watched.balance}
            p10, median, p90 = np.nanpercentile(values, [10, 50, 90])
            return {
                "p10": p10,
                "median": median,
                "p90": p90,
                watched.name: watched.balance,
            }

        def per_service(attr: str) -> Callable[[], dict[str, float]]:
            return lambda: {s.name: float(getattr(s, attr)) for s in services}

        if seller is not None:
            last_panel = (
                "AI reward",
                lambda: dict(zip((s.name for s in services), seller.last_rewards)),
            )
        else:
            last_panel = (
                "Currency value",
                lambda: {c.name: c.value for c in world.currencies},
            )

        specs = [
            (f"Balance (in {home.name})", balances),
            (f"{watched.name}: price", per_service("price")),
            (f"{watched.name}: demand", per_service("demand")),
            (
                f"{watched.name}: supply before sales",
                per_service("supply_before_sales"),
            ),
            (f"{watched.name}: revenue", per_service("revenue")),
            last_panel,
        ]
        self.panels = [
            _Panel(ax, title, sample, self.window)
            for ax, (title, sample) in zip(self.axes, specs)
        ]

    def update(self, day: int) -> None:
        """Record today's data, redraw if graphs are on, and process key presses."""
        if self.controls.quit:
            return
        for panel in self.panels:
            panel.record(day)
        if self.controls.visualize:
            for panel in self.panels:
                panel.draw()
            self.canvas.draw_idle()
        self.root.update()

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass  # Already closed

    def _on_close(self) -> None:
        self.controls.quit = True
