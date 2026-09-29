"""Headless monitor: records the same data as the dashboard and saves PNGs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from econsim.viz.figure import DashboardFigure
from econsim.viz.model import DashboardModel
from econsim.viz.theme import THEMES

if TYPE_CHECKING:
    from econsim.agents.ai_seller import AISeller
    from econsim.world import World


class Snapshotter:
    def __init__(self, window: int = 50, theme: str = "light") -> None:
        self.model = DashboardModel(window)
        self.figure = DashboardFigure(self.model, THEMES[theme])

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

    def update(self, day: int) -> None:
        self.model.record(day)

    def save_snapshot(self, path: Path) -> None:
        self.figure.save(path)

    def close(self) -> None:
        pass
