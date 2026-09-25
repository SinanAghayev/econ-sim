"""What the dashboard shows, kept apart from how it is drawn.

``DashboardModel`` samples the world once per day into rolling histories and
KPI values. It has no GUI dependencies, so headless runs can use it for
end-of-episode snapshots.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from econsim.viz.formatting import compact, percent_change, signed

if TYPE_CHECKING:
    from econsim.agents.ai_seller import AISeller
    from econsim.world import World

# Colour roles: an int is an index into the categorical palette.
ACCENT = "accent"
MUTED = "muted"
ColorRole = int | str


@dataclass
class PanelSpec:
    key: str
    title: str
    series: list[str]
    colors: list[ColorRole]
    kind: str = "lines"  # "lines" or "balance" (median + band + emphasis line)
    log_scale: bool = False
    sampler: Callable[[], list[float]] = field(repr=False, default=lambda: [])


@dataclass
class Kpi:
    label: str
    value: str
    delta: str | None = None
    delta_good: bool | None = None  # None = neutral
    caption: str = ""
    meter: float | None = None  # 0..1 progress


class DashboardModel:
    def __init__(self, window: int = 50) -> None:
        self.window = window
        self.episode = 0
        self.days_per_episode = 1
        self.panels: list[PanelSpec] = []
        self.days: deque[int] = deque(maxlen=window)
        self.values: dict[str, dict[str, deque[float]]] = {}
        self.episode_rewards: list[float] = []
        self.has_agent = False
        self._kpi_now: dict[str, float] = {}
        self._kpi_prev: dict[str, float] = {}
        self._kpi_sampler: Callable[[], dict[str, float]] = dict
        self.watched_name = ""
        self.day = -1

    # --- Setup ------------------------------------------------------------------

    def reset(
        self,
        world: World,
        seller: AISeller | None,
        episode: int,
        days_per_episode: int,
        episode_rewards: list[float] | None = None,
    ) -> None:
        self.episode = episode
        self.days_per_episode = days_per_episode
        self.episode_rewards = episode_rewards if episode_rewards is not None else []
        self.has_agent = seller is not None
        self.day = -1

        watched = world.people[0]
        self.watched_name = watched.name
        services = watched.provided_services
        service_names = [s.name for s in services]
        service_colors: list[ColorRole] = list(range(len(services)))
        cumulative = [0.0] * len(services)

        country = watched.country
        residents = [p for p in world.people if p.country is country]

        def balances() -> list[float]:
            # Compared within one country, so no noisy currency conversion.
            p10, median, p90 = np.percentile(
                [p.balance for p in residents], [10, 50, 90]
            )
            return [watched.balance, float(median), float(p10), float(p90)]

        def per_service(attr: str) -> Callable[[], list[float]]:
            return lambda: [float(getattr(s, attr)) for s in services]

        def cumulative_reward() -> list[float]:
            if seller is not None and len(seller.last_rewards) == len(services):
                for i, reward in enumerate(seller.last_rewards):
                    cumulative[i] += reward
            return list(cumulative)

        ai_label = f"{watched.name} (AI)" if seller else watched.name
        currencies = world.currencies
        countries = world.countries
        self.panels = [
            PanelSpec(
                "balance",
                f"Balance vs {country.name} residents ({country.currency.name}, log scale)",
                [ai_label, "Median resident", "p10", "p90"],
                [ACCENT, MUTED, MUTED, MUTED],
                kind="balance",
                log_scale=True,
                sampler=balances,
            ),
            PanelSpec("price", "Price", service_names, service_colors,
                      sampler=per_service("price")),
            PanelSpec("demand", "Demand (people wanting it)", service_names,
                      service_colors, sampler=per_service("demand")),
            PanelSpec("supply", "Supply before sales", service_names, service_colors,
                      sampler=per_service("supply_before_sales")),
            PanelSpec("revenue", "Revenue per day", service_names, service_colors,
                      sampler=per_service("revenue")),
        ]  # fmt: skip
        if seller is not None:
            self.panels.append(
                PanelSpec("reward", "Cumulative reward this episode", service_names,
                          service_colors, sampler=cumulative_reward)
            )  # fmt: skip
        else:
            self.panels.append(
                PanelSpec("sold", "Units sold per day", service_names, service_colors,
                          sampler=per_service("sold_today"))
            )  # fmt: skip
        self.panels.append(
            PanelSpec(
                "currency",
                "Currency value (demand ÷ supply)",
                [c.name for c in currencies],
                list(range(len(currencies))),
                sampler=lambda: [c.value for c in currencies],
            )
        )
        if seller is None:
            self.panels.append(
                PanelSpec(
                    "inflation",
                    "Inflation (%)",
                    [c.name for c in countries],
                    [c.currency.id for c in countries],
                    sampler=lambda: [c.inflation for c in countries],
                )
            )

        self.days.clear()
        self.values = {
            p.key: {name: deque(maxlen=self.window) for name in p.series}
            for p in self.panels
        }

        def kpi_sampler() -> dict[str, float]:
            return {
                "balance": watched.balance,
                "revenue": sum(s.revenue for s in services),
                "sold": float(sum(s.sold_today for s in services)),
                "market_sold": float(sum(s.sold_today for s in world.services)),
                "reward": sum(seller.last_rewards) if seller else 0.0,
                "episode_reward": seller.episode_reward if seller else 0.0,
            }

        self._kpi_sampler = kpi_sampler
        self._kpi_now, self._kpi_prev = {}, {}

    # --- Recording ------------------------------------------------------------------

    def record(self, day: int) -> None:
        self.day = day
        self.days.append(day)
        for panel in self.panels:
            for name, value in zip(panel.series, panel.sampler()):
                self.values[panel.key][name].append(value)
        self._kpi_prev = self._kpi_now
        self._kpi_now = self._kpi_sampler()
        self._kpi_now["median"] = self.values["balance"]["Median resident"][-1]

    def series(self, key: str, name: str) -> list[float]:
        return list(self.values[key][name])

    # --- KPIs -------------------------------------------------------------------------

    def kpis(self) -> list[Kpi]:
        now, prev = self._kpi_now, self._kpi_prev
        progress = (self.day + 1) / self.days_per_episode if self.day >= 0 else 0.0
        tiles = [
            Kpi(
                "Day",
                f"{self.day + 1} / {self.days_per_episode}",
                caption=f"Episode {self.episode}",
                meter=progress,
            ),
            self._pct_tile(f"{self.watched_name} balance", "balance", now, prev),
            self._pct_tile("Revenue today", "revenue", now, prev),
            self._abs_tile("Units sold today", "sold", now, prev),
        ]
        if self.has_agent:
            reward_today = now.get("reward")
            tiles.append(
                Kpi(
                    "Episode reward",
                    compact(now.get("episode_reward")),
                    delta=(
                        None
                        if reward_today is None
                        else f"{signed(reward_today)} today"
                    ),
                    delta_good=None if reward_today is None else reward_today >= 0,
                )
            )
        else:
            tiles.append(self._abs_tile("Market sales today", "market_sold", now, prev))
        tiles.append(self._pct_tile("Median resident balance", "median", now, prev))
        return tiles

    @staticmethod
    def _pct_tile(label: str, key: str, now: dict, prev: dict) -> Kpi:
        value = now.get(key)
        change = (
            percent_change(value, prev[key])
            if key in prev and value is not None
            else None
        )
        if change is None:
            return Kpi(label, compact(value))
        if abs(change) < 0.05:
            return Kpi(label, compact(value), delta="No change vs yesterday")
        return Kpi(
            label,
            compact(value),
            delta=f"{'▲' if change >= 0 else '▼'} {abs(change):.1f}% vs yesterday",
            delta_good=change >= 0,
        )

    @staticmethod
    def _abs_tile(label: str, key: str, now: dict, prev: dict) -> Kpi:
        value = now.get(key)
        if value is None or key not in prev:
            return Kpi(label, compact(value))
        change = value - prev[key]
        if change == 0:
            return Kpi(label, compact(value), delta="No change vs yesterday")
        return Kpi(
            label,
            compact(value),
            delta=f"{'▲' if change >= 0 else '▼'} {compact(abs(change))} vs yesterday",
            delta_good=change > 0,
        )

    # --- Export -------------------------------------------------------------------------

    def table(self) -> tuple[list[str], list[list[float]]]:
        """All histories as one wide table (the chart data, for CSV export)."""
        header = ["day"]
        columns = [list(self.days)]
        for panel in self.panels:
            for name in panel.series:
                header.append(f"{panel.key}:{name}")
                columns.append(list(self.values[panel.key][name]))
        return header, [list(row) for row in zip(*columns)]
