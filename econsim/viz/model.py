"""What the dashboard shows, kept apart from how it is drawn.

``DashboardModel`` samples the world once per day into rolling histories and
KPI values. It has no GUI dependencies, so headless runs can use it for
end-of-episode snapshots.
"""

from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from econsim.viz.formatting import compact, percent_change, signed
from econsim.viz.tracker import METRICS, EntityTracker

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
    kind: str = "lines"  # "lines", "balance" (median + band + emphasis) or "episodes"
    log_scale: bool = False
    sampler: Callable[[], list[float]] = field(repr=False, default=lambda: [])
    group: str = "Economy"  # Heading in the chart picker
    wide: bool = False  # Takes two columns in the grid


@dataclass
class Kpi:
    label: str
    value: str
    delta: str | None = None
    delta_good: bool | None = None  # None = neutral
    caption: str = ""
    meter: float | None = None  # 0..1 progress


AI_DEFAULT = ["balance", "learning", "ai_price", "ai_share", "ai_profit",
              "inflation", "unemployment", "fx"]  # fmt: skip
ECONOMY_DEFAULT = ["balance", "cpi", "inflation", "unemployment", "fx",
                   "money", "gdp", "wage"]  # fmt: skip


class DashboardModel:
    """Records every available chart (the catalog) each day. ``selected`` is
    which of them the grid shows; the tracker keeps per-object history for
    the explorer."""

    def __init__(self, window: int = 50) -> None:
        self.window = window
        self.episode = 0
        self.days_per_episode = 1
        self.catalog: dict[str, PanelSpec] = {}
        self.selected: list[str] | None = None  # None = the default for the mode
        self.tracker: EntityTracker | None = None
        self.days: deque[int] = deque(maxlen=window)
        self.values: dict[str, dict[str, deque[float]]] = {}
        self.history: list[dict] = []  # Per-episode AI results (see Simulation)
        self.has_agent = False
        self._kpi_now: dict[str, float] = {}
        self._kpi_prev: dict[str, float] = {}
        self._kpi_sampler: Callable[[], dict[str, float]] = dict
        self.watched_name = ""
        self._home_country = ""
        self.evaluation = False
        self.day = -1

    # --- Setup ------------------------------------------------------------------

    def reset(
        self,
        world: World,
        seller: AISeller | None,
        episode: int,
        days_per_episode: int,
        history: list[dict] | None = None,
        eco=None,
    ) -> None:
        self.episode = episode
        self.days_per_episode = days_per_episode
        self.history = history if history is not None else []
        self.has_agent = seller is not None
        self.evaluation = seller is not None and not seller.training
        self.day = -1

        currencies = world.currencies
        countries = world.countries
        country_names = [c.name for c in countries]
        country_colors: list[ColorRole] = [c.currency.id for c in countries]

        if seller is not None:
            watched = seller.person
            self.watched_name = f"{watched.name} (AI)"
        else:
            watched = next((p for p in world.people if not p.owned), world.people[0])
            self.watched_name = watched.name
        country = watched.country
        residents = [p for p in country.residents if not p.owned]

        def balances() -> list[float]:
            # Compared within one country, so no currency conversion is needed.
            own = seller.wealth if seller is not None else watched.balance
            p10, median, p90 = np.percentile(
                [p.balance for p in residents], [10, 50, 90]
            )
            return [own, float(median), float(p10), float(p90)]

        def per_country(fn: Callable) -> Callable[[], list[float]]:
            return lambda: [fn(c) for c in countries]

        ai_label = f"{self.watched_name} wealth" if seller else self.watched_name
        firms_by_country = {c: c.firms for c in countries}

        def per_country_sum(fn: Callable) -> Callable[[], list[float]]:
            return lambda: [
                float(sum(fn(f) for f in firms_by_country[c])) for c in countries
            ]

        def last(c, attr: str) -> float:
            return getattr(c.stats.history[-1], attr) if c.stats.history else 0.0

        catalog = [
            PanelSpec(
                "balance",
                f"{'Wealth' if seller else 'Balance'} vs {country.name} households "
                f"({country.currency.name}, log scale)",
                [ai_label, "Median household", "p10", "p90"],
                [ACCENT, MUTED, MUTED, MUTED],
                kind="balance", log_scale=True, sampler=balances,
                group="Households", wide=True,
            ),
            PanelSpec("cpi", "Consumer price index", country_names, country_colors,
                      sampler=per_country(lambda c: c.stats.cpi), group="Prices & money"),
            PanelSpec("inflation", "Inflation (%, last 12 months)", country_names,
                      country_colors, sampler=per_country(lambda c: 100 * c.stats.inflation),
                      group="Prices & money"),
            PanelSpec("money", "Money growth set by central bank (%/yr)", country_names,
                      country_colors, sampler=per_country(lambda c: 100 * c.money_growth),
                      group="Prices & money"),
            PanelSpec("money_supply", "Money supply", [c.name for c in currencies],
                      list(range(len(currencies))),
                      sampler=lambda: [c.supply for c in currencies], group="Prices & money"),
            PanelSpec("fx", "Currency value (exchange-rate index)",
                      [c.name for c in currencies], list(range(len(currencies))),
                      sampler=lambda: [c.value for c in currencies], group="Prices & money"),
            PanelSpec("unemployment", "Unemployment (%)", country_names, country_colors,
                      sampler=per_country(lambda c: 100 * c.stats.unemployment),
                      group="Labour & income"),
            PanelSpec("wage", "Daily wage (local currency)", country_names, country_colors,
                      sampler=per_country(lambda c: c.wage), group="Labour & income"),
            PanelSpec("income", "Median household income per day", country_names,
                      country_colors, group="Labour & income",
                      sampler=per_country(lambda c: statistics.median(
                          p.income_ema for p in c.residents if not p.owned) if c.residents else 0.0)),
            PanelSpec("gdp", "GDP (last period, local currency)", country_names,
                      country_colors, sampler=per_country(lambda c: c.stats.gdp),
                      group="Trade & government"),
            PanelSpec("net_exports", "Net exports (last period)", country_names,
                      country_colors, group="Trade & government",
                      sampler=per_country(lambda c: last(c, "exports") - last(c, "imports"))),
            PanelSpec("gov_cash", "Government cash", country_names, country_colors,
                      sampler=per_country(lambda c: c.government.balance),
                      group="Trade & government"),
            PanelSpec("sales", "Units sold per day, by firms of each country", country_names,
                      country_colors, sampler=per_country_sum(lambda f: f.sales_today),
                      group="Markets"),
            PanelSpec("unmet", "Unmet demand per day (empty shelves)", country_names,
                      country_colors, sampler=per_country_sum(lambda f: f.unmet_today),
                      group="Markets"),
            PanelSpec("idle", "Firms with no workers", country_names, country_colors,
                      sampler=per_country_sum(lambda f: not f.workers), group="Markets"),
        ]  # fmt: skip
        if seller is not None:
            services = seller.services
            names = [f"{s.product.name}" for s in services]
            colors: list[ColorRole] = list(range(len(services)))

            def price_gap() -> list[float]:
                out = []
                for s in services:
                    rival = seller.competitor_price(s)
                    out.append(100 * (s.price / rival - 1) if rival else 0.0)
                return out

            catalog += [
                PanelSpec("learning", "AI profit vs rivals across episodes", [], [],
                          kind="episodes", group="AI seller"),
                PanelSpec("ai_price", "AI price vs rivals' average (%)", names, colors,
                          sampler=price_gap, group="AI seller"),
                PanelSpec("ai_share", "AI market share (%)", names, colors,
                          sampler=lambda: [100 * s.market_share for s in services],
                          group="AI seller"),
                PanelSpec("ai_profit", "AI profit per day", names, colors,
                          sampler=lambda: [s.profit_today for s in services], group="AI seller"),
                PanelSpec("ai_stock", "AI inventory (days of demand)", names, colors,
                          sampler=lambda: [s.inventory / max(s.expected_demand, 0.5)
                                           for s in services], group="AI seller"),
                PanelSpec("ai_workers", "AI workers", names, colors,
                          sampler=lambda: [float(len(s.workers)) for s in services],
                          group="AI seller"),
            ]  # fmt: skip
        self.catalog = {spec.key: spec for spec in catalog}
        self.product_names = {p.name: ("product", p.id) for p in world.products}

        self.days.clear()
        self.values = {
            p.key: {name: deque(maxlen=self.window) for name in p.series}
            for p in self.catalog.values()
        }
        self.tracker = EntityTracker(world, self.window, eco)

        def kpi_sampler() -> dict[str, float]:
            values = {
                "market_sold": float(sum(s.sales_today for s in world.services)),
                "inflation": country.stats.inflation,
                "unemployment": country.stats.unemployment,
            }
            if seller is not None:
                values.update(
                    wealth=seller.wealth,
                    profit=sum(s.profit_today for s in seller.services),
                    sold=float(sum(s.sales_today for s in seller.services)),
                    reward=sum(seller.last_rewards),
                    episode_reward=seller.episode_reward,
                )
            return values

        self._kpi_sampler = kpi_sampler
        self._kpi_now, self._kpi_prev = {}, {}
        self._home_country = country.name

    # --- Recording ------------------------------------------------------------------

    @property
    def panels(self) -> list[PanelSpec]:
        """The charts currently selected for the grid, in catalog order."""
        keys = self.selected_keys
        return [spec for key, spec in self.catalog.items() if key in keys]

    @property
    def selected_keys(self) -> list[str]:
        if self.selected is None:
            default = AI_DEFAULT if self.has_agent else ECONOMY_DEFAULT
            return [k for k in default if k in self.catalog]
        return [k for k in self.selected if k in self.catalog]

    def set_selected(self, keys: list[str]) -> None:
        self.selected = list(keys)

    def record(self, day: int) -> None:
        self.day = day
        self.days.append(day)
        for panel in self.catalog.values():
            for name, value in zip(panel.series, panel.sampler()):
                self.values[panel.key][name].append(value)
        if self.tracker is not None:
            self.tracker.record()
        self._kpi_prev = self._kpi_now
        self._kpi_now = self._kpi_sampler()
        self._kpi_now["median"] = self.values["balance"]["Median household"][-1]

    def series(self, key: str, name: str) -> list[float]:
        if key.startswith("entity:"):
            _, kind, ident, metric = key.split(":")
            return self.tracker.series((kind, int(ident)), metric, name)
        return list(self.values[key][name])

    # --- Objects ------------------------------------------------------------------------

    def entity_for_series(self, name: str):
        """The object a chart series stands for (a country, firm, ...), if any."""
        if self.tracker is None:
            return None
        return self.tracker.by_name.get(name) or self.product_names.get(name)

    def inspect_specs(self, key) -> list[PanelSpec]:
        """Small-multiple charts for one object, one per metric."""
        tracker = self.tracker
        kind, ident = key
        name = tracker.name(key)
        specs = []
        for metric in METRICS[kind]:
            labels = tracker.labels(key, metric.key)
            if not labels:
                continue
            many = len(labels) > 3 or kind == "product"
            colors: list[ColorRole] = (
                list(range(len(labels))) if many
                else [ACCENT] + [MUTED if i == 1 else 0 for i in range(1, len(labels))]
            )  # fmt: skip
            specs.append(
                PanelSpec(
                    f"entity:{kind}:{ident}:{metric.key}",
                    f"{name} · {metric.title}",
                    labels,
                    colors,
                    log_scale=metric.log_scale,
                    group="Inspect",
                )
            )
        return specs

    # --- KPIs -------------------------------------------------------------------------

    def kpis(self) -> list[Kpi]:
        now, prev = self._kpi_now, self._kpi_prev
        progress = (self.day + 1) / self.days_per_episode if self.day >= 0 else 0.0
        tiles = [
            Kpi(
                "Day",
                f"{self.day + 1} / {self.days_per_episode}",
                caption=f"Episode {self.episode}"
                + (" · evaluation" if self.evaluation else ""),
                meter=progress,
            ),
        ]
        if self.has_agent:
            reward_today = now.get("reward")
            tiles += [
                self._pct_tile("AI wealth", "wealth", now, prev),
                self._abs_tile("AI profit today", "profit", now, prev),
                self._abs_tile("AI units sold today", "sold", now, prev),
                Kpi(
                    "Episode reward",
                    compact(now.get("episode_reward")),
                    delta=(
                        None
                        if reward_today is None
                        else f"{signed(reward_today)} today"
                    ),
                    delta_good=None if reward_today is None else reward_today >= 0,
                ),
            ]
        else:
            tiles += [
                self._pct_tile("Median household balance", "median", now, prev),
                self._abs_tile("Units sold today (world)", "market_sold", now, prev),
                self._rate_tile(f"Unemployment, {self._home_country}", "unemployment", now,
                                caption="Natural rate 6%"),
            ]  # fmt: skip
        tiles.append(
            self._rate_tile(f"Inflation, {self._home_country}", "inflation", now,
                            caption="Target 2% a year")
        )  # fmt: skip
        return tiles

    @staticmethod
    def _rate_tile(label: str, key: str, now: dict, caption: str) -> Kpi:
        value = now.get(key)
        text = "—" if value is None else f"{100 * value:.1f}%"
        return Kpi(label, text, caption=caption)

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
        """All chart histories as one wide table (for CSV export)."""
        header = ["day"]
        columns = [list(self.days)]
        for panel in self.catalog.values():
            for name in panel.series:
                header.append(f"{panel.key}:{name}")
                columns.append(list(self.values[panel.key][name]))
        return header, [list(row) for row in zip(*columns)]
