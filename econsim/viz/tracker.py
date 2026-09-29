"""Per-object history and descriptions, for the dashboard's explorer.

Every country, currency, product, firm and person gets a key like
``("firm", 12)``. The tracker records a few metrics for all of them every day
(cheap: a few thousand numbers), so any object can be inspected with its
recent history, not only from the moment it was selected.
"""

from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from econsim.enums import Job

if TYPE_CHECKING:
    from econsim.entities import Service
    from econsim.world import World

EntityKey = tuple[str, int]  # (kind, id)

KIND_LABELS = {
    "country": "Country",
    "currency": "Currency",
    "product": "Product",
    "firm": "Firm",
    "person": "Person",
}


@dataclass
class Metric:
    """One small chart in the inspector: a few series in the same unit."""

    key: str
    title: str
    series: Callable[[Any], dict[str, float]]  # entity -> {label: value}
    log_scale: bool = False


def rival_price(service: Service) -> float:
    rivals = [s for s in service.product.offers if s is not service]
    if not rivals:
        return float("nan")
    return sum(s.price * s.currency.rate_to(service.currency) for s in rivals) / len(
        rivals
    )


def _world_price(service: Service) -> float:
    """Price in 'world units' (local price × currency value), comparable across currencies."""
    return service.price * service.currency.value


METRICS: dict[str, list[Metric]] = {
    "country": [
        Metric("inflation", "Inflation (%, last 12 months)",
               lambda c: {"Inflation": 100 * c.stats.inflation}),
        Metric("unemployment", "Unemployment (%)",
               lambda c: {"Unemployment": 100 * c.stats.unemployment}),
        Metric("wage", "Daily wage", lambda c: {"Wage": c.wage}),
        Metric("cpi", "Consumer price index", lambda c: {"CPI": c.stats.cpi}),
        Metric("gdp", "GDP (last period)", lambda c: {"GDP": c.stats.gdp}),
        Metric("trade", "Trade (last period)", lambda c: {
            "Exports": c.stats.history[-1].exports if c.stats.history else 0.0,
            "Imports": c.stats.history[-1].imports if c.stats.history else 0.0,
        }),
        Metric("money", "Money growth (%/yr)", lambda c: {"Money growth": 100 * c.money_growth}),
        Metric("gov", "Government cash", lambda c: {"Government": c.government.balance}),
    ],
    "currency": [
        Metric("value", "Value (exchange-rate index)", lambda c: {"Value": c.value}),
        Metric("supply", "Money supply", lambda c: {"Supply": c.supply}),
    ],
    "product": [
        Metric("prices", "Prices by seller (world units)",
               lambda p: {s.name: _world_price(s) for s in p.offers}),
        Metric("sales", "Units sold per day by seller",
               lambda p: {s.name: float(s.sales_today) for s in p.offers}),
        Metric("unmet", "Unmet demand per day",
               lambda p: {"Unmet": float(sum(s.unmet_today for s in p.offers))}),
    ],
    "firm": [
        Metric("price", "Price vs cost and rivals", lambda s: {
            "Price": s.price, "Unit cost": s.unit_cost, "Rivals' average": rival_price(s),
        }),
        Metric("demand", "Sales and demand per day", lambda s: {
            "Sold": float(s.sales_today), "Wanted": float(s.attempts_today),
        }),
        Metric("stock", "Inventory", lambda s: {"Inventory": float(s.inventory)}),
        Metric("workers", "Workers", lambda s: {
            "Workers": float(len(s.workers)), "Target": float(s.target_workers),
        }),
        Metric("profit", "Profit per day", lambda s: {"Profit": s.profit_today}),
        Metric("cash", "Cash", lambda s: {"Cash": s.cash}),
        Metric("share", "Market share (%)", lambda s: {"Share": 100 * s.market_share}),
    ],
    "person": [
        Metric("money", "Money", lambda p: {"Balance": p.balance}),
        Metric("income", "Expected income per day", lambda p: {"Income": p.income_ema}),
    ],
}  # fmt: skip


class EntityTracker:
    def __init__(self, world: World, window: int, eco=None) -> None:
        self.world = world
        self.window = window
        self.eco = eco
        self.entities: dict[EntityKey, Any] = {}
        for kind, items in (
            ("country", world.countries),
            ("currency", world.currencies),
            ("product", world.products),
            ("firm", world.services),
            ("person", world.people),
        ):
            for item in items:
                self.entities[(kind, item.id)] = item
        self.by_name = {obj.name: key for key, obj in self.entities.items()}
        self.history: dict[tuple[EntityKey, str], dict[str, deque[float]]] = {}
        self.recorded = 0

    # --- Recording --------------------------------------------------------------------

    def record(self) -> None:
        for key, obj in self.entities.items():
            for metric in METRICS[key[0]]:
                store = self.history.setdefault((key, metric.key), {})
                for label, value in metric.series(obj).items():
                    series = store.get(label)
                    if series is None:
                        # Pad a newly appearing series so all stay day-aligned.
                        series = store[label] = deque(
                            [float("nan")] * min(self.recorded, self.window),
                            maxlen=self.window,
                        )
                    series.append(value)
        self.recorded += 1

    def series(self, key: EntityKey, metric: str, label: str) -> list[float]:
        return list(self.history.get((key, metric), {}).get(label, []))

    def labels(self, key: EntityKey, metric: str) -> list[str]:
        return list(self.history.get((key, metric), {}))

    # --- Describing -------------------------------------------------------------------

    def name(self, key: EntityKey) -> str:
        return self.entities[key].name

    def key_of(self, obj: Any) -> EntityKey | None:
        return self.by_name.get(getattr(obj, "name", None))

    def describe(self, key: EntityKey) -> list[tuple[str, str, EntityKey | None]]:
        """Rows of (property, value, link). A link points at a related object."""
        obj = self.entities[key]
        kind = key[0]
        rows: list[tuple[str, str, EntityKey | None]] = [
            ("Type", KIND_LABELS[kind], None)
        ]
        link = self._link

        if kind == "country":
            c = obj
            residents = c.residents
            households = [p for p in residents if not p.owned]
            rows += [
                link("Currency", c.currency),
                ("Prosperity", f"{c.prosperity}", None),
                ("Productivity factor", f"{c.productivity_factor:.2f}", None),
                ("Wage", _money(c.wage), None),
                ("Inflation (12 m)", f"{100 * c.stats.inflation:.1f}%", None),
                ("Unemployment", f"{100 * c.stats.unemployment:.1f}%", None),
                ("CPI", f"{c.stats.cpi:.1f}", None),
                ("GDP (last period)", _money(c.stats.gdp), None),
                ("Money growth", f"{100 * c.money_growth:.1f}%/yr", None),
                ("Government cash", _money(c.government.balance), None),
                ("Government workers", f"{len(c.gov_workers)}", None),
                ("Residents", f"{len(residents)}", None),
                ("Firms", f"{len(c.firms)}", None),
                ("Median household money", _money(
                    statistics.median(p.balance for p in households) if households else 0.0
                ), None),
                ("Average tariff", f"{100 * statistics.mean(c.tariffs.values()):.1f}%", None),
            ]  # fmt: skip
            rows += [link("Firm", f) for f in c.firms]
        elif kind == "currency":
            country = next(c for c in self.world.countries if c.currency is obj)
            dealer = self.world.fx.dealer[obj].balance if self.world.fx else 0.0
            rows += [
                link("Country", country),
                ("Value", f"{obj.value:.3f}", None),
                ("Money supply", _money(obj.supply), None),
                ("Currency dealer's stock", _money(dealer), None),
            ]
            rows += [
                (f"Rate to {other.name}", f"{obj.rate_to(other):.3f}", None)
                for other in self.world.currencies
                if other is not obj
            ]
        elif kind == "product":
            p = obj
            rows += [
                ("Bought by", p.consumer_type.name.lower(), None),
                ("Productivity", f"{p.productivity:.2f} units/worker-day", None),
                ("Sellers", f"{len(p.offers)}", None),
                ("Sold today", f"{sum(s.sales_today for s in p.offers)}", None),
                ("Unmet today", f"{sum(s.unmet_today for s in p.offers)}", None),
            ]
            rows += [
                (f"Seller: {s.name}", f"{_money(s.price)} {s.currency.name}",
                 self.key_of(s))
                for s in sorted(p.offers, key=lambda s: _world_price(s))
            ]  # fmt: skip
        elif kind == "firm":
            s = obj
            rival = rival_price(s)
            rows += [
                link("Product", s.product),
                link("Owner", s.owner),
                link("Country", s.country),
                ("Controlled by", "AI" if s.agent_controlled else "rules", None),
                ("Price", f"{_money(s.price)} {s.currency.name}", None),
                ("Unit cost", _money(s.unit_cost), None),
                ("Markup", f"{s.price / s.unit_cost:.2f}×", None),
                ("vs rivals' average", "—" if rival != rival else f"{100 * (s.price / rival - 1):+.0f}%", None),
                ("Productivity", f"{s.productivity:.2f} units/worker-day", None),
                ("Inventory", f"{s.inventory}", None),
                ("Workers (target)", f"{len(s.workers)} ({s.target_workers})", None),
                ("Sold / wanted today", f"{s.sales_today} / {s.attempts_today}", None),
                ("Market share", f"{100 * s.market_share:.0f}%", None),
                ("Profit today", _money(s.profit_today), None),
                ("Cash", _money(s.cash), None),
                ("Units sold (episode)", f"{s.total_sold}", None),
            ]  # fmt: skip
            rows += [link("Rival", r) for r in s.product.offers if r is not s]
        elif kind == "person":
            p = obj
            job = {Job.OWNER: "Owner", Job.PRIVATE: "Private worker",
                   Job.GOVERNMENT: "Government worker", Job.UNEMPLOYED: "Unemployed"}[p.job]  # fmt: skip
            rows += [
                link("Country", p.country),
                ("Age group", p.age_group.name.lower(), None),
                ("Gender", p.gender.name.lower(), None),
                ("Job", job + (" (AI)" if p.agent_controlled else ""), None),
            ]
            if p.employer is not None:
                rows.append(link("Employer", p.employer))
            rows += [
                ("Money", _money(p.balance), None),
                ("Expected income/day", _money(p.income_ema), None),
            ]
            if self.eco is not None:
                rows.append(("Daily budget", _money(p.daily_budget(self.eco)), None))
            rows += [link("Owns", s) for s in p.owned]
            favourites = sorted(
                (i for i, t in enumerate(p.tastes) if t > 0), key=lambda i: -p.tastes[i]
            )[:3]
            rows += [
                (f"Likes {self.world.products[i].name}", f"{p.tastes[i]:.2f}",
                 ("product", i))
                for i in favourites
            ]  # fmt: skip
        return rows

    def _link(self, label: str, obj: Any) -> tuple[str, str, EntityKey | None]:
        return (label, obj.name, self.key_of(obj))

    def tree(self) -> list[tuple[str, list]]:
        """Hierarchy for the explorer: (label, children) with entity keys as leaves."""
        world = self.world
        countries = []
        for c in world.countries:
            households = sorted(
                (p for p in c.residents if not p.owned), key=lambda p: p.id
            )
            owners = sorted((p for p in c.residents if p.owned), key=lambda p: p.id)
            countries.append((
                ("country", c.id),
                [
                    (f"Firms ({len(c.firms)})", [("firm", f.id) for f in c.firms]),
                    (f"Owners ({len(owners)})", [("person", p.id) for p in owners]),
                    (f"Households ({len(households)})", [("person", p.id) for p in households]),
                ],
            ))  # fmt: skip
        tree = [
            ("Countries", countries),
            ("Products", [(("product", p.id), [("firm", s.id) for s in p.offers])
                          for p in world.products]),
            ("Currencies", [("currency", c.id) for c in world.currencies]),
        ]  # fmt: skip
        ai = world.ai_person
        if ai is not None:
            tree.insert(
                0,
                ("AI seller", [("person", ai.id)] + [("firm", s.id) for s in ai.owned]),
            )
        return tree


def _money(value: float) -> str:
    from econsim.viz.formatting import compact

    return compact(value)
