"""Household shopping: budgets, product choice and choosing among sellers."""

from __future__ import annotations

import bisect
import itertools
import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from econsim.ledger import Ledger

if TYPE_CHECKING:
    from econsim.config import EconomyConfig
    from econsim.entities import Country, Person, Service
    from econsim.fx import FxMarket
    from econsim.world import World


@dataclass
class Offer:
    service: Service
    local_price: float  # In the buyer's currency, before tariff
    tariff_rate: float

    @property
    def total(self) -> float:
        return self.local_price * (1 + self.tariff_rate)


@dataclass
class ProductMenu:
    """All offers of one product as seen from one country, with logit weights."""

    offers: list[Offer]
    cumulative: list[float]
    cheapest: float


def build_menus(world: World, eco: EconomyConfig) -> list[dict[int, ProductMenu]]:
    """menus[country.id][product.id] for products households may buy."""
    menus = []
    beta = eco.choice_price_sensitivity
    for country in world.countries:
        by_product: dict[int, ProductMenu] = {}
        for product in world.products:
            if not product.consumer_type.households_buy or not product.offers:
                continue
            offers = [
                Offer(
                    s,
                    s.price * s.currency.rate_to(country.currency),
                    country.tariff_on(s),
                )
                for s in product.offers
            ]
            cheapest = min(o.total for o in offers)
            weights = [(o.total / cheapest) ** -beta for o in offers]
            by_product[product.id] = ProductMenu(
                offers, list(itertools.accumulate(weights)), cheapest
            )
        menus.append(by_product)
    return menus


def _pick(
    menu: ProductMenu, rng: random.Random, exclude: int | None = None
) -> int | None:
    total = menu.cumulative[-1]
    if exclude is not None:
        total -= menu.cumulative[exclude] - (
            menu.cumulative[exclude - 1] if exclude else 0
        )
        if total <= 1e-12:
            return None
    for _ in range(8):
        index = bisect.bisect_right(menu.cumulative, rng.random() * menu.cumulative[-1])
        index = min(index, len(menu.offers) - 1)
        if index != exclude:
            return index
    return None


def households_shop(
    world: World,
    menus: list[dict[int, ProductMenu]],
    eco: EconomyConfig,
    rng: random.Random,
) -> None:
    """Each person, in random order, visits products in random order and buys
    at most one unit of each product they want today, within their budget.
    Within a product they pick a seller at random, favouring better value.
    An empty shelf counts as unmet demand and they try one other seller."""
    people = list(world.people)
    rng.shuffle(people)
    fx = world.fx
    for person in people:
        budget = person.daily_budget(eco)
        if budget <= 0:
            continue
        menu_by_product = menus[person.country.id]
        reference_income = 0.25 * person.country.wage
        product_ids = list(menu_by_product)
        rng.shuffle(product_ids)
        for pid in product_ids:
            menu = menu_by_product[pid]
            if menu.cheapest > budget:
                continue
            # Dearer products (relative to one's income) are wanted less often:
            # this gives every product a downward-sloping demand curve.
            relative_price = menu.cheapest / max(person.income_ema, reference_income)
            want = person.tastes[pid] * math.exp(
                -eco.price_income_sensitivity * relative_price
            )
            want *= 1 + eco.daily_taste_noise * rng.gauss(0, 1)
            if rng.random() >= want:
                continue
            index = _pick(menu, rng)
            spent = _try_buy(person, menu.offers[index], budget, fx)
            if spent is None and menu.offers[index].service.inventory < 1:
                second = _pick(menu, rng, exclude=index)
                if second is not None:
                    spent = _try_buy(person, menu.offers[second], budget, fx)
            if spent:
                budget -= spent
                if budget <= 0:
                    break


def _try_buy(person: Person, offer: Offer, budget: float, fx: FxMarket) -> float | None:
    """Buy one unit. Returns the amount paid, or None."""
    total = offer.total
    if total > budget or total > person.account.balance:
        return None
    service = offer.service
    if service.inventory < 1:
        service.record_stockout()
        return None
    if not fx.pay(person.account, service.account, service.price):
        service.record_stockout()  # The currency market couldn't supply the currency
        return None
    country: Country = person.country
    tariff = offer.local_price * offer.tariff_rate
    if tariff > 0:
        Ledger.transfer(
            person.account, country.government, min(tariff, person.account.balance)
        )
    service.record_sale()
    country.stats.record_household_purchase(service.id, total)
    if service.country is not country:
        country.stats.imports += offer.local_price
        service.country.stats.exports += service.price
    person.spent_today += total
    return total
