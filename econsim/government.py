"""Government purchases, the central bank and wage setting."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from econsim.config import EconomyConfig
    from econsim.entities import Country
    from econsim.world import World


def governments_buy(world: World, eco: EconomyConfig, rng: random.Random) -> None:
    """Each government spends a share of its spare cash (beyond a reserve for
    wages) on products it may buy, taking the best value on offer.
    Governments pay no tariffs (they would be paying themselves)."""
    for country in world.countries:
        gov = country.government
        reserve = eco.gov_reserve_days * max(country.gov_wage_bill, country.wage)
        budget = eco.gov_purchase_rate * (gov.balance - reserve)
        if budget <= 0:
            continue
        products = [
            p for p in world.products if p.consumer_type.government_buys and p.offers
        ]
        rng.shuffle(products)
        for product in products:
            offers = sorted(
                product.offers,
                key=lambda s: s.price * s.currency.rate_to(country.currency),
            )
            bought = 0
            for service in offers:
                while bought < eco.gov_max_units_per_product and service.inventory >= 1:
                    local = service.price * service.currency.rate_to(country.currency)
                    if local > budget or not world.fx.pay(
                        gov, service.account, service.price
                    ):
                        break
                    budget -= local
                    bought += 1
                    service.record_sale()
                    country.stats.gov_goods += local
                    if service.country is not country:
                        country.stats.imports += local
                        service.country.stats.exports += service.price
                if bought >= eco.gov_max_units_per_product or budget <= 0:
                    break
            if budget <= 0:
                return


def mint_new_money(world: World, eco: EconomyConfig) -> None:
    """The central bank grows the money supply at its policy rate and hands
    the new money to the government."""
    for country in world.countries:
        amount = country.currency.supply * country.money_growth / eco.days_per_year
        if amount > 0:
            world.ledger.mint(country.government, amount)


def monetary_policy(country: Country, eco: EconomyConfig) -> None:
    """A money-growth rule: grow money at the inflation target, plus more
    when recent inflation (last ~3 periods) is below target and less when above."""
    gap = eco.inflation_target - country.stats.recent_inflation
    growth = eco.inflation_target + eco.policy_sensitivity * gap
    country.money_growth = min(max(growth, 0.0), eco.max_money_growth)


def update_wage(country: Country, eco: EconomyConfig, unemployment: float) -> None:
    """Wages follow the inflation trend, plus a pull from the labour
    market: up when unemployment is below its natural rate, down when above.
    Cuts are limited (nominal wages are sticky downwards)."""
    trend = (1 + country.stats.recent_inflation) ** (
        eco.period_days / eco.days_per_year
    ) - 1
    change = eco.wage_indexation * trend + eco.wage_unemployment_sensitivity * (
        eco.natural_unemployment - unemployment
    )
    change = min(max(change, -eco.max_wage_cut), eco.max_wage_step)
    country.wage *= 1 + change
