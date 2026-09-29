"""One simulated day of the whole economy."""

from __future__ import annotations

import random
from collections import defaultdict

from econsim import government, households, labour
from econsim.config import SimConfig
from econsim.world import World


class Market:
    """Runs the daily cycle. Agent-controlled firms are skipped in the
    pricing and workforce-planning steps; their agent sets those beforehand.

    Order of a day:
        1. Exchange rates update; firms produce with yesterday's workforce.
        2. The central bank mints new money for the government.
        3. Households shop, then governments buy.
        4. Wages (taxed), then dividends, are paid.
        5. Firms review prices and plan their workforce; hiring and firing.
        6. At the end of each period: CPI, GDP, monetary policy, wages.
    """

    def __init__(self, world: World, cfg: SimConfig, rng: random.Random) -> None:
        self.world = world
        self.cfg = cfg
        self.eco = cfg.economy
        self.rng = rng
        self.day = -1

    def step(self, day: int) -> None:
        world, eco, rng = self.world, self.eco, self.rng
        self.day = day

        world.fx.update_rates()
        for firm in world.services:
            firm.start_day()
            firm.produce()
        government.mint_new_money(world, eco)

        menus = households.build_menus(world, eco)
        households.households_shop(world, menus, eco, rng)
        government.governments_buy(world, eco, rng)

        product_sales: dict[int, int] = defaultdict(int)
        for firm in world.services:
            product_sales[firm.product.id] += firm.sales_today
        for firm in world.services:
            firm.end_day(eco, product_sales[firm.product.id])

        labour.pay_wages(world, eco)
        labour.pay_dividends(world, eco)

        for firm in world.services:
            if not firm.agent_controlled:
                firm.review_price(rng, eco)
                firm.plan_workforce(eco)
        labour.recapitalise(world, eco)
        labour.adjust_employment(world, eco, rng)

        for person in world.people:
            person.end_day(eco)
        for country in world.countries:
            country.stats.unemployment = labour.unemployment_rate(country)

        if (day + 1) % eco.period_days == 0:
            self.close_period((day + 1) // eco.period_days)

    def warm_up(self, days: int) -> None:
        """Run the economy for ``days`` before the episode starts, so it has
        settled from its starting guesses. Any AI firms follow the rule-based
        behaviour meanwhile. Statistics restart afterwards."""
        ai = self.world.ai_person
        if ai is not None:
            ai.agent_controlled = False
        for day in range(days):
            self.step(day)
        if ai is not None:
            ai.agent_controlled = True
        for country in self.world.countries:
            country.stats.rebase()
        for firm in self.world.services:
            firm.total_sold = 0

    def close_period(self, period: int) -> None:
        eco = self.eco
        for country in self.world.countries:
            unemployment = labour.unemployment_rate(country)
            country.stats.close_period(
                period,
                eco.days_per_year,
                eco.period_days,
                unemployment,
                country.wage,
                country.currency.supply,
                country.money_growth,
            )
            government.monetary_policy(country, eco)
            government.update_wage(country, eco, unemployment)
