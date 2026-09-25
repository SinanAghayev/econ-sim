"""One simulated day of market activity (formerly ``update_utils``)."""

from __future__ import annotations

import random

from econsim.config import SimConfig
from econsim.world import World


class Market:
    def __init__(self, world: World, cfg: SimConfig, rng: random.Random) -> None:
        self.world = world
        self.cfg = cfg
        self.rng = rng

    def evaluate_demand(self) -> None:
        for person in self.world.people:
            person.evaluate_services(self.world.services, self.rng)

    def update_exchange_rates(self) -> None:
        """Rate from A to B is ``demand(A) / demand(B)``, or 1 if B has no demand."""
        for currency in self.world.currencies:
            for other in self.world.currencies:
                rate = currency.demand / other.demand if other.demand > 0 else 1.0
                currency.exchange_rate[other] = max(rate, 0.0)

    def step(self, day: int) -> None:
        """Advance the market one day.

        Agent-controlled people and services are skipped here; their
        decisions are made by the agent before ``step`` is called.
        """
        world, rng = self.world, self.rng

        self.evaluate_demand()
        self.update_exchange_rates()

        for service in world.services:
            service.start_day()

        for person in world.people:
            if not person.agent_controlled:
                person.act(world.services, rng)

        for country in world.countries:
            country.try_buying(world.services)

        if day % self.cfg.interval == 0:
            for country in world.countries:
                country.calculate_inflation()
            for country in world.countries:
                country.print_money(self.cfg.money_printing_rate)
            for service in world.services:
                if service.agent_controlled:
                    continue
                service.adjust_price(rng, self.cfg.min_price, self.cfg.max_price)
                service.reprice_supply_cost(rng)
                service.adjust_supply()
