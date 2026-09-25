from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from econsim.enums import AgeGroup, Gender

if TYPE_CHECKING:
    from econsim.entities.country import Country
    from econsim.entities.service import Service

MAX_SAVE_URGE = 0.8
DEMAND_PATIENCE_DAYS = 3  # Days a service must be wanted before it becomes demand
SKIP_PURCHASE_CHANCE = 0.1
SAVE_URGE_UPDATE_CHANCE = 0.05


@dataclass(eq=False)
class Person:
    """A consumer who may also sell services.

    Attributes:
        balance: Money, in the person's country's currency.
        save_urge: Tendency to save rather than spend (0 to ``MAX_SAVE_URGE``).
            A service is only bought if the preference for it beats this.
        agent_controlled: True if an external agent (the PPO seller) makes this
            person's decisions; the market then skips its rule-based behaviour.
        preferences: Preference for each service, indexed by service id.
        demand_state: ``(is_demanding, days_wanted)`` for each service, indexed by id.
        provided_services: Services this person sells.
    """

    name: str
    age_group: AgeGroup
    gender: Gender
    country: Country = field(repr=False)
    balance: float
    save_urge: float
    agent_controlled: bool = False
    id: int = -1
    previous_balance: float = field(init=False)
    bought_services_count: int = 0
    preferences: list[float] = field(default_factory=list, repr=False)
    demand_state: list[tuple[bool, int]] = field(default_factory=list, repr=False)
    provided_services: list[Service] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.previous_balance = self.balance

    def reset_market_view(self, service_count: int) -> None:
        self.preferences = [0.0] * service_count
        self.demand_state = [(False, 0)] * service_count

    # --- Daily behaviour ------------------------------------------------------

    def act(self, services: Sequence[Service], rng: random.Random) -> None:
        """Rule-based daily behaviour: shop, then update the urge to save."""
        self.try_buying(services, rng)
        self.update_save_urge(rng)
        self.previous_balance = self.balance

    def evaluate_services(
        self, services: Sequence[Service], rng: random.Random
    ) -> None:
        """Recompute preferences and update demand for every service.

        This is the hottest loop in the simulation (people x services per day),
        so the preference formula is inlined here.
        """
        currency = self.country.currency
        age_group, gender, balance = self.age_group, self.gender, self.balance
        preferences = self.preferences
        for service in services:
            if service.seller is self:
                preference = -1.0
            else:
                price = service.price
                affordability_penalty = price / balance if balance > 0 else 1.0
                discount = (service.base_price - price) / price if price > 0 else 0.0
                preference = (
                    0.2 * service.age_preference[age_group]
                    + 0.2 * service.gender_preference[gender]
                    + 0.3 * rng.random()
                    - 0.2 * affordability_penalty
                    + 0.3 * discount
                )
            preferences[service.id] = preference
            self._update_demand_state(service, preference, service.price_in(currency))

    def _update_demand_state(
        self, service: Service, preference: float, price_local: float
    ) -> None:
        """Start demanding a wanted, affordable service once more than
        ``DEMAND_PATIENCE_DAYS`` days have passed since the last demand change;
        stop as soon as it is no longer wanted or affordable.

        Note: the day counter runs whether or not the service was wanted on
        those days (the original comment said "3 consecutive days"). Kept as
        is to preserve demand levels.
        """
        is_demanding, days_wanted = self.demand_state[service.id]
        wants_it = preference > self.save_urge and price_local < self.balance

        if not is_demanding and wants_it and days_wanted > DEMAND_PATIENCE_DAYS:
            service.demand += 1
            self.demand_state[service.id] = (True, 0)
        elif is_demanding and (
            preference < self.save_urge or price_local > self.balance
        ):
            service.demand -= 1
            self.demand_state[service.id] = (False, 0)
        elif not is_demanding:
            self.demand_state[service.id] = (False, days_wanted + 1)

    def update_save_urge(self, rng: random.Random) -> None:
        """Save more after losing money, less after gaining it."""
        if rng.random() < SAVE_URGE_UPDATE_CHANCE and self.balance > 0:
            self.save_urge *= self.previous_balance / self.balance
        self.save_urge = min(self.save_urge, MAX_SAVE_URGE)

    def try_buying(self, services: Sequence[Service], rng: random.Random) -> None:
        for service in services:
            if service.supply < 1:
                continue
            if self.preferences[service.id] < self.save_urge:
                continue
            if rng.random() < SKIP_PURCHASE_CHANCE:
                continue
            self.buy(service)

    def buy(self, service: Service) -> bool:
        """Buy one unit, paying import tax on foreign services.

        Returns True if the purchase succeeded, False if it was unaffordable.
        """
        price_local = service.price_in(self.country.currency)
        tax_rate = self.country.import_tax_for(service)
        total_price = price_local * (1 + tax_rate)
        if total_price < 0 or total_price > self.balance:
            return False

        if self.country is not service.origin_country:
            self.country.gdp -= price_local
        self.balance -= total_price
        self.bought_services_count += 1

        self.country.balance += price_local * tax_rate
        self.country.currency.demand -= price_local
        self.country.exports -= price_local

        is_demanding, _ = self.demand_state[service.id]
        if is_demanding:
            service.demand -= 1
            self.demand_state[service.id] = (False, 0)

        service.record_sale()
        return True
