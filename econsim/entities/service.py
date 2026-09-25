from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from econsim.enums import AgeGroup, Gender, ServiceConsumerType

if TYPE_CHECKING:
    from econsim.entities.country import Country
    from econsim.entities.currency import Currency
    from econsim.entities.person import Person


@dataclass(eq=False)
class Service:
    """A service sold by a person, priced in the seller's country's currency.

    Attributes:
        base_price: Starting price. Rule-based sellers set their price relative to it.
        supply: Units currently available.
        demand: Number of people currently demanding the service.
        new_supply: Units a rule-based seller produces when restocking.
        cost_of_new_supply: Cost per unit of new supply.
        age_preference / gender_preference: How much each group likes it (0-1).
        revenue: Revenue earned today; ``previous_revenue`` is yesterday's.
        sold_today: Units sold today.
        supply_before_sales: Supply at the start of today, before sales.
    """

    name: str
    seller: Person = field(repr=False)
    consumer_type: ServiceConsumerType
    base_price: float
    supply: int
    new_supply: float
    cost_of_new_supply: float
    age_preference: dict[AgeGroup, float] = field(repr=False)
    gender_preference: dict[Gender, float] = field(repr=False)
    id: int = -1
    demand: int = 0
    price: float = field(init=False)
    previous_price: float = field(init=False)
    revenue: float = 0.0
    previous_revenue: float = 0.0
    sold_today: int = 0
    total_sold: int = 0
    supply_before_sales: int = field(init=False)

    def __post_init__(self) -> None:
        self.price = self.base_price
        self.previous_price = self.base_price
        self.supply_before_sales = self.supply

    # --- Derived properties -------------------------------------------------

    @property
    def origin_country(self) -> Country:
        return self.seller.country

    @property
    def currency(self) -> Currency:
        return self.seller.country.currency

    @property
    def agent_controlled(self) -> bool:
        """True if an external agent (the PPO seller) sets price and supply."""
        return self.seller.agent_controlled

    def price_in(self, currency: Currency) -> float:
        return self.price * self.currency.exchange_rate[currency]

    # --- Daily bookkeeping -----------------------------------------------------

    def start_day(self) -> None:
        self.supply_before_sales = self.supply
        self.previous_revenue = self.revenue
        self.revenue = 0.0
        self.sold_today = 0

    def record_sale(self) -> None:
        """Apply the effects of one unit being sold (payment already taken from the buyer)."""
        self.seller.balance += self.price
        self.currency.demand += self.price
        self.origin_country.exports += self.price
        self.origin_country.gdp += self.price

        self.supply -= 1
        self.revenue += self.price
        self.sold_today += 1
        self.total_sold += 1

    # --- Rule-based seller behaviour ----------------------------------------

    def adjust_price(
        self, rng: random.Random, min_price: float, max_price: float
    ) -> None:
        """Occasionally move the price towards what supply and demand suggest."""
        if rng.random() < 0.1:
            self.previous_price = self.price
            if self.demand == 0:
                self.price *= 0.99
            elif self.supply > 0:
                self.price = self.base_price * (self.demand / self.supply)
        self.price = min(max(self.price, min_price), max_price)

    def reprice_supply_cost(self, rng: random.Random) -> None:
        self.cost_of_new_supply = random_supply_cost(rng, self.price)

    def adjust_supply(self) -> None:
        """Restock when demand exceeds supply; invest when it far exceeds it."""
        if self.supply * 2 < self.demand:
            self.invest()
        if self.supply < self.demand:
            self.supply += int(self.new_supply)

    def invest(self) -> None:
        """Pay to increase future production capacity by 10%.

        TODO: The money paid here leaves the economy entirely.
        """
        investment_cost = self.new_supply * self.price
        if self.seller.balance > investment_cost:
            self.seller.balance -= investment_cost
            self.new_supply *= 1.1


def random_supply_cost(rng: random.Random, price: float) -> float:
    """Cost of producing one more unit: roughly the price, never below 1.

    TODO: Needs a more realistic model.
    """
    return rng.uniform(max(price - 5, 1), price + 5)
