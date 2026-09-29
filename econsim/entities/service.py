from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from econsim.config import EconomyConfig
    from econsim.entities.country import Country
    from econsim.entities.currency import Currency
    from econsim.entities.person import Person
    from econsim.entities.product import Product
    from econsim.ledger import Account


@dataclass(eq=False)
class Service:
    """A firm: one owner's offering of a product, priced in the owner's currency.

    Output is ``workers × productivity`` per day, so the cost of one unit is
    ``wage / productivity``. Revenue goes to the firm's own account, which pays
    wages and then dividends to the owner.

    Attributes:
        inventory: Units in stock.
        target_workers: Workforce the firm is moving towards (set by its pricing
            and production rules, or by the AI for agent-controlled firms).
        attempts_today: Purchase attempts today, including those that found the
            shelf empty (``unmet_today``). This is the firm's measured demand.
    """

    name: str
    product: Product = field(repr=False)
    owner: Person = field(repr=False)
    account: Account = field(repr=False)
    productivity: float
    price: float
    markup: float
    id: int = -1
    inventory: int = 0
    workers: list[Person] = field(default_factory=list, repr=False)
    target_workers: int = 0
    output_carry: float = 0.0
    previous_price: float = field(init=False)

    # Today's activity
    supply_before_sales: int = 0
    sales_today: int = 0
    attempts_today: int = 0
    unmet_today: int = 0
    revenue_today: float = 0.0
    wage_cost_today: float = 0.0
    previous_revenue: float = 0.0
    previous_wage_cost: float = 0.0

    # Smoothed history
    sales_ema: float = 0.0
    attempts_ema: float = 0.0
    market_share: float = 0.0
    total_sold: int = 0

    def __post_init__(self) -> None:
        self.previous_price = self.price

    # --- Derived --------------------------------------------------------------

    @property
    def country(self) -> Country:
        return self.owner.country

    @property
    def currency(self) -> Currency:
        return self.owner.country.currency

    @property
    def agent_controlled(self) -> bool:
        return self.owner.agent_controlled

    @property
    def unit_cost(self) -> float:
        return self.country.wage / self.productivity

    @property
    def cash(self) -> float:
        return self.account.balance

    @property
    def expected_demand(self) -> float:
        """Smoothed sales plus half the unmet attempts (some of those buyers
        were served by a rival on their second try)."""
        return self.sales_ema + 0.5 * max(self.attempts_ema - self.sales_ema, 0.0)

    @property
    def profit_today(self) -> float:
        return self.revenue_today - self.wage_cost_today

    # --- Daily cycle ------------------------------------------------------------

    def start_day(self) -> None:
        self.previous_revenue = self.revenue_today
        self.previous_wage_cost = self.wage_cost_today
        self.sales_today = self.attempts_today = self.unmet_today = 0
        self.revenue_today = self.wage_cost_today = 0.0

    def produce(self) -> None:
        output = len(self.workers) * self.productivity + self.output_carry
        units = int(output)
        self.output_carry = output - units
        self.inventory += units
        self.supply_before_sales = self.inventory

    def record_sale(self) -> None:
        self.inventory -= 1
        self.sales_today += 1
        self.attempts_today += 1
        self.total_sold += 1
        self.revenue_today += self.price

    def record_stockout(self) -> None:
        self.attempts_today += 1
        self.unmet_today += 1

    def end_day(self, eco: EconomyConfig, product_sales: int) -> None:
        alpha = eco.sales_smoothing
        self.sales_ema += alpha * (self.sales_today - self.sales_ema)
        self.attempts_ema += alpha * (self.attempts_today - self.attempts_ema)
        share = self.sales_today / product_sales if product_sales else 0.0
        self.market_share += alpha * (share - self.market_share)

    # --- Rule-based decisions -----------------------------------------------------

    def set_price(self, new_price: float) -> None:
        self.previous_price = self.price
        self.price = max(new_price, 1e-6)

    def review_price(self, rng: random.Random, eco: EconomyConfig) -> None:
        """Sticky markup pricing: occasionally nudge the markup on unit cost
        down when stock piles up and up when shelves run empty."""
        if rng.random() >= eco.reprice_probability:
            return
        stock_days = self.inventory / max(self.expected_demand, 0.5)
        if stock_days > 1.25 * eco.target_inventory_days:
            self.markup *= 1 - eco.markup_step
        elif stock_days < 0.75 * eco.target_inventory_days:
            self.markup *= 1 + eco.markup_step
        self.markup = min(max(self.markup, eco.min_markup), eco.max_markup)

        target = self.markup * self.unit_cost
        step = eco.max_price_step
        self.set_price(
            min(max(target, self.price * (1 - step)), self.price * (1 + step))
        )

    def plan_workforce(self, eco: EconomyConfig) -> None:
        """Aim to produce expected demand and restore the target inventory."""
        expected = max(self.expected_demand, 0.5)
        stock_gap = eco.target_inventory_days * expected - self.inventory
        desired_output = max(0.0, expected + stock_gap / eco.target_inventory_days)
        workers = round(desired_output / self.productivity)
        # A going concern keeps at least one worker unless it is drowning in stock.
        if self.inventory < 2 * eco.target_inventory_days * expected:
            workers = max(workers, 1)
        self.target_workers = workers
