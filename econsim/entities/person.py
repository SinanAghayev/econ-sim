from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from econsim.enums import AgeGroup, Gender, Job

if TYPE_CHECKING:
    from econsim.config import EconomyConfig
    from econsim.entities.country import Country
    from econsim.entities.service import Service
    from econsim.ledger import Account


@dataclass(eq=False)
class Person:
    """A household: works (or owns firms), earns, saves and shops.

    Attributes:
        tastes: Lasting liking for each product (indexed by product id), 0-1.
        income_ema: Expected daily income after tax (smoothed).
        owned: Firms this person owns (their dividends are the owner's income).
    """

    name: str
    age_group: AgeGroup
    gender: Gender
    country: Country = field(repr=False)
    account: Account = field(repr=False)
    agent_controlled: bool = False
    id: int = -1
    job: Job = Job.UNEMPLOYED
    employer: Service | None = field(default=None, repr=False)
    owned: list[Service] = field(default_factory=list, repr=False)
    tastes: list[float] = field(default_factory=list, repr=False)
    income_today: float = 0.0
    income_ema: float = 0.0
    spent_today: float = 0.0

    @property
    def balance(self) -> float:
        return self.account.balance

    @property
    def wealth(self) -> float:
        """Own money plus the cash of firms owned."""
        return self.account.balance + sum(s.cash for s in self.owned)

    @property
    def in_labour_force(self) -> bool:
        return self.job is not Job.OWNER

    def daily_budget(self, eco: EconomyConfig) -> float:
        """Buffer-stock consumption: spend most of expected income, and draw
        savings down towards (or build them up to) a target of
        ``buffer_days`` of income."""
        income = max(self.income_ema, 0.0)
        target = eco.buffer_days * income
        excess = self.account.balance - target
        budget = eco.consume_of_income * income + eco.consume_of_excess_wealth * excess
        return min(max(budget, 0.0), self.account.balance)

    def end_day(self, eco: EconomyConfig) -> None:
        self.income_ema += eco.income_smoothing * (self.income_today - self.income_ema)
        self.income_today = 0.0
        self.spent_today = 0.0
