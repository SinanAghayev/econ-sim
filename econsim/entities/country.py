from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from econsim.stats import CountryStats

if TYPE_CHECKING:
    from econsim.entities.currency import Currency
    from econsim.entities.person import Person
    from econsim.entities.product import Product
    from econsim.entities.service import Service
    from econsim.ledger import Account


@dataclass(eq=False)
class Country:
    """A country: its currency, government, central bank policy and statistics.

    Attributes:
        prosperity: 1..max_prosperity; richer countries are more productive.
        productivity_factor: Multiplies the productivity of domestic firms.
        wage: Daily wage (private and government jobs), in local currency.
        government: The government's account (taxes in, wages and purchases out).
        tariffs: Product id -> import tariff rate.
        money_growth: Central bank's annual money growth rate.
    """

    name: str
    currency: Currency = field(repr=False)
    prosperity: int
    productivity_factor: float
    wage: float
    government: Account = field(repr=False)
    id: int = -1
    tariffs: dict[int, float] = field(default_factory=dict, repr=False)
    money_growth: float = 0.0
    residents: list[Person] = field(default_factory=list, repr=False)
    firms: list[Service] = field(default_factory=list, repr=False)
    gov_workers: list[Person] = field(default_factory=list, repr=False)
    stats: CountryStats = field(default_factory=CountryStats, repr=False)

    def tariff_on(self, service: Service) -> float:
        if service.country is self:
            return 0.0
        return self.tariffs.get(service.product.id, 0.0)

    def tariff_on_product(self, product: Product) -> float:
        return self.tariffs.get(product.id, 0.0)

    @property
    def labour_force(self) -> list[Person]:
        return [p for p in self.residents if p.in_labour_force]

    @property
    def gov_wage_bill(self) -> float:
        return self.wage * len(self.gov_workers)
