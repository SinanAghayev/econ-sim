from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from econsim.enums import ServiceConsumerType

if TYPE_CHECKING:
    from econsim.entities.currency import Currency
    from econsim.entities.service import Service


@dataclass(eq=False)
class Country:
    """A country with its own currency, government budget and import taxes.

    Attributes:
        prosperity: Between 1 and ``max_prosperity``; scales citizens' wealth.
        balance: Government budget, in the country's currency.
        exports: Net exports (sales abroad minus purchases).
        import_taxes: Service id -> tax rate charged on imported services.
        services: Services that originate from this country.
    """

    name: str
    currency: Currency = field(repr=False)
    prosperity: int
    balance: float
    id: int = -1
    gdp: float = 0.0
    inflation: float = 0.0
    exports: float = 0.0
    import_taxes: dict[int, float] = field(default_factory=dict, repr=False)
    services: list[Service] = field(default_factory=list, repr=False)

    def import_tax_for(self, service: Service) -> float:
        """Tax rate on ``service``. Domestic services are not taxed."""
        if service.origin_country is self:
            return 0.0
        return self.import_taxes.get(service.id, 0.0)

    def try_buying(self, services: Iterable[Service]) -> None:
        """The government buys one unit of every service it may buy and can afford."""
        for service in services:
            if service.consumer_type is ServiceConsumerType.REGULAR:
                continue
            if service.supply < 1:
                continue
            self.buy(service)

    def buy(self, service: Service) -> bool:
        price_local = service.price_in(self.currency)
        if price_local > self.balance:
            return False

        if service.origin_country is not self:
            self.gdp -= price_local
        self.balance -= price_local
        self.currency.demand -= price_local

        service.record_sale()
        return True

    def print_money(self, rate: float) -> None:
        """Increase the money supply by ``rate`` and give it to the government."""
        issued = self.currency.supply * rate
        self.balance += issued
        self.currency.supply += issued
        self.currency.adjust_value()

    def calculate_inflation(self) -> None:
        """Simple CPI: percentage change of the summed price of domestic services.

        TODO: A real CPI would use a basket of what people buy, not only
        domestically produced services.
        """
        current_cpi = sum(s.price for s in self.services)
        previous_cpi = sum(s.previous_price for s in self.services)
        if previous_cpi == 0:
            self.inflation = 0.0
        else:
            self.inflation = (current_cpi - previous_cpi) / previous_cpi * 100
