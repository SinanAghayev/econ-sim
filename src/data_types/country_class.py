import random
import src.data_types.constants as constants
import src.data_types.data_collections as data_collections
import src.data_types.enums as enums
from src.data_types.currency_class import Currency
from src.data_types.service_class import Service


class Country(object):
    """
    Represents a country in the economic simulation.

    Attributes:
        name (str): Name of the country.
        currency (Currency): Currency used by the country.
        prosperity (int): Value between 1 and MAX_PROSPERITY.
        balance (float): Treasury balance in country's currency.
        gdp (float): Gross domestic product (value of sales by domestic sellers).
        inflation (float): Day-over-day change of the price level, in percent.
        price_level (float): Average price / base price of the country's services.
        exports (float): Value of sales to foreign buyers.
        imports (float): Value of purchases from foreign sellers (in local currency).
        import_taxes (dict[Service, float]): Mapping of service -> tax percentage.
        country_services (list): Services originated from this country.
        residents (list): People living in this country.
        wage_pool (float): Production spending waiting to be paid out as wages.
    """

    name: str
    currency: Currency
    prosperity: int
    balance: float
    gdp: float
    inflation: float
    price_level: float
    exports: float
    imports: float
    import_taxes: dict
    country_services: list
    residents: list
    wage_pool: float

    def __init__(self, name: str, currency: Currency, prosperity: int) -> None:
        self.name = name
        self.currency = currency
        self.prosperity = prosperity
        self.balance = self.prosperity * random.uniform(100, 10000)

        self.gdp = 0
        self.inflation = 0
        self.price_level = 1.0
        self.exports = 0
        self.imports = 0

        self.currency.supply += self.balance
        self.currency.demand += self.balance

        self.import_taxes = {}
        self.country_services = []
        self.residents = []
        self.wage_pool = 0.0

    def country_next(self) -> None:
        """Do country actions"""
        self.distribute_wages()
        self.collect_wealth_tax()
        self.pay_transfers()
        self.try_buying()

    # ------------------------------------------------------------------- labour
    def pay_wages(self, amount: float) -> None:
        """Money spent on production in this country becomes wages."""
        if amount > 0:
            self.wage_pool += amount

    def distribute_wages(self) -> None:
        """Pay the wage pool to residents, weighted by how much each age group works."""
        if self.wage_pool <= 0 or not self.residents:
            return
        weights = [p.age_group.work_share for p in self.residents]
        total = sum(weights)
        if total <= 0:
            return
        for person, weight in zip(self.residents, weights):
            person.balance += self.wage_pool * weight / total
        self.wage_pool = 0.0

    # --------------------------------------------------------------- government
    def collect_wealth_tax(self) -> None:
        """Tax the part of large balances above a multiple of the average."""
        if constants.WEALTH_TAX_RATE <= 0 or not self.residents:
            return
        average = sum(max(0.0, p.balance) for p in self.residents) / len(self.residents)
        threshold = average * constants.WEALTH_TAX_THRESHOLD
        for person in self.residents:
            if person.balance > threshold:
                tax = (person.balance - threshold) * constants.WEALTH_TAX_RATE
                person.balance -= tax
                self.balance += tax

    def pay_transfers(self) -> None:
        """Pay part of the daily budget out equally to residents."""
        if not self.residents or self.balance <= 0:
            return
        amount = self.balance * constants.GOVERNMENT_SPEND_SHARE * constants.GOVERNMENT_TRANSFER_SHARE
        self.balance -= amount
        share = amount / len(self.residents)
        for person in self.residents:
            person.balance += share

    def try_buying(self) -> None:
        """Spend a share of the treasury on services the government consumes."""
        budget = (
            self.balance
            * constants.GOVERNMENT_SPEND_SHARE
            * (1 - constants.GOVERNMENT_TRANSFER_SHARE)
        )
        candidates = [
            s
            for s in data_collections.all_services
            if s.consumer_type != enums.ServiceConsumerType.REGULAR and s.supply >= 1
        ]
        random.shuffle(candidates)
        for service in candidates:
            if budget <= 0:
                break
            spent = self.buy(service, budget)
            budget -= spent

    def buy(self, service: Service, budget: float = float("inf")) -> float:
        """Buy the given service if the treasury and budget allow it.

        Returns:
            float: Amount spent in local currency (0 if nothing was bought).
        """
        price_in_local = service.price * service.currency.exchange_rate[self.currency]
        if price_in_local > self.balance or price_in_local > budget:
            return 0.0
        if self is not service.origin_country:
            self.imports += price_in_local

        self.balance -= price_in_local
        self.currency.demand -= price_in_local

        service.sale_operations(buyer_country=self)
        return price_in_local

    def add_supply_to_currency(self):
        """Print new money (MONEY_PRINTING_RATE of the money supply per day)."""
        new_money = self.currency.supply * constants.MONEY_PRINTING_RATE
        self.balance += new_money
        self.currency.supply += new_money
        self.currency.adjust_value()

    def set_taxes(self):
        """Sets import taxes randomly. Domestic services are never taxed as imports."""
        for service in data_collections.all_services:
            if service.origin_country is self:
                self.import_taxes[service] = 0.0
            else:
                self.import_taxes[service] = random.uniform(
                    constants.IMPORT_TAX_MIN, constants.IMPORT_TAX_MAX
                )

    def calculate_inflation(self):
        """
        Calculates inflation from a simple price index: the average of
        price / base_price over the services originating in this country.
        """
        if not self.country_services:
            self.inflation = 0
            return

        current = sum(s.price / s.base_price for s in self.country_services)
        previous = sum(s.previous_price / s.base_price for s in self.country_services)
        current /= len(self.country_services)
        previous /= len(self.country_services)

        self.price_level = current
        self.inflation = 0 if previous == 0 else ((current - previous) / previous) * 100
