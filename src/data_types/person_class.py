import random
import src.data_types.constants as constants
from src.data_types.enums import AgeGroup, Gender
from src.data_types.country_class import Country
from src.data_types.service_class import Service
import src.data_types.data_collections as data_collections


class Person(object):
    """
    Represents an individual participating in the economic simulation.

    Attributes:
        name (str): Name of the person.
        age_group (AgeGroup): Age group of the person.
        gender (Gender): Gender of the person.
        country (Country): Country the person belongs to.
        balance (float): Current monetary balance.
        previous_balance (float): Balance from the previous step.
        save_urge (float): Tendency to save money (0.0–0.8).
        service_preferences (dict[Service, float]): Preference weights for services.
        service_demand_state (list[tuple[bool, int]]):
            Per-service demand state, indexed by service id.
            Each value is (is_demanding, wait_days).
        provided_services (list[Service]): Services provided by this person.
        bought_services_count (int): Number of services bought so far.
    """

    name: str
    age_group: AgeGroup
    gender: Gender
    country: Country
    balance: float
    previous_balance: float
    save_urge: float
    service_preferences: dict[Service, float]
    service_demand_state: list
    provided_services: list
    bought_services_count: int

    def __init__(
        self, name: str, age_group: AgeGroup, gender: Gender, country: Country
    ) -> None:
        self.name = name
        self.age_group = age_group
        self.gender = gender
        self.country = country

        self.balance = (
            self.age_group.balance_multiplier
            * self.country.prosperity
            * random.uniform(1, 100)
        )
        self.previous_balance = self.balance

        self.country.currency.supply += self.balance
        self.country.currency.demand += self.balance
        self.save_urge = random.uniform(0, 0.8)

        self.service_preferences = {}
        self.service_demand_state = []

        self.provided_services = []
        self.bought_services_count = 0

    def person_next(self):
        """Do person actions"""
        # Compare start-of-day balances, so today's shopping doesn't count as "getting poorer"
        self.update_save_urge()
        self.previous_balance = self.balance
        self.try_buying()

    def urge(self) -> float:
        """Save urge used for decisions, including any confidence shock."""
        return min(0.95, self.save_urge + constants.SAVE_URGE_SHOCK)

    def local_price(self, service: Service) -> float:
        """Price of a service in this person's currency, import tax included."""
        price_in_local_currency = (
            service.price * service.currency.exchange_rate[self.country.currency]
        )
        return price_in_local_currency * (1 + self.country.import_taxes.get(service, 0.0))

    def evaluate_services(self):
        """Updates preferences and demands."""
        for service in data_collections.all_services:
            preference = self.compute_service_preference(service)
            self.service_preferences[service] = preference
            self.update_demand_state(service, preference, self.local_price(service))

    def compute_service_preference(self, service: Service) -> float:
        if service.seller is self:
            return -1.0

        # How big a bite of the wallet the service is (0 = negligible, 1 = everything)
        affordability_penalty = (
            min(1.0, service.price / self.balance) if self.balance > 0 else 1.0
        )

        # Positive when the service is cheaper than what people are used to, in [-1, 1]
        discount_factor = max(
            -1.0,
            min(1.0, (service.reference_price - service.price) / service.reference_price),
        )

        return (
            0.2 * service.age_preference[self.age_group]
            + 0.2 * service.gender_preference[self.gender]
            + 0.3 * random.random()
            - 0.2 * affordability_penalty
            + 0.3 * discount_factor
        )

    def update_demand_state(
        self,
        service: Service,
        preference: float,
        price_in_local: float,
    ):
        """
            Updates the demand state for given service
            Services that are cheap and have high preference and are not already demanded
        Args:
            service (Service): Service to update state
            preference (float): Preference of the service
            price_in_local (float): Price of the service in local currency, tax included
        """

        is_demanding, wait_days = self.service_demand_state[service.id]

        # If preferred the service for 3 consecutive days, then it is demanded.
        if (
            not is_demanding
            and preference > self.urge()
            and price_in_local < self.balance * (1 - self.urge())
            and wait_days > 3
        ):
            service.demand += 1
            self.service_demand_state[service.id] = (True, 0)

        elif (
            preference < self.urge()  # Would rather save money than buy
            or price_in_local > self.balance * (1 - self.urge())  # Can't afford it
        ) and is_demanding:
            service.demand -= 1
            self.service_demand_state[service.id] = (False, 0)

        elif not is_demanding:
            self.service_demand_state[service.id] = (False, wait_days + 1)

    def update_save_urge(self):
        """People save more after their balance shrinks and less after it grows."""
        if self.balance > 0 and self.previous_balance > 0:
            ratio = self.previous_balance / self.balance
            ratio = min(max(ratio, 0.5), 2.0)
            self.save_urge *= ratio**0.1
        self.save_urge = min(max(self.save_urge, 0.05), 0.8)

    def try_buying(self):
        """Buy the most preferred services within today's budget.

        Besides the daily budget, a person may make one bigger purchase a day,
        paid from savings (up to the part of the balance they are willing to spend).
        """
        budget = (
            max(0.0, self.balance)
            * constants.DAILY_SPEND_SHARE
            * (1 - self.urge())
        )
        big_purchase_allowed = True

        candidates = [
            service
            for service, preference in self.service_preferences.items()
            if preference >= self.urge() and service.supply >= 1
        ]
        candidates.sort(key=lambda s: self.service_preferences[s], reverse=True)

        for service in candidates:
            if random.random() < 0.1:
                continue
            spent = self.buy(service, budget) if budget > 0 else 0.0
            if spent > 0:
                budget -= spent
            elif big_purchase_allowed:
                spent = self.buy(service, max(0.0, self.balance) * (1 - self.urge()))
                if spent > 0:
                    big_purchase_allowed = False
                    budget = min(budget, max(0.0, self.balance) * constants.DAILY_SPEND_SHARE)
            if spent > 0:
                # Diminishing appetite for something just bought
                self.service_preferences[service] *= 0.5
            if budget <= 0 and not big_purchase_allowed:
                break

    def buy(self, service: Service, budget: float = float("inf")) -> float:
        """
        Attempts to purchase a service.

        Applies currency conversion and import taxes, checks affordability,
        updates balances, demand, and economic indicators, and triggers the
        service sale operation.

        Returns:
            float: Amount spent in local currency, 0 if the purchase failed.
        """
        if service.supply < 1:
            return 0.0

        price_in_local_currency = (
            service.price * service.currency.exchange_rate[self.country.currency]
        )
        import_tax = self.country.import_taxes.get(service, 0.0)
        tax_included_local_price = price_in_local_currency * (1 + import_tax)

        if tax_included_local_price <= 0:
            return 0.0
        if tax_included_local_price > self.balance or tax_included_local_price > budget:
            return 0.0

        service.can_buy_count += 1

        self.balance -= tax_included_local_price
        self.bought_services_count += 1

        self.country.balance += price_in_local_currency * import_tax
        self.country.currency.demand -= price_in_local_currency
        if self.country is not service.origin_country:
            self.country.imports += price_in_local_currency

        is_demanding, _ = self.service_demand_state[service.id]
        if is_demanding:
            service.demand -= 1
            self.service_demand_state[service.id] = (False, 0)

        service.sale_operations(buyer_country=self.country)
        return tax_included_local_price
