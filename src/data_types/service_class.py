import random
import src.data_types.constants as constants
from src.data_types.enums import ServiceConsumerType, AgeGroup, Gender
from src.data_types.currency_class import Currency


class Service(object):
    """
    Represents a service offered in the economic simulation.

    A service is sold by a seller, originates from a country, and is priced in the country's currency.
    Its price, demand, and supply evolve over time based on market interactions and consumer preferences.

    Producing a unit costs `cost_of_new_supply`. That money is paid as wages to the
    workers of the origin country (see Country.pay_wages), so production moves money
    around the economy instead of destroying it.

    Class Attributes:
        services_bought_total (int): Total number of services bought across the simulation.
        service_id (int): Auto-incrementing identifier for services.

    Attributes:
        id (int): Unique identifier of the service.
        name (str): Name of the service.
        base_price (float): Initial base price of the service.
        price (float): Current market price.
        previous_price (float): Price in the previous simulation step.
        reference_price (float): Price customers are used to (slow moving average).
        average_sales (float): Smoothed units sold per day.
        supply (int): Current available supply.
        demand (int): Current demand count.
        new_supply (float): Production capacity per step.
        cost_of_new_supply (float): Cost to produce one unit (in the service's currency).
        origin_country (Country): Country where the service originates.
        seller (Person): Seller providing the service.
        currency (Currency): Currency used for transactions.
        age_preference (dict[AgeGroup, float]): Preference weights by age group.
        gender_preference (dict[Gender, float]): Preference weights by gender.
        revenue (float): Revenue generated in the current step.
        previous_revenue (float): Revenue from the previous step.
        costs (float): Production and holding costs paid in the current step.
        previous_costs (float): Costs from the previous step.
        previous_sold (int): Units sold in the previous step.
        bought_recently_count (int): Number of recent purchases.
        can_buy_count (int): Number of agents able to buy this service.
        supply_before_sales (int): Supply level before sales occur.
    """

    # Class attributes
    services_bought_total: int = 0
    service_id: int = 0
    cross_border_sold_today: int = 0

    # Instance attributes
    id: int
    name: str
    base_price: float
    price: float
    previous_price: float
    reference_price: float
    average_sales: float
    demand: int
    supply: int
    new_supply: float
    cost_of_new_supply: float
    currency: Currency
    consumer_type: ServiceConsumerType
    age_preference: dict
    gender_preference: dict
    revenue: float
    previous_revenue: float
    costs: float
    previous_costs: float
    previous_sold: int
    bought_recently_count: int
    can_buy_count: int
    supply_before_sales: int

    def __init__(
        self,
        name: str,
        base_price: float,
        initial_supply: int,
        seller,
        consumer_type: ServiceConsumerType,
    ) -> None:
        self.id = Service.service_id
        Service.service_id += 1
        self.name = name
        self.base_price = base_price
        self.supply = initial_supply
        self.demand = 0

        self.origin_country = seller.country
        self.origin_country.country_services.append(self)
        self.currency = self.origin_country.currency

        self.seller = seller
        self.seller.provided_services.append(self)

        self.consumer_type = consumer_type

        self.price = self.base_price
        self.previous_price = self.base_price
        # The price customers are used to; it slowly follows the actual price
        self.reference_price = self.base_price
        # Smoothed daily sales, used by rule-based sellers to plan production
        self.average_sales = 1.0

        self.new_supply = random.randint(1, 20)
        # A stable unit cost below the starting price, so selling can be profitable.
        self.cost_of_new_supply = self.base_price * random.uniform(
            constants.MIN_COST_RATIO, constants.MAX_COST_RATIO
        )

        self.age_preference = {}
        for i in AgeGroup:
            self.age_preference[i] = random.random()

        self.gender_preference = {}
        for i in Gender:
            self.gender_preference[i] = random.random()

        self.previous_revenue = 0
        self.revenue = 0
        self.previous_costs = 0
        self.costs = 0
        self.previous_sold = 0
        self.bought_recently_count = 0
        self.can_buy_count = 0

        self.supply_before_sales = self.supply

    # ------------------------------------------------------------------ production
    def produce(self, units: int) -> int:
        """Produce up to `units` new units if the seller can pay for them.

        The production cost is paid as wages in the origin country.
        Returns the number of units actually produced.
        """
        units = int(max(0, units))
        units = min(units, constants.MAX_SUPPLY - self.supply)
        if units <= 0 or self.cost_of_new_supply <= 0:
            return 0

        affordable = int(max(0.0, self.seller.balance) // self.cost_of_new_supply)
        units = min(units, affordable)
        if units <= 0:
            return 0

        cost = units * self.cost_of_new_supply
        self.seller.balance -= cost
        self.origin_country.pay_wages(cost)
        self.costs += cost
        self.supply += units
        return units

    def pay_holding_cost(self) -> None:
        """Storing unsold stock costs a little every day (paid as wages)."""
        if self.supply <= 0:
            return
        cost = self.supply * self.cost_of_new_supply * constants.HOLDING_COST_RATIO
        cost = min(cost, max(0.0, self.seller.balance))
        self.seller.balance -= cost
        self.origin_country.pay_wages(cost)
        self.costs += cost

    def spoil(self) -> None:
        """Unsold stock expires (services cannot be stored forever)."""
        if self.supply > 0:
            expired = int(self.supply * constants.SPOILAGE_RATE + random.random())
            self.supply = max(0, self.supply - expired)

    def adjust_supply(self) -> None:
        """Rule-based sellers stock for expected sales plus a small buffer."""
        sold_out = self.supply_before_sales > 0 and self.supply == 0
        target = int(
            self.average_sales * constants.RESTOCK_SALES_MULTIPLIER
            + constants.RESTOCK_DEMAND_SHARE * max(0, self.demand)
        )
        # Only carry a buffer for things that actually sell; slow sellers keep 1 unit on the shelf
        if self.average_sales >= 0.5:
            target += constants.RESTOCK_BUFFER
        elif self.demand > 0:
            target = max(target, 1)
        if sold_out:
            target += constants.RESTOCK_BUFFER
        # Keep selling out and can't produce enough per day: grow capacity
        if sold_out and target > self.new_supply:
            self.invest()
        if self.supply < target:
            self.produce(min(self.new_supply, target - self.supply))

    def invest(self):
        """Invest capital to increase future manufacturing capacity.

        The investment is spent in the origin country (wages), not destroyed.
        """
        investment_cost = self.new_supply * self.cost_of_new_supply * constants.INVESTMENT_COST_SHARE
        if self.seller.balance > investment_cost * 2:
            self.seller.balance -= investment_cost
            self.origin_country.pay_wages(investment_cost)
            self.costs += investment_cost
            self.new_supply *= 11 / 10

    # ---------------------------------------------------------------------- prices
    def adjust_price(self):
        """Rule-based pricing based on how much of today's stock actually sold.

        Selling out pushes the price up, unsold stock pushes it down. The move is a
        bounded percentage and the price never goes below unit cost * MIN_MARKUP.
        """
        if random.random() >= constants.PRICE_ADJUST_PROBABILITY:
            return

        sold = self.bought_recently_count
        if self.supply_before_sales > 0:
            sell_through = sold / self.supply_before_sales
            signal = max(-1.0, min(1.0, 2 * (sell_through - constants.TARGET_SELL_THROUGH)))
        else:
            signal = 1.0 if self.demand > 0 else -1.0

        self.price *= 1 + constants.PRICE_ADJUST_SPEED * signal
        self.price = min(
            max(
                self.price,
                self.cost_of_new_supply * constants.MIN_MARKUP,
                constants.MIN_PRICE,
            ),
            constants.MAX_PRICE,
        )

    # ----------------------------------------------------------------- transaction
    def sale_operations(self, buyer_country=None):
        """Consequences of transaction"""
        tax = self.price * constants.SALES_TAX_RATE
        self.seller.balance += self.price - tax
        self.origin_country.balance += tax
        self.currency.demand += self.price

        if buyer_country is not None and buyer_country is not self.origin_country:
            self.origin_country.exports += self.price
            Service.cross_border_sold_today += 1
        self.origin_country.gdp += self.price

        self.supply -= 1
        self.revenue += self.price

        Service.services_bought_total += 1
        self.bought_recently_count += 1
