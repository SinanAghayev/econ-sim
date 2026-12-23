import src.data_types.constants as constants
import src.data_types.data_collections as data_collections

from src.data_types.person_ai_class import PersonAI
from src.data_types.service_class import Service
import src.utils.shocks as shocks

day = 0


def simulate_day(d, agent=None):
    """Run one full day of the simulation.

    Order: book-keeping, AI seller acts, households and governments trade,
    rule-based sellers reprice and restock, everyone pays holding costs,
    then the AI records its reward (today's profit).
    """
    begin_day(d)

    if agent is not None:
        agent.decide_action()
        agent.apply_action()

    update(d)

    if agent is not None:
        agent.store_reward()
        if agent.should_update():
            agent.update_policy()


def begin_day(d):
    global day
    day = d
    constants.day = d
    Service.cross_border_sold_today = 0
    shocks.apply(d)
    for service in data_collections.all_services:
        service.previous_price = service.price
        service.previous_revenue = service.revenue
        service.previous_costs = service.costs
        service.previous_sold = service.bought_recently_count
        service.average_sales += 0.2 * (service.bought_recently_count - service.average_sales)
        service.reference_price += 0.02 * (service.price - service.reference_price)
        service.revenue = 0
        service.costs = 0
        service.bought_recently_count = 0
        service.can_buy_count = 0


def update(d):
    global day
    day = d
    next_iteration()


def next_iteration():
    global day
    evaluate_all_services()
    set_exchange_rates()

    for service in data_collections.all_services:
        service.supply_before_sales = service.supply

    person_actions()
    country_actions()

    if day % constants.INTERVAL == 0:
        currency_actions()
        service_actions()
        calculate_inflation()

    for service in data_collections.all_services:
        service.pay_holding_cost()
        service.spoil()


def evaluate_all_services():
    for person in data_collections.all_people:
        person.evaluate_services()


def set_exchange_rates():
    for currency in data_collections.all_currencies:
        currency.adjust_value()
    for currency in data_collections.all_currencies:
        for other_currency in data_collections.all_currencies:
            currency.exchange_rate[other_currency] = (
                currency.demand / other_currency.demand
            )


def calculate_inflation():
    for country in data_collections.all_countries:
        country.calculate_inflation()


def person_actions():
    for person in data_collections.all_people:
        if isinstance(person, PersonAI):
            continue
        person.person_next()


def country_actions():
    for country in data_collections.all_countries:
        country.country_next()


def service_actions():
    for service in data_collections.all_services:
        if isinstance(service.seller, PersonAI):
            continue
        service.adjust_price()
        service.adjust_supply()


def currency_actions():
    for country in data_collections.all_countries:
        country.add_supply_to_currency()


def after_update():
    """Kept for backwards compatibility; per-day counters now reset in begin_day."""
    pass
