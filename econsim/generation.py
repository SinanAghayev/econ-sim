"""Building worlds: randomly generated, or from a saved layout in ``data/``.

A layout fixes the structure (who lives where, which products exist, who
sells what). Everything quantitative (productivity, tastes, prices, starting
money) is drawn fresh when a world is built.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path

from econsim import persistence
from econsim.config import EconomyConfig, SimConfig
from econsim.entities import Country, Currency, Person, Product, Service
from econsim.enums import AgeGroup, ConsumerType, Gender, Job
from econsim.fx import FxMarket
from econsim.world import World

log = logging.getLogger(__name__)

CONSUMER_TYPE_WEIGHTS = {
    ConsumerType.REGULAR: 0.6,
    ConsumerType.ALL: 0.25,
    ConsumerType.GOVERNMENT: 0.15,
}
PRODUCT_POPULARITY_EXPONENT = 0.9  # Zipf-like: a few crowded products, many small


@dataclass
class Layout:
    """The structural skeleton of a world (what persistence saves)."""

    countries: list[str]
    products: list[tuple[str, ConsumerType]]
    people: list[tuple[str, AgeGroup, Gender, int]]  # name, age, gender, country index
    services: list[tuple[str, int, int]]  # name, product index, owner index


# --- Random layouts --------------------------------------------------------------


def random_layout(cfg: SimConfig, rng: random.Random) -> Layout:
    countries = [f"Country_{i}" for i in range(cfg.country_count)]
    types, weights = zip(*CONSUMER_TYPE_WEIGHTS.items())
    products = [
        (f"Product_{i}", rng.choices(types, weights)[0])
        for i in range(cfg.product_count)
    ]
    # Make sure households have something to buy.
    if all(t is ConsumerType.GOVERNMENT for _, t in products):
        products[0] = (products[0][0], ConsumerType.REGULAR)

    people = [
        (
            f"Person_{i}",
            rng.choice(list(AgeGroup)),
            rng.choice(list(Gender)),
            rng.randrange(cfg.country_count),
        )
        for i in range(cfg.people_count)
    ]

    ai_count = cfg.ai_service_count if cfg.ai_enabled else 0
    rule_count = cfg.service_count - ai_count
    if rule_count + 1 > cfg.people_count:
        raise ValueError("Need more people than firms (each firm has its own owner)")

    # Every product gets one seller, the rest follow Zipf-like popularity.
    ranks = list(range(cfg.product_count))
    rng.shuffle(ranks)
    popularity = [1 / (rank + 1) ** PRODUCT_POPULARITY_EXPONENT for rank in ranks]
    product_of = list(range(min(rule_count, cfg.product_count)))
    product_of += rng.choices(
        range(cfg.product_count), popularity, k=rule_count - len(product_of)
    )

    offers = [0] * cfg.product_count
    for p in product_of:
        offers[p] += 1
    ai_products: list[int] = []
    if ai_count:
        # The AI competes in household products with enough rule-based rivals.
        eligible = [
            p for p in range(cfg.product_count)
            if offers[p] >= cfg.ai_min_competitors and products[p][1].households_buy
        ]  # fmt: skip
        if len(eligible) < ai_count:
            log.warning(
                "Not enough crowded products; the AI gets the most crowded ones"
            )
            eligible = sorted(range(cfg.product_count), key=lambda p: -offers[p])[
                :ai_count
            ]
        ai_products = rng.sample(eligible, ai_count)

    owners = rng.sample(range(1, cfg.people_count), rule_count)
    pairs = [(p, o) for p, o in zip(product_of, owners)] + [(p, 0) for p in ai_products]
    rng.shuffle(pairs)  # So the AI's service ids are random
    services = [(f"Service_{i}", p, o) for i, (p, o) in enumerate(pairs)]
    return Layout(countries, products, people, services)


# --- Building a world from a layout --------------------------------------------------


def build_from_layout(layout: Layout, cfg: SimConfig, rng: random.Random) -> World:
    eco = cfg.economy
    world = World()
    ledger = world.ledger

    for i, name in enumerate(layout.countries):
        currency = world.add_currency(Currency(f"Currency_{i}"))
        prosperity = rng.randint(1, cfg.max_prosperity)
        low, high = eco.country_productivity_range
        share = (prosperity - 1) / max(cfg.max_prosperity - 1, 1)
        world.add_country(
            Country(
                name,
                currency,
                prosperity,
                productivity_factor=low + (high - low) * share,
                wage=eco.base_wage,
                government=ledger.open(currency, f"Government of {name}"),
                money_growth=eco.initial_money_growth,
            )
        )

    for name, consumer_type in layout.products:
        low, high = eco.productivity_range
        world.add_product(
            Product(
                name,
                consumer_type,
                productivity=math.exp(rng.uniform(math.log(low), math.log(high))),
                age_affinity={a: rng.random() for a in AgeGroup},
                gender_affinity={g: rng.random() for g in Gender},
            )
        )

    for name, age, gender, country_index in layout.people:
        country = world.countries[country_index]
        person = world.add_person(
            Person(
                name, age, gender, country,
                account=ledger.open(country.currency, name),
                agent_controlled=(len(world.people) == 0 and cfg.ai_enabled),
            )
        )  # fmt: skip
        person.tastes = [
            _taste(person, product, eco, rng) for product in world.products
        ]

    for name, product_index, owner_index in layout.services:
        product = world.products[product_index]
        owner = world.people[owner_index]
        owner.job = Job.OWNER
        productivity = (
            product.productivity
            * owner.country.productivity_factor
            * rng.uniform(
                1 - eco.firm_efficiency_spread, 1 + eco.firm_efficiency_spread
            )
        )
        world.add_service(
            Service(
                name,
                product,
                owner,
                account=ledger.open(owner.country.currency, name),
                productivity=productivity,
                price=eco.initial_markup * owner.country.wage / productivity,
                markup=eco.initial_markup,
            )
        )

    for country in world.countries:
        country.tariffs = {p.id: rng.uniform(0, eco.max_tariff) for p in world.products}
        _assign_jobs(world, country, eco, rng)

    _initial_money_and_expectations(world, eco, rng)
    # Start at purchasing-power parity: with equal nominal wages, a more
    # productive country's goods are cheaper, so its currency starts stronger.
    mean_log = sum(math.log(c.productivity_factor) for c in world.countries) / len(
        world.countries
    )
    for country in world.countries:
        country.currency.value = math.exp(
            math.log(country.productivity_factor) - mean_log
        )

    world.fx = FxMarket(ledger, world.currencies, eco)
    world.fx.stock_reserves()
    world.audit()
    return world


def _taste(
    person: Person, product: Product, eco: EconomyConfig, rng: random.Random
) -> float:
    if not product.consumer_type.households_buy:
        return 0.0
    base = (
        0.5 * product.age_affinity[person.age_group]
        + 0.5 * product.gender_affinity[person.gender]
    )
    return min(max(base + rng.gauss(0, eco.taste_noise), 0.0), 1.0)


def _assign_jobs(
    world: World, country: Country, eco: EconomyConfig, rng: random.Random
) -> None:
    """Government jobs, a little unemployment, the rest spread over domestic
    firms in proportion to how much people like their product."""
    labour = [p for p in country.residents if p.job is not Job.OWNER]
    rng.shuffle(labour)
    n_gov = round(eco.gov_employment_share * len(labour))
    n_unemployed = round(eco.initial_unemployment * len(labour))
    for person in labour[:n_gov]:
        person.job = Job.GOVERNMENT
        country.gov_workers.append(person)
    private = labour[n_gov + n_unemployed :]
    firms = country.firms
    if not firms:
        return  # Everyone else stays unemployed
    demand = {
        p.id: (sum(h.tastes[p.id] for h in world.people) / len(world.people) or 0.0)
        + (0.3 if p.consumer_type.government_buys else 0.0)
        for p in world.products
    }
    weights = [max(demand[f.product.id], 0.01) / len(f.product.offers) for f in firms]
    for i, person in enumerate(private):
        firm = firms[i] if i < len(firms) else rng.choices(firms, weights)[0]
        hire(person, firm)


def hire(person: Person, firm: Service) -> None:
    person.job = Job.PRIVATE
    person.employer = firm
    firm.workers.append(person)


def _initial_money_and_expectations(
    world: World, eco: EconomyConfig, rng: random.Random
) -> None:
    ledger = world.ledger
    net = 1 - eco.income_tax
    for firm in world.services:
        workers = len(firm.workers)
        output = workers * firm.productivity
        firm.target_workers = workers
        firm.inventory = int(eco.target_inventory_days * output)
        firm.supply_before_sales = firm.inventory
        firm.sales_ema = firm.attempts_ema = output
        ledger.mint(
            firm.account, eco.initial_cash_days * firm.country.wage * max(workers, 1)
        )
    for person in world.people:
        wage = person.country.wage
        if person.job in (Job.PRIVATE, Job.GOVERNMENT):
            person.income_ema = net * wage
        elif person.job is Job.OWNER:
            margin = 1 - 1 / eco.initial_markup
            person.income_ema = net * sum(
                margin * f.sales_ema * f.price for f in person.owned
            )
        # Start near the savings target, so nobody splurges or starves on day one.
        reference = person.income_ema or 0.5 * net * wage
        low, high = eco.initial_wealth_spread
        ledger.mint(
            person.account, eco.buffer_days * reference * rng.uniform(low, high)
        )
    for country in world.countries:
        ledger.mint(
            country.government,
            eco.gov_initial_cash_days * max(country.gov_wage_bill, country.wage),
        )


# --- Entry points ------------------------------------------------------------------------


def generate_world(cfg: SimConfig, rng: random.Random) -> World:
    return build_from_layout(random_layout(cfg, rng), cfg, rng)


def load_world(data_dir: Path, cfg: SimConfig, rng: random.Random) -> World:
    return build_from_layout(persistence.load_layout(data_dir), cfg, rng)


def build_world(
    cfg: SimConfig, rng: random.Random, from_file: bool, data_dir: Path | None = None
) -> World:
    if from_file:
        return load_world(data_dir or cfg.data_dir, cfg, rng)
    return generate_world(cfg, rng)
