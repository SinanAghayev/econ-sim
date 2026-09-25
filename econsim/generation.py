"""Building worlds: randomly generated, or from the CSV files in ``data/``."""

from __future__ import annotations

import random
from pathlib import Path

from econsim import persistence
from econsim.config import SimConfig
from econsim.entities import Country, Currency, Person, Service
from econsim.entities.person import MAX_SAVE_URGE
from econsim.entities.service import random_supply_cost
from econsim.enums import AgeGroup, Gender, ServiceConsumerType
from econsim.world import World

# --- Entity factories (all randomness for new entities lives here) ------------


def make_country(
    world: World, name: str, currency: Currency, cfg: SimConfig, rng: random.Random
) -> Country:
    prosperity = rng.randint(1, cfg.max_prosperity)
    balance = prosperity * rng.uniform(100, 10_000)
    currency.issue(balance)
    return world.add_country(Country(name, currency, prosperity, balance))


def make_person(
    world: World,
    name: str,
    age_group: AgeGroup,
    gender: Gender,
    country: Country,
    rng: random.Random,
    agent_controlled: bool = False,
) -> Person:
    balance = age_group.balance_multiplier * country.prosperity * rng.uniform(1, 100)
    country.currency.issue(balance)
    person = Person(
        name,
        age_group,
        gender,
        country,
        balance=balance,
        save_urge=rng.uniform(0, MAX_SAVE_URGE),
        agent_controlled=agent_controlled,
    )
    return world.add_person(person)


def make_service(
    world: World,
    name: str,
    seller: Person,
    consumer_type: ServiceConsumerType,
    cfg: SimConfig,
    rng: random.Random,
) -> Service:
    price = rng.uniform(1, cfg.initial_price_ceiling)
    service = Service(
        name,
        seller,
        consumer_type,
        base_price=price,
        supply=cfg.initial_supply,
        new_supply=rng.randint(1, 20),
        cost_of_new_supply=random_supply_cost(rng, price),
        age_preference={a: rng.random() for a in AgeGroup},
        gender_preference={g: rng.random() for g in Gender},
    )
    return world.add_service(service)


# --- Whole worlds ----------------------------------------------------------------


def generate_world(cfg: SimConfig, rng: random.Random) -> World:
    world = World()

    for i in range(cfg.country_count):
        world.add_currency(Currency(f"Currency_{i}"))
    for i, currency in enumerate(world.currencies):
        make_country(world, f"Country_{i}", currency, cfg, rng)

    for i in range(cfg.people_count):
        make_person(
            world,
            f"Person_{i}",
            rng.choice(list(AgeGroup)),
            rng.choice(list(Gender)),
            rng.choice(world.countries),
            rng,
            agent_controlled=(i == 0 and cfg.ai_enabled),
        )

    for i in range(cfg.service_count):
        # The first services belong to person 0 (the AI seller, if enabled).
        if i < cfg.ai_service_count:
            seller = world.people[0]
        else:
            seller = world.people[rng.randint(1, len(world.people) - 1)]
        make_service(
            world,
            f"Service_{i}",
            seller,
            rng.choice(list(ServiceConsumerType)),
            cfg,
            rng,
        )

    world.finalize(rng)
    return world


def load_world(data_dir: Path, cfg: SimConfig, rng: random.Random) -> World:
    layout = persistence.load_layout(data_dir)
    world = World()

    for row in layout.currencies:
        world.add_currency(Currency(row["name"]))

    for row in layout.countries:
        currency = world.currencies[int(row["currency_index"])]
        make_country(world, row["name"], currency, cfg, rng)

    for i, row in enumerate(layout.people):
        make_person(
            world,
            row["name"],
            AgeGroup[row["age_group"]],
            Gender[row["gender"]],
            world.countries[int(row["country_index"])],
            rng,
            agent_controlled=(i == 0 and cfg.ai_enabled),
        )

    for row in layout.services:
        make_service(
            world,
            row["name"],
            world.people[int(row["seller_index"])],
            ServiceConsumerType[row["consumer_type"]],
            cfg,
            rng,
        )

    world.finalize(rng)
    return world


def build_world(
    cfg: SimConfig, rng: random.Random, from_file: bool, data_dir: Path | None = None
) -> World:
    if from_file:
        return load_world(data_dir or cfg.data_dir, cfg, rng)
    return generate_world(cfg, rng)
