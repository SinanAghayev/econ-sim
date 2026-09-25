import random

from econsim import persistence
from econsim.generation import generate_world, load_world
from econsim.market import Market


def test_generated_world_shape(cfg, world):
    assert len(world.currencies) == cfg.country_count
    assert len(world.countries) == cfg.country_count
    assert len(world.people) == cfg.people_count
    assert len(world.services) == cfg.service_count
    assert [s.id for s in world.services] == list(range(cfg.service_count))
    assert world.ai_person is world.people[0]
    assert (
        world.services[: cfg.ai_service_count]
        == world.people[0].provided_services[: cfg.ai_service_count]
    )
    for currency in world.currencies:
        assert set(currency.exchange_rate) == set(world.currencies)


def test_supply_cost_never_below_one(world):
    assert all(s.cost_of_new_supply >= 1 for s in world.services)


def test_no_ai_means_no_agent_controlled_person(cfg):
    cfg.ai_enabled = False
    world = generate_world(cfg, random.Random(0))
    assert world.ai_person is None


def test_same_seed_same_simulation(cfg):
    def run(seed):
        world = generate_world(cfg, random.Random(seed))
        market = Market(world, cfg, random.Random(seed))
        for day in range(5):
            market.step(day)
        return [round(p.balance, 6) for p in world.people]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_market_keeps_quantities_sane(cfg, world):
    market = Market(world, cfg, random.Random(1))
    market.evaluate_demand()
    for day in range(10):
        market.step(day)
    assert all(p.balance >= -1e-6 for p in world.people)
    assert all(s.supply >= 0 for s in world.services)
    assert all(s.demand >= 0 for s in world.services)
    assert all(
        cfg.min_price <= s.price <= cfg.max_price
        for s in world.services
        if not s.agent_controlled
    )


def test_sales_counter_is_visible_after_step(cfg, world):
    """Regression: the per-day sales count used to be reset before the agent read it."""
    market = Market(world, cfg, random.Random(1))
    total_sold = 0
    for day in range(10):
        market.step(day)
        total_sold += sum(s.sold_today for s in world.services)
    assert total_sold > 0
    assert total_sold == sum(s.total_sold for s in world.services)


def test_domestic_purchases_are_not_taxed(world):
    country = world.countries[0]
    domestic = next(s for s in world.services if s.origin_country is country)
    assert country.import_tax_for(domestic) == 0.0


def test_layout_roundtrip(cfg, world, tmp_path):
    persistence.save_world(world, tmp_path)
    loaded = load_world(tmp_path, cfg, random.Random(0))
    assert [p.name for p in loaded.people] == [p.name for p in world.people]
    assert [p.country.id for p in loaded.people] == [p.country.id for p in world.people]
    assert [s.seller.id for s in loaded.services] == [
        s.seller.id for s in world.services
    ]
    assert [s.consumer_type for s in loaded.services] == [
        s.consumer_type for s in world.services
    ]
