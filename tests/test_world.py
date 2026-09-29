import math
import random

import pytest

from econsim import persistence
from econsim.enums import Job
from econsim.generation import generate_world, load_world
from econsim.ledger import InsufficientFunds, Ledger
from econsim.market import Market


def run(world, cfg, days, seed=1):
    market = Market(world, cfg, random.Random(seed))
    for day in range(days):
        market.step(day)
    return market


# --- Structure ---------------------------------------------------------------------


def test_generated_world_shape(cfg, world):
    assert len(world.countries) == len(world.currencies) == cfg.country_count
    assert len(world.people) == cfg.people_count
    assert len(world.services) == cfg.service_count
    assert len(world.products) == cfg.product_count
    assert [s.id for s in world.services] == list(range(cfg.service_count))
    assert all(p.offers for p in world.products), "every product has a seller"


def test_competition_varies_and_ai_has_rivals(cfg, world):
    offers = [len(p.offers) for p in world.products]
    assert min(offers) < max(offers), "not every product is equally crowded"
    ai = world.ai_person
    assert ai is world.people[0] and len(ai.owned) == cfg.ai_service_count
    for service in ai.owned:
        rivals = [s for s in service.product.offers if s is not service]
        assert len(rivals) >= cfg.ai_min_competitors
    ids = sorted(s.id for s in ai.owned)
    assert ids != list(range(cfg.ai_service_count)) or cfg.service_count <= 3


def test_owners_are_distinct_and_everyone_has_a_role(world):
    rule_owners = [s.owner for s in world.services if not s.agent_controlled]
    assert len(set(map(id, rule_owners))) == len(rule_owners)
    for person in world.people:
        if person.owned:
            assert person.job is Job.OWNER
        elif person.job is Job.PRIVATE:
            assert person in person.employer.workers


def test_domestic_goods_are_not_tariffed(world):
    country = world.countries[0]
    domestic = next(s for s in world.services if s.country is country)
    assert country.tariff_on(domestic) == 0.0


# --- Money --------------------------------------------------------------------------


def test_ledger_rejects_overdrafts_and_cross_currency(world):
    a = world.people[0].account
    same = next(p.account for p in world.people[1:] if p.account.currency is a.currency)
    other = next(
        p.account for p in world.people if p.account.currency is not a.currency
    )
    with pytest.raises(InsufficientFunds):
        Ledger.transfer(a, same, a.balance + 1)
    with pytest.raises(ValueError):
        Ledger.transfer(a, other, 1)


def test_money_is_only_created_by_minting(cfg, world):
    """Across a simulation, every currency's accounts add up to its supply, and
    the supply only grew by what the central bank minted."""
    start = {c: c.supply for c in world.currencies}
    minted_before = dict(world.ledger.minted)
    run(world, cfg, 90)
    world.audit()
    for c in world.currencies:
        minted = world.ledger.minted[c] - minted_before.get(c, 0.0)
        burned = world.ledger.burned[c]
        assert c.supply == pytest.approx(start[c] + minted - burned, rel=1e-9)


def test_exchange_rates_are_consistent(cfg, world):
    run(world, cfg, 30)
    a, b, c = world.currencies[:3]
    assert a.rate_to(b) * b.rate_to(a) == pytest.approx(1.0)
    assert a.rate_to(b) * b.rate_to(c) == pytest.approx(a.rate_to(c))
    assert all(cur.value > 0 for cur in world.currencies)


# --- Behaviour ----------------------------------------------------------------------


def test_macro_statistics_are_sane(cfg, world):
    run(world, cfg, 120)
    for country in world.countries:
        stats = country.stats
        assert len(stats.history) == 120 // cfg.economy.period_days
        assert math.isfinite(stats.inflation) and stats.cpi > 0
        assert 0.0 <= stats.unemployment <= 1.0
        assert stats.gdp > 0
        assert 0.0 <= country.money_growth <= cfg.economy.max_money_growth


def test_output_comes_only_from_workers(cfg, world):
    """No free production: output is at most workers × productivity per day."""
    market = Market(world, cfg, random.Random(2))
    for day in range(30):
        before = {f: (f.inventory, len(f.workers)) for f in world.services}
        market.step(day)
        for firm in world.services:
            stock, workers = before[firm]
            assert firm.supply_before_sales - stock <= workers * firm.productivity + 1


def test_demand_includes_empty_shelves(cfg, world):
    run(world, cfg, 60)
    for firm in world.services:
        assert firm.attempts_today == firm.sales_today + firm.unmet_today


def test_balances_never_negative(cfg, world):
    run(world, cfg, 60)
    assert all(a.balance >= -1e-6 for a in world.ledger.accounts)
    assert all(f.inventory >= 0 for f in world.services)


def test_same_seed_same_simulation(cfg):
    def simulate(seed):
        world = generate_world(cfg, random.Random(seed))
        run(world, cfg, 15, seed)
        return [round(p.balance, 6) for p in world.people]

    assert simulate(7) == simulate(7)
    assert simulate(7) != simulate(8)


def test_warm_up_restarts_statistics(cfg, world):
    market = Market(world, cfg, random.Random(3))
    market.warm_up(60)
    assert all(not c.stats.history for c in world.countries)
    assert world.ai_person.agent_controlled


# --- Persistence ----------------------------------------------------------------------


def test_layout_roundtrip(cfg, world, tmp_path):
    persistence.save_world(world, tmp_path)
    loaded = load_world(tmp_path, cfg, random.Random(0))
    assert [p.name for p in loaded.people] == [p.name for p in world.people]
    assert [p.country.id for p in loaded.people] == [p.country.id for p in world.people]
    assert [(s.product.id, s.owner.id) for s in loaded.services] == [
        (s.product.id, s.owner.id) for s in world.services
    ]
    assert [p.consumer_type for p in loaded.products] == [
        p.consumer_type for p in world.products
    ]


def test_old_layout_files_give_a_clear_error(tmp_path, cfg):
    (tmp_path / "services.csv").write_text("name,seller_index,consumer_type\nS,0,ALL\n")
    with pytest.raises(FileNotFoundError, match="economy v2"):
        load_world(tmp_path, cfg, random.Random(0))
