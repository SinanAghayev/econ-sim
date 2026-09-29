"""Jobs and pay: wages, dividends, hiring and firing."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from econsim.enums import Job
from econsim.ledger import Ledger

if TYPE_CHECKING:
    from econsim.config import EconomyConfig
    from econsim.entities import Country, Person, Service
    from econsim.world import World

HIRING_CASH_DAYS = 3.0  # Firms only hire if they can pay everyone for this many days


def _pay_with_tax(
    source, person: Person, gross: float, country: Country, tax: float
) -> None:
    net = gross * (1 - tax)
    Ledger.transfer(source, person.account, net)
    if source is not country.government:
        Ledger.transfer(source, country.government, gross - net)
    person.income_today += net


def pay_wages(world: World, eco: EconomyConfig) -> None:
    """Firms and governments pay today's wages. A firm that can't pay a
    worker lets them go; so does a government."""
    for firm in world.services:
        country = firm.country
        wage = country.wage
        for worker in list(firm.workers):
            if firm.account.balance + 1e-9 < wage:
                leave_job(worker)
                continue
            _pay_with_tax(firm.account, worker, wage, country, eco.income_tax)
            firm.wage_cost_today += wage

    for country in world.countries:
        gov = country.government
        net_wage = country.wage * (1 - eco.income_tax)  # The tax would go to itself
        paid = 0
        for worker in list(country.gov_workers):
            if gov.balance + 1e-9 < net_wage:
                leave_job(worker)
                continue
            Ledger.transfer(gov, worker.account, net_wage)
            worker.income_today += net_wage
            paid += 1
        country.stats.gov_wages += country.wage * paid


def pay_dividends(world: World, eco: EconomyConfig) -> None:
    """Firms keep a cash reserve for wages and pay part of the rest to the owner."""
    for firm in world.services:
        country = firm.country
        workforce = max(firm.target_workers, len(firm.workers), 1)
        reserve = eco.cash_reserve_days * country.wage * workforce
        excess = firm.account.balance - reserve
        if excess > 0:
            _pay_with_tax(
                firm.account,
                firm.owner,
                eco.dividend_rate * excess,
                country,
                eco.income_tax,
            )


def recapitalise(world: World, eco: EconomyConfig) -> None:
    """An owner whose firm has run out of workers and cash puts some of their
    savings back in, so the firm can hire again when there is demand."""
    for firm in world.services:
        wage = firm.country.wage
        if firm.workers or firm.target_workers == 0:
            continue
        if firm.account.balance >= wage * HIRING_CASH_DAYS:
            continue
        amount = min(
            eco.restart_capital_days * wage,
            eco.restart_owner_share * firm.owner.balance,
        )
        if amount > 0:
            Ledger.transfer(firm.owner.account, firm.account, amount)


def leave_job(person: Person) -> None:
    if person.job is Job.PRIVATE and person.employer is not None:
        person.employer.workers.remove(person)
    elif person.job is Job.GOVERNMENT:
        person.country.gov_workers.remove(person)
    person.job = Job.UNEMPLOYED
    person.employer = None


def _hire(person: Person, firm: Service | None) -> None:
    if firm is None:
        person.job = Job.GOVERNMENT
        person.country.gov_workers.append(person)
    else:
        person.job = Job.PRIVATE
        person.employer = firm
        firm.workers.append(person)


def adjust_employment(world: World, eco: EconomyConfig, rng: random.Random) -> None:
    """Move every employer's workforce towards its target, a few people a day.
    Hiring draws from the local unemployed and needs cash to pay them."""
    for country in world.countries:
        pool = [p for p in country.residents if p.job is Job.UNEMPLOYED]
        rng.shuffle(pool)
        wage = country.wage

        firms = list(country.firms)
        rng.shuffle(firms)
        for firm in firms:
            current = len(firm.workers)
            step = max(1, int(eco.max_hire_rate * current))
            gap = firm.target_workers - current
            if gap > 0:
                affordable = (
                    int(firm.account.balance / (wage * HIRING_CASH_DAYS)) - current
                )
                for _ in range(max(0, min(gap, step, affordable, len(pool)))):
                    _hire(pool.pop(), firm)
            elif gap < 0:
                for worker in firm.workers[-min(-gap, step) :]:
                    leave_job(worker)
                    pool.append(worker)

        labour_force = sum(1 for p in country.residents if p.in_labour_force)
        target = round(eco.gov_employment_share * labour_force)
        current = len(country.gov_workers)
        step = max(1, int(eco.max_hire_rate * current))
        affordable = (
            int(country.government.balance / (wage * eco.gov_reserve_days / 2))
            - current
        )
        target = min(target, current + max(affordable, -current))
        if target > current:
            for _ in range(min(target - current, step, len(pool))):
                _hire(pool.pop(), None)
        elif target < current:
            for worker in country.gov_workers[-min(current - target, step) :]:
                leave_job(worker)


def unemployment_rate(country: Country) -> float:
    labour = [p for p in country.residents if p.in_labour_force]
    if not labour:
        return 0.0
    return sum(1 for p in labour if p.job is Job.UNEMPLOYED) / len(labour)
