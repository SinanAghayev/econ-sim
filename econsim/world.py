"""The world: every entity in one simulation, replacing the old global lists."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from econsim.entities import Country, Currency, Person, Service

MAX_IMPORT_TAX = 0.3


@dataclass
class World:
    currencies: list[Currency] = field(default_factory=list)
    countries: list[Country] = field(default_factory=list)
    people: list[Person] = field(default_factory=list)
    services: list[Service] = field(default_factory=list)

    # --- Construction -----------------------------------------------------------
    # Each ``add_*`` assigns the entity's id (its index) and wires up references.

    def add_currency(self, currency: Currency) -> Currency:
        currency.id = len(self.currencies)
        self.currencies.append(currency)
        return currency

    def add_country(self, country: Country) -> Country:
        country.id = len(self.countries)
        self.countries.append(country)
        return country

    def add_person(self, person: Person) -> Person:
        person.id = len(self.people)
        self.people.append(person)
        return person

    def add_service(self, service: Service) -> Service:
        service.id = len(self.services)
        self.services.append(service)
        service.seller.provided_services.append(service)
        service.origin_country.services.append(service)
        return service

    def finalize(self, rng: random.Random) -> None:
        """Set up state that depends on all entities existing."""
        for currency in self.currencies:
            currency.exchange_rate = {other: 1.0 for other in self.currencies}
        for person in self.people:
            person.reset_market_view(len(self.services))
        for country in self.countries:
            country.import_taxes = {
                s.id: rng.uniform(0, MAX_IMPORT_TAX) for s in self.services
            }

    # --- Queries ----------------------------------------------------------------

    @property
    def ai_person(self) -> Person | None:
        return next((p for p in self.people if p.agent_controlled), None)
