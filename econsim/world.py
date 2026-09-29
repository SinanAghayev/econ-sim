"""The world: every entity of one simulation plus its ledger and FX market."""

from __future__ import annotations

from dataclasses import dataclass, field

from econsim.entities import Country, Currency, Person, Product, Service
from econsim.fx import FxMarket
from econsim.ledger import Ledger


@dataclass
class World:
    ledger: Ledger = field(default_factory=Ledger)
    currencies: list[Currency] = field(default_factory=list)
    countries: list[Country] = field(default_factory=list)
    products: list[Product] = field(default_factory=list)
    people: list[Person] = field(default_factory=list)
    services: list[Service] = field(default_factory=list)
    fx: FxMarket | None = None

    # --- Construction: each ``add_*`` assigns the id and wires references ----------

    def add_currency(self, currency: Currency) -> Currency:
        currency.id = len(self.currencies)
        self.currencies.append(currency)
        return currency

    def add_country(self, country: Country) -> Country:
        country.id = len(self.countries)
        self.countries.append(country)
        return country

    def add_product(self, product: Product) -> Product:
        product.id = len(self.products)
        self.products.append(product)
        return product

    def add_person(self, person: Person) -> Person:
        person.id = len(self.people)
        self.people.append(person)
        person.country.residents.append(person)
        return person

    def add_service(self, service: Service) -> Service:
        service.id = len(self.services)
        self.services.append(service)
        service.owner.owned.append(service)
        service.product.offers.append(service)
        service.country.firms.append(service)
        return service

    # --- Queries ------------------------------------------------------------------

    @property
    def ai_person(self) -> Person | None:
        return next((p for p in self.people if p.agent_controlled), None)

    def competitors(self, service: Service) -> list[Service]:
        return [s for s in service.product.offers if s is not service]

    def audit(self) -> None:
        self.ledger.audit(self.currencies)
