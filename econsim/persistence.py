"""Saving and loading a world's layout (its structure) as CSV files.

Only structure is stored: countries, products, people and who sells what.
Quantities are re-drawn when a world is built (see ``generation``).

Files: ``countries.csv``, ``products.csv``, ``people.csv``, ``services.csv``.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from econsim.enums import AgeGroup, ConsumerType, Gender

if TYPE_CHECKING:
    from econsim.generation import Layout
    from econsim.world import World

COUNTRIES_FILE = "countries.csv"
PRODUCTS_FILE = "products.csv"
PEOPLE_FILE = "people.csv"
SERVICES_FILE = "services.csv"


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run once without --from-file to generate a world "
            "(world files from before economy v2 are not compatible)."
        )
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_rows(path: Path, header: list[str], rows: Iterable[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_world(world: World, data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(
        data_dir / COUNTRIES_FILE, ["name"], ([c.name] for c in world.countries)
    )
    _write_rows(
        data_dir / PRODUCTS_FILE,
        ["name", "consumer_type"],
        ([p.name, p.consumer_type.name] for p in world.products),
    )
    _write_rows(
        data_dir / PEOPLE_FILE,
        ["name", "age_group", "gender", "country_index"],
        ([p.name, p.age_group.name, p.gender.name, p.country.id] for p in world.people),
    )
    _write_rows(
        data_dir / SERVICES_FILE,
        ["name", "product_index", "seller_index"],
        ([s.name, s.product.id, s.owner.id] for s in world.services),
    )


def load_layout(data_dir: Path) -> Layout:
    from econsim.generation import Layout

    services = _read_rows(data_dir / SERVICES_FILE)
    if services and "product_index" not in services[0]:
        raise FileNotFoundError(
            f"{data_dir / SERVICES_FILE} is from before economy v2; run once without "
            "--from-file to generate a new world."
        )
    return Layout(
        countries=[r["name"] for r in _read_rows(data_dir / COUNTRIES_FILE)],
        products=[
            (r["name"], ConsumerType[r["consumer_type"]])
            for r in _read_rows(data_dir / PRODUCTS_FILE)
        ],
        people=[
            (
                r["name"],
                AgeGroup[r["age_group"]],
                Gender[r["gender"]],
                int(r["country_index"]),
            )
            for r in _read_rows(data_dir / PEOPLE_FILE)
        ],
        services=[
            (r["name"], int(r["product_index"]), int(r["seller_index"]))
            for r in services
        ],
    )
