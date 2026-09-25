"""Saving and loading a world's layout (names and relationships) as CSV.

Only the structure is stored. Prices, balances and preferences are re-drawn
when a world is built from a layout (see ``generation.load_world``). The file
format is unchanged from the original project, so existing ``data/*.csv``
files still load.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from econsim.world import World

CURRENCIES_FILE = "currencies.csv"
COUNTRIES_FILE = "countries.csv"
PEOPLE_FILE = "people.csv"
SERVICES_FILE = "services.csv"


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run once without --from-file to generate a world."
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
        data_dir / CURRENCIES_FILE, ["name"], ([c.name] for c in world.currencies)
    )
    _write_rows(
        data_dir / COUNTRIES_FILE,
        ["name", "currency_index"],
        ([c.name, c.currency.id] for c in world.countries),
    )
    _write_rows(
        data_dir / PEOPLE_FILE,
        ["name", "age_group", "gender", "country_index"],
        ([p.name, p.age_group.name, p.gender.name, p.country.id] for p in world.people),
    )
    _write_rows(
        data_dir / SERVICES_FILE,
        ["name", "seller_index", "consumer_type"],
        ([s.name, s.seller.id, s.consumer_type.name] for s in world.services),
    )


@dataclass
class WorldLayout:
    """The raw rows of a saved world."""

    currencies: list[dict[str, str]]
    countries: list[dict[str, str]]
    people: list[dict[str, str]]
    services: list[dict[str, str]]


def load_layout(data_dir: Path) -> WorldLayout:
    return WorldLayout(
        currencies=_read_rows(data_dir / CURRENCIES_FILE),
        countries=_read_rows(data_dir / COUNTRIES_FILE),
        people=_read_rows(data_dir / PEOPLE_FILE),
        services=_read_rows(data_dir / SERVICES_FILE),
    )
