"""Daily economy metrics, written to CSV so runs can be compared and plotted."""

import csv
import os

import src.data_types.data_collections as data_collections
from src.data_types.service_class import Service


def gini(values):
    values = sorted(max(0.0, v) for v in values)
    n = len(values)
    total = sum(values)
    if n == 0 or total == 0:
        return 0.0
    cumulative = sum((i + 1) * v for i, v in enumerate(values))
    return (2 * cumulative) / (n * total) - (n + 1) / n


def total_money_in(currency):
    """All money denominated in one currency: households, treasury and unpaid wages."""
    total = 0.0
    for country in data_collections.all_countries:
        if country.currency is currency:
            total += country.balance + country.wage_pool
            total += sum(p.balance for p in country.residents)
    return total


def snapshot(day, episode=0):
    people = data_collections.all_people
    services = data_collections.all_services
    ai = people[0]
    ai_services = ai.provided_services
    row = {
        "episode": episode,
        "day": day,
        "units_sold": sum(s.bought_recently_count for s in services),
        "household_money": sum(p.balance for p in people),
        "treasury_money": sum(c.balance for c in data_collections.all_countries),
        "broke_share": sum(1 for p in people if p.balance < 5) / len(people),
        "mean_save_urge": sum(p.save_urge for p in people) / len(people),
        "gini": gini([p.balance for p in people]),
        "mean_price_index": sum(s.price / s.base_price for s in services) / len(services),
        "total_supply": sum(s.supply for s in services),
        "total_demand": sum(max(0, s.demand) for s in services),
        "ai_balance": ai.balance,
        "ai_revenue": sum(s.revenue for s in ai_services),
        "ai_costs": sum(s.costs for s in ai_services),
        "ai_units_sold": sum(s.bought_recently_count for s in ai_services),
        "ai_price_index": sum(s.price / s.base_price for s in ai_services) / max(1, len(ai_services)),
        "services_bought_total": Service.services_bought_total,
        "trade_share": Service.cross_border_sold_today / max(1, sum(s.bought_recently_count for s in services)),
        "sales_value": sum(s.revenue for s in services),
        "business_profit": sum(s.revenue - s.costs for s in services),
    }
    # Money is conserved in value terms; convert every currency to currency 0
    row["total_money_value"] = sum(
        total_money_in(c.currency) * c.currency.exchange_rate.get(data_collections.all_currencies[0], 1.0)
        for c in data_collections.all_countries
    )
    for i, country in enumerate(data_collections.all_countries):
        row[f"money_c{i}"] = total_money_in(country.currency)
        row[f"price_level_c{i}"] = country.price_level
        row[f"gdp_c{i}"] = country.gdp
        row[f"fx_c{i}"] = country.currency.exchange_rate.get(
            data_collections.all_currencies[0], 1.0
        )
    return row


class MetricsWriter:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.file = None
        self.writer = None

    def write(self, row):
        if self.writer is None:
            self.file = open(self.path, "w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=list(row.keys()))
            self.writer.writeheader()
        self.writer.writerow(row)

    def close(self):
        if self.file:
            self.file.close()
