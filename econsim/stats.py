"""National accounts: CPI, inflation, GDP and unemployment, per period."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class PeriodSnapshot:
    period: int
    cpi: float
    inflation: float  # Annualised
    gdp: float
    consumption: float
    government: float
    exports: float
    imports: float
    unemployment: float
    wage: float
    money_supply: float
    money_growth: float


@dataclass
class CountryStats:
    """Accumulates flows during a period and closes them into a snapshot.

    GDP (expenditure approach, local currency, per period)::

        GDP = C + G + X − M

    C is household spending including imports and tariffs, G is government
    purchases plus government wages, X is domestic firms' sales abroad and M is
    residents' and the government's purchases from abroad (before tariffs).

    CPI is a chained Paasche index over what residents actually bought: each
    period links to the previous one by ``Σ p_t q_t / Σ p_{t−1} q_t`` over
    offers (a given firm's product) bought in both periods, at the local price
    paid including tariffs. ``inflation`` is annualised over up to the last
    year of periods, which smooths out month-to-month noise.
    """

    cpi: float = 100.0
    inflation: float = 0.0  # Annualised, over up to the last year
    recent_inflation: float = 0.0  # Annualised, over up to the last 3 periods
    period_inflation: float = 0.0  # Last period only, not annualised
    unemployment: float = 0.0
    gdp: float = 0.0
    history: list[PeriodSnapshot] = field(default_factory=list)
    _base_cpi: float = 100.0  # CPI when the history started

    consumption: float = 0.0
    gov_goods: float = 0.0
    gov_wages: float = 0.0
    exports: float = 0.0
    imports: float = 0.0
    _quantity: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    _spending: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    _last_prices: dict[int, float] = field(default_factory=dict)

    def _annualised(self, periods: int, periods_per_year: float) -> float:
        """Inflation over the last ``periods`` (fewer if the history is short)."""
        if len(self.history) >= periods:
            base, span = self.history[-periods].cpi, periods
        else:
            base, span = self._base_cpi, len(self.history) + 1
        return (self.cpi / base) ** (periods_per_year / span) - 1

    def rebase(self) -> None:
        """Forget the history (e.g. after a warm-up), keeping current levels."""
        self.history.clear()
        self._base_cpi = self.cpi

    def record_household_purchase(self, offer_id: int, paid: float) -> None:
        self.consumption += paid
        self._quantity[offer_id] += 1
        self._spending[offer_id] += paid

    def close_period(
        self,
        period: int,
        days_per_year: int,
        period_days: int,
        unemployment: float,
        wage: float,
        money_supply: float,
        money_growth: float,
    ) -> PeriodSnapshot:
        prices = {
            pid: self._spending[pid] / q for pid, q in self._quantity.items() if q
        }
        common = [pid for pid in prices if pid in self._last_prices]
        if common:
            now = sum(prices[pid] * self._quantity[pid] for pid in common)
            before = sum(self._last_prices[pid] * self._quantity[pid] for pid in common)
            link = now / before if before > 0 else 1.0
        else:
            link = 1.0
        self.cpi *= link
        self.period_inflation = link - 1
        self._last_prices.update(prices)

        periods_per_year = days_per_year / period_days
        self.inflation = self._annualised(int(periods_per_year), periods_per_year)
        self.recent_inflation = self._annualised(3, periods_per_year)

        self.unemployment = unemployment
        government = self.gov_goods + self.gov_wages
        self.gdp = self.consumption + government + self.exports - self.imports
        snapshot = PeriodSnapshot(
            period, self.cpi, self.inflation, self.gdp, self.consumption, government,
            self.exports, self.imports, unemployment, wage, money_supply, money_growth,
        )  # fmt: skip
        self.history.append(snapshot)

        self.consumption = self.gov_goods = self.gov_wages = 0.0
        self.exports = self.imports = 0.0
        self._quantity.clear()
        self._spending.clear()
        return snapshot
