from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(eq=False)
class Currency:
    """A currency whose value floats with how much it is used.

    Attributes:
        name: Display name.
        demand: How much the currency is used in transactions. Sales add to the
            seller's currency demand, purchases subtract from the buyer's.
        supply: Total amount of this currency in existence.
        value: ``demand / supply``.
        exchange_rate: ``exchange_rate[other]`` is how many units of ``other``
            one unit of this currency buys.
    """

    name: str
    id: int = -1
    demand: float = 0.0
    supply: float = 0.0
    value: float = 0.0
    exchange_rate: dict[Currency, float] = field(default_factory=dict, repr=False)

    def issue(self, amount: float) -> None:
        """Bring new money into existence (e.g. an initial balance)."""
        self.supply += amount
        self.demand += amount

    def adjust_value(self) -> None:
        self.demand = max(0.0, self.demand)
        self.value = self.demand / self.supply if self.supply > 0 else 0.0
