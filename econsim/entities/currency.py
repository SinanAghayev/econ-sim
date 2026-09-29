from __future__ import annotations

from dataclasses import dataclass


@dataclass(eq=False)
class Currency:
    """A currency. ``supply`` is maintained by the ledger (mint/burn only);
    ``value`` is its price in an abstract numeraire, set by the FX market."""

    name: str
    id: int = -1
    supply: float = 0.0
    value: float = 1.0

    def rate_to(self, other: Currency) -> float:
        """Units of ``other`` that one unit of this currency buys."""
        return self.value / other.value
