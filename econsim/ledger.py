"""Money bookkeeping.

Every holder of money owns an ``Account`` in one currency. Money only enters or
leaves existence through ``mint`` and ``burn``; everything else is a
``transfer`` between two accounts in the same currency. So the money held in
a currency always equals its supply, and ``audit`` checks exactly that.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from econsim.entities.currency import Currency


class InsufficientFunds(Exception):
    pass


@dataclass(eq=False)
class Account:
    currency: Currency = field(repr=False)
    owner: str
    balance: float = 0.0


class Ledger:
    def __init__(self) -> None:
        self.accounts: list[Account] = []
        self.minted: dict[Currency, float] = defaultdict(float)
        self.burned: dict[Currency, float] = defaultdict(float)

    def open(self, currency: Currency, owner: str) -> Account:
        account = Account(currency, owner)
        self.accounts.append(account)
        return account

    def mint(self, account: Account, amount: float) -> None:
        if amount < 0:
            raise ValueError("Cannot mint a negative amount")
        account.balance += amount
        account.currency.supply += amount
        self.minted[account.currency] += amount

    def burn(self, account: Account, amount: float) -> None:
        if amount < 0 or amount > account.balance + 1e-9:
            raise InsufficientFunds(f"{account.owner} cannot burn {amount:.2f}")
        account.balance -= amount
        account.currency.supply -= amount
        self.burned[account.currency] += amount

    @staticmethod
    def transfer(source: Account, target: Account, amount: float) -> None:
        """Move ``amount`` between two accounts in the same currency."""
        if source.currency is not target.currency:
            raise ValueError("Cross-currency transfers must go through the FX market")
        if amount < 0:
            raise ValueError("Cannot transfer a negative amount")
        if amount > source.balance + 1e-9:
            raise InsufficientFunds(
                f"{source.owner} has {source.balance:.2f}, needs {amount:.2f}"
            )
        source.balance -= amount
        target.balance += amount
        if source.balance < 0:  # Rounding dust
            target.balance += source.balance
            source.balance = 0.0

    def held(self, currency: Currency) -> float:
        return sum(a.balance for a in self.accounts if a.currency is currency)

    def audit(self, currencies, tolerance: float = 1e-6) -> None:
        """Raise if any currency's accounts don't add up to its supply."""
        for currency in currencies:
            held = self.held(currency)
            if abs(held - currency.supply) > tolerance * max(1.0, currency.supply):
                raise AssertionError(
                    f"{currency.name}: accounts hold {held:.4f}, supply is {currency.supply:.4f}"
                )
        for account in self.accounts:
            if account.balance < -1e-6:
                raise AssertionError(f"{account.owner} has a negative balance")
