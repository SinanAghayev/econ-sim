"""Foreign exchange: a dealer that converts currencies for cross-border payments.

The dealer holds a stock of every currency. When someone in country A buys
from country B, the buyer pays currency A to the dealer and the dealer pays the
seller in currency B. Each currency's value then drifts with the dealer's
order flow: a currency people are selling on net today (to pay for imports)
weakens, one they are buying on net strengthens. A weaker pull towards the
dealer's target stock keeps its inventories from drifting away. Rates are ``value_A / value_B``, so they
are always consistent in both directions and around any loop of currencies.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from econsim.ledger import Account, Ledger

if TYPE_CHECKING:
    from econsim.config import EconomyConfig
    from econsim.entities.currency import Currency


class FxMarket:
    def __init__(self, ledger: Ledger, currencies: list[Currency], eco: EconomyConfig):
        self.ledger = ledger
        self.eco = eco
        self.currencies = currencies
        self.dealer: dict[Currency, Account] = {
            c: ledger.open(c, f"FX dealer ({c.name})") for c in currencies
        }
        self.target: dict[Currency, float] = {c: 0.0 for c in currencies}
        self.inflow: dict[Currency, float] = {
            c: 0.0 for c in currencies
        }  # Sold to dealer
        self.outflow: dict[Currency, float] = {
            c: 0.0 for c in currencies
        }  # Bought from dealer
        self.failed_today = 0

    def stock_reserves(self) -> None:
        """Mint the dealer's starting stock: a share of each money supply."""
        for currency in self.currencies:
            amount = self.eco.fx_reserve_share * currency.supply
            self.ledger.mint(self.dealer[currency], amount)
            self.target[currency] = amount

    @staticmethod
    def rate(source: Currency, target: Currency) -> float:
        return source.value / target.value

    def pay(self, buyer: Account, seller: Account, amount: float) -> bool:
        """Pay ``amount`` (in the seller's currency) from ``buyer`` to ``seller``.

        Returns False, moving nothing, if the buyer or the dealer can't cover it.
        """
        if buyer.currency is seller.currency:
            if buyer.balance + 1e-9 < amount:
                return False
            Ledger.transfer(buyer, seller, amount)
            return True
        cost = amount * self.rate(seller.currency, buyer.currency)
        dealer_out = self.dealer[seller.currency]
        if buyer.balance + 1e-9 < cost or dealer_out.balance + 1e-9 < amount:
            self.failed_today += 1
            return False
        Ledger.transfer(buyer, self.dealer[buyer.currency], cost)
        Ledger.transfer(dealer_out, seller, amount)
        self.inflow[buyer.currency] += cost
        self.outflow[seller.currency] += amount
        return True

    def update_rates(self) -> None:
        """Move each currency's value against yesterday's net selling and its
        stock imbalance, then re-centre so the average (log) value stays at 1."""
        eco = self.eco
        for currency in self.currencies:
            target = self.target[currency]
            if target <= 0:
                continue
            turnover = self.inflow[currency] + self.outflow[currency]
            net_selling = (
                (self.inflow[currency] - self.outflow[currency]) / turnover
                if turnover
                else 0.0
            )
            imbalance = (self.dealer[currency].balance - target) / target
            move = -eco.fx_flow_speed * net_selling - eco.fx_stock_speed * imbalance
            move = min(max(move, -eco.fx_max_daily_move), eco.fx_max_daily_move)
            currency.value = max(currency.value * math.exp(move), eco.fx_min_value)
        mean_log = sum(math.log(c.value) for c in self.currencies) / len(
            self.currencies
        )
        for currency in self.currencies:
            currency.value = max(currency.value / math.exp(mean_log), eco.fx_min_value)
        self.failed_today = 0
        for currency in self.currencies:
            self.inflow[currency] = self.outflow[currency] = 0.0
