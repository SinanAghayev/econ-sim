"""Connects a PPO agent to the firms of one person: observations, actions, rewards.

The AI plays by the same rules as every other firm: it pays wages for what it
produces, hires from the same labour market and competes for the same buyers.
It only replaces the rule-based pricing and workforce planning.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from econsim.agents.ppo import ActionBatch, PPOAgent
from econsim.config import SimConfig
from econsim.entities import Person, Service

if TYPE_CHECKING:
    from econsim.world import World

PROFIT_CLIP = 5.0


class AISeller:
    """Sets price and output target for every firm an agent-controlled person owns.

    Per day: ``act()`` before the market step, ``learn()`` after it.
    With ``training=False`` it takes its policy's mean action and learns
    nothing: an evaluation of what it has learnt so far.
    """

    STATE_DIM = 12
    ACTION_DIM = 2  # (price change, output target), each in [-1, 1]

    def __init__(
        self,
        person: Person,
        agent: PPOAgent,
        cfg: SimConfig,
        world: World,
        training: bool = True,
    ) -> None:
        if not person.agent_controlled:
            raise ValueError(f"{person.name} is not agent-controlled")
        self.person = person
        self.agent = agent
        self.cfg = cfg
        self.world = world
        self.episode_reward = 0.0
        self.last_rewards: list[float] = []
        self.last_update_stats: dict[str, float] = {}
        self.training = training
        self.bankrupt = False
        self._idle_days = 0
        self._pending: ActionBatch | None = None
        # Benchmark: daily profit per firm (in days of wages) vs rivals, and share.
        self.firm_days = 0
        self.total_profit = 0.0
        self.total_rival_profit = 0.0
        self.total_share = 0.0

    @property
    def services(self) -> list[Service]:
        return self.person.owned

    @property
    def wealth(self) -> float:
        return self.person.wealth

    # --- Observation ------------------------------------------------------------------

    def competitor_price(self, service: Service) -> float | None:
        """Average rival price for the same product, in this firm's currency."""
        rivals = [s for s in service.product.offers if s is not service]
        if not rivals:
            return None
        return sum(
            s.price * s.currency.rate_to(service.currency) for s in rivals
        ) / len(rivals)

    def observe(self) -> np.ndarray:
        return np.stack([self._service_state(s) for s in self.services])

    def _service_state(self, s: Service) -> np.ndarray:
        """Everything in real terms (relative to costs, wages or demand), so
        the meaning of a number doesn't drift as the price level moves."""
        wage = s.country.wage
        rival = self.competitor_price(s)
        return np.array(
            [
                math.log(s.price / s.unit_cost),
                math.log(s.price / rival) if rival else 0.0,
                math.log1p(s.inventory / max(s.expected_demand, 0.5)),
                math.log1p(s.sales_today),
                math.log1p(s.unmet_today),
                s.sales_today / max(s.attempts_today, 1),
                math.log1p(len(s.workers)),
                math.log1p(max(s.cash, 0.0) / (wage * max(len(s.workers), 1))),
                s.market_share,
                max(min(s.country.stats.inflation, 1.0), -1.0),
                math.log(s.price / s.previous_price),
                math.log1p(max(self.person.balance, 0.0) / wage),
            ],
            dtype=np.float32,
        )

    # --- Reward -------------------------------------------------------------------------

    @staticmethod
    def profit_in_wages(s: Service) -> float:
        """Today's profit in days of the firm's local wage (a currency-free unit)."""
        return s.profit_today / s.country.wage

    def reward(self, s: Service) -> float:
        """Daily profit, scaled by the running spread of profits and clipped.

        The old shaping terms are still available (``cfg.ai_reward_shaping``)
        but off by default: they paid for volume and for holding stock, not
        for making money."""
        profit = self.profit_in_wages(s)
        if self.training:
            self.agent.profit_rms.update(np.array([profit]))
        scaled = profit / float(self.agent.profit_rms.std)
        reward = max(min(scaled, PROFIT_CLIP), -PROFIT_CLIP)
        if self.cfg.ai_reward_shaping:
            reward += self.cfg.ai_reward_shaping * self.legacy_shaping(s)
        return reward

    @staticmethod
    def legacy_shaping(s: Service) -> float:
        """The reward terms of the original project (units sold, revenue trend,
        zero revenue, selling below cost, excess stock, having stock)."""
        reward = float(s.sales_today)
        if s.revenue_today > s.previous_revenue:
            reward += 4.0
        elif s.revenue_today < s.previous_revenue:
            reward -= 1.0
        if s.revenue_today <= 0:
            reward -= 10.0
        if s.price < s.unit_cost:
            reward -= 3.0
        if s.inventory > s.attempts_today:
            reward -= (s.inventory - s.attempts_today) / (s.inventory + 1e-8)
        if s.inventory > 0:
            reward += 3.0
        return reward

    def _record_benchmark(self) -> None:
        """Compare each AI firm's profit and share with its rivals' today."""
        for s in self.services:
            rivals = [r for r in s.product.offers if r is not s]
            product_sales = s.sales_today + sum(r.sales_today for r in rivals)
            self.firm_days += 1
            self.total_profit += self.profit_in_wages(s)
            if rivals:
                self.total_rival_profit += sum(map(self.profit_in_wages, rivals)) / len(
                    rivals
                )
            self.total_share += s.sales_today / product_sales if product_sales else 0.0

    def summary(self) -> dict:
        """Averages per firm-day over the episode so far."""
        n = max(self.firm_days, 1)
        return {
            "ai_profit": self.total_profit / n,
            "rival_profit": self.total_rival_profit / n,
            "ai_share": self.total_share / n,
        }

    def _check_bankruptcy(self) -> None:
        cfg = self.cfg
        idle = all(not s.workers and s.inventory == 0 for s in self.services)
        self._idle_days = self._idle_days + 1 if idle else 0
        wage = self.person.country.wage
        self.bankrupt = (
            self.wealth < cfg.ai_bankruptcy_days * wage
            or self._idle_days >= cfg.ai_idle_days
        )

    # --- Daily loop ------------------------------------------------------------------------

    def act(self) -> None:
        """Choose and apply a price change and an output target for every firm."""
        if not self.services:
            self._pending = None
            return
        batch = self.agent.act(self.observe(), deterministic=not self.training)
        for service, action in zip(self.services, batch.actions.numpy()):
            self._apply(service, np.clip(action, -1.0, 1.0))
        self._pending = batch

    def _apply(self, service: Service, action: np.ndarray) -> None:
        cfg = self.cfg
        low, high = cfg.ai_price_bounds
        new_price = service.price * math.exp(float(action[0]) * cfg.max_price_change)
        service.set_price(
            min(max(new_price, low * service.unit_cost), high * service.unit_cost)
        )
        multiplier = math.exp(float(action[1]) * math.log(cfg.max_output_multiplier))
        desired_output = max(service.expected_demand, 0.5) * multiplier
        service.target_workers = round(desired_output / service.productivity)

    def learn(self, episode_done: bool) -> None:
        """Score today, store the transition and update the policy when enough
        data is collected. Bankruptcy ends the episode with a penalty."""
        if self._pending is None:
            return
        self._record_benchmark()
        self._check_bankruptcy()
        rewards = np.array([self.reward(s) for s in self.services], dtype=np.float32)
        if self.bankrupt:
            rewards -= self.cfg.ai_bankruptcy_penalty
        self.last_rewards = rewards.tolist()
        self.episode_reward += float(rewards.sum())
        done = episode_done or self.bankrupt
        batch, self._pending = self._pending, None
        if not self.training:
            return
        self.agent.remember(batch, rewards, done)
        if self.agent.ready_to_update():
            self.last_update_stats = self.agent.update(self.observe())
