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

PROFIT_WEIGHT = 2.0
PROFIT_CLIP = 5.0


class AISeller:
    """Sets price and output target for every firm an agent-controlled person owns.

    Per day: ``act()`` before the market step, ``learn()`` after it.
    """

    STATE_DIM = 12
    ACTION_DIM = 2  # (price change, output target), each in [-1, 1]

    def __init__(
        self, person: Person, agent: PPOAgent, cfg: SimConfig, world: World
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
        self._pending: ActionBatch | None = None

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

    def reward(self, s: Service) -> float:
        """The original shaping terms, plus a profit term scaled by the running
        spread of profits (so it stays meaningful as prices change)."""
        reward = float(s.sales_today)  # Units sold

        if s.revenue_today > s.previous_revenue:
            reward += 4.0
        elif s.revenue_today < s.previous_revenue:
            reward -= 1.0
        if s.revenue_today <= 0:
            reward -= 10.0

        if s.price < s.unit_cost:  # Selling below cost
            reward -= 3.0

        demand = s.attempts_today
        if s.inventory > demand:  # Excess stock
            reward -= (s.inventory - demand) / (s.inventory + 1e-8)
        if s.inventory > 0:  # Keeping stock available
            reward += 3.0

        profit = s.profit_today / s.country.wage  # In days of wages
        self.agent.profit_rms.update(np.array([profit]))
        scaled = profit / float(self.agent.profit_rms.std)
        reward += PROFIT_WEIGHT * max(min(scaled, PROFIT_CLIP), -PROFIT_CLIP)
        return reward

    # --- Daily loop ------------------------------------------------------------------------

    def act(self) -> None:
        """Choose and apply a price change and an output target for every firm."""
        if not self.services:
            self._pending = None
            return
        batch = self.agent.act(self.observe())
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
        """Store today's rewards and run a PPO update when enough data is collected."""
        if self._pending is None:
            return
        rewards = np.array([self.reward(s) for s in self.services], dtype=np.float32)
        self.last_rewards = rewards.tolist()
        self.episode_reward += float(rewards.sum())
        self.agent.remember(self._pending, rewards, episode_done)
        self._pending = None

        if self.agent.ready_to_update():
            self.last_update_stats = self.agent.update(self.observe())
