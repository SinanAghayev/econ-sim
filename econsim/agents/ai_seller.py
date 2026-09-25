"""Connects a PPO agent to a person in the world: observations, actions, rewards."""

from __future__ import annotations

import numpy as np

from econsim.agents.ppo import ActionBatch, PPOAgent
from econsim.config import SimConfig
from econsim.entities import Person, Service

EPS = 1e-8


class AISeller:
    """Sets price and supply for every service an agent-controlled person sells.

    Per day: ``act()`` before the market step, ``learn()`` after it.
    """

    STATE_DIM = 8
    ACTION_DIM = 2  # (price change, supply change), each in [-1, 1]

    def __init__(self, person: Person, agent: PPOAgent, cfg: SimConfig) -> None:
        if not person.agent_controlled:
            raise ValueError(f"{person.name} is not agent-controlled")
        self.person = person
        self.agent = agent
        self.cfg = cfg
        self.episode_reward = 0.0
        self.last_rewards: list[float] = []
        self.last_update_stats: dict[str, float] = {}
        self._pending: ActionBatch | None = None

    @property
    def services(self) -> list[Service]:
        return self.person.provided_services

    # --- Observation / reward -------------------------------------------------------

    def observe(self) -> np.ndarray:
        return np.stack([self._service_state(s) for s in self.services])

    def _service_state(self, s: Service) -> np.ndarray:
        people = self.cfg.people_count + EPS
        max_price = self.cfg.max_price + EPS
        revenue_scale = s.price * self.cfg.people_count + EPS
        return np.array(
            [
                s.demand / people,
                s.supply / people,
                (s.demand - s.supply) / people,
                s.price / max_price,
                (s.price - s.previous_price) / max_price,
                s.revenue / revenue_scale,
                (s.revenue - s.previous_revenue) / revenue_scale,
                s.sold_today / people,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def reward(s: Service) -> float:
        reward = float(s.sold_today)  # Units sold

        if s.revenue > s.previous_revenue:
            reward += 4.0
        elif s.revenue < s.previous_revenue:
            reward -= 1.0
        if s.revenue <= 0:
            reward -= 10.0

        if s.price < s.cost_of_new_supply:  # Selling below cost
            reward -= 3.0

        if s.supply > s.demand:  # Excess stock
            reward -= (s.supply - s.demand) / (s.supply + EPS)
        if s.supply > 0:  # Keeping stock available
            reward += 3.0
        return reward

    # --- Daily loop ------------------------------------------------------------------

    def act(self) -> None:
        """Choose and apply a price/supply change for every service."""
        if not self.services:
            self._pending = None
            return
        batch = self.agent.act(self.observe())
        for service, action in zip(self.services, batch.actions.numpy()):
            self._apply(service, np.clip(action, -1.0, 1.0))
        self._pending = batch

    def _apply(self, service: Service, action: np.ndarray) -> None:
        cfg, person = self.cfg, self.person

        service.previous_price = service.price
        new_price = service.price + float(action[0]) * cfg.max_price_change
        service.price = float(np.clip(new_price, cfg.min_price, cfg.max_price))

        units = int(float(action[1]) * cfg.max_supply_change)
        if units > 0:
            cost = units * service.cost_of_new_supply
            if person.balance >= cost:
                service.supply += units
                person.balance -= cost
        elif units < 0:
            # Sell surplus stock back at half its cost.
            removed = min(-units, service.supply)
            service.supply -= removed
            person.balance += removed * service.cost_of_new_supply * 0.5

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
