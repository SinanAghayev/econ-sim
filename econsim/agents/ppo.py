"""A domain-agnostic PPO agent (actor-critic, GAE, clipped objectives).

The agent drives ``N`` parallel streams (one per service it sells). Each
stream's trajectory is stored and advantage-estimated separately, so one
service's value estimate never leaks into another's advantage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from econsim.config import PPOConfig

log = logging.getLogger(__name__)


class ActorCritic(nn.Module):
    """Shared trunk, Gaussian policy head with learnable std, value head.

    Layer names match the original project, so old checkpoints still load.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU())
        self.actor_mean = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
            nn.Tanh(),  # Mean in [-1, 1]
        )
        self.log_std = nn.Parameter(torch.zeros(output_dim))
        self.critic = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, obs: torch.Tensor):
        features = self.shared(obs)
        mean = self.actor_mean(features)
        std = torch.exp(self.log_std).clamp(min=1e-6, max=2.0)
        value = self.critic(features).squeeze(-1)
        return mean, std, value

    def distribution(self, obs: torch.Tensor):
        mean, std, value = self(obs)
        return torch.distributions.Normal(mean, std), value


@dataclass
class ActionBatch:
    """The agent's decision for every stream at one step."""

    states: torch.Tensor  # [N, state_dim]
    actions: torch.Tensor  # [N, action_dim], raw (unclipped) samples
    log_probs: torch.Tensor  # [N]
    values: torch.Tensor  # [N]


class RolloutBuffer:
    """Transitions stored step by step, each step holding ``N`` streams."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.states: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.log_probs: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.dones: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.states)

    @property
    def stream_count(self) -> int | None:
        return self.states[0].shape[0] if self.states else None

    def add(self, batch: ActionBatch, rewards: torch.Tensor, done: bool) -> None:
        n = batch.states.shape[0]
        if self.stream_count not in (None, n):
            log.warning(
                "Number of services changed (%d -> %d); discarding %d buffered steps",
                self.stream_count,
                n,
                len(self),
            )
            self.clear()
        self.states.append(batch.states)
        self.actions.append(batch.actions)
        self.log_probs.append(batch.log_probs)
        self.values.append(batch.values)
        self.rewards.append(rewards)
        self.dones.append(torch.full((n,), float(done)))


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation over ``[T, N]`` tensors, per stream.

    ``dones[t]`` marks that step ``t`` ended an episode, so step ``t + 1``
    (or ``last_values``) is not used to bootstrap it.
    """
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_values)
    for t in reversed(range(steps)):
        next_values = last_values if t == steps - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * not_done - values[t]
        gae = delta + gamma * gae_lambda * not_done * gae
        advantages[t] = gae
    returns = advantages + values
    return returns, advantages


class PPOAgent:
    def __init__(self, state_dim: int, action_dim: int, cfg: PPOConfig) -> None:
        self.cfg = cfg
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=cfg.learning_rate)
        self.buffer = RolloutBuffer()
        self.episode_rewards: list[float] = []

    # --- Acting -----------------------------------------------------------------

    @torch.no_grad()
    def act(self, states: np.ndarray) -> ActionBatch:
        obs = torch.as_tensor(states, dtype=torch.float32)
        dist, values = self.policy.distribution(obs)
        actions = dist.sample()
        return ActionBatch(obs, actions, dist.log_prob(actions).sum(-1), values)

    @torch.no_grad()
    def value(self, states: np.ndarray) -> torch.Tensor:
        _, _, values = self.policy(torch.as_tensor(states, dtype=torch.float32))
        return values

    def remember(self, batch: ActionBatch, rewards: np.ndarray, done: bool) -> None:
        self.buffer.add(batch, torch.as_tensor(rewards, dtype=torch.float32), done)

    def ready_to_update(self) -> bool:
        return len(self.buffer) >= self.cfg.update_frequency

    # --- Learning -----------------------------------------------------------------

    def update(self, next_states: np.ndarray) -> dict[str, float]:
        """Run PPO on the buffer, bootstrapping from ``next_states``, then clear it."""
        if len(self.buffer) == 0:
            return {}
        cfg, buf = self.cfg, self.buffer

        values = torch.stack(buf.values)  # [T, N]
        returns, advantages = compute_gae(
            torch.stack(buf.rewards),
            values,
            torch.stack(buf.dones),
            self.value(next_states),
            cfg.gamma,
            cfg.gae_lambda,
        )

        # Flatten time and streams into one batch.
        states = torch.cat(buf.states)
        actions = torch.cat(buf.actions)
        old_log_probs = torch.cat(buf.log_probs)
        old_values = values.reshape(-1)
        returns = returns.reshape(-1)
        advantages = advantages.reshape(-1)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
        n_batches = 0
        size = states.shape[0]
        for _ in range(cfg.n_epochs):
            order = torch.randperm(size)
            for start in range(0, size, cfg.mini_batch_size):
                idx = order[start : start + cfg.mini_batch_size]
                actor_loss, critic_loss, entropy = self._losses(
                    states[idx],
                    actions[idx],
                    old_log_probs[idx],
                    old_values[idx],
                    returns[idx],
                    advantages[idx],
                )
                loss = (
                    actor_loss
                    + cfg.value_coef * critic_loss
                    - cfg.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                stats["actor_loss"] += actor_loss.item()
                stats["critic_loss"] += critic_loss.item()
                stats["entropy"] += entropy.item()
                n_batches += 1

        buf.clear()
        return {k: v / n_batches for k, v in stats.items()}

    def _losses(self, states, actions, old_log_probs, old_values, returns, advantages):
        eps = self.cfg.clip_epsilon
        dist, new_values = self.policy.distribution(states)
        new_log_probs = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().mean()

        ratio = torch.exp(new_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
        actor_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        values_clipped = old_values + torch.clamp(new_values - old_values, -eps, eps)
        critic_loss = (
            0.5
            * torch.max(
                (returns - new_values).pow(2), (returns - values_clipped).pow(2)
            ).mean()
        )
        return actor_loss, critic_loss, entropy

    # --- Persistence ----------------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "episode_rewards": self.episode_rewards,
            },
            path,
        )
        log.info("Model saved to %s", path)

    def load(self, path: Path) -> bool:
        if not path.exists():
            log.info("No checkpoint at %s, starting fresh", path)
            return False
        checkpoint = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.episode_rewards = list(checkpoint.get("episode_rewards", []))
        log.info("Model loaded from %s", path)
        return True
