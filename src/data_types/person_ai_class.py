import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

import src.data_types.constants as constants
import src.data_types.config as config
from src.data_types.person_class import Person
from src.data_types.service_class import Service


CHECKPOINT_PATH = "data/networks/ppo_agent.pt"


class PPOBrain:
    """Policy, optimizer and hyperparameters shared by every PersonAI instance.

    The world (and the PersonAI object) is rebuilt every episode, but the brain is
    created once per process, so learning carries over between episodes.
    """

    state_dim = 10
    action_dim = 2  # (price change, stock target)

    def __init__(self):
        # PPO hyperparameters
        self.gamma = 0.97  # Discount factor (daily)
        self.gae_lambda = 0.95  # GAE lambda
        self.clip_epsilon = 0.2  # PPO clip parameter
        self.entropy_coef = 0.005  # Entropy bonus coefficient
        self.value_coef = 0.5  # Value loss coefficient
        self.max_grad_norm = 0.5  # Gradient clipping
        self.n_epochs = 6  # Number of epochs per update
        self.mini_batch_size = 64  # Mini-batch size for updates

        self.policy = ActorCritic(self.state_dim, self.action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=3e-4)
        self.episode_rewards = []

        if config.READ_NETWORKS_FROM_FILE:
            self.load()

    def save(self, path=CHECKPOINT_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        checkpoint = {
            "version": 2,
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "episode_rewards": self.episode_rewards,
            "state_dim": self.state_dim,
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path=CHECKPOINT_PATH):
        if not os.path.exists(path):
            print(f"No checkpoint found at {path}, starting fresh")
            return
        checkpoint = torch.load(path, weights_only=False)
        if checkpoint.get("state_dim") != self.state_dim or checkpoint.get("version") != 2:
            print("Checkpoint was made for a different state layout, starting fresh")
            return
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.episode_rewards = checkpoint.get("episode_rewards", [])
        print(f"Model loaded from {path}")


class PersonAI(Person):
    """A seller whose prices and production are chosen by a PPO policy.

    One shared policy controls every service the AI owns. Each service keeps its
    own trajectory, so advantages are computed along that service's timeline.
    The reward is the service's daily profit (revenue minus production and
    holding costs), scaled by its unit cost.
    """

    brain: PPOBrain = None

    def initVariables(self):
        if PersonAI.brain is None:
            PersonAI.brain = PPOBrain()
        self.brain = PersonAI.brain
        self.policy = self.brain.policy
        self.optimizer = self.brain.optimizer

        # One trajectory buffer per service
        self.memory = {}
        self.steps = 0
        self.episode_reward = 0.0
        self.episode_profit = 0.0
        self.current_actions = {}
        self.current_log_probs = {}
        self.current_values = {}
        self.current_states = {}

    # ----------------------------------------------------------------- observation
    def get_state(self, service: Service):
        """Convert service state to a normalized feature vector"""
        cost = max(service.cost_of_new_supply, 1e-6)
        profit = service.previous_revenue - service.previous_costs
        state = [
            service.demand / (service.demand + service.supply + 1),
            min(service.supply / 50.0, 2.0),
            min(service.demand / 50.0, 2.0),
            np.clip(math.log(service.price / cost), -2, 3),
            np.clip(math.log(service.price / service.base_price), -3, 3),
            min(service.average_sales / 20.0, 2.0),
            np.clip(profit / (cost * 10.0), -2, 2),
            np.clip(math.log(max(service.origin_country.price_level, 1e-3)), -3, 3),
            min(max(self.balance, 0.0) / (cost * constants.MAX_SUPPLY_CHANGE * 5), 1.0),
            (constants.day % constants.MAX_DAY) / constants.MAX_DAY,
        ]
        return np.array(state, dtype=np.float32)

    # ----------------------------------------------------------------------- acting
    def decide_action(self):
        """Sample actions from the policy for all services"""
        for service in self.provided_services:
            state = self.get_state(service)
            state_tensor = torch.tensor(state).unsqueeze(0)

            with torch.no_grad():
                mean, std, value = self.policy(state_tensor)
                if config.AI_TRAINING:
                    dist = torch.distributions.Normal(mean, std)
                    action = dist.sample()
                    log_prob = dist.log_prob(action).sum(dim=-1)
                else:
                    action = mean
                    log_prob = torch.zeros(1)

            self.current_states[service.id] = state
            self.current_actions[service.id] = action.squeeze(0)
            self.current_log_probs[service.id] = log_prob.squeeze(0)
            self.current_values[service.id] = value.squeeze()

    def apply_action(self):
        """Apply the sampled actions to services"""
        for service in self.provided_services:
            action = self.current_actions[service.id].clamp(-1.0, 1.0)

            # Price: relative change of at most MAX_PRICE_CHANGE per day
            service.price *= 1 + action[0].item() * constants.MAX_PRICE_CHANGE
            service.price = float(
                np.clip(service.price, constants.MIN_PRICE, constants.MAX_PRICE)
            )

            # Production: the action picks a stock target between 0 and
            # 3 days of recent sales (+2 units); the AI produces the difference,
            # at most MAX_SUPPLY_CHANGE units a day.
            level = (action[1].item() + 1) / 2  # 0..1
            expected = max(service.average_sales, service.previous_sold)
            target = int(round(level * (3 * expected + 2)))
            units = min(constants.MAX_SUPPLY_CHANGE, target - service.supply)
            if units > 0:
                service.produce(units)

    # --------------------------------------------------------------------- learning
    def get_reward(self, service: Service):
        """Daily profit of the service, in units of 10x its production cost."""
        profit = service.revenue - service.costs
        return profit / (max(service.cost_of_new_supply, 1e-6) * 10.0)

    def store_reward(self):
        """Store transitions in memory after the day has been simulated"""
        for service in self.provided_services:
            reward = self.get_reward(service)
            self.episode_reward += reward
            self.episode_profit += service.revenue - service.costs

            buffer = self.memory.setdefault(service.id, PPOMemory())
            buffer.store(
                state=torch.tensor(self.current_states[service.id]),
                action=self.current_actions[service.id],
                log_prob=self.current_log_probs[service.id],
                value=self.current_values[service.id],
                reward=reward,
                done=False,
            )
        self.steps += 1

    def should_update(self):
        """Update once per episode, on its last day"""
        return config.AI_TRAINING and (constants.day + 1) % constants.MAX_DAY == 0

    def update_policy(self):
        """Perform a PPO update on the trajectories collected this episode"""
        if not self.memory:
            return

        states, actions, old_log_probs, returns, advantages = [], [], [], [], []
        for buffer in self.memory.values():
            if len(buffer) == 0:
                continue
            buffer.dones[-1] = True  # Episode ends
            values = torch.stack(buffer.values).detach().reshape(-1)
            rewards = torch.tensor(buffer.rewards, dtype=torch.float32)
            dones = torch.tensor(buffer.dones, dtype=torch.float32)
            ret, adv = self.compute_gae(rewards, values, dones)
            states.append(torch.stack(buffer.states))
            actions.append(torch.stack(buffer.actions))
            old_log_probs.append(torch.stack(buffer.log_probs).detach().reshape(-1))
            returns.append(ret)
            advantages.append(adv)

        states = torch.cat(states)
        actions = torch.cat(actions)
        old_log_probs = torch.cat(old_log_probs)
        returns = torch.cat(returns)
        advantages = torch.cat(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_size = len(states)
        brain = self.brain
        for _ in range(brain.n_epochs):
            indices = np.random.permutation(dataset_size)
            for start in range(0, dataset_size, brain.mini_batch_size):
                batch = indices[start : start + brain.mini_batch_size]

                mean, std, new_values = self.policy(states[batch])
                dist = torch.distributions.Normal(mean, std)
                new_log_probs = dist.log_prob(actions[batch]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(new_log_probs - old_log_probs[batch])
                surr1 = ratio * advantages[batch]
                surr2 = (
                    torch.clamp(ratio, 1.0 - brain.clip_epsilon, 1.0 + brain.clip_epsilon)
                    * advantages[batch]
                )
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = 0.5 * (returns[batch] - new_values.squeeze(-1)).pow(2).mean()

                loss = (
                    actor_loss
                    + brain.value_coef * critic_loss
                    - brain.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), brain.max_grad_norm)
                self.optimizer.step()

        brain.episode_rewards.append(self.episode_reward)
        self.memory = {}

    def compute_gae(self, rewards, values, dones):
        """Compute Generalized Advantage Estimation along one service's timeline"""
        gamma, lam = self.brain.gamma, self.brain.gae_lambda
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = 0.0 if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values
        return returns, advantages

    def save(self):
        """Save the policy network"""
        self.brain.save()

    def load(self):
        """Load the policy network"""
        self.brain.load()


class ActorCritic(nn.Module):
    """Actor-Critic network for PPO"""

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
        )

        # Actor network (policy)
        self.actor_mean = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, output_dim),
            nn.Tanh(),  # Output in [-1, 1]
        )

        # Learnable log standard deviation (starts at std ~0.6)
        self.log_std = nn.Parameter(torch.full((output_dim,), -0.5))

        # Critic network (value function)
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, obs):
        """Forward pass through both actor and critic"""
        shared_features = self.shared(obs)
        mean = self.actor_mean(shared_features)
        std = torch.exp(self.log_std).clamp(min=0.05, max=1.0).expand_as(mean)
        value = self.critic(shared_features)
        return mean, std, value


class PPOMemory:
    """Memory buffer for storing one trajectory"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.values = []
        self.rewards = []
        self.dones = []

    def store(self, state, action, log_prob, value, reward, done=False):
        """Store a single transition"""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def clear(self):
        """Clear all stored transitions"""
        self.__init__()

    def __len__(self):
        return len(self.states)
