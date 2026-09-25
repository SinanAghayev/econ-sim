"""All tunable parameters in one place.

Replaces the old ``constants.py`` / ``config.py`` modules, which were mutated at
runtime as global state. A ``SimConfig`` instance is created once (usually from
the command line) and passed explicitly to everything that needs it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class PPOConfig:
    """Hyperparameters for the PPO seller agent."""

    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE lambda
    clip_epsilon: float = 0.2  # PPO clip parameter (policy and value)
    entropy_coef: float = 0.01  # Entropy bonus coefficient
    value_coef: float = 0.5  # Value loss coefficient
    max_grad_norm: float = 0.5  # Gradient clipping
    n_epochs: int = 4  # Optimisation epochs per update
    mini_batch_size: int = 64
    update_frequency: int = 128  # Simulated days between policy updates
    learning_rate: float = 3e-4


@dataclass
class SimConfig:
    """Parameters for world generation, market rules and the run loop."""

    # --- World size -------------------------------------------------------
    country_count: int = 4
    people_count: int = 500
    service_count: int = 500
    ai_service_count: int = 3  # The first N services belong to person 0

    # --- Economy ----------------------------------------------------------
    initial_price_ceiling: float = 500  # Max starting price of a service
    min_price: float = 1
    max_price: float = 100_000
    max_prosperity: int = 20
    initial_supply: int = 10
    money_printing_rate: float = 0.1  # Share of money supply printed per interval

    # --- AI action scaling (action in [-1, 1] -> change per day) ------------
    max_price_change: float = 100
    max_supply_change: float = 30

    # --- Run loop -----------------------------------------------------------
    days_per_episode: int = 200
    interval: int = 1  # Days between currency / price updates
    episodes: int = 0  # 0 = run until stopped
    seed: int | None = None
    ai_enabled: bool = True
    load_checkpoint: bool = True
    read_world_from_file: bool = False  # Load the first episode's world from CSV
    reuse_world: bool = True  # Later episodes reuse the first episode's world layout
    visualize: bool = True
    slow_mode: bool = False
    log_every: int = 50
    graph_window: int = 50  # Days of history shown in the dashboard
    theme: str = "light"  # Dashboard theme: "light" or "dark"
    save_plots: bool = False  # Save a dashboard PNG after every episode

    data_dir: Path = DEFAULT_DATA_DIR
    ppo: PPOConfig = field(default_factory=PPOConfig)

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "networks" / "ppo_agent.pt"
