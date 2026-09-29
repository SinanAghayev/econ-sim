"""All tunable parameters in one place.

``SimConfig`` covers world size and the run loop; ``EconomyConfig`` holds the
economic model's parameters; ``PPOConfig`` holds the learning agent's.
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
    init_log_std: float = -1.0  # Starting exploration: std ≈ 0.37 on actions in [-1, 1]
    normalize_rewards: bool = True  # Scale rewards by the spread of discounted returns
    reward_clip: float = 10.0


@dataclass
class EconomyConfig:
    """Parameters of the economic model. Money amounts are in "wage units":
    the starting daily wage is ``base_wage`` in every country."""

    # --- Calendar -------------------------------------------------------------
    period_days: int = 30  # Statistics, wages and monetary policy update per period
    days_per_year: int = 360

    # --- Production -------------------------------------------------------------
    base_wage: float = 100.0  # Starting daily wage (same nominal level everywhere)
    productivity_range: tuple[float, float] = (
        0.8,
        6.0,
    )  # Units per worker-day, per product
    firm_efficiency_spread: float = 0.2  # Firms differ by ±20% within a product
    country_productivity_range: tuple[float, float] = (0.8, 1.2)  # By prosperity

    # --- Households -------------------------------------------------------------
    consume_of_income: float = 0.9  # Share of expected income spent per day
    consume_of_excess_wealth: float = 0.03  # Share of wealth above target spent per day
    buffer_days: float = 30.0  # Target savings, in days of income
    initial_wealth_spread: tuple[float, float] = (
        0.6,
        1.4,
    )  # Starting savings, × target
    choice_price_sensitivity: float = (
        4.0  # Logit weight on log price when choosing sellers
    )
    price_income_sensitivity: float = (
        1.0  # Want falls as exp(-k × price / daily income)
    )
    taste_noise: float = 0.25  # Personal variation of product tastes
    daily_taste_noise: float = 0.2  # Day-to-day variation of wanting a product
    income_smoothing: float = 0.1  # EMA weight of today's income in expected income

    # --- Firms -------------------------------------------------------------------
    target_inventory_days: float = 5.0
    initial_markup: float = 1.3
    min_markup: float = 0.95
    max_markup: float = 3.0
    markup_step: float = 0.02  # Markup change per repricing when over/under-stocked
    reprice_probability: float = 0.15  # Chance per day that a firm reviews its price
    max_price_step: float = 0.03  # Max price move per repricing
    cash_reserve_days: float = 10.0  # Cash kept for wages before paying dividends
    dividend_rate: float = 0.1  # Share of excess cash paid to the owner per day
    initial_cash_days: float = 30.0  # Starting working capital, in days of wage bill
    restart_capital_days: float = (
        10.0  # Owner re-invests this many days of wages into an idle firm
    )
    restart_owner_share: float = 0.5  # ...but at most this share of the owner's savings
    max_hire_rate: float = 0.1  # Max workforce change per day (at least one worker)
    sales_smoothing: float = 0.2  # EMA weight of today's sales

    # --- Labour --------------------------------------------------------------------
    gov_employment_share: float = (
        0.12  # Target share of the labour force in government jobs
    )
    initial_unemployment: float = 0.06
    natural_unemployment: float = 0.06
    wage_unemployment_sensitivity: float = (
        0.3  # Per period, per unit of unemployment gap
    )
    wage_indexation: float = 0.8  # Share of the inflation trend passed into wages
    max_wage_step: float = 0.05  # Max wage rise per period
    max_wage_cut: float = 0.01  # Max wage cut per period (wages are sticky downwards)

    # --- Government ----------------------------------------------------------------
    income_tax: float = 0.10  # Flat tax on wages and dividends
    max_tariff: float = 0.3  # Import tariffs are drawn per product in [0, max]
    gov_purchase_rate: float = 0.05  # Share of spare cash spent on goods per day
    gov_reserve_days: float = 20.0  # Gov cash kept for wages before buying goods
    gov_initial_cash_days: float = 30.0
    gov_max_units_per_product: int = 5  # Per day

    # --- Central bank ----------------------------------------------------------------
    inflation_target: float = 0.02  # Annual
    initial_money_growth: float = 0.02  # Annual
    policy_sensitivity: float = 1.5  # Extra money growth per unit of inflation gap
    max_money_growth: float = 0.15  # Annual

    # --- Foreign exchange ----------------------------------------------------------------
    fx_reserve_share: float = (
        0.1  # Dealer's starting stock of each currency (share of M)
    )
    fx_flow_speed: float = (
        0.01  # Daily value change per unit of net selling (share of turnover)
    )
    fx_stock_speed: float = (
        0.0005  # Daily value change per unit of dealer stock imbalance
    )
    fx_max_daily_move: float = 0.005
    fx_min_value: float = 0.01  # Floor on a currency's value (start = 1)


@dataclass
class SimConfig:
    """World size, AI settings and the run loop."""

    # --- World size -------------------------------------------------------
    country_count: int = 4
    people_count: int = 600
    service_count: int = 80  # Firms, including the AI's
    product_count: int = 25
    ai_service_count: int = 3
    ai_min_competitors: int = 2  # Rule-based rivals in each of the AI's products
    max_prosperity: int = 20

    # --- AI action scaling ---------------------------------------------------
    max_price_change: float = 0.10  # Max price change per day (fraction)
    max_output_multiplier: float = 3.0  # Output target from sales/3 to sales*3
    ai_price_bounds: tuple[float, float] = (0.2, 10.0)  # Price range, × unit cost
    ai_reward_shaping: float = 0.0  # Weight of the old shaping terms (0 = profit only)
    ai_bankruptcy_days: float = 5.0  # Episode ends if AI wealth < this many days' wages
    ai_idle_days: int = (
        30  # ...or if all its firms have no workers and no stock this long
    )
    ai_bankruptcy_penalty: float = 20.0  # Subtracted from each firm's final reward
    eval_every: int = 5  # Every Nth episode is a no-exploration evaluation (0 = never)

    # --- Run loop -----------------------------------------------------------
    days_per_episode: int = 500
    warmup_days: int = 180  # Days simulated before each episode so the economy settles
    episodes: int = 0  # 0 = run until stopped
    seed: int | None = None
    ai_enabled: bool = True
    load_checkpoint: bool = True
    read_world_from_file: bool = False  # Load the first episode's world from CSV
    reuse_world: bool = True  # Later episodes reuse the first episode's world layout
    visualize: bool = True
    slow_mode: bool = False
    log_every: int = 50
    graph_window: int = 120  # Days of history shown in the dashboard
    theme: str = "light"  # Dashboard theme: "light" or "dark"
    save_plots: bool = False  # Save a dashboard PNG after every episode

    data_dir: Path = DEFAULT_DATA_DIR
    economy: EconomyConfig = field(default_factory=EconomyConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "networks" / "ppo_agent.pt"
