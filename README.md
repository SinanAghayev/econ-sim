# RL-Based Economic Simulation

This project is an agent-based economic simulation that models supply–demand dynamics, pricing strategies, and capital constraints in a simplified market environment. The project explores how reinforcement learning agents (PPO) adapt pricing and supply decisions over time based on market feedback.

## Project Motivation

The goal of this project is to simulate bounded rational economic agents and observe how pricing, production, and balance evolve under realistic constraints such as limited capital, changing demand, and over- or under-supply penalties.

Rather than using fixed heuristics, agents learn their strategies through interaction with the environment.

## Key Features

- **Agent-Based Economic Simulation:** Individuals provide services with dynamic pricing and supply. Demand emerges from population behavior, and capital and production costs constrain decisions.

- **Reinforcement Learning (PPO):** Actor–Critic architecture using Proximal Policy Optimization with a continuous action space for price and stock decisions. The reward is the service's daily profit.

- **Adaptive AI Agents:** Agents learn pricing and production strategies over time, balancing exploration and exploitation via entropy regularization. A shared policy is used across multiple services per agent, with a separate trajectory per service.

- **Real-Time Visualization:** Live graphs display the evolution of price, demand, supply, and balance during the simulation. Visualization can be toggled at runtime.

- **Interactive Simulation Control:** Core economic parameters can be modified via configuration files, and keyboard controls allow switching between visualization modes.

## Technical Stack

Python  
PyTorch (PPO, Actor–Critic)  
NumPy  
Matplotlib  
Custom entity-based simulation framework  

## How the economy works

Every simulated day:

1. **Book-keeping**: yesterday's revenue, costs and sales are stored; customers' reference prices drift towards current prices.
2. **The AI seller acts** (Person_0, if enabled): for each of its services it picks a price change (up to +-10%) and a stock target, and produces the difference.
3. **Households shop**: each person scores every service (age/gender fit, randomness, affordability, discount versus the price they are used to) and buys the ones they like most, within a daily budget plus at most one bigger purchase from savings.
4. **Governments** pay out the wage pool, pay transfers to residents and buy government services. They are funded by a 10% sales tax and import taxes on foreign services.
5. **Rule-based sellers** reprice from sell-through (selling out raises the price, unsold stock lowers it, never below cost + 25%) and restock for expected sales.
6. **Stock** costs a little to hold and part of it spoils.

Production is the only source of wages: every unit a business produces costs money, and that money is paid to the residents of the producer's country. Money therefore circulates instead of appearing or disappearing.

## Getting Started
### Prerequisites

Python 3.10+
Required packages listed in requirements.txt

### Installation

`git clone https://github.com/SinanAghayev/econ-sim.git`
`cd econ-sim`
`pip install -r requirements.txt`

### Running the Simulation

With live graphs:

`python -m src.main`

Headless (no tkinter or keyboard needed), e.g. 20 training episodes:

`python -m src.main --headless --episodes 20`

Useful options:

| Option | What it does |
|---|---|
| `--days N` | Days per episode (default 100) |
| `--rule-based` | Person_0 uses the rule-based seller instead of PPO |
| `--eval` | Use the trained policy without exploring or learning |
| `--print-rate 0.1` | Governments print 10% of the money supply per day |
| `--wealth-tax 0.01` | 1% daily tax on balances above 3x the country average |
| `--tariff 1.0` | Every import tax set to this rate (default: random 0-30%) |
| `--transfer-share 0.5` | Share of government spending paid out to residents |
| `--shock supply` / `--shock confidence` | Temporary shock (see `src/utils/shocks.py`; `--shock-day`, `--shock-length`, `--shock-strength`) |
| `--seed N` | Reproducible world |
| `--run-name NAME` | Daily metrics go to `runs/NAME/metrics.csv` |

Faster training with several worlds in parallel:

`python -m src.train_parallel --iterations 30 --workers 3`

The policy is saved to `data/networks/ppo_agent.pt` and loaded automatically.

Core economic parameters are in `src/data_types/constants.py`.

### Controls (graph mode)

V: graphs on, B: graphs off, S/A: pause/resume (needs the `keyboard` package)

### Metrics

Each run writes one row per day to `runs/<run-name>/metrics.csv`: units sold, household and treasury money, total money in currency-0 terms, share of broke people, Gini coefficient, price index, supply and demand, and the AI's revenue, costs and prices.

## Results (seed 7, 150 days unless noted)

- With the money loop in place, the economy is stable: about 800 purchases a day, 1-2% of people broke, prices +7% over 150 days.
- Printing 10% of the money supply per day: prices +239%. Printing 2% per day: prices barely move but sales grow about 6x, because businesses can expand without a capacity limit (a known simplification).
- The old save-urge update (measured right after shopping) makes purchases fall from ~750 to under 20 a day while savings double.
- PPO seller trained on 90 random 100-day economies (`python -m src.train_parallel`), then tested on 6 unseen worlds against the rule-based seller running the same 5 businesses: it earned more in 5 of 6, on average about 2x (46k vs 22k). It prices lower (15-50% above cost vs 35-80%) and sells up to 3x more units. The trained policy is included at `data/networks/ppo_agent.pt`.

## Experiments (3 worlds: seeds 7, 11, 23; 150 days; compared with the baseline)

| Rule change | Prices | Purchases | Gini (end) | Broke |
|---|---|---|---|---|
| Baseline | 0% | 0% | 0.66 | 1.3% |
| Print 2% a day | +3% | x3.0 | 0.46 | 0.7% |
| Print 10% a day | +236% | x71 | 0.18 | 0.0% |
| No payments to residents | +2% | +2% | 0.67 | 1.4% |
| All government spending to residents | -3% | -2% | 0.65 | 1.2% |
| Wealth tax 1% a day | -1% | +1% | 0.65 | 1.4% |
| Free trade (0% tariff) | -1% | +13% | 0.65 | 1.5% |
| 100% tariff | -8% | -24% | 0.69 | 1.1% |
| Supply shock (Country 0, days 50-80, costs x2) | +7% | -2% | 0.65 | 1.2% |
| Confidence shock (days 50-80, save urge +0.3) | -5% | -15% | 0.67 | 1.4% |

Prices: final price level vs baseline. Purchases: average daily purchases (days 20-150) vs baseline. Notable details: during the confidence shock purchases fall ~75% and households hold ~60% more money; after the supply shock, Country 0 prices stay ~80% higher for weeks (prices rise fast, fall slowly).

## Learning Outcomes

### This project explores and demonstrates:

Proximal Policy Optimization with Generalized Advantage Estimation
Continuous control in economic environments
Reward shaping for multi-objective optimization
Designing simulations around interacting economic entities

## Future Improvements

Multi-agent competition and market dynamics
Capacity limits (workers, machines) so production can't grow without bound
More realistic consumer behavior models
External market shocks and policy interventions
Faster (vectorized) household decisions

## Contributing

Contributions, feedback, and discussions are welcome.
