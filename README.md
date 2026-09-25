# RL-Based Economic Simulation

This project is an agent-based economic simulation that models supply–demand dynamics, pricing strategies, and capital constraints in a simplified market environment. The project explores how reinforcement learning agents (PPO) adapt pricing and supply decisions over time based on market feedback.

## Project Motivation

The goal of this project is to simulate bounded rational economic agents and observe how pricing, production, and balance evolve under realistic constraints such as limited capital, changing demand, and over- or under-supply penalties.

Rather than using fixed heuristics, agents learn their strategies through interaction with the environment.

## Key Features

- **Agent-Based Economic Simulation:** Individuals provide services with dynamic pricing and supply. Demand emerges from population behavior, and capital and production costs constrain decisions. Countries have their own currencies, floating exchange rates, and import taxes.
- **Reinforcement Learning (PPO):** Actor–Critic architecture using Proximal Policy Optimization with Generalized Advantage Estimation and a continuous action space for price and supply adjustments. Reward shaping is based on units sold, revenue, demand fulfillment, and sustainability.
- **Adaptive AI Seller:** One shared policy controls all of the AI's services. Each service is treated as its own trajectory for advantage estimation. The policy persists across episodes and is saved to `data/networks/ppo_agent.pt`.
- **Live Dashboard:** One window with a KPI strip and synchronized charts: the AI seller's balance against its country's residents, a cross-episode learning curve, and price, demand, supply, revenue and reward per service. Includes light/dark themes, hover crosshairs with tooltips, pause, and PNG/CSV export.
- **Reproducible Runs:** Pass `--seed` to make world generation, market randomness and the policy deterministic.

![Dashboard](docs/dashboard.png)

## Getting Started

### Prerequisites

- Python 3.10+
- tkinter for the dashboard (bundled with Python on Windows/macOS; `sudo apt install python3-tk` on Linux)

### Installation

```bash
git clone https://github.com/SinanAghayev/EconSimPython.git
cd EconSimPython
pip install -r requirements.txt
```

### Running the Simulation

```bash
python -m econsim                         # dashboard, runs until you press Q or close the window
python -m econsim --headless --episodes 20 --seed 1   # train without graphics
python -m econsim --no-ai                 # rule-based sellers only (no PyTorch needed)
python -m econsim --theme dark            # start the dashboard in dark mode
python -m econsim --headless --save-plots # save a dashboard PNG per episode to data/plots/
python -m econsim --help                  # all options
```

The simulation advances in discrete days. Each episode (200 days by default) builds a world. The first episode's world layout is saved to `data/`, and later episodes reuse it unless you pass `--new-world-each-episode`. The PPO checkpoint is loaded at startup (skip with `--fresh`) and saved after every episode.

Economic parameters and PPO hyperparameters live in `econsim/config.py` (`SimConfig`, `PPOConfig`). The most common ones are also command-line flags.

### Dashboard Controls

Press these keys with the dashboard window focused:

| Key | Action |
|-----|--------|
| Space / P | Pause or resume. While paused, hover any chart to inspect a day |
| V / B | Graphs on / off (the simulation keeps running, much faster) |
| S / A | Slow mode (1 day per second) / full speed |
| T | Switch between light and dark theme |
| E | Export the current charts as PNG plus the data as CSV to `data/exports/` |
| Q | Save and quit (closing the window does the same) |

Hovering a chart shows a crosshair on every time chart at once. The hovered chart also gets a tooltip with that day's values. Each line ends in a dot labelled with its latest value.

### Tests

```bash
pip install pytest
python -m pytest
```

## Project Structure

```
econsim/
├── __main__.py        CLI entry point (python -m econsim)
├── config.py          SimConfig and PPOConfig
├── enums.py           ServiceConsumerType, AgeGroup, Gender
├── entities/          Currency, Country, Person, Service (domain logic, no global state)
├── world.py           World: holds all entities of one simulation
├── generation.py      Builds random worlds or loads them from data/
├── persistence.py     CSV save/load of world layouts
├── market.py          Market.step(): one simulated day
├── simulation.py      Episode loop tying market, agent and dashboard together
├── controls.py        Runtime switches (graphs, speed, quit)
├── agents/
│   ├── ppo.py         Domain-independent PPO agent (ActorCritic, rollout buffer, GAE)
│   └── ai_seller.py   Observation, action and reward mapping for the AI seller
└── viz/
    ├── model.py       What is charted: rolling histories and KPIs (no GUI code)
    ├── figure.py      Draws the model on a matplotlib figure (window or PNG)
    ├── dashboard.py   Tk window: embedding, keys, hover, export
    ├── snapshot.py    Headless PNG snapshots (--save-plots)
    ├── theme.py       Light/dark colour tokens (colour-blind-checked palette)
    └── formatting.py  Compact number formatting (1.28K, 4.2M)
tests/                 pytest suite
```

## Learning Outcomes

This project explores and demonstrates:

- Proximal Policy Optimization with Generalized Advantage Estimation
- Continuous control in economic environments
- Reward shaping for multi-objective optimization
- Designing simulations around interacting economic entities

## Future Improvements

- Multi-agent competition and market dynamics
- Curriculum learning
- More realistic consumer behavior models and a basket-based CPI
- External market shocks and policy interventions
- Keep money spent on investment inside the economy (it currently disappears)

## Contributing

Contributions, feedback, and discussions are welcome.
