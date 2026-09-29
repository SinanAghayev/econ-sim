# RL-Based Economic Simulation

This project is an agent-based economic simulation that models supply–demand dynamics, pricing strategies, and capital constraints in a simplified market environment. The project explores how reinforcement learning agents (PPO) adapt pricing and supply decisions over time based on market feedback.

## Project Motivation

The goal of this project is to simulate bounded rational economic agents and observe how pricing, production, and balance evolve under realistic constraints such as limited capital, changing demand, and over- or under-supply penalties.

Rather than using fixed heuristics, agents learn their strategies through interaction with the environment.

## Key Features

- **Agent-Based Economy:** Households work, earn, save and shop. Firms pay wages to produce, set prices as a markup on cost and compete with other firms selling the same product. Some products are crowded and some have a single seller. Governments tax, hire and buy, and central banks steer money growth towards an inflation target. Countries trade through a currency market with floating exchange rates. Every unit of money is tracked in a ledger. See [docs/ECONOMY.md](docs/ECONOMY.md) for the full model.
- **Reinforcement Learning (PPO):** Actor–Critic architecture using Proximal Policy Optimization with Generalized Advantage Estimation and a continuous action space for price and output decisions. The reward is the firm's daily profit, scaled so the critic's targets stay small. Observations are expressed in real terms and normalised with running statistics. Every 5th episode is an evaluation run without exploration. Skill is measured as the AI's profit against its rivals'.
- **Adaptive AI Seller:** One shared policy runs the AI's three firms. Each firm competes with at least two rule-based rivals selling the same product, which gives a built-in baseline for its skill. The AI follows the same rules as every other firm. Each firm is its own trajectory for advantage estimation. The policy persists across episodes and is saved to `data/networks/ppo_agent.pt`.
- **Live Dashboard:** One window with a KPI strip and synchronized charts:
  - with the AI: its wealth against households, its profit against rivals' across episodes (training average and evaluation runs), its price against rivals, its market share and profit, plus inflation, unemployment and exchange rates
  - without the AI: the price index, money growth, GDP and wages

  Pick which charts to show (grouped, with presets) and double-click one to enlarge it. The **explorer** lets you browse or search every country, currency, product, firm and person. Selecting one shows its details, with links to related objects, and its recent history as charts. Clicking a line in any chart opens the object it stands for. Includes light/dark themes, hover crosshairs with tooltips, pause, and PNG/CSV export.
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

The simulation advances in discrete days, with statistics and policy updates every 30-day period. Each episode builds a world and runs a 180-day warm-up (`--warmup`) so the economy settles before the AI takes over. Then it runs 500 days (`--days`). The first episode's world layout is saved to `data/`, and later episodes reuse it unless you pass `--new-world-each-episode`. The PPO checkpoint is loaded at startup (skip with `--fresh`) and saved after every episode.

Parameters live in `econsim/config.py`:
- `SimConfig`: world size and the run loop
- `EconomyConfig`: the economic model
- `PPOConfig`: the agent

The most common ones are also command-line flags (`--people`, `--services`, `--products`, `--countries`, …).

> **Upgrading from before economy v2:** world files in `data/` from older versions can't be loaded. Run once without `--from-file` to generate a new world. An older `ppo_agent.pt` saw 8 inputs; it is renamed to `ppo_agent.state8.pt` and training starts fresh.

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
| Esc | Back to the chart grid |

With the mouse:

- **Charts tab:** tick the charts you want in the grid, or use a preset (Default, AI, Economy, All, None).
- **Explore tab:** browse the tree (AI seller, countries with their firms, owners and households, products with their sellers, currencies) or type in the search box. Selecting an object shows:
  - its properties in the inspector, updated live
  - its history as a set of small charts in the main area

  Double-click an underlined row (owner, employer, product, rival…) to jump to that object.
- **Double-click a chart** to enlarge it; double-click again (or Esc) to go back.
- **Click a line** (a country, currency, product or firm) to open that object in the explorer.
- **Hover** a chart for a crosshair on every time chart at once and a tooltip with that day's values. Each line ends in a dot labelled with its latest value.

### Tests

```bash
pip install pytest
python -m pytest
```

## Project Structure

```
econsim/
├── __main__.py        CLI entry point (python -m econsim)
├── config.py          SimConfig, EconomyConfig and PPOConfig
├── enums.py           ConsumerType, Job, AgeGroup, Gender
├── entities/          Currency, Country, Product, Person (household), Service (firm)
├── ledger.py          Accounts; money moves only by mint, burn and transfer
├── fx.py              Currency dealer and exchange rates
├── households.py      Budgets, product choice and choosing among sellers
├── labour.py          Wages, dividends, hiring and firing
├── government.py      Government purchases, central bank, wage setting
├── stats.py           CPI, inflation, GDP, unemployment per period
├── world.py           World: all entities, the ledger and the FX market
├── generation.py      Builds random worlds or loads them from data/
├── persistence.py     CSV save/load of world layouts
├── market.py          Market.step(): one simulated day (and the warm-up)
├── simulation.py      Episode loop tying market, agent and dashboard together
├── controls.py        Runtime switches (graphs, speed, quit)
├── agents/
│   ├── ppo.py         Domain-independent PPO agent (ActorCritic, rollout buffer, GAE)
│   └── ai_seller.py   Observation, action and reward mapping for the AI seller
└── viz/
    ├── model.py       What can be charted (the catalog), the selection and KPIs (no GUI code)
    ├── tracker.py     Per-object history, descriptions and links for the explorer
    ├── figure.py      Draws the grid, one enlarged chart, or one object's charts
    ├── sidebar.py     Chart picker, object explorer and inspector (Tk)
    ├── dashboard.py   Tk window: layout, keys, hover, clicks, export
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

- Multi-agent competition (several learning sellers)
- Curriculum learning
- A useful role for government workers (public services), households and ages that matter for work
- Banks: deposits, loans and interest rates
- External market shocks and policy interventions

## Contributing

Contributions, feedback, and discussions are welcome.
