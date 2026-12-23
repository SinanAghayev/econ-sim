import argparse
import os
import sys
import time

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.data_types.constants as constants
import src.data_types.config as config
import src.data_types.data_collections as data_collections

import src.utils.initialize as initialize
import src.utils.update_utils as update_utils
import src.utils.io_utils as io_utils
from src.utils.metrics import MetricsWriter, snapshot
from src.data_types.person_ai_class import PersonAI

show_index = 0


def setup_graphs():
    # Imported here so headless runs don't need tkinter or a display
    import src.utils.graph_utils as graph_utils
    from src.utils.graph import RealTimeGraph

    RealTimeGraph.graph_count = 0
    p = data_collections.all_people[0]
    shown = lambda: data_collections.all_people[show_index].provided_services

    graph_utils.initialize_new_graph(
        lambda: [
            person.balance / p.country.currency.exchange_rate[person.country.currency]
            for person in data_collections.all_people
        ],
        constants.PEOPLE_COUNT,
        "People Balance",
    )
    for title, getter in [
        ("Service Price", lambda s: s.price),
        ("Service Demand", lambda s: s.demand),
        ("Service Supply", lambda s: s.supply_before_sales),
        ("Service Bought Recently Count", lambda s: s.bought_recently_count),
        ("Service Revenue", lambda s: s.revenue),
    ]:
        graph_utils.initialize_new_graph(
            lambda getter=getter: [getter(s) for s in shown()], len(shown()), title
        )
    graph_utils.initialize_new_graph(
        lambda: [c.value for c in data_collections.all_currencies],
        constants.COUNTRY_COUNT,
        "Currency Value",
    )
    return graph_utils


def episode(i, metrics=None):
    initialize.start()
    print(f"Episode {i} started")

    graph_utils = setup_graphs() if config.VISUALIZE_GRAPHS else None
    agent = data_collections.all_people[0]
    if not isinstance(agent, PersonAI):
        agent = None

    for day in range(constants.MAX_DAY):
        update_utils.simulate_day(day, agent)

        if metrics is not None:
            metrics.write(snapshot(day, i))

        if config.VISUALIZE_GRAPHS and graph_utils is not None:
            graph_utils.update_graphs(day)

        io_utils.check_keyboard()

        if day % 25 == 0:
            print("Day:", day, " AI balance:", round(data_collections.all_people[0].balance, 1))

    if graph_utils is not None:
        graph_utils.close_graphs()

    if agent is not None:
        print(
            f"AI balance: {agent.balance:.1f}  episode profit: {agent.episode_profit:.1f}  "
            f"reward: {agent.episode_reward:.2f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Agent-based economic simulation")
    parser.add_argument("--headless", action="store_true", help="No graphs, no keyboard")
    parser.add_argument("--episodes", type=int, default=0, help="0 = run forever")
    parser.add_argument("--days", type=int, default=constants.MAX_DAY, help="Days per episode")
    parser.add_argument("--rule-based", action="store_true", help="Person_0 uses the rule-based seller instead of PPO")
    parser.add_argument("--eval", action="store_true", help="Use the trained policy without exploring or learning")
    parser.add_argument("--print-rate", type=float, default=None, help="Daily money printing rate, e.g. 0.1")
    parser.add_argument("--wealth-tax", type=float, default=None, help="Daily wealth tax on large balances, e.g. 0.005")
    parser.add_argument("--tariff", type=float, default=None, help="Set every import tax to this rate, e.g. 0.5")
    parser.add_argument("--transfer-share", type=float, default=None, help="Share of government spending paid out to residents (0..1)")
    parser.add_argument("--shock", choices=["supply", "confidence"], default=None, help="Apply a temporary shock")
    parser.add_argument("--shock-day", type=int, default=None)
    parser.add_argument("--shock-length", type=int, default=None)
    parser.add_argument("--shock-strength", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", default=None, help="Metrics go to runs/<run-name>/metrics.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.headless:
        config.VISUALIZE_GRAPHS = False
        config.KEYBOARD_CONTROLS = False
    if args.rule_based:
        config.AI_PERSON_EXISTS = False
    if args.eval:
        config.AI_TRAINING = False
    if args.print_rate is not None:
        constants.MONEY_PRINTING_RATE = args.print_rate
    if args.wealth_tax is not None:
        constants.WEALTH_TAX_RATE = args.wealth_tax
    if args.tariff is not None:
        constants.IMPORT_TAX_MIN = constants.IMPORT_TAX_MAX = args.tariff
    if args.transfer_share is not None:
        constants.GOVERNMENT_TRANSFER_SHARE = args.transfer_share
    if args.shock is not None:
        constants.SHOCK = args.shock
        if args.shock == "confidence" and args.shock_strength is None:
            constants.SHOCK_STRENGTH = 0.3
    for name in ("shock_day", "shock_length", "shock_strength"):
        if getattr(args, name) is not None:
            setattr(constants, name.upper(), getattr(args, name))
    if args.seed is not None:
        config.SEED = args.seed
    constants.MAX_DAY = args.days

    metrics = None
    if config.RECORD_METRICS:
        run_name = args.run_name or time.strftime("%Y%m%d-%H%M%S")
        metrics = MetricsWriter(os.path.join("runs", run_name, "metrics.csv"))

    print("Starting simulation...")
    i = 0
    try:
        while args.episodes == 0 or i < args.episodes:
            episode(i, metrics)
            print(f"Episode {i} finished")

            if isinstance(data_collections.all_people[0], PersonAI) and config.AI_TRAINING:
                data_collections.all_people[0].save()

            io_utils.write_data_to_file()
            i += 1
    finally:
        if metrics is not None:
            metrics.close()


if __name__ == "__main__":
    main()
