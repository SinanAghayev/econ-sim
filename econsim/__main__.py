"""Command-line entry point: ``python -m econsim --help``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from econsim.config import SimConfig
from econsim.controls import HELP


def parse_args(argv: list[str] | None = None) -> SimConfig:
    defaults = SimConfig()
    p = argparse.ArgumentParser(
        prog="econsim",
        description="Agent-based economic simulation with a PPO-trained seller.",
        epilog=f"Dashboard keys: {HELP}",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=defaults.episodes,
        help="number of episodes to run (0 = until stopped)",
    )
    p.add_argument(
        "--days", type=int, default=defaults.days_per_episode, help="days per episode"
    )
    p.add_argument(
        "--seed", type=int, default=None, help="random seed for reproducible runs"
    )
    p.add_argument(
        "--warmup", type=int, default=defaults.warmup_days,
        help="days simulated before each episode so the economy settles",
    )  # fmt: skip
    p.add_argument("--products", type=int, default=defaults.product_count)
    p.add_argument("--headless", action="store_true", help="run without the dashboard")
    p.add_argument(
        "--theme", choices=["light", "dark"], default=defaults.theme,
        help="dashboard colour theme (press T to switch while running)",
    )  # fmt: skip
    p.add_argument(
        "--save-plots", action="store_true",
        help="save a dashboard PNG to <data-dir>/plots after every episode "
        "(also works with --headless)",
    )  # fmt: skip
    p.add_argument(
        "--slow", action="store_true", help="start in slow mode (1 day per second)"
    )
    p.add_argument("--no-ai", action="store_true", help="disable the PPO seller")
    p.add_argument(
        "--eval-every", type=int, default=defaults.eval_every,
        help="every Nth episode runs without exploration or learning (0 = never)",
    )  # fmt: skip
    p.add_argument(
        "--fresh",
        action="store_true",
        help="ignore the saved checkpoint and start a new policy",
    )
    p.add_argument(
        "--from-file",
        action="store_true",
        help="load the world layout from the data directory",
    )
    p.add_argument(
        "--new-world-each-episode",
        action="store_true",
        help="generate a new random world every episode",
    )
    p.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    p.add_argument("--people", type=int, default=defaults.people_count)
    p.add_argument("--services", type=int, default=defaults.service_count)
    p.add_argument("--countries", type=int, default=defaults.country_count)
    p.add_argument("--log-every", type=int, default=defaults.log_every)
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    return SimConfig(
        episodes=args.episodes,
        days_per_episode=args.days,
        warmup_days=args.warmup,
        product_count=args.products,
        seed=args.seed,
        visualize=not args.headless,
        theme=args.theme,
        save_plots=args.save_plots,
        slow_mode=args.slow,
        ai_enabled=not args.no_ai,
        eval_every=args.eval_every,
        load_checkpoint=not args.fresh,
        read_world_from_file=args.from_file,
        reuse_world=not args.new_world_each_episode,
        data_dir=args.data_dir,
        people_count=args.people,
        service_count=args.services,
        country_count=args.countries,
        log_every=args.log_every,
    )


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    from econsim.simulation import Simulation

    Simulation(cfg).run()


if __name__ == "__main__":
    main()
