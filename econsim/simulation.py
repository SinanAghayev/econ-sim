"""The run loop: episodes of simulated days, with an optional learning seller."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass

from econsim import persistence
from econsim.config import SimConfig
from econsim.controls import RunControls
from econsim.generation import build_world
from econsim.market import Market
from econsim.world import World

log = logging.getLogger(__name__)


@dataclass
class EpisodeResult:
    episode: int
    days: int
    ai_wealth: float | None
    ai_reward: float | None
    evaluation: bool = False
    bankrupt: bool = False
    ai_profit: float | None = None  # Per firm-day, in days of wages
    rival_profit: float | None = None  # Rivals' average, same units
    ai_share: float | None = None  # Average share of its products' sales


class Simulation:
    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.controls = RunControls(visualize=cfg.visualize, slow=cfg.slow_mode)
        self.agent = self._create_agent() if cfg.ai_enabled else None
        self.dashboard = None  # Live window, or a headless snapshotter
        if cfg.visualize:
            from econsim.viz.dashboard import Dashboard

            self.dashboard = Dashboard(
                self.controls,
                cfg.graph_window,
                theme=cfg.theme,
                export_dir=cfg.data_dir / "exports",
            )
        elif cfg.save_plots:
            from econsim.viz.snapshot import Snapshotter

            self.dashboard = Snapshotter(cfg.graph_window, theme=cfg.theme)

    def _create_agent(self):
        # Imported lazily so the simulation runs without PyTorch when AI is off.
        import numpy as np
        import torch

        from econsim.agents.ai_seller import AISeller
        from econsim.agents.ppo import PPOAgent

        if self.cfg.seed is not None:
            np.random.seed(self.cfg.seed)
            torch.manual_seed(self.cfg.seed)

        agent = PPOAgent(AISeller.STATE_DIM, AISeller.ACTION_DIM, self.cfg.ppo)
        if self.cfg.load_checkpoint:
            agent.load(self.cfg.checkpoint_path)
        return agent

    # --- Running -------------------------------------------------------------------

    def run(self) -> list[EpisodeResult]:
        results = []
        episode = 0
        try:
            while not self.controls.quit and (
                self.cfg.episodes == 0 or episode < self.cfg.episodes
            ):
                results.append(self.run_episode(episode))
                episode += 1
        except KeyboardInterrupt:
            log.info("Interrupted")
            if self.agent is not None:
                self.agent.save(self.cfg.checkpoint_path)
        finally:
            if self.dashboard is not None:
                self.dashboard.close()
        return results

    def build_episode_world(self, episode: int) -> World:
        from_file = self.cfg.read_world_from_file or (
            self.cfg.reuse_world and episode > 0
        )
        return build_world(self.cfg, self.rng, from_file=from_file)

    def run_episode(self, episode: int) -> EpisodeResult:
        cfg = self.cfg
        world = self.build_episode_world(episode)
        market = Market(world, cfg, self.rng)
        market.warm_up(cfg.warmup_days)

        evaluation = self.is_evaluation(episode)
        seller = None
        if self.agent is not None and world.ai_person is not None:
            from econsim.agents.ai_seller import AISeller

            seller = AISeller(
                world.ai_person, self.agent, cfg, world, training=not evaluation
            )

        if self.dashboard is not None:
            self.dashboard.reset(
                world,
                seller,
                episode,
                cfg.days_per_episode,
                self.agent.history if self.agent is not None else None,
                cfg.economy,
            )

        log.info("Episode %d started%s", episode, " (evaluation)" if evaluation else "")
        last_day = cfg.days_per_episode - 1
        day = 0
        for day in range(cfg.days_per_episode):
            if seller is not None:
                seller.act()
            market.step(day)
            if seller is not None:
                seller.learn(episode_done=(day == last_day or self.controls.quit))
                if seller.bankrupt:
                    log.info("Day %d: the AI went bankrupt; ending the episode", day)

            if self.dashboard is not None:
                self.dashboard.update(day)
            if day % cfg.log_every == 0:
                self._log_day(day, world, seller)
            self._wait_while_paused()
            if self.controls.quit or (seller is not None and seller.bankrupt):
                break
            if self.controls.slow:
                self._wait(1.0)

        summary = seller.summary() if seller else {}
        result = EpisodeResult(
            episode=episode,
            days=day + 1,
            ai_wealth=seller.wealth if seller else None,
            ai_reward=seller.episode_reward if seller else None,
            evaluation=evaluation,
            bankrupt=bool(seller and seller.bankrupt),
            **summary,
        )
        if seller is None:
            log.info("Episode %d finished", episode)
        else:
            log.info(
                "Episode %d %sfinished after %d days: AI profit %.2f vs rivals %.2f "
                "(days of wages per firm-day), market share %.0f%%, wealth %s%s",
                episode, "(evaluation) " if evaluation else "", result.days,
                result.ai_profit, result.rival_profit, 100 * result.ai_share,
                _fmt(result.ai_wealth), ", BANKRUPT" if result.bankrupt else "",
            )  # fmt: skip

        if seller is not None:
            if not evaluation:
                self.agent.episode_rewards.append(seller.episode_reward)
            self.agent.history.append(
                {
                    "episode": len(self.agent.history),
                    "evaluation": evaluation,
                    "days": result.days,
                    "bankrupt": result.bankrupt,
                    "reward": seller.episode_reward,
                    **summary,
                }
            )
            self.agent.save(cfg.checkpoint_path)
        persistence.save_world(world, cfg.data_dir)

        if self.dashboard is not None:
            if hasattr(self.dashboard, "refresh"):
                self.dashboard.refresh()  # Learning curve gained a point
            if cfg.save_plots:
                path = cfg.data_dir / "plots" / f"episode_{episode:04d}.png"
                self.dashboard.save_snapshot(path)
                log.info("Snapshot saved to %s", path)
        return result

    def is_evaluation(self, episode: int) -> bool:
        every = self.cfg.eval_every
        return bool(self.agent is not None and every and (episode + 1) % every == 0)

    # --- Waiting without freezing the window -----------------------------------------

    def _idle(self) -> None:
        if self.dashboard is not None and hasattr(self.dashboard, "idle"):
            self.dashboard.idle()
        else:
            time.sleep(0.03)

    def _wait_while_paused(self) -> None:
        while self.controls.paused and not self.controls.quit:
            self._idle()

    def _wait(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not self.controls.quit:
            self._idle()

    @staticmethod
    def _log_day(day: int, world: World, seller) -> None:
        macro = "  ".join(
            f"{c.name}: π={c.stats.inflation:+.1%} u={c.stats.unemployment:.1%}"
            for c in world.countries
        )
        if seller is None:
            log.info("Day %d  %s", day, macro)
            return
        stats = ", ".join(f"{k}={v:.3f}" for k, v in seller.last_update_stats.items())
        log.info("Day %d: AI wealth=%.0f  %s  %s", day, seller.wealth, macro, stats)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"
