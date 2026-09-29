import pytest

torch = pytest.importorskip("torch")

from econsim.agents.ai_seller import AISeller  # noqa: E402
from econsim.agents.ppo import PPOAgent, compute_gae  # noqa: E402
from econsim.config import PPOConfig  # noqa: E402
from econsim.simulation import Simulation  # noqa: E402


def test_gae_streams_are_independent():
    """Changing one service's values must not change another service's advantages."""
    rewards = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    dones = torch.zeros(3, 2)
    values = torch.tensor([[0.5, 0.1], [0.2, 0.3], [0.4, 0.9]])
    last = torch.tensor([0.3, 0.7])
    _, adv = compute_gae(rewards, values, dones, last, 0.99, 0.95)

    values2 = values.clone()
    values2[:, 1] = torch.tensor([5.0, -3.0, 2.0])
    last2 = torch.tensor([0.3, 100.0])
    _, adv2 = compute_gae(rewards, values2, dones, last2, 0.99, 0.95)

    assert torch.allclose(adv[:, 0], adv2[:, 0])
    assert not torch.allclose(adv[:, 1], adv2[:, 1])


def test_gae_does_not_bootstrap_across_episode_end():
    rewards = torch.tensor([[1.0], [1.0]])
    values = torch.tensor([[0.0], [0.0]])
    dones = torch.tensor([[1.0], [0.0]])
    _, adv = compute_gae(rewards, values, dones, torch.tensor([50.0]), 0.99, 0.95)
    assert adv[0, 0].item() == pytest.approx(1.0)


def test_checkpoint_roundtrip(tmp_path):
    agent = PPOAgent(AISeller.STATE_DIM, AISeller.ACTION_DIM, PPOConfig())
    agent.episode_rewards = [1.0, 2.0]
    path = tmp_path / "ppo.pt"
    agent.save(path)

    other = PPOAgent(AISeller.STATE_DIM, AISeller.ACTION_DIM, PPOConfig())
    assert other.load(path)
    assert other.episode_rewards == [1.0, 2.0]
    for a, b in zip(agent.policy.parameters(), other.policy.parameters()):
        assert torch.equal(a, b)


def test_policy_persists_and_learns_across_episodes(cfg):
    """Regression: the policy used to be recreated at the start of every episode."""
    cfg.episodes = 2
    cfg.ppo.update_frequency = 8
    cfg.ppo.mini_batch_size = 8
    sim = Simulation(cfg)
    before = [p.clone() for p in sim.agent.policy.parameters()]
    agent_id = id(sim.agent)

    results = sim.run()

    assert len(results) == 2
    assert id(sim.agent) == agent_id
    assert len(sim.agent.episode_rewards) == 2
    assert any(
        not torch.equal(a, b) for a, b in zip(before, sim.agent.policy.parameters())
    )
    assert cfg.checkpoint_path.exists()
    # Episode 1 reused the layout saved by episode 0.
    assert (cfg.data_dir / "people.csv").exists()


def test_ai_actions_move_prices_and_targets(cfg):
    sim = Simulation(cfg)
    world = sim.build_episode_world(0)
    seller = AISeller(world.ai_person, sim.agent, cfg, world)
    prices = [s.price for s in seller.services]
    seller.act()
    assert [s.previous_price for s in seller.services] == prices
    low, high = cfg.ai_price_bounds
    for s in seller.services:
        assert low * s.unit_cost - 1e-9 <= s.price <= high * s.unit_cost + 1e-9
        assert s.target_workers >= 0
    assert seller.observe().shape == (cfg.ai_service_count, AISeller.STATE_DIM)


def test_ai_firms_skip_rule_based_decisions(cfg):
    import random

    from econsim.market import Market

    sim = Simulation(cfg)
    world = sim.build_episode_world(0)
    market = Market(world, cfg, random.Random(0))
    for s in world.ai_person.owned:
        s.markup = 99.0  # A rule-based review would clamp this
    market.step(0)
    assert all(s.markup == 99.0 for s in world.ai_person.owned)


def test_reward_includes_profit(cfg):
    sim = Simulation(cfg)
    world = sim.build_episode_world(0)
    seller = AISeller(world.ai_person, sim.agent, cfg, world)
    s = seller.services[0]
    s.revenue_today, s.wage_cost_today = 0.0, 0.0
    base = seller.reward(s)
    s.revenue_today = s.previous_revenue  # no change bonus either way
    s.wage_cost_today = -10 * s.country.wage  # artificial profit of 10 days' wages
    assert seller.reward(s) > base


def test_old_checkpoint_is_backed_up_not_loaded(tmp_path):
    old = PPOAgent(8, 2, PPOConfig())  # The pre-v2 agent saw 8 inputs
    path = tmp_path / "ppo_agent.pt"
    old.save(path)
    new = PPOAgent(AISeller.STATE_DIM, AISeller.ACTION_DIM, PPOConfig())
    assert not new.load(path)
    assert not path.exists()
    assert (tmp_path / "ppo_agent.state8.pt").exists()


def test_headless_run_saves_episode_plots(cfg):
    cfg.save_plots = True
    Simulation(cfg).run()
    assert (cfg.data_dir / "plots" / "episode_0000.png").exists()
