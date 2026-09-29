import random

import pytest

from econsim.config import SimConfig
from econsim.generation import generate_world


@pytest.fixture
def cfg(tmp_path) -> SimConfig:
    return SimConfig(
        people_count=150,
        service_count=24,
        product_count=8,
        country_count=3,
        days_per_episode=40,
        warmup_days=30,
        episodes=1,
        seed=123,
        visualize=False,
        load_checkpoint=False,
        data_dir=tmp_path / "data",
    )


@pytest.fixture
def world(cfg):
    return generate_world(cfg, random.Random(cfg.seed))
