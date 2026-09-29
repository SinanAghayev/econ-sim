import random

import pytest

pytest.importorskip("matplotlib")

from econsim.market import Market  # noqa: E402
from econsim.viz.formatting import compact, percent_change  # noqa: E402
from econsim.viz.model import DashboardModel  # noqa: E402
from econsim.viz.snapshot import Snapshotter  # noqa: E402


@pytest.mark.parametrize(
    ("value", "text"),
    [(0, "0"), (12, "12"), (1284, "1.28K"), (4_200_000, "4.2M"), (-1500, "-1.5K"),
     (0.25, "0.25"), (0.0001, "≈0"), (None, "—"), (float("nan"), "—")],
)  # fmt: skip
def test_compact(value, text):
    assert compact(value) == text


def test_percent_change_handles_zero():
    assert percent_change(110, 100) == pytest.approx(10)
    assert percent_change(5, 0) is None


def _run(world, cfg, recorder, days=6):
    market = Market(world, cfg, random.Random(0))
    for day in range(days):
        market.step(day)
        recorder.record(day) if hasattr(recorder, "record") else recorder.update(day)


def test_model_records_rolling_history(cfg, world):
    model = DashboardModel(window=4)
    world.ai_person.agent_controlled = False
    model.reset(world, None, episode=0, days_per_episode=cfg.days_per_episode)
    _run(world, cfg, model, days=6)

    assert list(model.days) == [2, 3, 4, 5]
    header, rows = model.table()
    assert header[0] == "day" and len(rows) == 4
    assert all(len(row) == len(header) for row in rows)
    tiles = model.kpis()
    assert tiles[0].value == f"6 / {cfg.days_per_episode}"
    assert all(t.value for t in tiles)


def test_snapshot_renders_png(cfg, world, tmp_path):
    snapshot = Snapshotter(window=20, theme="dark")
    snapshot.reset(world, None, 0, cfg.days_per_episode)
    _run(world, cfg, snapshot, days=8)
    path = tmp_path / "plots" / "snap.png"
    snapshot.save_snapshot(path)
    assert path.stat().st_size > 10_000
