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


def _recorded_model(world, cfg, days=10):
    model = DashboardModel(window=30)
    world.ai_person.agent_controlled = False
    model.reset(world, None, 0, cfg.days_per_episode, None, cfg.economy)
    _run(world, cfg, model, days=days)
    return model


def test_every_object_can_be_described_and_charted(cfg, world):
    model = _recorded_model(world, cfg)
    tracker = model.tracker
    for kind in ("country", "currency", "product", "firm", "person"):
        key = next(k for k in tracker.entities if k[0] == kind)
        rows = tracker.describe(key)
        assert rows and rows[0][0] == "Type"
        for _, _, link in rows:
            assert link is None or link in tracker.entities
        specs = model.inspect_specs(key)
        assert specs
        for spec in specs:
            for name in spec.series:
                assert len(model.series(spec.key, name)) == len(model.days)


def test_chart_selection_and_series_lookup(cfg, world):
    model = _recorded_model(world, cfg)
    assert [p.key for p in model.panels][:2] == ["balance", "cpi"]
    model.set_selected(["gdp", "inflation"])
    assert [p.key for p in model.panels] == ["inflation", "gdp"]  # Catalog order
    assert model.entity_for_series(world.countries[1].name) == ("country", 1)
    assert model.entity_for_series("Median household") is None


def test_figure_modes_render(cfg, world, tmp_path):
    from econsim.viz.figure import DashboardFigure
    from econsim.viz.theme import LIGHT

    model = _recorded_model(world, cfg)
    figure = DashboardFigure(model, LIGHT)
    figure.render()
    assert figure.mode == "grid" and len(figure.panels) == len(model.panels)
    figure.show_focus("unemployment")
    figure.render()
    assert [p.spec.key for p in figure.panels] == ["unemployment"]
    firm = world.services[0]
    figure.show_inspect(("firm", firm.id))
    figure.render()
    assert all(p.spec.key.startswith("entity:firm") for p in figure.panels)
    line = next(iter(figure.panels[0].lines.values()))
    assert figure.series_at(line) == "Price"
    model.set_selected([])
    figure.show_grid()
    figure.render()
    assert figure.panels == []
    figure.save(tmp_path / "empty.png")
