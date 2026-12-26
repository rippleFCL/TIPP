from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.rainbow_spin import RainbowSpinBlock
from tipp.registry import Registry


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


_engines: list[Engine] = []


@pytest.fixture(autouse=True)
def _close_engines() -> Iterator[None]:
    yield
    while _engines:
        _engines.pop().close()


def spin_engine(reg: Registry, spec: dict | None = None, runtime: dict | None = None) -> Engine:
    block: dict[str, object] = {"plugin": "generators.rainbow_spin", "config": {"output": "r.out"}}
    if runtime is not None:
        block["runtime_config"] = runtime
    e = Engine.from_dict(
        {"pipelines": [{"id": "p", "blocks": {"r": block},
                        "patchbay": {"outputs": {"r.out": spec or {"width": 40, "height": 20, "fps": 10}}}}]},
        reg,
    )
    _engines.append(e)
    return e


class Rig:
    """A block driven by hand (no thread), and the last frame it emitted."""

    def __init__(self, block: RainbowSpinBlock) -> None:
        self.block = block
        self.last: np.ndarray | None = None
        block.emit = self._capture  # type: ignore[method-assign]
        block.start()

    def _capture(self, port: str, frame: Frame) -> None:
        self.last = frame.data

    def tick(self, n: int = 1) -> np.ndarray:
        for _ in range(n):
            self.block.tick()
        assert self.last is not None
        return self.last


def spin(reg: Registry, spec: dict | None = None, runtime: dict | None = None) -> Rig:
    return Rig(spin_engine(reg, spec, runtime).block("p", "r", RainbowSpinBlock))


def test_needs_a_full_spec(reg: Registry) -> None:
    with pytest.raises(ConfigError, match="output r.out must set width, height and fps"):
        spin_engine(reg, spec={"width": 40, "height": 20})


@pytest.mark.parametrize(("values", "match"), [
    ({"angle": 400}, "angle: Input should be less than or equal to 360"),
    ({"spin": 4000}, "spin: Input should be less than or equal to 3600"),
    ({"spread": 0}, "spread: Input should be greater than 0"),
])
def test_runtime_bounds(reg: Registry, values: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        spin(reg).block.set_runtime_config(values)


def test_angle_sets_the_direction_of_the_bands(reg: Registry) -> None:
    across = spin(reg, runtime={"angle": 0, "spin": 0}).tick()
    assert (across == across[:1]).all() and not (across == across[:, :1]).all()  # columns differ, rows don't
    down = spin(reg, runtime={"angle": 90, "spin": 0}).tick()
    assert (down == down[:, :1]).all() and not (down == down[:1]).all()  # rows differ, columns don't
    assert (across[..., 3] == 255).all()


def test_spin_turns_the_direction_over_time(reg: Registry) -> None:
    r = spin(reg, runtime={"angle": 0, "spin": 90, "speed": 0})  # a quarter turn per second at 10 fps
    assert r.block.direction() == 0
    r.tick(10)
    assert r.block.direction() == pytest.approx(90)
    turned = r.tick()  # drawn at 90°
    still = spin(reg, runtime={"angle": 90, "spin": 0, "speed": 0}).tick()
    assert np.abs(turned.astype(int) - still).max() <= 1
    r.block.set_runtime_config({"spin": -45})
    r.tick(10)
    assert r.block.direction() == pytest.approx(54)  # 90, +9 for the extra tick, then -45 over a second


def test_live_changes_dont_jump(reg: Registry) -> None:
    r = spin(reg, runtime={"spin": 30, "speed": 0.5})
    r.tick(7)
    turn, phase = r.block.turn, r.block.phase
    r.block.set_runtime_config({"spin": 5, "speed": -1})
    assert (r.block.turn, r.block.phase) == (turn, phase)  # carries on from where it was
    r.tick()
    assert r.block.turn == pytest.approx(turn + 0.5) and r.block.phase == pytest.approx((phase - 0.1) % 1)
