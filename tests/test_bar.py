from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.bar import BarBlock
from tipp.registry import Registry


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


def bar(reg: Registry, config: dict, spec: dict | None = None) -> np.ndarray:
    """The frame a bar block sends."""
    e = Engine.from_dict(
        {"pipelines": [{"id": "p", "blocks": {"f": {"plugin": "generators.bar", "config": {"output": "f.out", **config}}},
                        "patchbay": {"outputs": {"f.out": spec or {"width": 10, "height": 1, "fps": 10}}}}]},
        reg,
    )
    try:
        b = e.block("p", "f", BarBlock)
        sent: list[Frame] = []
        b.emit = lambda port, frame: sent.append(frame)  # type: ignore[method-assign]
        b.tick()
        return sent[0].data
    finally:
        e.close()


W, O, R = [255, 255, 255, 255], [0, 0, 0, 255], [255, 0, 0, 255]


def test_range(reg: Registry) -> None:
    assert bar(reg, {"start": 3, "length": 4})[0].tolist() == [O] * 3 + [W] * 4 + [O] * 3
    assert bar(reg, {"start": 7})[0].tolist() == [O] * 7 + [W] * 3  # default: to the end
    assert bar(reg, {"length": 0})[0].tolist() == [O] * 10
    assert bar(reg, {"start": 0, "length": 2, "color": [0, 0, 255], "background": [1, 1, 1, 0]})[0, :3].tolist() == [
        [0, 0, 255, 255], [0, 0, 255, 255], [1, 1, 1, 0]]


def test_markers(reg: Registry) -> None:
    row = bar(reg, {"start": 2, "length": 4, "marker_every": 5})[0].tolist()
    assert row == [R, O, W, W, W, R, O, O, O, O]  # pixel 0 and 5 marked, on top of the bar too


def test_every_row_and_fps(reg: Registry) -> None:
    f = bar(reg, {"start": 1, "length": 1}, {"width": 4, "height": 3, "fps": 5})
    assert f.shape == (3, 4, 4) and (f[0] == f[2]).all() and f[1, 1].tolist() == W


@pytest.mark.parametrize(
    ("config", "match"),
    [({"start": 10}, r"start 10 is past the last pixel \(9\) of output f.out"),
     ({"start": 8, "length": 3}, "start 8 \\+ length 3 runs past the 10 pixels of output f.out"),
     ({"length": -1}, "greater than or equal to 0"),
     ({"color": [1, 2]}, "color")],
)
def test_config_errors(reg: Registry, config: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        bar(reg, config)
