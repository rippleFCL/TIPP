from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.noise3d import Noise3DBlock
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


def noise_engine(reg: Registry, *, spec: dict | None = None, runtime: dict | None = None, seed: int | None = 1) -> Engine:
    config: dict[str, object] = {"output": "n.out"}
    if seed is not None:
        config["seed"] = seed
    block: dict[str, object] = {"plugin": "generators.noise3d", "config": config}
    if runtime is not None:
        block["runtime_config"] = runtime
    e = Engine.from_dict(
        {"pipelines": [{"id": "p", "blocks": {"n": block},
                        "patchbay": {"outputs": {"n.out": spec or {"width": 30, "height": 8, "fps": 10}}}}]},
        reg,
    )
    _engines.append(e)
    return e


@dataclass
class Rig:
    """A noise block driven by hand (no thread), and the frames it emitted."""

    block: Noise3DBlock
    sent: list[np.ndarray] = field(default_factory=list)

    def tick(self, n: int = 1) -> np.ndarray:
        for _ in range(n):
            self.block.tick()
        return self.sent[-1]


def noise(reg: Registry, *, spec: dict | None = None, runtime: dict | None = None, seed: int | None = 1) -> Rig:
    rig = Rig(noise_engine(reg, spec=spec, runtime=runtime, seed=seed).block("p", "n", Noise3DBlock))

    def capture(port: str, frame: Frame) -> None:
        rig.sent.append(frame.data)

    rig.block.emit = capture
    rig.block.start()
    return rig


def test_needs_a_full_spec(reg: Registry) -> None:
    with pytest.raises(ConfigError, match="output n.out must set width, height and fps"):
        noise_engine(reg, spec={"width": 30, "height": 8})


@pytest.mark.parametrize(
    ("values", "match"),
    [({"scale": 0}, "scale: Input should be greater than or equal to 1"),
     ({"loop": 0}, "loop: Input should be greater than or equal to 1"),
     ({"evolve": 0}, "evolve: Input should be greater than or equal to 0.01"),
     ({"contrast": -1}, "contrast: Input should be greater than or equal to 0")],
)
def test_runtime_bounds(reg: Registry, values: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        noise(reg).block.set_runtime_config(values)


def test_pixels_blend_between_the_two_colours(reg: Registry) -> None:
    a, b = np.array([10, 200, 30]), np.array([250, 0, 130])
    n = noise(reg, runtime={"colors": [a.tolist(), b.tolist()], "contrast": 2})
    f = n.tick()
    assert f.shape == (8, 30, 4) and (f[..., 3] == 255).all()
    s = (f[..., :3].astype(float) - a) / (b - a)
    assert np.allclose(s[..., 0], s[..., 1], atol=0.02) and np.allclose(s[..., 0], s[..., 2], atol=0.02)
    assert s.min() >= -0.01 and s.max() <= 1.01 and s.max() - s.min() > 0.3


@pytest.mark.parametrize("evolve", [0.01, 0.2, 1.5])
def test_loops_exactly(reg: Registry, evolve: float) -> None:
    n = noise(reg, runtime={"loop": 3, "evolve": evolve})  # 30 ticks at 10 fps
    first = n.tick().copy()
    middle = [n.tick().copy() for _ in range(29)]
    assert all(not np.array_equal(first, m) for m in middle)
    assert np.array_equal(n.tick(), first)


def test_evolves_rather_than_slides(reg: Registry) -> None:
    """A later frame isn't the first one shifted: the blobs change shape in place."""
    n = noise(reg, spec={"width": 60, "height": 30, "fps": 10}, runtime={"loop": 20, "evolve": 0.5, "scale": 10})
    v0 = n.block.values()
    n.tick(20)  # two seconds: one lattice cell along the time axis
    v1 = n.block.values()
    best = min(np.abs(v1[max(0, dy):30 + min(0, dy), max(0, dx):60 + min(0, dx)]
                      - v0[max(0, -dy):30 + min(0, -dy), max(0, -dx):60 + min(0, -dx)]).mean()
               for dy in range(-8, 9) for dx in range(-8, 9))
    assert best > 0.05


@pytest.mark.parametrize("scale", [6, 12, 24])
def test_smooth_in_space_and_time(reg: Registry, scale: float) -> None:
    n = noise(reg, spec={"width": 120, "height": 40, "fps": 30}, runtime={"scale": scale, "loop": 30})
    v0 = n.block.values()
    n.tick()
    v1 = n.block.values()
    step = max(np.abs(np.diff(v0, axis=1)).max(), np.abs(np.diff(v0, axis=0)).max())
    assert step < 5 / scale
    assert np.abs(v1 - v0).max() < 0.15


def test_seeds_and_reshuffle(reg: Registry) -> None:
    a, b, c = noise(reg, seed=5), noise(reg, seed=5), noise(reg, seed=6)
    fa, fb, fc = a.tick().copy(), b.tick().copy(), c.tick().copy()
    assert np.array_equal(fa, fb) and not np.array_equal(fa, fc)
    before = a.tick().copy()
    a.block.on_trigger("reshuffle")
    a.block._t -= 1  # same place in the loop, new pattern
    assert not np.array_equal(a.tick(), before)


def test_loop_change_keeps_the_place(reg: Registry) -> None:
    n = noise(reg, runtime={"loop": 4})  # 40 ticks
    n.tick(10)
    n.block.set_runtime_config({"loop": 8})
    assert n.block._t == 20 and n.block._steps == 80


def test_evolve_sets_the_depth(reg: Registry) -> None:
    n = noise(reg, runtime={"loop": 30, "evolve": 0.2})
    assert n.block.depth(n.block.runtime) == 6
    n.tick(5)
    n.block.set_runtime_config({"evolve": 1.0})
    assert n.block.depth(n.block.runtime) == 30 and n.block._t == 5
    n.block.set_runtime_config({"evolve": 0.01})
    assert n.block.depth(n.block.runtime) == 2  # never less than 2 cells, so it still changes
    n.tick()


def test_needs_two_colours(reg: Registry) -> None:
    with pytest.raises(ConfigError, match="colors: List should have at least 2 items"):
        noise(reg).block.set_runtime_config({"colors": [[255, 0, 0]]})


def test_many_colours_blend_between_neighbours(reg: Registry) -> None:
    stops = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]], float)
    n = noise(reg, spec={"width": 120, "height": 40, "fps": 10}, runtime={"colors": stops.tolist(), "contrast": 4})
    v = n.block.values()
    rgb = n.tick()[..., :3].astype(float)
    seg = np.minimum(2, (v * 3).astype(int))  # which pair of neighbouring stops
    t = (v * 3 - seg)[..., None]
    want = stops[seg] + t * (stops[seg + 1] - stops[seg])
    assert np.abs(rgb - want).max() <= 1  # rounding only
    assert len({tuple(p) for p in rgb.reshape(-1, 3).astype(int)}) > 50  # blended, not cut


def test_blend_controls_how_quickly_colours_change(reg: Registry) -> None:
    colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
    stops = np.array(colors, float)
    n = noise(reg, spec={"width": 120, "height": 40, "fps": 10}, runtime={"colors": colors, "contrast": 2})
    v = n.block.values()
    smooth = n.tick()[..., :3].astype(float)
    want = np.stack([np.interp(v, [0, 0.5, 1], stops[:, ch]) for ch in range(3)], axis=-1)
    assert np.abs(smooth - want).max() <= 1  # blend 1: a straight blend between stops
    listed = {tuple(c) for c in colors}

    def solid(f: np.ndarray) -> float:  # share of pixels that are exactly a listed colour
        return np.mean([tuple(p) in listed for p in f.reshape(-1, 3).tolist()])

    n.block.set_runtime_config({"blend": 0})
    n.block._t -= 1  # same moment, new blend: applies on the next tick
    hard = n.tick()[..., :3]
    assert solid(hard) == 1 and {tuple(p) for p in hard.reshape(-1, 3).tolist()} == listed
    n.block.set_runtime_config({"blend": 0.2})
    n.block._t -= 1
    quick = n.tick()[..., :3]
    assert solid(quick) > 0.6 > solid(smooth.astype(np.uint8))
    near_a_stop = (np.abs(v * 2 - np.round(v * 2)) < 0.3)  # within 0.3 of a gap of a stop: held solid
    stop = np.round(v * 2).astype(int)
    assert (quick[near_a_stop] == stops[stop[near_a_stop]]).all()


@pytest.mark.parametrize("blend", [-0.1, 1.1])
def test_blend_bounds(reg: Registry, blend: float) -> None:
    with pytest.raises(ConfigError, match="blend: Input should be"):
        noise(reg).block.set_runtime_config({"blend": blend})
