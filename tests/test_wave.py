from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.wave import WaveBlock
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


def wave_engine(reg: Registry, *, spec: dict | None = None, runtime: dict | None = None, max_waves: int | None = None) -> Engine:
    config: dict[str, object] = {"output": "w.out"}
    if max_waves is not None:
        config["max_waves"] = max_waves
    block: dict[str, object] = {"plugin": "generators.wave", "config": config}
    if runtime is not None:
        block["runtime_config"] = runtime
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"w": block},
                    "patchbay": {"outputs": {"w.out": spec or {"width": 20, "height": 2, "fps": 10}}},
                }
            ]
        },
        reg,
    )
    _engines.append(e)
    return e


@dataclass
class Rig:
    """A wave block driven by hand (no thread), and the frames it emitted."""

    block: WaveBlock
    sent: list[np.ndarray] = field(default_factory=list)

    def tick(self, n: int = 1) -> np.ndarray:
        for _ in range(n):
            self.block.tick()
        return self.sent[-1]


def wave(reg: Registry, *, spec: dict | None = None, runtime: dict | None = None, max_waves: int | None = None) -> Rig:
    rig = Rig(wave_engine(reg, spec=spec, runtime=runtime, max_waves=max_waves).block("p", "w", WaveBlock))

    def capture(port: str, frame: Frame) -> None:
        rig.sent.append(frame.data)

    rig.block.emit = capture
    rig.block.start()
    return rig


def peak(frame: np.ndarray, axis: int) -> int:
    """Where alpha is highest along an axis (0: columns, 1: rows)."""
    a = frame[..., 3].astype(int)
    return int(np.argmax(a.sum(axis=0) if axis == 0 else a.sum(axis=1)))


def test_needs_a_full_spec(reg: Registry) -> None:
    with pytest.raises(ConfigError, match=r"output w.out must set width, height and fps"):
        wave_engine(reg, spec={"width": 4, "height": 1})


@pytest.mark.parametrize(
    ("values", "match"),
    [({"speed": 0}, "speed: Input should be greater than 0"), ({"width": -1}, "width: Input should be greater than 0"),
     ({"softness": 2}, "softness: Input should be less than or equal to 1"),
     ({"angle": 400}, "angle: Input should be less than or equal to 360"), ({"angle": -1}, "angle: Input should be greater than or equal to 0"),
     ({"direction": "left_to_right"}, "direction: Extra inputs are not permitted")],
)
def test_runtime_bounds(reg: Registry, values: dict, match: str) -> None:
    b = wave(reg)
    with pytest.raises(ConfigError, match=match):
        b.block.set_runtime_config(values)


def test_nothing_spawned_is_see_through(reg: Registry) -> None:
    b = wave(reg)
    assert (b.tick() == 0).all() and b.tick().shape == (2, 20, 4)


def test_a_wave_crosses_and_leaves(reg: Registry) -> None:
    b = wave(reg, runtime={"speed": 20, "width": 4, "front_color": [255, 0, 0], "back_color": [255, 0, 0]})  # 2 px per tick at 10 fps
    b.block.on_trigger("spawn")
    first = b.tick()  # centre at -2: just off-screen, nothing shows yet
    assert first[..., 3].max() == 0
    peaks = []
    for _ in range(8):
        f = b.tick()
        peaks.append(peak(f, 0))
    assert peaks == [0, 2, 4, 6, 8, 10, 12, 14]  # 2 px per tick
    f = b.sent[-1]
    assert f[0, 14].tolist() == [255, 0, 0, 255]  # full colour at the centre ...
    assert f[0, 13, 3] == f[0, 15, 3] == 128  # ... fading out ...
    assert f[0, 12, 3] == f[0, 16, 3] == 0 and (f[:, :12, 3] == 0).all()  # ... see-through elsewhere
    assert (f[0] == f[1]).all()  # the same down the other axis
    b.tick(5)
    assert len(b.block.waves) == 0 and (b.tick() == 0).all()


@pytest.mark.parametrize(
    ("angle", "axis", "start"),
    [(0, 0, 0), (180, 0, 9), (90, 1, 0), (270, 1, 9), (360, 0, 0)],
)
def test_straight_angles(reg: Registry, angle: float, axis: int, start: int) -> None:
    b = wave(reg, spec={"width": 10, "height": 10, "fps": 10}, runtime={"angle": angle, "speed": 10, "width": 2})
    b.block.on_trigger("spawn")
    b.tick()  # centre at -1
    b.tick()  # centre at 0: the first row / column
    assert peak(b.sent[-1], axis) == start
    moved = peak(b.tick(3), axis)
    assert moved == (start + 3 if start == 0 else start - 3)
    f = b.sent[-1][..., 3]
    assert (f == f[:1]).all() if axis == 0 else (f == f[:, :1]).all()  # a straight front: every row (or column) the same


def test_diagonal(reg: Registry) -> None:
    b = wave(reg, spec={"width": 10, "height": 10, "fps": 10}, runtime={"angle": 45, "speed": 5, "width": 3})
    b.block.on_trigger("spawn")
    order = np.full((10, 10), -1)  # the tick each pixel first lit
    for t in range(60):
        a = b.tick()[..., 3]
        order[(a > 0) & (order < 0)] = t
        if not b.block.waves:
            break
    assert (order >= 0).all() and not b.block.waves  # crossed the whole image and left
    assert order[0, 0] == order.min() and order[9, 9] == order.max()  # from the top-left corner to the bottom-right
    assert (order == order.T).all()  # symmetric about the diagonal: the front is at 45°
    assert order[0, 9] == order[9, 0] and order[0, 0] < order[0, 9] < order[9, 9]


def test_any_angle_leaves_after_crossing(reg: Registry) -> None:
    b = wave(reg, spec={"width": 20, "height": 8, "fps": 10}, runtime={"angle": 30, "speed": 10, "width": 4})
    rad = np.deg2rad(30)
    length = 19 * np.cos(rad) + 7 * np.sin(rad)  # top-left corner to bottom-right, along the direction of travel
    b.block.on_trigger("spawn")
    ticks = 0
    while b.block.waves:
        b.tick()
        ticks += 1
    # starts centred at -2, moves 1 px a tick, dropped once its back edge passes the last corner
    assert ticks == int(np.floor(length + 2 + 2)) + 1


def test_geometry_is_cached_per_angle(reg: Registry) -> None:
    b = wave(reg, runtime={"angle": 30})
    b.block.on_trigger("spawn")
    b.block.on_trigger("spawn")
    b.tick(3)
    assert list(b.block._geometry) == [30]
    dist, length = b.block.geometry(0)
    assert dist[0].tolist() == list(range(20)) and length == 19 and (dist[1] == dist[0]).all()


def test_waves_keep_their_settings_and_coexist(reg: Registry) -> None:
    b = wave(reg, runtime={"speed": 20, "width": 2, "front_color": [255, 0, 0], "back_color": [255, 0, 0]})
    b.block.on_trigger("spawn")
    b.tick(4)  # red drawn at -1, 1, 3, 5; now at 7
    b.block.set_runtime_config({"front_color": [0, 0, 255], "back_color": [0, 0, 255], "speed": 10})
    b.block.on_trigger("spawn")
    f = b.tick(2)  # red drawn at 7 then 9 (still 2 px a tick); blue at -1 then 0
    assert len(b.block.waves) == 2
    assert f[0, 9].tolist() == [255, 0, 0, 255]  # red kept its colour and speed
    assert f[0, 0, 2] == 255 and f[0, 0, 3] == 255  # the new wave is blue
    b.block.on_trigger("clear")
    assert len(b.block.waves) == 0 and (b.tick() == 0).all()


def test_max_waves_drops_the_oldest(reg: Registry) -> None:
    b = wave(reg, max_waves=2, runtime={"front_color": [1, 1, 1]})
    for color in ([1, 1, 1], [2, 2, 2], [3, 3, 3]):
        b.block.set_runtime_config({"front_color": color})
        b.block.on_trigger("spawn")
    assert [w.front for w in b.block.waves] == [(2, 2, 2), (3, 3, 3)]


def test_spawn_through_the_engine(reg: Registry) -> None:
    e = wave_engine(reg, spec={"width": 8, "height": 1, "fps": 100}, runtime={"speed": 400})
    b = e.block("p", "w", WaveBlock)
    seen: list[int] = []
    b.emit = lambda port, frame: seen.append(int(frame.data[..., 3].max()))  # type: ignore[method-assign]
    e.start()
    e.trigger("p", "w", "spawn")
    deadline = time.monotonic() + 2
    while not any(seen):
        assert time.monotonic() < deadline, "the wave never showed"
        time.sleep(0.01)
    assert b.stats.triggers == 1


def row_at(reg: Registry, softness: float, width: float) -> list[int]:
    """Alpha along a row, with a straight wave centred on pixel 10."""
    b = wave(reg, spec={"width": 21, "height": 1, "fps": 10}, runtime={"speed": 10, "width": width, "softness": softness})
    b.block.on_trigger("spawn")
    b.block.waves[0].pos = 10
    return b.block.render()[0, :, 3].tolist()


def test_softness_0_is_a_hard_band(reg: Registry) -> None:
    assert row_at(reg, 0, 4) == [0] * 8 + [255] * 5 + [0] * 8  # d <= 2 solid, clear beyond


def test_softness_half_has_a_solid_core(reg: Registry) -> None:
    a = row_at(reg, 0.5, 8)
    assert a[8:13] == [255] * 5  # the core, d <= 2
    assert a[13] == a[7] == 128  # halfway through the fade
    assert a[12:15] == sorted(a[12:15], reverse=True) and a[14] == a[6] == 0  # down to clear at d = 4
    assert a[:6] == a[15:] == [0] * 6


def test_softness_1_is_soft_to_the_centre(reg: Registry) -> None:
    a = row_at(reg, 1, 4)
    assert a[8:13] == [0, 128, 255, 128, 0]


def test_softness_is_kept_per_wave(reg: Registry) -> None:
    b = wave(reg, runtime={"softness": 0.2})
    b.block.on_trigger("spawn")
    b.block.set_runtime_config({"softness": 0.9})
    b.block.on_trigger("spawn")
    assert [w.softness for w in b.block.waves] == [0.2, 0.9]


def test_the_band_blends_front_to_back(reg: Registry) -> None:
    b = wave(reg, runtime={"speed": 20, "width": 8, "softness": 0, "front_color": [255, 0, 0], "back_color": [0, 0, 255]})
    b.block.on_trigger("spawn")
    f = b.tick(7)  # centre at -4 + 6*2 = 8: band from 4 to 12, moving right
    row = f[0]
    band = [x for x in range(20) if row[x, 3] == 255]
    assert band and (row[[x for x in range(20) if x not in band], 3] == 0).all()
    reds, blues = row[band, 0].astype(int), row[band, 2].astype(int)
    assert reds[-1] > 200 and blues[-1] < 55  # the leading (right) edge is red ...
    assert reds[0] < 55 and blues[0] > 200  # ... the trailing (left) edge blue
    assert (np.diff(reds) > 0).all() and (np.diff(blues) < 0).all()  # blended in between
    assert (reds + blues >= 254).all() and (row[band, 1] == 0).all()


def test_same_front_and_back_is_one_colour(reg: Registry) -> None:
    b = wave(reg, runtime={"speed": 20, "width": 6, "front_color": [10, 20, 30], "back_color": [10, 20, 30]})
    b.block.on_trigger("spawn")
    f = b.tick(5)
    shown = f[f[..., 3] > 0]
    assert len(shown) and (shown[:, :3] == [10, 20, 30]).all()


def test_the_old_color_key_is_refused(reg: Registry) -> None:
    b = wave(reg)
    with pytest.raises(Exception, match="color"):
        b.block.set_runtime_config({"color": [255, 0, 0]})
