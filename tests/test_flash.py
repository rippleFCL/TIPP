from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.flash import FlashBlock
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


def flash_engine(reg: Registry, *, spec: dict | None = None, runtime: dict | None = None) -> Engine:
    block: dict[str, object] = {"plugin": "generators.flash", "config": {"output": "f.out"}}
    if runtime is not None:
        block["runtime_config"] = runtime
    e = Engine.from_dict(
        {"pipelines": [{"id": "p", "blocks": {"f": block}, "patchbay": {"outputs": {"f.out": spec or {"width": 4, "height": 2, "fps": 10}}}}]},
        reg,
    )
    _engines.append(e)
    return e


@dataclass
class Rig:
    """A flash block driven by hand (no thread), and the frames it emitted."""

    block: FlashBlock
    sent: list[Frame] = field(default_factory=list)

    def ticks(self, n: int) -> list[bool]:
        """Run ``n`` ticks; whether each frame was lit."""
        lit = []
        for _ in range(n):
            self.block.tick()
            lit.append(bool(self.sent[-1].data[..., 3].any()))
        return lit


def flash(reg: Registry, **runtime: object) -> Rig:
    rig = Rig(flash_engine(reg, runtime=runtime or None).block("p", "f", FlashBlock))
    rig.block.emit = lambda port, frame: rig.sent.append(frame)
    rig.block.start()
    return rig


def test_idle_is_see_through(reg: Registry) -> None:
    r = flash(reg)
    assert r.ticks(5) == [False] * 5
    assert r.sent[-1].data.shape == (2, 4, 4) and (r.sent[-1].data == 0).all()


def test_flashes_count_times_at_rate(reg: Registry) -> None:
    r = flash(reg, rate=2, duty=0.5, count=2, color=[0, 255, 0], fade=0)  # 5 ticks a flash at 10 fps, lit for 2.5
    r.block.on_trigger("flash")
    on, off = [True] * 3, [False] * 2
    assert r.ticks(10) == on + off + on + off
    assert r.sent[0].data[0, 0].tolist() == [0, 255, 0, 255]
    assert r.block.run is None and r.ticks(10) == [False] * 10  # done: clear for good
    assert [f.seq for f in r.sent] == list(range(20))


def alphas(r: Rig, n: int) -> list[int]:
    r.ticks(n)
    return [int(f.data[0, 0, 3]) for f in r.sent[-n:]]


def test_fade_1_swells_up_and_down(reg: Registry) -> None:
    r = Rig(flash_engine(reg, spec={"width": 4, "height": 2, "fps": 20},
                         runtime={"rate": 1, "duty": 1, "count": 1, "color": [10, 20, 30], "fade": 1}).block("p", "f", FlashBlock))
    r.block.emit = lambda port, frame: r.sent.append(frame)
    r.block.start()
    r.block.on_trigger("flash")
    a = alphas(r, 20)
    assert all(x < y for x, y in zip(a[:10], a[1:10])) and all(x > y for x, y in zip(a[10:], a[11:]))
    assert max(a) > 245 and a[0] < 40 and a[-1] < 40
    assert all((f.data[..., :3] == [10, 20, 30]).all() for f in r.sent if f.data[0, 0, 3])  # colour kept, only alpha fades


def test_fade_half_has_a_flat_top(reg: Registry) -> None:
    r = Rig(flash_engine(reg, spec={"width": 4, "height": 2, "fps": 20},
                         runtime={"rate": 1, "duty": 1, "count": 1, "fade": 0.5}).block("p", "f", FlashBlock))
    r.block.emit = lambda port, frame: r.sent.append(frame)
    r.block.start()
    r.block.on_trigger("flash")
    a = alphas(r, 20)
    assert a[5:15] == [255] * 10  # the middle half is fully lit
    assert a[0] < a[2] < a[4] < 255 and a[19] < a[17] < a[15] < 255  # the ends ramp


def test_color_with_alpha(reg: Registry) -> None:
    r = flash(reg, color=[255, 0, 0, 128], fade=0)
    r.block.on_trigger("flash")
    r.ticks(1)
    assert (r.sent[-1].data.reshape(-1, 4) == [255, 0, 0, 128]).all()


def test_stop_and_restart(reg: Registry) -> None:
    r = flash(reg, rate=2, duty=0.5, count=3, fade=0)
    r.block.on_trigger("flash")
    assert r.ticks(4) == [True, True, True, False]
    r.block.on_trigger("stop")
    assert r.ticks(3) == [False] * 3
    r.block.on_trigger("flash")
    assert r.ticks(4) == [True, True, True, False]  # from the start again
    r.block.on_trigger("flash")
    assert r.ticks(1) == [True]  # restarted mid-run


def test_a_run_keeps_its_settings(reg: Registry) -> None:
    r = flash(reg, rate=5, duty=0.5, count=1, fade=0)  # 2 ticks: lit, clear
    r.block.on_trigger("flash")
    r.block.set_runtime_config({"count": 100, "color": [1, 2, 3], "fade": 1})
    assert r.ticks(4) == [True, False, False, False]
    r.block.on_trigger("flash")
    r.ticks(1)
    assert r.sent[-1].data[0, 0].tolist() == [1, 2, 3, 255]  # the next run uses the new settings


@pytest.mark.parametrize(
    ("values", "match"),
    [({"rate": 0}, "rate: Input should be greater than 0"), ({"duty": 0}, "duty: Input should be greater than 0"),
     ({"count": 0}, "count: Input should be greater than or equal to 1"),
     ({"fade": 1.5}, "fade: Input should be less than or equal to 1")],
)
def test_runtime_bounds(reg: Registry, values: dict, match: str) -> None:
    r = flash(reg)
    with pytest.raises(ConfigError, match=match):
        r.block.set_runtime_config(values)


def test_needs_a_full_spec(reg: Registry) -> None:
    with pytest.raises(ConfigError, match="output f.out must set width, height and fps"):
        flash_engine(reg, spec={"width": 4, "height": 1})


def test_runs_in_an_engine(reg: Registry) -> None:
    e = flash_engine(reg, spec={"width": 3, "height": 1, "fps": 100}, runtime={"rate": 10, "count": 1})
    b = e.block("p", "f", FlashBlock)
    seen: list[np.ndarray] = []
    b.emit = lambda port, frame: seen.append(frame.data)
    e.start()
    try:
        b.trigger("flash")
        import time

        time.sleep(0.3)
    finally:
        e.stop()
    lit = [bool(d[..., 3].any()) for d in seen]
    assert any(lit) and not lit[-1]  # flashed, then went clear
