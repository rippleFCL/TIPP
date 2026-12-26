from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tipp import ConfigError, Engine, Frame
from tipp.plugins.web.control import ControlPlugin
from tipp.plugins.mixers.switch import SwitchBlock, SwitchRuntime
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


def switch_engine(reg: Registry, *, runtime: dict | None = None, inputs: dict | None = None, out: dict | None = None) -> Engine:
    block: dict[str, object] = {"plugin": "mixers.switch", "config": {"inputs": ["sw.a", "sw.b", "sw.c"], "output": "sw.out"}}
    if runtime is not None:
        block["runtime_config"] = runtime
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"sw": block},
                    "patchbay": {"inputs": inputs or {"sw.a": {}, "sw.b": {}, "sw.c": {}},
                                 "outputs": {"sw.out": out or {"width": 2, "height": 1, "fps": 10}}},
                }
            ]
        },
        reg,
    )
    _engines.append(e)
    return e


@dataclass
class Rig:
    block: SwitchBlock
    sent: list[np.ndarray] = field(default_factory=list)

    def feed(self, **frames: list[list[int]]) -> None:
        for port, pixels in frames.items():
            self.block.on_frame(f"sw.{port}", Frame(np.array([pixels], np.uint8)))

    def tick(self, n: int = 1) -> list[list[int]]:
        for _ in range(n):
            self.block.tick()
        return self.sent[-1][0].tolist()


def switch(reg: Registry, **kwargs: dict | None) -> Rig:
    rig = Rig(switch_engine(reg, **kwargs).block("p", "sw", SwitchBlock))

    def capture(port: str, frame: Frame) -> None:
        rig.sent.append(frame.data)

    rig.block.emit = capture
    rig.block.start()
    return rig


RED, BLUE, GREEN = [255, 0, 0, 255], [0, 0, 255, 255], [0, 255, 0, 255]


def test_defaults_to_the_first_input(reg: Registry) -> None:
    s = switch(reg)
    assert s.block.runtime.selected == s.block.default_runtime.selected == "sw.a"
    assert s.tick() == [[0, 0, 0, 0]] * 2  # nothing received yet: see-through
    s.feed(a=[RED, RED], b=[BLUE, BLUE])
    assert s.tick() == [RED, RED]


def test_cut(reg: Registry) -> None:
    s = switch(reg, runtime={"fade": 0})
    s.feed(a=[RED, RED], b=[BLUE, BLUE])
    s.tick()
    s.block.set_runtime_config({"selected": "sw.b"})
    assert s.tick() == [BLUE, BLUE]


def test_crossfade(reg: Registry) -> None:
    s = switch(reg, runtime={"fade": 1, "selected": "sw.a"})  # 10 ticks at 10 fps
    s.feed(a=[RED, [255, 0, 0, 0]], b=[BLUE, BLUE])  # a's second pixel is see-through
    s.tick()
    s.block.set_runtime_config({"selected": "sw.b"})
    frames = [s.tick() for _ in range(10)]
    reds = [f[0][0] for f in frames]
    assert reds == sorted(reds, reverse=True) and 0 < reds[0] < 255  # fading out, step by step
    assert abs(frames[4][0][0] - 128) <= 10 and abs(frames[4][0][2] - 128) <= 10  # about halfway (smoothstep at 0.5)
    assert all(f[1][:3] == [0, 0, 255] for f in frames)  # from see-through: colour is b's all along ...
    assert [f[1][3] for f in frames] == sorted(f[1][3] for f in frames)  # ... fading in
    assert frames[-1] == [BLUE, BLUE] and s.tick() == [BLUE, BLUE]


def test_switching_mid_fade_starts_from_the_target(reg: Registry) -> None:
    s = switch(reg, runtime={"fade": 1})
    s.feed(a=[RED, RED], b=[BLUE, BLUE], c=[GREEN, GREEN])
    s.tick()
    s.block.set_runtime_config({"selected": "sw.b"})
    s.tick(3)
    s.block.set_runtime_config({"selected": "sw.c"})
    f = s.tick()
    assert f[0][0] == 0 and f[0][2] > 0 and f[0][1] > 0  # from blue towards green: no red left
    assert s.tick(9) == [GREEN, GREEN]


def test_selection_is_checked_and_listed(reg: Registry) -> None:
    e = switch_engine(reg)
    s = e.block("p", "sw", SwitchBlock)
    with pytest.raises(ConfigError, match=r"p/sw runtime: selected must be one of: sw.a, sw.b, sw.c \(got 'sw.z'\)"):
        s.set_runtime_config({"selected": "sw.z"})
    with pytest.raises(ConfigError, match="selected must be one of"):
        switch_engine(reg, runtime={"selected": "nope"})
    app = FastAPI()
    app.include_router(ControlPlugin(ControlPlugin.validate({})).router(e), prefix="/control")
    schema = TestClient(app).get("/control/blocks/p/sw").json()["schema"]
    assert schema["properties"]["selected"]["enum"] == ["sw.a", "sw.b", "sw.c"]
    assert "enum" not in SwitchRuntime.model_json_schema()["properties"]["selected"]  # the class schema is untouched


def test_sizes(reg: Registry) -> None:
    with pytest.raises(ConfigError, match=r"input sw.b width 3 != output sw.out width 2; switch doesn't resize"):
        switch_engine(reg, inputs={"sw.a": {}, "sw.b": {"width": 3}, "sw.c": {}})
    with pytest.raises(ConfigError, match="must set width, height and fps"):
        switch_engine(reg, out={"width": 2, "height": 1})
    s = switch(reg)
    with pytest.raises(ValueError, match="frame on sw.a is 3x1, expected 2x1"):
        s.feed(a=[RED, RED, RED])
