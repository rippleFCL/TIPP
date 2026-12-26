from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import Field

from tipp import (
    Block,
    BaseConfig,
    BlockConfig,
    ConfigError,
    Engine,
    Frame,
    PatchbayError,
    PipelineError,
    PipelinePatchbay,
    Plugin,
    PortRef,
)
from tipp.plugins.outputs.null import NullBlock, NullPlugin
from tipp.plugins.generators.test_pattern import TestPatternBlock as PatternBlock
from tipp.registry import Registry

CONFIG = Path(__file__).parent.parent / "config" / "pipeline.yaml"


def wait_until(cond: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for condition")
        time.sleep(0.01)


def spec(w: int = 8, h: int = 4, fps: float = 200) -> dict[str, Any]:
    return {"width": w, "height": h, "fps": fps}


def one(blocks: dict, *, inputs=None, outputs=None, connections=None, id: str = "p") -> dict:
    """Config for a single pipeline ``id``."""
    pb = {"inputs": inputs or {}, "outputs": outputs or {}, "connections": connections or {}}
    return {"pipelines": [{"id": id, "blocks": blocks, "patchbay": pb}]}


# -- test-only plugins ---------------------------------------------------


class CollectConfig(BaseConfig):
    input: PortRef = Field()


class CollectBlock(Block[CollectConfig]):
    def __init__(self, id: str, config: BlockConfig[CollectConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        self.bind_input(self.config.input)
        self.frames: list[Frame] = []
        self.lock = threading.Lock()

    def on_frame(self, port: str, frame: Frame) -> None:
        with self.lock:
            self.frames.append(frame)


class CollectPlugin(Plugin[BlockConfig[CollectConfig], CollectBlock]):
    Config = BlockConfig[CollectConfig]

    def new(self, id: str, config: BlockConfig[CollectConfig], patchbay: PipelinePatchbay) -> CollectBlock:
        return CollectBlock(id, config, patchbay)


class RecConfig(BaseConfig):
    input: PortRef = "rec.in"


EVENTS: list[str] = []


class RecBlock(Block[RecConfig]):
    def start(self) -> None:
        EVENTS.append("start")

    def stop(self) -> None:
        EVENTS.append("stop")


class RecPlugin(Plugin[BlockConfig[RecConfig], RecBlock]):
    Config = BlockConfig[RecConfig]
    loads = 0

    def load(self) -> None:
        type(self).loads += 1
        EVENTS.append("load")

    def unload(self) -> None:
        EVENTS.append("unload")

    def new(self, id: str, config: BlockConfig[RecConfig], patchbay: PipelinePatchbay) -> RecBlock:
        EVENTS.append("new")
        block = RecBlock(id, config, patchbay)
        block.bind_input(block.config.input)
        return block

    def delete(self, block: RecBlock) -> None:
        EVENTS.append("delete")


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()  # discovers the built-ins via entry points
    r.register("collect", CollectPlugin)
    r.register("rec", RecPlugin)
    EVENTS.clear()
    RecPlugin.loads = 0
    yield r
    r.shutdown()


@pytest.fixture
def build(reg: Registry) -> Iterator[Callable[[dict], Engine]]:
    engines: list[Engine] = []

    def make(data: dict) -> Engine:
        e = Engine.from_dict(data, reg)
        engines.append(e)
        return e

    yield make
    for e in engines:
        e.close()


# A source -> red -> collector inside one pipeline.
LOCAL = one(
    {
        "src": {"plugin": "generators.test_pattern", "config": {"output": "src.out"}},
        "paint": {"plugin": "generators.red", "config": {"input": "paint.in", "output": "paint.out"}},
        "sink": {"plugin": "collect", "config": {"input": "sink.in"}},
    },
    outputs={"src.out": spec(), "paint.out": spec()},
    inputs={"paint.in": spec(), "sink.in": spec()},
    connections={"src.out": "paint.in", "paint.out": "sink.in"},
)


# -- registry ------------------------------------------------------------


def test_builtins_discovered_via_entry_points(reg: Registry) -> None:
    assert {"generators.red", "outputs.null", "generators.test_pattern"} <= set(reg.available())


def test_plugin_is_global_and_loaded_once(reg: Registry) -> None:
    assert reg.get("rec") is reg.get("rec")
    assert RecPlugin.loads == 1
    reg.shutdown()
    assert EVENTS == ["load", "unload"]


# -- lifecycle -----------------------------------------------------------


def test_hook_order(reg: Registry) -> None:
    e = Engine.from_dict(one({"r": {"plugin": "rec"}}, inputs={"rec.in": {}}), reg)
    e.start()
    e.close()
    reg.shutdown()
    assert EVENTS == ["load", "new", "start", "stop", "delete", "unload"]


def test_build_once(build: Callable[[dict], Engine]) -> None:
    e = build(LOCAL)
    e.start()
    with pytest.raises(PipelineError, match="cannot start"):
        e.start()
    with pytest.raises(PatchbayError, match="sealed"):
        e.patchbay.declare_input(("p", "late.in"), e.patchbay.input_spec(("p", "sink.in")))
    e.close()
    with pytest.raises(PipelineError, match="cannot start"):
        e.start()


# -- data flow -----------------------------------------------------------


def test_red_paints_everything(build: Callable[[dict], Engine]) -> None:
    e = build(LOCAL)
    sink = e.block("p", "sink", CollectBlock)
    e.start()
    wait_until(lambda: len(sink.frames) >= 3)
    e.stop()
    for f in sink.frames:
        assert f.data.shape == (4, 8, 4)  # from the output spec
        assert (f.data == [255, 0, 0, 255]).all()


def test_example_config_runs_across_pipelines(reg: Registry) -> None:
    data = yaml.safe_load(CONFIG.read_text())
    data["system"]["webserver"]["port"] = 0  # don't need, or collide on, the real port
    e = Engine.from_dict(data, reg)
    try:
        assert set(e.pipelines) == {"input_pipeline", "transform_pipeline", "draw", "output_pipeline"}
        sink = e.block("output_pipeline", "sink", NullBlock)
        e.start()
        wait_until(lambda: all(n >= 2 for n in sink.count.values()), timeout=3)
        assert set(sink.count) == {"sink.painted", "sink.raw", "sink.slow", "sink.drawn"}
    finally:
        e.close()


def test_fan_out_gives_each_input_a_copy(build: Callable[[dict], Engine]) -> None:
    e = build(
        one(
            {
                "src": {"plugin": "generators.test_pattern", "config": {"output": "src.out"}},
                "s1": {"plugin": "collect", "config": {"input": "s1.in"}},
                "s2": {"plugin": "collect", "config": {"input": "s2.in"}},
            },
            outputs={"src.out": spec()},
            inputs={"s1.in": {}, "s2.in": {}},
            connections={"src.out": ["s1.in", "s2.in"]},
        )
    )
    s1, s2 = e.block("p", "s1", CollectBlock), e.block("p", "s2", CollectBlock)
    e.start()
    wait_until(lambda: len(s1.frames) >= 3 and len(s2.frames) >= 3)
    e.stop()
    by_seq = {f.seq: f for f in s2.frames}
    shared = [f for f in s1.frames if f.seq in by_seq]
    assert shared
    for f in shared:
        assert f.data is not by_seq[f.seq].data
        assert np.array_equal(f.data, by_seq[f.seq].data)


def test_null_plugin_state_is_shared(reg: Registry, build: Callable[[dict], Engine]) -> None:
    e = build(
        {
            "pipelines": [
                {
                    "id": "a",
                    "blocks": {"src": {"plugin": "generators.test_pattern", "config": {"output": "s.out"}}, "n": {"plugin": "outputs.null", "config": {"inputs": "n.in"}}},
                    "patchbay": {"outputs": {"s.out": spec()}, "inputs": {"n.in": {}}, "connections": {"s.out": "n.in"}},
                },
                {"id": "b", "blocks": {"n": {"plugin": "outputs.null", "config": {"inputs": "n.in"}}}, "patchbay": {"inputs": {"n.in": {}}}},
            ],
            "patchbay": {"connections": {"a.s.out": "b.n.in"}},
        }
    )
    a, b = e.block("a", "n", NullBlock), e.block("b", "n", NullBlock)
    e.start()
    wait_until(lambda: a.count["n.in"] >= 5 and b.count["n.in"] >= 5)
    e.stop()
    plugin = reg.get("outputs.null")
    assert isinstance(plugin, NullPlugin)
    assert plugin.total == a.count["n.in"] + b.count["n.in"]


# -- specs ---------------------------------------------------------------


def test_source_takes_size_and_rate_from_spec(build: Callable[[dict], Engine]) -> None:
    e = build(one({"src": {"plugin": "generators.test_pattern", "config": {"output": "src.out"}}}, outputs={"src.out": spec(5, 3, 7)}))
    src = e.block("p", "src", PatternBlock)
    assert (src.width, src.height, src.tick_fps) == (5, 3, 7)


def test_source_needs_full_spec(reg: Registry) -> None:
    data = one({"src": {"plugin": "generators.test_pattern", "config": {"output": "src.out"}}}, outputs={"src.out": {"width": 5}})
    with pytest.raises(ConfigError, match="p/src: output src.out must set width, height and fps"):
        Engine.from_dict(data, reg)


def test_red_refuses_to_resize(reg: Registry) -> None:
    data = one(
        {"paint": {"plugin": "generators.red", "config": {"input": "a.in", "output": "a.out"}}},
        inputs={"a.in": spec(8, 4)},
        outputs={"a.out": spec(9, 4)},
    )
    with pytest.raises(ConfigError, match="width 8 != output a.out width 9"):
        Engine.from_dict(data, reg)


# -- build errors --------------------------------------------------------


def test_unbound_ports_warn(build: Callable[[dict], Engine], caplog: pytest.LogCaptureFixture) -> None:
    build(one({}, inputs={"x.in": {}}, outputs={"y.out": {}}))
    assert "input p.x.in is not bound" in caplog.text
    assert "output p.y.out is not bound" in caplog.text


@pytest.mark.parametrize(
    ("data", "error", "match"),
    [
        (one({}, connections={"x.out": "y.in"}), PatchbayError, r"no output p.x.out; p declares no outputs"),
        (
            one({}, outputs={"x.out": spec(fps=30)}, inputs={"y.in": spec(fps=2)}, connections={"x.out": "y.in"}),
            PatchbayError,
            "specs don't match",
        ),
        (one({"n": {"plugin": "outputs.null", "config": {"inputs": "nope.in"}}}), PatchbayError, "p/n: no input p.nope.in"),
        (
            one({"a": {"plugin": "outputs.null", "config": {"inputs": "x.in"}}, "b": {"plugin": "outputs.null", "config": {"inputs": "x.in"}}}, inputs={"x.in": {}}),
            PatchbayError,
            "p/b: input p.x.in is already bound by p/a",
        ),
        ({"pipelines": [{"id": "a"}, {"id": "a"}]}, PipelineError, r"repeated: \['a'\]"),
        ({"pipelines": [{"id": "a"}], "patchbay": {"connections": {"a.b": "a.c.d"}}}, PipelineError, "pipeline.group.port"),
        ({"pipelines": [{"id": "a.b"}]}, PipelineError, "pipelines.0.id"),
        ({"pipelines": [{"id": "a", "patchbay": {"inputs": {"x.in": {}, "x": {"in": {}}}}}]}, PipelineError, "declared twice"),
        ({"pipelines": [{"id": "a", "patchbay": {"inputs": {"x.in": {"wdth": 1}}}}]}, PipelineError, "wdth"),
        ({"pipelines": [{"id": "a", "blocks": {"n": {"plugin": None}}}]}, PipelineError, "the null sink is plugin: outputs.null"),
    ],
)
def test_build_errors(reg: Registry, data: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        Engine.from_dict(data, reg)


def test_port_declaration_forms(build: Callable[[dict], Engine]) -> None:
    e = build(
        {
            "pipelines": [
                {
                    "id": "p",
                    "patchbay": {
                        "inputs": {"a.in": spec(), "b": {"in": spec(), "other": None}},
                        "connections": [],
                    },
                }
            ]
        }
    )
    assert set(e.patchbay.inputs("p")) == {"a.in", "b.in", "b.other"}


@pytest.mark.parametrize(
    ("plugin", "config", "match"),
    [
        ("generators.red", {"runtime_config": {"colour": [1, 2, 3]}}, r"runtime_config\.colour: Extra inputs"),
        ("generators.red", {"runtime_config": {"color": [300, 0, 0]}}, r"runtime_config\.color\.0: .*less than or equal to 255"),
        ("generators.red", {"config": {"input": "a.in"}}, r"config\.output: Field required"),
        ("generators.red", {}, r"config\.input: Field required"),  # config: left out
        ("generators.red", {"input": "a.in", "color": [1, 2, 3]}, "put input under config:, color under runtime_config:"),
        ("generators.red", {"config": {"input": "a.in", "output": "a.out"}, "extra": 1}, "extra: Extra inputs"),
        ("outputs.null", {"config": {"inputs": "a.in"}, "runtime_config": {}}, "null blocks have no runtime settings"),
        ("outputs.null", {"config": {"inputs": []}}, "inputs: .*at least 1"),
        ("outputs.null", {"config": {"inputs": ["a.in", {"a": "in"}]}}, "unique"),
        ("outputs.null", {"config": {"inputs": "a"}}, "'a' is not a port id like 'group.port'"),
    ],
)
def test_bad_block_config(reg: Registry, plugin: str, config: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        Engine.from_dict(one({"x": {"plugin": plugin, **config}}), reg)


def test_config_is_frozen(build: Callable[[dict], Engine]) -> None:
    paint = build(LOCAL).block("p", "paint")
    with pytest.raises(ValueError, match="frozen"):
        paint.config.input = "x.in"
    with pytest.raises(ValueError, match="frozen"):
        paint.runtime.color = (1, 2, 3)
