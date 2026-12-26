from __future__ import annotations

import logging
import socket
import threading
import time
from collections.abc import Iterator

import numpy as np
import pytest
from pydantic import Field

from tipp import (
    Block,
    BaseConfig,
    BlockConfig,
    ConfigError,
    Engine,
    Frame,
    PipelinePatchbay,
    Plugin,
    PortRef,
    RuntimeConfig,
)
from tipp.plugins.generators.rainbow import RainbowBlock
from tipp.plugins.generators.red import RedBlock
from tipp.plugins.outputs.wled import WledBlock
from tipp.registry import Registry


ENGINES: list[Engine] = []


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    r.register("probe", ProbePlugin)
    yield r
    while ENGINES:
        ENGINES.pop().close()
    r.shutdown()


# A block whose runtime hook records calls and can refuse values.
class ProbeRuntime(RuntimeConfig):
    level: int = Field(1, ge=0, le=10)
    label: str = "a"


class ProbeConfig(BaseConfig):
    input: PortRef = "p.in"


class ProbeBlock(Block[ProbeConfig, ProbeRuntime]):
    Runtime = ProbeRuntime

    def __init__(self, id: str, config: BlockConfig[ProbeConfig, ProbeRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        self.bind_input(self.config.input)
        self.calls: list[tuple[ProbeRuntime, ProbeRuntime]] = []

    def on_runtime_config(self, new: ProbeRuntime, old: ProbeRuntime) -> None:
        if new.label == "forbidden":
            raise ConfigError("label 'forbidden' is not allowed")
        self.calls.append((new, old))


class ProbePlugin(Plugin[BlockConfig[ProbeConfig, ProbeRuntime], ProbeBlock]):
    Config = BlockConfig[ProbeConfig, ProbeRuntime]

    def new(self, id: str, config: BlockConfig[ProbeConfig, ProbeRuntime], patchbay: PipelinePatchbay) -> ProbeBlock:
        return ProbeBlock(id, config, patchbay)


def probe_engine(reg: Registry, **runtime) -> Engine:
    block = {"plugin": "probe", "runtime_config": runtime} if runtime else {"plugin": "probe"}
    data = {"pipelines": [{"id": "p", "blocks": {"b": block}, "patchbay": {"inputs": {"p.in": {}}}}]}
    e = Engine.from_dict(data, reg)
    ENGINES.append(e)
    return e


# -- the base mechanism --------------------------------------------------


def test_starts_from_runtime_config(reg: Registry) -> None:
    b = probe_engine(reg, level=4).block("p", "b", ProbeBlock)
    assert b.runtime == b.default_runtime == ProbeRuntime(level=4, label="a")


def test_starts_from_model_defaults(reg: Registry) -> None:
    b = probe_engine(reg).block("p", "b", ProbeBlock)
    assert b.runtime == b.default_runtime == ProbeRuntime()


def test_reset_goes_back_to_runtime_config(reg: Registry) -> None:
    e = probe_engine(reg, level=4)
    b = e.block("p", "b", ProbeBlock)
    b.set_runtime_config({"level": 9})
    b.set_runtime_config({"label": "z"})
    changed = b.runtime
    assert e.reset_runtime_config("p", "b") is b.default_runtime
    assert b.runtime == ProbeRuntime(level=4, label="a")
    assert b.calls[-1] == (b.default_runtime, changed)  # the block sees a reset like any change


def test_reset_can_be_refused(reg: Registry) -> None:
    # starting values don't go through on_runtime_config, so a block can start on a label it would refuse
    b = probe_engine(reg, label="forbidden").block("p", "b", ProbeBlock)
    b.set_runtime_config({"label": "ok"})
    with pytest.raises(ConfigError, match="p/b runtime: label 'forbidden' is not allowed"):
        b.reset_runtime_config()
    assert b.runtime.label == "ok"


def test_wled_needs_a_host(reg: Registry) -> None:
    data = {
        "pipelines": [
            {"id": "p", "blocks": {"w": {"plugin": "outputs.wled", "config": {"input": "w.in"}}}, "patchbay": {"inputs": {"w.in": {"height": 1}}}}
        ]
    }
    with pytest.raises(ConfigError, match="^p/w: runtime_config: host: Field required$"):
        Engine.from_dict(data, reg)


def test_partial_update_merges_and_calls_hook(reg: Registry) -> None:
    e = probe_engine(reg)
    b = e.block("p", "b", ProbeBlock)
    old = b.runtime
    new = e.set_runtime_config("p", "b", {"level": 7})
    assert new == b.runtime == ProbeRuntime(level=7, label="a")
    assert b.calls == [(new, old)]
    assert b.default_runtime.level == 1  # the starting values never change


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"level": 11}, r"p/b runtime: level: .*less than or equal to 10"),
        ({"lvl": 1}, "p/b runtime: lvl: Extra inputs"),
        ({"level": "high"}, "p/b runtime: level"),
        ({"label": "forbidden"}, "p/b runtime: label 'forbidden' is not allowed"),  # refused by the block
    ],
)
def test_bad_values_change_nothing(reg: Registry, values: dict, match: str) -> None:
    b = probe_engine(reg).block("p", "b", ProbeBlock)
    before = b.runtime
    with pytest.raises(ConfigError, match=match):
        b.set_runtime_config(values)
    assert b.runtime is before


def test_block_without_runtime(reg: Registry) -> None:
    data = {"pipelines": [{"id": "p", "blocks": {"n": {"plugin": "outputs.null", "config": {"inputs": "x.in"}}}, "patchbay": {"inputs": {"x.in": {}}}}]}
    e = Engine.from_dict(data, reg)
    ENGINES.append(e)
    with pytest.raises(ConfigError, match="p/n has no runtime settings"):
        e.set_runtime_config("p", "n", {"x": 1})
    with pytest.raises(ConfigError, match="p/n has no runtime settings"):
        e.reset_runtime_config("p", "n")


def test_concurrent_updates_all_apply(reg: Registry) -> None:
    b = probe_engine(reg, level=0).block("p", "b", ProbeBlock)
    labels = [f"t{i}" for i in range(20)]
    threads = [threading.Thread(target=b.set_runtime_config, args=({"label": l},)) for l in labels]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # serialised: each call saw the previous call's result as `old`
    assert len(b.calls) == 20
    for (new, _), (_, old) in zip(b.calls, b.calls[1:]):
        assert old is new


# -- built-in plugins ----------------------------------------------------


def rainbow_engine(reg: Registry, sink: dict | None = None, **rainbow) -> Engine:
    blocks = {
        "rb": {"plugin": "generators.rainbow", "config": {"output": "r.out"}, "runtime_config": rainbow},
        "paint": {"plugin": "generators.red", "config": {"input": "r.in", "output": "p.out"}},
    }
    if sink:
        blocks["sink"] = sink
    return Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": blocks,
                    "patchbay": {
                        "outputs": {"r.out": {"width": 8, "height": 1, "fps": 100}, "p.out": {}},
                        "inputs": {"r.in": {}, "w.in": {"height": 1}},
                        "connections": {"r.out": "r.in", "p.out": "w.in"},
                    },
                }
            ]
        },
        reg,
    )


def test_red_color_changes_while_running(reg: Registry) -> None:
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2)
    sink = {"plugin": "outputs.wled", "config": {"input": "w.in"}, "runtime_config": {"host": "127.0.0.1", "port": rx.getsockname()[1]}}
    e = rainbow_engine(reg, sink)
    try:
        e.start()
        assert rx.recv(4096)[4:7] == bytes([255, 0, 0])
        e.set_runtime_config("p", "paint", {"color": [0, 0, 255]})
        deadline = time.monotonic() + 2
        while rx.recv(4096)[4:7] != bytes([0, 0, 255]):
            assert time.monotonic() < deadline, "new color never arrived"
    finally:
        e.close()
        rx.close()
    assert e.block("p", "paint", RedBlock).runtime.color == (0, 0, 255)


def test_rainbow_speed_change_is_smooth(reg: Registry) -> None:
    e = rainbow_engine(reg, speed=1.0)
    rb = e.block("p", "rb", RainbowBlock)
    frames: list[np.ndarray] = []

    def capture(port: str, frame: Frame) -> None:
        frames.append(frame.rgb[0, 0].astype(int))

    rb.emit = capture
    rb.start()
    for _ in range(10):
        rb.tick()
    phase_before = rb.phase
    rb.set_runtime_config({"speed": 0.0})
    rb.tick()
    rb.tick()
    e.close()
    assert rb.phase == pytest.approx(phase_before)  # stopped where it was: no jump back to t=0 * speed
    assert (frames[-1] == frames[-2]).all()
    rb.set_runtime_config({"brightness": 0.0})
    rb.tick()
    assert frames[-1].max() == 0


def test_wled_host_change(reg: Registry, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"w": {"plugin": "outputs.wled", "config": {"input": "w.in"}, "runtime_config": {"host": "127.0.0.1", "port": 9}}},
                    "patchbay": {"inputs": {"w.in": {"height": 1}}},
                }
            ]
        },
        reg,
    )
    w = e.block("p", "w", WledBlock)
    with pytest.raises(ConfigError, match="p/w runtime: can't resolve host.invalid"):
        w.set_runtime_config({"host": "host.invalid"})
    assert w.address == ("127.0.0.1", 9) and w.runtime.host == "127.0.0.1"

    w.set_runtime_config({"host": "localhost", "port": 1234, "start": 5})
    assert w.address == ("localhost", 1234) and w.runtime.start == 5
    assert "now sending to localhost:1234" in caplog.text
    e.close()
