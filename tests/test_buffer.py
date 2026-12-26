from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.mixers.buffer import BufferBlock
from tipp.plugins.outputs.debug import DebugBlock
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


def buffer(reg: Registry, keepalive: float | None = None, out: dict | None = None) -> tuple[BufferBlock, list[Frame]]:
    """A buffer block driven by hand, and the frames it sent."""
    block: dict = {"plugin": "mixers.buffer", "config": {"input": "b.in", "output": "b.out"}}
    if keepalive is not None:
        block["runtime_config"] = {"keepalive": keepalive}
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"b": block},
                    "patchbay": {"inputs": {"b.in": {"width": 3, "height": 1}}, "outputs": {"b.out": out or {}}},
                }
            ]
        },
        reg,
    )
    _engines.append(e)
    b = e.block("p", "b", BufferBlock)
    sent: list[Frame] = []
    b.emit = lambda port, frame: sent.append(frame)
    b.start()
    return b, sent


def row(*values: int) -> np.ndarray:
    data = np.zeros((1, 3, 4), np.uint8)
    data[0, :, 0] = values
    data[..., 3] = 255
    return data


def test_only_changes_pass(reg: Registry) -> None:
    b, sent = buffer(reg)
    first = Frame(row(1, 2, 3), seq=1)
    b.on_frame("b.in", first)
    b.on_frame("b.in", Frame(row(1, 2, 3), seq=2))  # equal values, new array: dropped
    changed = Frame(row(1, 2, 4), seq=3)
    b.on_frame("b.in", changed)
    alpha = row(1, 2, 4)
    alpha[0, 0, 3] = 0
    b.on_frame("b.in", Frame(alpha, seq=4))  # alpha counts too
    assert [f.seq for f in sent] == [1, 3, 4] and sent[0] is first and sent[1] is changed  # passed on as is
    assert (b.sent, b.dropped) == (3, 1)


def test_no_keepalive_by_default(reg: Registry) -> None:
    b, sent = buffer(reg)
    b.on_frame("b.in", Frame(row(1, 1, 1)))
    time.sleep(0.02)
    b.tick()
    assert len(sent) == 1


def test_keepalive_resends_the_last_frame(reg: Registry) -> None:
    b, sent = buffer(reg, keepalive=0.05)
    b.tick()
    assert sent == []  # nothing to resend yet
    f = Frame(row(5, 5, 5))
    b.on_frame("b.in", f)
    b.tick()
    assert len(sent) == 1  # too soon
    time.sleep(0.06)
    b.tick()
    b.tick()
    assert len(sent) == 2 and sent[1] is f  # once, then the timer starts again


def test_start_forgets_the_last_frame(reg: Registry) -> None:
    b, sent = buffer(reg)
    b.on_frame("b.in", Frame(row(1, 2, 3)))
    b.start()
    b.on_frame("b.in", Frame(row(1, 2, 3)))
    assert len(sent) == 2


def test_output_must_match_the_input(reg: Registry) -> None:
    with pytest.raises(ConfigError, match=r"output b.out must be 3x1 like input b.in; it is 4x1"):
        buffer(reg, out={"width": 4, "height": 1})


def test_keepalive_bounds(reg: Registry) -> None:
    b, _ = buffer(reg)
    with pytest.raises(ConfigError, match="keepalive: Input should be greater than or equal to 0"):
        b.set_runtime_config({"keepalive": -1})


def chain(reg: Registry, source: dict, keepalive: float = 0) -> Engine:
    """source -> buffer -> debug, at 50 fps."""
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {
                        "src": source,
                        "buf": {"plugin": "mixers.buffer", "config": {"input": "buf.in", "output": "buf.out"},
                                "runtime_config": {"keepalive": keepalive}},
                        "dbg": {"plugin": "outputs.debug", "config": {"inputs": ["dbg.in"]}},
                    },
                    "patchbay": {
                        "outputs": {"src.out": {"width": 4, "height": 1, "fps": 50}, "buf.out": {}},
                        "inputs": {"buf.in": {}, "dbg.in": {}},
                        "connections": {"src.out": "buf.in", "buf.out": "dbg.in"},
                    },
                }
            ]
        },
        reg,
    )
    _engines.append(e)
    return e


def received(e: Engine, seconds: float) -> int:
    e.start()
    try:
        time.sleep(seconds)
    finally:
        e.stop()
    latest = e.block("p", "dbg", DebugBlock).latest("dbg.in")
    return 0 if latest is None else latest[0]


def test_a_moving_source_passes(reg: Registry) -> None:
    assert received(chain(reg, {"plugin": "generators.rainbow", "config": {"output": "src.out"}}), 0.3) > 5


def test_a_still_source_sends_once(reg: Registry) -> None:
    bar = {"plugin": "generators.bar", "config": {"output": "src.out"}}
    assert received(chain(reg, bar), 0.3) == 1
    assert received(chain(reg, bar, keepalive=0.1), 0.35) in (3, 4)  # once, then about every 0.1 s
