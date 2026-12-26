from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tipp import BaseConfig, Block, BlockConfig, ConfigError, Engine, PipelinePatchbay, Plugin
from tipp.block import MAX_PENDING_TRIGGERS
from tipp.plugins.web.control import ControlPlugin
from tipp.registry import Registry


class FlashBlock(Block[BaseConfig]):
    """No ports and no tick: only a trigger ever wakes its thread."""

    triggers = ("flash", "boom")

    def __init__(self, id: str, config: BlockConfig[BaseConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        self.fired: list[tuple[str, str]] = []  # (trigger, thread name)
        self.gate = threading.Event()
        self.gate.set()

    def on_trigger(self, name: str) -> None:
        self.gate.wait(5)
        self.fired.append((name, threading.current_thread().name))
        if name == "boom":
            raise RuntimeError("kaboom")


class FlashPlugin(Plugin[BlockConfig[BaseConfig], FlashBlock]):
    Config = BlockConfig[BaseConfig]

    def new(self, id: str, config: BlockConfig[BaseConfig], patchbay: PipelinePatchbay) -> FlashBlock:
        return FlashBlock(id, config, patchbay)


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    r.register("flash", FlashPlugin)
    yield r
    r.shutdown()


@pytest.fixture
def engine(reg: Registry) -> Iterator[Engine]:
    e = Engine.from_dict({"pipelines": [{"id": "p", "blocks": {"f": {"plugin": "flash"}, "sink": {"plugin": "outputs.null", "config": {"inputs": "s.in"}}},
                                         "patchbay": {"inputs": {"s.in": {}}}}]}, reg)
    yield e
    e.close()


def wait_until(cond: Callable[[], bool], timeout: float = 2) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_triggers_run_on_the_blocks_thread_in_order(engine: Engine) -> None:
    f = engine.block("p", "f", FlashBlock)
    engine.start()
    f.trigger("flash")
    engine.trigger("p", "f", "flash")  # through the engine too
    wait_until(lambda: len(f.fired) == 2)
    assert f.fired == [("flash", "tipp:p/f")] * 2  # woke a block with no inputs and no tick
    assert f.stats.triggers == 2 and f.stats.snapshot()["triggers"] == 2


def test_a_failing_trigger_is_counted_and_the_block_carries_on(engine: Engine) -> None:
    f = engine.block("p", "f", FlashBlock)
    engine.start()
    f.trigger("boom")
    f.trigger("flash")
    wait_until(lambda: len(f.fired) == 2)
    assert [n for n, _ in f.fired] == ["boom", "flash"]
    assert f.stats.state == "running" and f.stats.errors == 1 and f.stats.last_error == "RuntimeError: kaboom"


def test_refused_triggers(engine: Engine) -> None:
    f, sink = engine.block("p", "f", FlashBlock), engine.block("p", "sink")
    with pytest.raises(ConfigError, match="p/f isn't running"):
        f.trigger("flash")
    engine.start()
    with pytest.raises(ConfigError, match="p/f has no trigger 'nope'; it has: flash, boom"):
        f.trigger("nope")
    with pytest.raises(ConfigError, match="p/sink has no trigger 'flash'; it has none"):
        sink.trigger("flash")
    f.gate.clear()  # hold the block's thread inside the first trigger
    f.trigger("flash")
    wait_until(lambda: f.stats.triggers == 1)
    for _ in range(MAX_PENDING_TRIGGERS):
        f.trigger("flash")
    with pytest.raises(ConfigError, match="p/f has too many triggers waiting"):
        f.trigger("flash")
    f.gate.set()
    wait_until(lambda: len(f.fired) == MAX_PENDING_TRIGGERS + 1)
    engine.stop()
    with pytest.raises(ConfigError, match="p/f isn't running"):
        f.trigger("flash")


def test_control_api(engine: Engine) -> None:
    app = FastAPI()
    app.include_router(ControlPlugin(ControlPlugin.validate({})).router(engine), prefix="/control")
    client = TestClient(app)
    assert client.get("/control/blocks/p/f").json()["triggers"] == ["flash", "boom"]
    r = client.post("/control/blocks/p/f/trigger/flash")
    assert (r.status_code, r.json()) == (400, {"detail": "p/f isn't running"})
    engine.start()
    r = client.post("/control/blocks/p/f/trigger/flash")
    assert r.status_code == 202 and r.content == b""
    f = engine.block("p", "f", FlashBlock)
    wait_until(lambda: f.fired == [("flash", "tipp:p/f")])
    assert client.post("/control/blocks/p/f/trigger/nope").json() == {"detail": "p/f has no trigger 'nope'; it has: flash, boom"}
