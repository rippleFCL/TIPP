from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tipp import BaseConfig, Block, BlockConfig, Engine, Frame, PipelinePatchbay, Plugin, PortRef, PortSpec
from tipp.patchbay import Patchbay
from tipp.plugins.web.graph import create_router
from tipp.ports import InputPort
from tipp.registry import Registry

CONFIG = Path(__file__).parent.parent / "config" / "pipeline.yaml"


def frame() -> Frame:
    return Frame(np.zeros((1, 1, 3), np.uint8))


# -- input counters --------------------------------------------------------


def test_dropped_counts_queue_overflows() -> None:
    port = InputPort("p", "a.in", PortSpec(), threading.Condition(), maxsize=2)
    for _ in range(2):
        port.put(frame())
    assert port.dropped == 0
    port.put(frame())
    port.put(frame())
    assert (port.received, port.dropped) == (4, 2)
    assert port._pop() is not None and port._pop() is not None and port._pop() is None


def test_latency_is_queue_wait() -> None:
    port = InputPort("p", "a.in", PortSpec(), threading.Condition())
    port.put(frame())
    time.sleep(0.05)
    port._pop()
    assert 45 <= port.latency_ms < 500
    port.put(frame())
    port._pop()  # ~0 ms: the average moves a fifth of the way
    assert 0.7 * 45 <= port.latency_ms < 0.8 * 500
    stats = port.stats()
    assert stats["latency_max_ms"] >= 45 and stats["received"] == 2 and stats["dropped"] == 0
    assert port.stats()["latency_max_ms"] == 0  # reset by reading


# -- link counters ---------------------------------------------------------


def test_links_count_fan_out_and_fan_in() -> None:
    pb = Patchbay()
    for out in ("a.out", "b.out"):
        pb.declare_output(("p", out), PortSpec())
    for inp in ("x.in", "y.in", "z.in"):
        pb.declare_input(("p", inp), PortSpec())
    pb.connect(("p", "a.out"), ("p", "x.in"))  # fan-out: a -> x, y
    pb.connect(("p", "a.out"), ("p", "y.in"))
    pb.connect(("p", "b.out"), ("p", "y.in"))  # fan-in: a, b -> y
    pb.connect(("p", "b.out"), ("p", "z.in"))  # z is never bound
    a, b = pb.bind_output(("p", "a.out"), "p/a"), pb.bind_output(("p", "b.out"), "p/b")
    for inp in ("x.in", "y.in"):
        pb.bind_input(("p", inp), "p/sink", threading.Condition())
    pb.seal()
    for _ in range(3):
        a.send(frame())
    b.send(frame())
    stats = {(s["src"][1], s["dst"][1]): (s["bound"], s["delivered"]) for s in pb.link_stats()}
    assert stats == {
        ("a.out", "x.in"): (True, 3),
        ("a.out", "y.in"): (True, 3),
        ("b.out", "y.in"): (True, 1),
        ("b.out", "z.in"): (False, 0),
    }
    assert set(pb.bound_inputs()) == {("p", "x.in"), ("p", "y.in")}
    assert pb.bound_outputs()[("p", "a.out")][1] == "p/a"


# -- the API ---------------------------------------------------------------


class SlowConfig(BaseConfig):
    input: PortRef


class SlowBlock(Block[SlowConfig]):
    """Takes 50 ms per frame, so a 100 fps input overflows."""

    def __init__(self, id: str, config: BlockConfig[SlowConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        self.bind_input(self.config.input)

    def on_frame(self, port: str, frame: Frame) -> None:
        time.sleep(0.05)


class SlowPlugin(Plugin[BlockConfig[SlowConfig], SlowBlock]):
    Config = BlockConfig[SlowConfig]

    def new(self, id: str, config: BlockConfig[SlowConfig], patchbay: PipelinePatchbay) -> SlowBlock:
        return SlowBlock(id, config, patchbay)


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    r.register("slow", SlowPlugin)
    yield r
    r.shutdown()


def client_for(e: Engine) -> TestClient:
    app = FastAPI()
    app.include_router(create_router(e), prefix="/graph")
    return TestClient(app)


def test_topology_of_the_example_config(reg: Registry) -> None:
    data = yaml.safe_load(CONFIG.read_text())
    data["system"] = {}
    e = Engine.from_dict(data, reg)
    try:
        topo = client_for(e).get("/graph/topology").json()
    finally:
        e.close()
    pipelines = {p["id"]: p for p in topo["pipelines"]}
    assert list(pipelines) == ["input_pipeline", "transform_pipeline", "draw", "output_pipeline"]
    paint = pipelines["transform_pipeline"]["blocks"][0]
    assert paint == {"id": "paint", "plugin": "generators.red", "tick_fps": None, "inputs": {"pattern.in": "10x10@30fps"}, "outputs": {"pattern.out": "10x10@30fps"}}
    assert [(b["id"], b["plugin"]) for b in pipelines["draw"]["blocks"]] == [("glow", "rainbow"), ("board", "canvas"), ("ripple", "wave"), ("mix", "layers")]
    assert all(p["unbound"] == {"inputs": [], "outputs": []} for p in topo["pipelines"])
    assert {"src": "draw.mix.out", "dst": "output_pipeline.sink.drawn", "src_block": "draw/mix",
            "dst_block": "output_pipeline/sink", "spec": "32x8@anyfps", "bound": True} in topo["links"]
    assert {"src": "draw.board.out", "dst": "draw.mix.top", "src_block": "draw/board",
            "dst_block": "draw/mix", "spec": "32x8@anyfps", "bound": True} in topo["links"]
    assert len(topo["links"]) == 8


def test_stats_while_running(reg: Registry) -> None:
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {
                        "src": {"plugin": "generators.test_pattern", "config": {"output": "s.out"}},
                        "slow": {"plugin": "slow", "config": {"input": "slow.in"}},
                    },
                    "patchbay": {
                        "outputs": {"s.out": {"width": 2, "height": 2, "fps": 100}},
                        "inputs": {"slow.in": {}, "nobody.in": {}},
                        "connections": {"s.out": ["slow.in", "nobody.in"]},
                    },
                }
            ]
        },
        reg,
    )
    client = client_for(e)
    e.start()
    try:
        first = client.get("/graph/stats").json()
        time.sleep(0.5)
        second = client.get("/graph/stats").json()
    finally:
        e.close()
    assert second["time"] > first["time"]
    links = {l["dst"]: l["delivered"] for l in second["links"]}
    assert links["p.nobody.in"] == 0
    assert links["p.slow.in"] > {l["dst"]: l["delivered"] for l in first["links"]}["p.slow.in"]
    slow = second["inputs"]["p.slow.in"]
    assert slow["dropped"] > 0 and slow["latency_ms"] > 0  # 100 fps into a 20 fps block
    assert second["outputs"]["p.s.out"]["sent"] >= links["p.slow.in"]
    assert "p.nobody.in" not in second["inputs"]
    topo = client.get("/graph/topology").json()
    assert topo["pipelines"][0]["unbound"] == {"inputs": ["nobody.in"], "outputs": []}
    assert [l["bound"] for l in topo["links"]] == [True, False]


# -- block stats -----------------------------------------------------------


class TickConfig(BaseConfig):
    input: PortRef | None = None
    fail: bool = False
    tick_sleep: float = 0.0


class TickBlock(Block[TickConfig]):
    """Ticks at 50 fps; optionally takes an input, sleeps in tick() or raises on every frame."""

    tick_fps = 50

    def __init__(self, id: str, config: BlockConfig[TickConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        if self.config.input:
            self.bind_input(self.config.input)

    def on_frame(self, port: str, frame: Frame) -> None:
        if self.config.fail:
            raise ValueError("bad frame")
        time.sleep(0.02)

    def tick(self) -> None:
        time.sleep(self.config.tick_sleep)


class TickPlugin(Plugin[BlockConfig[TickConfig], TickBlock]):
    Config = BlockConfig[TickConfig]

    def new(self, id: str, config: BlockConfig[TickConfig], patchbay: PipelinePatchbay) -> TickBlock:
        return TickBlock(id, config, patchbay)


def stats_engine(reg: Registry, block: dict) -> Engine:
    reg.register("tick", TickPlugin)
    return Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {
                        "src": {"plugin": "generators.test_pattern", "config": {"output": "s.out"}},
                        "b": {"plugin": "tick", "config": block},
                    },
                    "patchbay": {
                        "outputs": {"s.out": {"width": 2, "height": 2, "fps": 20}},
                        "inputs": {"b.in": {}},
                        "connections": {"s.out": ["b.in"]},
                    },
                }
            ]
        },
        reg,
    )


def test_block_processing_time_and_state(reg: Registry) -> None:
    e = stats_engine(reg, {"input": "b.in"})
    block = e.pipelines["p"].blocks["b"]
    assert block.stats.snapshot()["state"] == "idle"
    e.start()
    try:
        time.sleep(0.5)
        s = block.stats.snapshot()
    finally:
        e.stop()
        e.close()
    assert s["state"] == "running" and s["uptime_s"] is not None
    assert s["frames"] >= 5 and s["ticks"] >= 10
    assert 15 <= s["proc_max_ms"] < 200 and s["proc_ms"] > 0  # 20 ms frames, ~0 ms ticks
    assert s["busy_s"] >= s["frames"] * 0.015
    assert s["errors"] == 0 and s["last_error"] is None
    assert block.stats.state == "stopped"
    block.stats.snapshot()
    assert block.stats.snapshot()["proc_max_ms"] == 0  # reset by reading


def test_slow_ticks_are_skipped(reg: Registry) -> None:
    e = stats_engine(reg, {"tick_sleep": 0.05})  # 50 ms ticks at 50 fps: 1 in 2.5 fits
    e.start()
    try:
        time.sleep(0.5)
    finally:
        e.close()
    s = e.pipelines["p"].blocks["b"].stats
    assert s.ticks_skipped > s.ticks > 0
    assert 15 <= s.ticks + s.ticks_skipped <= 35  # ~25 periods of 20 ms in 0.5 s


def test_a_failing_block_keeps_running(reg: Registry, caplog: pytest.LogCaptureFixture) -> None:
    e = stats_engine(reg, {"input": "b.in", "fail": True})
    block = e.pipelines["p"].blocks["b"]
    e.start()
    try:
        time.sleep(0.4)
        s = block.stats.snapshot()
    finally:
        e.close()
    assert s["state"] == "running"
    assert s["errors"] == s["frames"] >= 4
    assert s["last_error"] == "ValueError: bad frame"
    assert s["ticks"] >= 10  # the thread is still ticking
    reports = [r for r in caplog.records if "keeps running" in r.getMessage()]
    assert len(reports) == 1 and reports[0].exc_info is not None


def test_stats_api_has_every_block(reg: Registry) -> None:
    data = yaml.safe_load(CONFIG.read_text())
    data["system"] = {}
    e = Engine.from_dict(data, reg)
    try:
        client = client_for(e)
        blocks = client.get("/graph/stats").json()["blocks"]
        topo = client.get("/graph/topology").json()
    finally:
        e.close()
    assert set(blocks) == {"input_pipeline/slow", "input_pipeline/pattern", "transform_pipeline/paint",
                           "draw/glow", "draw/board", "draw/ripple", "draw/mix", "output_pipeline/sink"}
    assert blocks["draw/board"]["state"] == "idle"
    ticks = {b["id"]: b["tick_fps"] for p in topo["pipelines"] for b in p["blocks"]}
    assert ticks == {"slow": 2, "pattern": 30, "paint": None, "glow": 10, "board": 10, "ripple": 10, "mix": 10, "sink": None}
