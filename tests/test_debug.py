from __future__ import annotations

import struct
import time
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.sync.client import connect

from tipp import ConfigError, Engine, Frame
from tipp.plugins.outputs.debug import DebugBlock
from tipp.plugins.web.debug import DebugWebConfig, DebugWebPlugin
from tipp.plugins.outputs.null import NullBlock
from tipp.plugins.system.webserver import WebserverPlugin
from tipp.registry import Registry


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


def engine(reg: Registry, system: dict | None = None) -> Engine:
    """A 4x1 rainbow fanned out to a null sink and a debug block, plus an unfed 3x2 debug input."""
    return Engine.from_dict(
        {
            "system": system or {},
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {
                        "src": {"plugin": "generators.rainbow", "config": {"output": "src.out"}},
                        "sink": {"plugin": "outputs.null", "config": {"inputs": "sink.in"}},
                        "dbg": {"plugin": "outputs.debug", "config": {"inputs": ["dbg.strip", "dbg.idle"]}},
                    },
                    "patchbay": {
                        "outputs": {"src.out": {"width": 4, "height": 1, "fps": 50}},
                        "inputs": {"sink.in": {}, "dbg.strip": {"width": 4, "height": 1}, "dbg.idle": {"width": 3, "height": 2}},
                        "connections": {"src.out": ["sink.in", "dbg.strip"]},
                    },
                }
            ],
        },
        reg,
    )


def client(e: Engine, max_fps: float = 30, origin: str = "top_left") -> TestClient:
    app = FastAPI()
    app.include_router(DebugWebPlugin(DebugWebConfig.model_validate({"max_fps": max_fps, "origin": origin})).router(e), prefix="/debug")
    return TestClient(app)


def decode(msg: bytes | str) -> np.ndarray:
    assert isinstance(msg, bytes)
    w, h = struct.unpack("<HH", msg[:4])
    return np.frombuffer(msg[4:], np.uint8).reshape(h, w, 4)


def test_block_keeps_the_newest_frame(reg: Registry) -> None:
    e = engine(reg)
    dbg = e.block("p", "dbg", DebugBlock)
    assert dbg.latest("dbg.strip") is None
    a, b = np.zeros((1, 4, 4), np.uint8), np.full((1, 4, 4), 7, np.uint8)
    dbg.on_frame("dbg.strip", Frame(a))
    dbg.on_frame("dbg.strip", Frame(b))
    latest = dbg.latest("dbg.strip")
    assert latest is not None
    n, data = latest
    assert n == 2 and data is b and dbg.latest("dbg.idle") is None
    e.close()


def test_fan_out_feeds_both(reg: Registry) -> None:
    e = engine(reg)
    e.start()
    try:
        time.sleep(0.3)
        latest = e.block("p", "dbg", DebugBlock).latest("dbg.strip")
    finally:
        e.close()
    assert latest is not None
    n, data = latest
    sink = e.block("p", "sink", NullBlock).count["sink.in"]
    assert n >= 5 and abs(n - sink) <= 1 and data.shape == (1, 4, 4)


def test_taps(reg: Registry) -> None:
    e = engine(reg)
    assert client(e).get("/debug/taps").json() == {
        "p/dbg": {"dbg.strip": {"spec": "4x1@anyfps"}, "dbg.idle": {"spec": "3x2@anyfps"}}
    }
    e.close()


def test_stream_sends_new_frames_only(reg: Registry) -> None:
    e = engine(reg)
    dbg = e.block("p", "dbg", DebugBlock)
    frame = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    dbg.on_frame("dbg.idle", Frame(frame))
    with client(e).websocket_connect("/debug/taps/p/dbg/dbg.idle/stream?fps=200") as ws:  # over the cap: 30
        assert np.array_equal(decode(ws.receive_bytes()), frame)
        frame2 = frame + 1
        dbg.on_frame("dbg.idle", Frame(frame2))
        t = time.monotonic()
        assert np.array_equal(decode(ws.receive_bytes()), frame2)  # the unchanged frame wasn't resent
        assert time.monotonic() - t < 0.5
    e.close()


@pytest.mark.parametrize(
    ("path", "reason"),
    [("p/nope/x", "no block p/nope"), ("p/sink/sink.in", "is a NullBlock"), ("p/dbg/dbg.zzz", "p/dbg has no input 'dbg.zzz'")],
)
def test_unknown_tap(reg: Registry, path: str, reason: str) -> None:
    e = engine(reg)
    with pytest.raises(WebSocketDisconnect) as err, client(e).websocket_connect(f"/debug/taps/{path}/stream") as ws:
        ws.receive_bytes()
    assert err.value.code == 4404 and reason in err.value.reason
    e.close()


def test_streams_through_the_webserver(reg: Registry) -> None:
    e = engine(reg, {"webserver": {"port": 0, "plugins": {"debug": {"config": {"max_fps": 20}}}}})
    e.start()
    try:
        ws_plugin = e.system["webserver"]
        assert isinstance(ws_plugin, WebserverPlugin)
        with connect(f"ws://127.0.0.1:{ws_plugin.port}/debug/taps/p/dbg/dbg.strip/stream") as ws:
            t = time.monotonic()
            frames = [decode(ws.recv(timeout=2)) for _ in range(6)]
            elapsed = time.monotonic() - t
    finally:
        e.close()
    assert all(f.shape == (1, 4, 4) for f in frames)
    assert elapsed >= 0.2  # 6 frames at most 20/s (50 arrive)


def test_origin_bottom_left_flips_rows(reg: Registry) -> None:
    e = engine(reg)
    frame = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)  # row 0 is y 0
    e.block("p", "dbg", DebugBlock).on_frame("dbg.idle", Frame(frame))
    with client(e, origin="bottom_left").websocket_connect("/debug/taps/p/dbg/dbg.idle/stream") as ws:
        shown = decode(ws.receive_bytes())  # top row of the preview first
    assert np.array_equal(shown[-1], frame[0]) and np.array_equal(shown[0], frame[1])  # y 0 is drawn at the bottom
    assert DebugWebConfig().origin == "bottom_left"
    e.close()


# -- pass-through ------------------------------------------------------------


def through_engine(reg: Registry, outputs: dict, out_specs: dict | None = None) -> Engine:
    """dbg watches dbg.strip (4x1) and repeats it on ``outputs``, each to its own null sink."""
    sinks = {f"s{i}": {"plugin": "outputs.null", "config": {"inputs": f"s{i}.in"}} for i in range(len(outputs))}
    return Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"dbg": {"plugin": "outputs.debug", "config": {"inputs": ["dbg.strip"], "outputs": outputs}}, **sinks},
                    "patchbay": {
                        "inputs": {"dbg.strip": {"width": 4, "height": 1}, **{f"s{i}.in": {} for i in range(len(outputs))}},
                        "outputs": out_specs or {o: {} for o in outputs},
                        "connections": {o: f"s{i}.in" for i, o in enumerate(outputs)},
                    },
                }
            ]
        },
        reg,
    )


def test_outputs_pass_the_input_on(reg: Registry) -> None:
    e = through_engine(reg, {"dbg.out": "dbg.strip", "dbg.strip": "dbg.strip"})  # ids may match: separate namespaces
    try:
        dbg = e.block("p", "dbg", DebugBlock)
        sent: list[tuple[str, Frame]] = []
        dbg.emit = lambda port, frame: sent.append((port, frame))
        f = Frame(np.full((1, 4, 4), 7, np.uint8), seq=5)
        dbg.on_frame("dbg.strip", f)
        assert [p for p, _ in sent] == ["dbg.out", "dbg.strip"]
        assert all(fr is f for _, fr in sent)  # unchanged, seq and all
        latest = dbg.latest("dbg.strip")
        assert latest is not None and latest[1] is f.data
    finally:
        e.close()


def test_outputs_run_end_to_end(reg: Registry) -> None:
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {
                        "src": {"plugin": "generators.rainbow", "config": {"output": "src.out"}},
                        "dbg": {"plugin": "outputs.debug", "config": {"inputs": ["dbg.in"], "outputs": {"dbg.out": "dbg.in"}}},
                        "after": {"plugin": "outputs.debug", "config": {"inputs": ["after.in"]}},
                    },
                    "patchbay": {
                        "outputs": {"src.out": {"width": 4, "height": 1, "fps": 50}, "dbg.out": {"width": 4, "height": 1}},
                        "inputs": {"dbg.in": {}, "after.in": {}},
                        "connections": {"src.out": "dbg.in", "dbg.out": "after.in"},
                    },
                }
            ]
        },
        reg,
    )
    e.start()
    try:
        deadline = time.monotonic() + 2
        while e.block("p", "after", DebugBlock).latest("after.in") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        latest = e.block("p", "after", DebugBlock).latest("after.in")
        assert latest is not None and latest[1].shape == (1, 4, 4)
    finally:
        e.stop()
        e.close()


def test_no_outputs_emit_nothing(reg: Registry) -> None:
    e = through_engine(reg, {})
    try:
        dbg = e.block("p", "dbg", DebugBlock)
        sent: list[str] = []
        dbg.emit = lambda port, frame: sent.append(port)
        dbg.on_frame("dbg.strip", Frame(np.zeros((1, 4, 4), np.uint8)))
        assert sent == []
    finally:
        e.close()


def test_output_must_repeat_an_input(reg: Registry) -> None:
    with pytest.raises(ConfigError, match="output dbg.out repeats dbg.nope, which is not one of the inputs"):
        through_engine(reg, {"dbg.out": "dbg.nope"})


def test_output_must_match_its_input_size(reg: Registry) -> None:
    with pytest.raises(ConfigError, match=r"output dbg.out must be 4x1 like its input dbg.strip; it is 3x2"):
        through_engine(reg, {"dbg.out": "dbg.strip"}, {"dbg.out": {"width": 3, "height": 2}})
