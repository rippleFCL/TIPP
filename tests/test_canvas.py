from __future__ import annotations

import socket
import time
import urllib.request
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.canvas import CanvasBlock, CanvasError
from tipp.plugins.web.canvas import CanvasWebPlugin
from tipp.plugins.system.webserver import WebserverPlugin
from tipp.registry import Registry

W, H = 4, 3


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


def canvas_engine(reg: Registry, *, spec: dict | None = None, system: dict | None = None, background: list | None = None) -> Engine:
    config: dict = {"output": "c.out"}
    if background is not None:
        config["background"] = background
    return Engine.from_dict(
        {
            "system": system or {},
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {
                        "board": {"plugin": "generators.canvas", "config": config},
                        "sink": {"plugin": "outputs.null", "config": {"inputs": "s.in"}},
                    },
                    "patchbay": {
                        "outputs": {"c.out": spec or {"width": W, "height": H, "fps": 50}},
                        "inputs": {"s.in": {}},
                        "connections": {"c.out": "s.in"},
                    },
                }
            ],
        },
        reg,
    )


@pytest.fixture
def board(reg: Registry) -> Iterator[CanvasBlock]:
    e = canvas_engine(reg, background=[1, 2, 3])
    yield e.block("p", "board", CanvasBlock)
    e.close()


# -- the block -----------------------------------------------------------


def test_needs_a_full_spec(reg: Registry) -> None:
    with pytest.raises(ConfigError, match=r"p/board: output c.out must set width, height and fps .*\(has 4xany@anyfps\)"):
        canvas_engine(reg, spec={"width": 4})


def test_starts_as_background(board: CanvasBlock) -> None:
    f = board.frame()
    assert f.shape == (H, W, 4) and f.dtype == np.uint8
    assert (f == [1, 2, 3, 255]).all()  # an [r, g, b] background is opaque
    assert board.tick_fps == 50


def test_default_background_is_transparent(reg: Registry) -> None:
    e = canvas_engine(reg)
    assert (e.block("p", "board", CanvasBlock).frame() == 0).all()
    e.close()
    e = canvas_engine(reg, background=[9, 8, 7, 100])
    assert (e.block("p", "board", CanvasBlock).frame() == [9, 8, 7, 100]).all()
    e.close()


def test_set_frame(board: CanvasBlock) -> None:
    data = np.arange(H * W * 4, dtype=np.uint8).reshape(H, W, 4)
    board.set_frame(data)
    assert (board.frame() == data).all()
    board.set_frame(data.tolist())  # nested lists work too
    data[0, 0] = [9, 9, 9, 9]
    assert (board.frame()[0, 0] == [0, 1, 2, 3]).all()  # the canvas kept its own copy
    board.set_frame(np.full((H, W, 3), 7, np.uint8))  # rgb: made opaque
    assert (board.frame() == [7, 7, 7, 255]).all()


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (np.zeros((H, W - 1, 4), np.uint8), r"frame must be 3x4x4 \(rows x columns x rgba\) or 3x4x3, got 3x3x4"),
        (np.zeros((H, W, 2), np.uint8), r"got 3x4x2"),
        (np.zeros((H, W, 3)) + 0.5, "frame values must be integers 0-255, got float64"),
        (np.full((H, W, 3), 256), "frame values must be 0-255, got 256..256"),
        ([[1, 2], [3]], "frame isn't a rectangular array"),
        (7, "got a scalar"),
    ],
)
def test_bad_frames_change_nothing(board: CanvasBlock, data: object, match: str) -> None:
    before = board.frame()
    with pytest.raises(CanvasError, match=match):
        board.set_frame(data)
    assert (board.frame() == before).all()


def test_set_pixels_is_all_or_nothing(board: CanvasBlock) -> None:
    assert board.set_pixels([(0, 0, (255, 0, 0)), (3, 2, (0, 255, 0, 128)), (1, 0, (5, 5, 5, 0))]) == 3
    f = board.frame()
    assert f[0, 0].tolist() == [255, 0, 0, 255] and f[2, 3].tolist() == [0, 255, 0, 128]
    assert f[0, 1].tolist() == [5, 5, 5, 0]  # replaced, not blended: alpha 0 erases
    with pytest.raises(CanvasError, match=r"pixel 1 at \(4, 0\) is outside the 4x3 canvas"):
        board.set_pixels([(1, 1, (9, 9, 9)), (4, 0, (9, 9, 9))])
    with pytest.raises(CanvasError, match="colour must be"):
        board.set_pixels([(1, 1, (9, 9, 300))])
    with pytest.raises(CanvasError, match=r"colour must be \[r, g, b\] or \[r, g, b, a\]"):
        board.set_pixels([(1, 1, (9, 9))])
    assert (board.frame() == f).all()
    assert board.set_pixels([]) == 0


def test_fill_is_clipped(board: CanvasBlock) -> None:
    board.fill((10, 20, 30, 40), x=2, y=1, width=10, height=10)
    f = board.frame()
    assert (f[1:, 2:] == [10, 20, 30, 40]).all()
    assert (f[0] == [1, 2, 3, 255]).all() and (f[:, :2] == [1, 2, 3, 255]).all()
    board.fill((5, 5, 5), x=-2, y=-2, width=3, height=3)  # off the top-left corner
    assert (board.frame()[0, 0] == [5, 5, 5, 255]).all() and (board.frame()[1, 1] == [1, 2, 3, 255]).all()
    board.fill((7, 7, 7))
    assert (board.frame() == [7, 7, 7, 255]).all()
    with pytest.raises(CanvasError, match="can't be negative"):
        board.fill((0, 0, 0), width=-1)
    board.clear()
    assert (board.frame() == [1, 2, 3, 255]).all()


def test_tick_emits_a_copy(board: CanvasBlock) -> None:
    sent: list[Frame] = []

    def capture(port: str, frame: Frame) -> None:
        sent.append(frame)

    board.emit = capture
    board.tick()
    board.fill((9, 9, 9))
    board.tick()
    assert (sent[0].data == [1, 2, 3, 255]).all() and (sent[1].data == [9, 9, 9, 255]).all()
    assert [f.seq for f in sent] == [0, 1]


# -- the API -------------------------------------------------------------


@pytest.fixture
def api(reg: Registry) -> Iterator[tuple[TestClient, CanvasBlock]]:
    e = canvas_engine(reg)
    app = FastAPI()
    app.include_router(CanvasWebPlugin(CanvasWebPlugin.validate({})).router(e), prefix="/canvas")
    with TestClient(app) as client:
        yield client, e.block("p", "board", CanvasBlock)
    e.close()


URL = "/canvas/canvases/p/board"


def test_api_lists_canvases(api: tuple[TestClient, CanvasBlock]) -> None:
    client, _ = api
    assert client.get("/canvas/canvases").json() == {"p/board": {"width": W, "height": H, "fps": 50}}


def test_api_raw_frames(api: tuple[TestClient, CanvasBlock]) -> None:
    client, board = api
    raw = bytes(range(W * H * 4))
    r = client.put(f"{URL}/frame", content=raw, headers={"content-type": "application/octet-stream"})
    assert r.status_code == 204
    assert board.frame().tobytes() == raw
    r = client.get(f"{URL}/frame.rgba")
    assert r.headers["content-type"] == "application/octet-stream" and r.content == raw
    rgb = client.get(f"{URL}/frame.rgb").content  # shown against black
    assert len(rgb) == W * H * 3 and rgb[3:6] == bytes(round(v * 7 / 255) for v in (4, 5, 6))
    rows = client.get(f"{URL}/frame").json()
    assert rows["width"] == W and rows["height"] == H and rows["rows"][0][1] == [4, 5, 6, 7]
    raw3 = bytes(range(W * H * 3))  # rgb bodies are made opaque
    assert client.put(f"{URL}/frame", content=raw3, headers={"content-type": "application/octet-stream"}).status_code == 204
    assert board.frame()[0, 1].tolist() == [3, 4, 5, 255]
    assert client.get(f"{URL}/frame.rgb").content == raw3


def test_api_json_frames_pixels_fill_clear(api: tuple[TestClient, CanvasBlock]) -> None:
    client, board = api
    rows = [[[x, y, 7] for x in range(W)] for y in range(H)]
    assert client.put(f"{URL}/frame", json={"rows": rows}).status_code == 204
    assert board.frame()[..., :3].tolist() == rows and (board.frame()[..., 3] == 255).all()
    r = client.patch(f"{URL}/pixels", json={"pixels": [{"x": 1, "y": 2, "color": [255, 255, 0, 64]}]})
    assert r.status_code == 204 and board.frame()[2, 1].tolist() == [255, 255, 0, 64]
    assert client.post(f"{URL}/fill", json={"color": [0, 0, 9], "x": 2}).status_code == 204
    assert (board.frame()[:, 2:] == [0, 0, 9, 255]).all() and board.frame()[0, 0].tolist() == [0, 0, 7, 255]
    assert client.post(f"{URL}/clear").status_code == 204
    assert (board.frame() == 0).all()


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "status", "detail"),
    [
        ("put", URL + "/frame", {"content": b"\x00" * 5, "headers": {"content-type": "application/octet-stream"}}, 400,
         "raw frame must be 48 bytes (4x3x4) or 36 (4x3x3), got 5"),
        ("put", URL + "/frame", {"json": {"rows": [[[1, 2, 3]]]}}, 400,
         "frame must be 3x4x4 (rows x columns x rgba) or 3x4x3, got 1x1x3"),
        ("put", URL + "/frame", {"json": {"pixels": []}}, 400, 'JSON body must be {"rows": [[[r, g, b, a], ...], ...]}'),
        ("patch", URL + "/pixels", {"json": {"pixels": [{"x": 9, "y": 0, "color": [1, 1, 1]}]}}, 400,
         "pixel 0 at (9, 0) is outside the 4x3 canvas"),
        ("post", "/canvas/canvases/p/sink/clear", {}, 404, "p/sink is not a canvas"),
        ("get", "/canvas/canvases/p/nope/frame", {}, 404, "no block p/nope"),
    ],
)
def test_api_errors(api: tuple[TestClient, CanvasBlock], method: str, path: str, kwargs: dict, status: int, detail: str) -> None:
    client, board = api
    before = board.frame()
    r = getattr(client, method)(path, **kwargs)
    assert (r.status_code, r.json()) == (status, {"detail": detail})
    assert (board.frame() == before).all()


def test_api_validates_colours(api: tuple[TestClient, CanvasBlock]) -> None:
    client, _ = api
    r = client.patch(f"{URL}/pixels", json={"pixels": [{"x": 0, "y": 0, "color": [1, 2, 256]}]})
    assert r.status_code == 422
    assert client.post(f"{URL}/fill", json={"color": [1, 2]}).status_code == 422
    assert client.post(f"{URL}/fill", json={"color": [1, 2, 3, 4, 5]}).status_code == 422


# -- end to end ----------------------------------------------------------


def test_drawing_reaches_wled(reg: Registry) -> None:
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2)
    e = Engine.from_dict(
        {
            "system": {"webserver": {"port": 0, "plugins": {"canvas": {}}}},
            "pipelines": [
                {
                    "id": "paint",
                    "blocks": {"board": {"plugin": "generators.canvas", "config": {"output": "b.out"}}},
                    "patchbay": {"outputs": {"b.out": {"width": 5, "height": 1, "fps": 100}}},
                },
                {
                    "id": "leds",
                    "blocks": {"strip": {"plugin": "outputs.wled", "config": {"input": "s.in"},
                                         "runtime_config": {"host": "127.0.0.1", "port": rx.getsockname()[1]}}},
                    "patchbay": {"inputs": {"s.in": {"height": 1}}},
                },
            ],
            "patchbay": {"connections": {"paint.b.out": "leds.s.in"}},
        },
        reg,
    )
    e.start()
    try:
        ws = e.system["webserver"]
        assert isinstance(ws, WebserverPlugin)
        frame = bytes([10, 0, 0, 0, 20, 0, 0, 0, 30, 40, 40, 40, 50, 50, 50])
        req = urllib.request.Request(
            f"http://127.0.0.1:{ws.port}/canvas/canvases/paint/board/frame",
            data=frame, method="PUT", headers={"content-type": "application/octet-stream"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 204
        deadline = time.monotonic() + 2
        while (packet := rx.recv(4096))[4:] != frame:
            assert time.monotonic() < deadline, f"never received the drawn frame; last {packet[4:]!r}"
        assert packet[:4] == bytes([4, 2, 0, 0])
    finally:
        e.close()
        rx.close()
