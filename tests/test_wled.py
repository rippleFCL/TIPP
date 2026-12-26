from __future__ import annotations

import re
import socket
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.rainbow import RainbowBlock, hue_to_rgb
from tipp.plugins.outputs.wled import MAX_LEDS, WledBlock, dnrgb_packets
from tipp.registry import Registry

WLED_CONFIG = Path(__file__).parent.parent / "config" / "wled.yaml"


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


@pytest.fixture
def fake_wled() -> Iterator[socket.socket]:
    """A UDP socket standing in for a WLED controller."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(2)
    yield s
    s.close()


def config(leds: int, port: int, *, fps: float = 100, wled_input: dict | None = None, **wled) -> dict:
    return {
        "pipelines": [
            {
                "id": "fx",
                "blocks": {"rainbow": {"plugin": "generators.rainbow", "config": {"output": "r.out"}, "runtime_config": {"speed": 0}}},
                "patchbay": {"outputs": {"r.out": {"width": leds, "height": 1, "fps": fps}}},
            },
            {
                "id": "leds",
                "blocks": {"strip": {"plugin": "outputs.wled", "config": {"input": "s.in"}, "runtime_config": {"host": "127.0.0.1", "port": port, **wled}}},
                "patchbay": {"inputs": {"s.in": wled_input if wled_input is not None else {"height": 1}}},
            },
        ],
        "patchbay": {"connections": {"fx.r.out": "leds.s.in"}},
    }


# -- packets -------------------------------------------------------------


def test_dnrgb_packets_split_and_index() -> None:
    row = np.arange(600 * 3, dtype=np.uint32).reshape(600, 3).astype(np.uint8)
    p1, p2 = dnrgb_packets(row, start=10, timeout=5)
    assert p1[:4] == bytes([4, 5, 0, 10]) and len(p1) == 4 + MAX_LEDS * 3
    idx = 10 + MAX_LEDS
    assert p2[:4] == bytes([4, 5, idx >> 8, idx & 0xFF]) and len(p2) == 4 + (600 - MAX_LEDS) * 3
    assert p2[4:7] == row[MAX_LEDS].tobytes()


# -- end to end ----------------------------------------------------------


def test_rainbow_reaches_wled(reg: Registry, fake_wled: socket.socket) -> None:
    port = fake_wled.getsockname()[1]
    e = Engine.from_dict(config(6, port, start=3, timeout=7), reg)
    try:
        e.start()
        packet, _ = fake_wled.recvfrom(4096)
    finally:
        e.close()
    assert packet[:4] == bytes([4, 7, 0, 3])
    leds = np.frombuffer(packet[4:], np.uint8).reshape(-1, 3)
    # speed 0, 6 LEDs, one rainbow: red, yellow, green, cyan, blue, magenta
    assert leds.tolist() == [[255, 0, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255], [0, 0, 255], [255, 0, 255]]


def test_wled_counts_and_survives_send_errors(reg: Registry, caplog: pytest.LogCaptureFixture) -> None:
    e = Engine.from_dict(config(4, 9, host="host.invalid"), reg)  # unresolvable: every send fails
    strip = e.block("leds", "strip", WledBlock)
    e.start()
    time.sleep(0.2)
    e.close()
    assert strip.frames == 0
    assert caplog.text.count("can't send to host.invalid") == 1  # logged once, not per frame


# -- spec checks ---------------------------------------------------------


@pytest.mark.parametrize(
    ("wled_input", "match"),
    [({}, "must have height 1.*any height"), ({"height": 3}, "must have height 1.*height 3")],
)
def test_wled_requires_one_row(reg: Registry, wled_input: dict, match: str) -> None:
    data = config(6, 1, wled_input=wled_input)
    data["patchbay"]["connections"] = {}
    with pytest.raises(ConfigError, match=match):
        Engine.from_dict(data, reg)


def test_wled_accepts_any_width_and_fps(reg: Registry) -> None:
    Engine.from_dict(config(144, 1, fps=60), reg).close()
    Engine.from_dict(config(8, 1, fps=1), reg).close()


def test_rainbow_needs_full_spec(reg: Registry) -> None:
    data = {
        "pipelines": [
            {"id": "fx", "blocks": {"r": {"plugin": "generators.rainbow", "config": {"output": "r.out"}}}, "patchbay": {"outputs": {"r.out": {"width": 5}}}}
        ]
    }
    with pytest.raises(ConfigError, match="must set width, height and fps"):
        Engine.from_dict(data, reg)


def test_rainbow_frames(reg: Registry) -> None:
    data = config(10, 1)
    data["pipelines"][0]["patchbay"]["outputs"]["r.out"]["height"] = 2  # rainbow itself does any height
    data["pipelines"][0]["blocks"]["rainbow"]["runtime_config"]["brightness"] = 0.5
    data["patchbay"]["connections"] = {}
    data["pipelines"].pop()
    e = Engine.from_dict(data, reg)
    r = e.block("fx", "rainbow", RainbowBlock)
    got: list[Frame] = []

    def capture(port: str, frame: Frame) -> None:  # instead of sending
        got.append(frame)

    r.emit = capture
    r.start()
    r.tick()
    e.close()
    assert got[0].data.shape == (2, 10, 4) and got[0].rgb.max() == 128 and (got[0].alpha == 255).all()
    assert (got[0].data[0] == got[0].data[1]).all()


def test_hue_to_rgb_wraps() -> None:
    assert np.allclose(hue_to_rgb(np.array([0.0, 1.0, -1.0])), [[1, 0, 0]] * 3)


# -- example config + env ------------------------------------------------


def test_example_wled_config(reg: Registry, fake_wled: socket.socket, tmp_path: Path) -> None:
    """config/wled.yaml as shipped, but pointed at the fake WLED instead of the real one."""
    text = WLED_CONFIG.read_text()
    m = re.search(r"rainbow\.out: \{width: (\d+)", text)
    assert m, "config/wled.yaml should declare rainbow.out with a width"
    leds = int(m.group(1))
    text = re.sub(r"(\n\s+)host: .*", r"\1host: 127.0.0.1", text)
    text = text.replace("# port: 21324", f"port: {fake_wled.getsockname()[1]}")
    text = text.replace("    port: 8080", "    port: 0")  # the webserver: any free port
    tmp = tmp_path / "wled.yaml"
    tmp.write_text(text)
    e = Engine.from_yaml(tmp, reg)
    try:
        e.start()
        packet, _ = fake_wled.recvfrom(4096)
    finally:
        e.close()
    assert len(packet) == 4 + leds * 3
    assert max(packet[4:]) == round(255 * 0.6)
