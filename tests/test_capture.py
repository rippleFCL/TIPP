from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.maps.capture import CaptureBlock
from tipp.plugins.outputs.null import NullBlock
from tipp.registry import Registry


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


def capture_engine(reg: Registry, outputs: dict, *, size: tuple[int, int] | None = (10, 4), out_specs: dict | None = None) -> Engine:
    w, h = size or (None, None)
    return Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"cut": {"plugin": "maps.capture", "config": {"input": "cut.in", "outputs": outputs}}},
                    "patchbay": {"inputs": {"cut.in": {"width": w, "height": h}}, "outputs": out_specs or {p: {} for p in outputs}},
                }
            ]
        },
        reg,
    )


def image(w: int = 10, h: int = 4) -> np.ndarray:
    data = np.zeros((h, w, 4), np.uint8)
    data[..., 0] = np.arange(w)[None, :]
    data[..., 1] = np.arange(h)[:, None]
    data[..., 3] = np.arange(w * h).reshape(h, w)  # alpha differs per pixel too
    return data


def test_regions(reg: Registry) -> None:
    e = capture_engine(reg, {"a.out": {"x": 0, "y": 0, "width": 4, "height": 2}, "b.out": {"x": 6, "y": 1, "width": 4, "height": 3},
                             "row.out": {"x": 0, "y": 3, "width": 10, "height": 1}})
    cut = e.block("p", "cut", CaptureBlock)
    sent: dict[str, Frame] = {}

    def capture(port: str, frame: Frame) -> None:
        sent[port] = frame

    cut.emit = capture
    src = Frame(image(), timestamp=12.5, seq=7)
    cut.on_frame("cut.in", src)
    assert np.array_equal(sent["a.out"].data, src.data[0:2, 0:4])
    assert np.array_equal(sent["b.out"].data, src.data[1:4, 6:10])  # alpha kept
    assert sent["row.out"].data.shape == (1, 10, 4) and np.array_equal(sent["row.out"].data[0], src.data[3])
    assert all(f.timestamp == 12.5 and f.seq == 7 for f in sent.values())
    sent["a.out"].data[0, 0] = 99  # each output owns its own copy
    assert src.data[0, 0, 0] == 0 and not np.shares_memory(sent["b.out"].data, src.data)
    e.close()


@pytest.mark.parametrize(
    ("outputs", "kwargs", "match"),
    [
        ({"a.out": {"x": 8, "y": 0, "width": 3, "height": 1}}, {}, r"output a.out: region x 8-10, y 0-0 is outside the 10x4 input"),
        ({"a.out": {"x": 0, "y": 3, "width": 1, "height": 2}}, {}, r"region x 0-0, y 3-4 is outside"),
        ({"a.out": {"x": 0, "y": 0, "width": 4, "height": 1}}, {"out_specs": {"a.out": {"width": 5}}}, "output a.out width 5 != its region's width 4"),
        ({"a.out": {"x": 0, "y": 0, "width": 4, "height": 1}}, {"size": None}, "input cut.in must set width and height"),
        ({"a.out": {"x": 0, "y": 0, "w": 4, "height": 1}}, {}, "w: Extra inputs are not permitted"),
        ({}, {}, "at least 1 item"),
    ],
)
def test_config_errors(reg: Registry, outputs: dict, kwargs: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        capture_engine(reg, outputs, **kwargs)


def test_through_an_engine(reg: Registry) -> None:
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {
                        "src": {"plugin": "generators.test_pattern", "config": {"output": "s.out"}},
                        "cut": {"plugin": "maps.capture", "config": {"input": "cut.in", "outputs": {
                            "l.out": {"x": 0, "y": 0, "width": 5, "height": 1}, "r.out": {"x": 5, "y": 0, "width": 5, "height": 1}}}},
                        "sink": {"plugin": "outputs.null", "config": {"inputs": ["k.l", "k.r"]}},
                    },
                    "patchbay": {
                        "outputs": {"s.out": {"width": 10, "height": 1, "fps": 50}, "l.out": {"width": 5, "height": 1}, "r.out": {"width": 5, "height": 1}},
                        "inputs": {"cut.in": {"width": 10, "height": 1}, "k.l": {"width": 5}, "k.r": {"width": 5}},
                        "connections": {"s.out": "cut.in", "l.out": "k.l", "r.out": "k.r"},
                    },
                }
            ]
        },
        reg,
    )
    e.start()
    try:
        time.sleep(0.3)
    finally:
        e.close()
    count = e.block("p", "sink", NullBlock).count
    assert count["k.l"] >= 5 and abs(count["k.l"] - count["k.r"]) <= 1


# -- mask --------------------------------------------------------------------


def masked(reg: Registry, outputs: dict, mask_spec: dict | None = None) -> CaptureBlock:
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"cut": {"plugin": "maps.capture", "config": {"input": "cut.in", "outputs": outputs, "mask": "cut.mask"}}},
                    "patchbay": {"inputs": {"cut.in": {"width": 10, "height": 4}},
                                 "outputs": {**{p: {} for p in outputs}, "cut.mask": mask_spec or {}}},
                }
            ]
        },
        reg,
    )
    _engines.append(e)
    return e.block("p", "cut", CaptureBlock)


_engines: list[Engine] = []


@pytest.fixture(autouse=True)
def _close_engines() -> Iterator[None]:
    yield
    while _engines:
        _engines.pop().close()


def run(cut: CaptureBlock, seq: int = 0) -> dict[str, Frame]:
    sent: dict[str, Frame] = {}
    cut.emit = lambda port, frame: sent.__setitem__(port, frame)
    cut.on_frame("cut.in", Frame(image(), seq=seq))
    return sent


def black(mask: np.ndarray) -> set[tuple[int, int]]:
    on = mask[..., 3] == 255
    assert (mask[..., :3] == 0).all() and ((mask[..., 3] == 0) | on).all()
    ys, xs = np.nonzero(on)
    return set(zip(xs.tolist(), ys.tolist()))


def outline(x: int, y: int, w: int, h: int) -> set[tuple[int, int]]:
    return {(i, j) for i in range(x, x + w) for j in range(y, y + h) if i in (x, x + w - 1) or j in (y, y + h - 1)}


def test_mask_frames_each_region(reg: Registry) -> None:
    cut = masked(reg, {"a.out": {"x": 1, "y": 0, "width": 3, "height": 3}, "b.out": {"x": 6, "y": 1, "width": 4, "height": 3}})
    sent = run(cut, seq=9)
    mask = sent["cut.mask"]
    assert mask.data.shape == (4, 10, 4) and mask.seq == 9
    assert black(mask.data) == outline(1, 0, 3, 3) | outline(6, 1, 4, 3)
    assert (2, 1) not in black(mask.data)  # inside a region: see-through


def test_mask_of_thin_regions_is_solid(reg: Registry) -> None:
    cut = masked(reg, {"col.out": {"x": 0, "y": 0, "width": 1, "height": 4}, "row.out": {"x": 2, "y": 3, "width": 8, "height": 1}})
    assert black(run(cut)["cut.mask"].data) == {(0, y) for y in range(4)} | {(x, 3) for x in range(2, 10)}


def test_mask_must_be_the_input_size(reg: Registry) -> None:
    with pytest.raises(ConfigError, match=r"output cut.mask must be 10x4 \(the input's size\); it is 5x4"):
        masked(reg, {"a.out": {"x": 0, "y": 0, "width": 2, "height": 2}}, {"width": 5, "height": 4})


def test_no_mask_by_default(reg: Registry) -> None:
    e = capture_engine(reg, {"a.out": {"x": 0, "y": 0, "width": 2, "height": 2}})
    _engines.append(e)
    assert set(run(e.block("p", "cut", CaptureBlock))) == {"a.out"}
