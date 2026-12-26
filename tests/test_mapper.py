from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.generators.canvas import CanvasBlock
from tipp.plugins.maps.mapper import MapperBlock
from tipp.registry import Registry


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


def mapper_engine(reg: Registry, segments: list[dict], *, size: tuple[int, int] | None = (6, 4),
                  out: dict | None = None, area: float | None = None, marks: dict | None = None) -> Engine:
    block: dict = {"plugin": "maps.mapper", "config": {"input": "img.in", "output": "row.out", "segments": segments}}
    outputs: dict = {"row.out": out or {}}
    if marks is not None:
        block["config"]["marks"] = "row.marks"
        outputs["row.marks"] = marks
    if area is not None:
        block["runtime_config"] = {"area": area}
    w, h = size or (None, None)
    return Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"map": block, "sink": {"plugin": "outputs.null", "config": {"inputs": "s.in"}}},
                    "patchbay": {
                        "inputs": {"img.in": {"width": w, "height": h}, "s.in": {}},
                        "outputs": outputs,
                        "connections": {"row.out": "s.in"},
                    },
                }
            ]
        },
        reg,
    )


_engines: list[Engine] = []


def mapper(reg: Registry, segments: list[dict], *, size: tuple[int, int] | None = (6, 4), area: float | None = None,
           marks: dict | None = None) -> MapperBlock:
    """A built (not started) mapper block; closed after the test."""
    e = mapper_engine(reg, segments, size=size, area=area, marks=marks)
    _engines.append(e)
    return e.block("p", "map", MapperBlock)


@pytest.fixture(autouse=True)
def _close_engines() -> Iterator[None]:
    yield
    while _engines:
        _engines.pop().close()


def run(block: MapperBlock, data: np.ndarray) -> np.ndarray:
    """Feed one image, return the emitted row (N×4)."""
    sent: list[Frame] = []

    def capture(port: str, frame: Frame) -> None:
        sent.append(frame)

    block.emit = capture
    block.on_frame("img.in", Frame(data))
    assert sent[0].data.shape[0] == 1
    return sent[0].data[0]


def run_all(block: MapperBlock, data: np.ndarray, seq: int = 0) -> dict[str, Frame]:
    """Feed one image, return every emitted frame by port."""
    sent: dict[str, Frame] = {}

    def capture(port: str, frame: Frame) -> None:
        sent[port] = frame

    block.emit = capture
    block.on_frame("img.in", Frame(data, seq=seq))
    return sent


def image(w: int = 6, h: int = 4) -> np.ndarray:
    """Each pixel's red = 10x + y, green = 100, opaque."""
    data = np.zeros((h, w, 4), np.uint8)
    data[..., 0] = np.arange(w)[None, :] * 10 + np.arange(h)[:, None]
    data[..., 1] = 100
    data[..., 3] = 255
    return data


# -- layout ----------------------------------------------------------------


def test_layout_positions(reg: Registry) -> None:
    m = mapper(reg, [
        {"from": [0, 0], "to": [5, 0], "pixels": 6},
        {"dark": 2},
        {"from": [5, 2], "to": [0, 2], "pixels": 3},  # reversed, spaced 2.5 apart
        {"from": [1, 3], "pixels": 1},
    ])
    p = m.positions
    assert len(p) == 12
    assert np.allclose(p[:6], [[x, 0] for x in range(6)])
    assert np.isnan(p[6:8]).all()
    assert np.allclose(p[8:11], [[5, 2], [2.5, 2], [0, 2]])
    assert p[11].tolist() == [1, 3]


@pytest.mark.parametrize(
    ("segments", "kwargs", "match"),
    [
        ([{"from": [0, 0], "to": [6, 0], "pixels": 2}], {}, r"segment 0: to \[6.0, 0.0\] is outside the 6x4 input \(x 0-5, y 0-3\)"),
        ([{"dark": 1}, {"from": [0, -1], "pixels": 1}], {}, r"segment 1: from \[0.0, -1.0\] is outside"),
        ([{"from": [0, 0], "to": [5, 0], "pixels": 6}], {"out": {"width": 5}}, "segments make 6 pixels but output row.out has width 5"),
        ([{"from": [0, 0], "pixels": 1}], {"out": {"height": 2}}, "output row.out must have height 1"),
        ([{"from": [0, 0], "pixels": 1}], {"size": None}, "input img.in must set width and height"),
        ([{"from": [0, 0], "pixels": 3}], {}, "a run of 3 pixels needs 'to'"),
        ([{"from": [0, 0], "pixels": 1, "colour": 3}], {}, "colour"),
        ([{"dark": 0}], {}, "greater than or equal to 1"),
        ([], {}, "at least 1 item"),
    ],
)
def test_config_errors(reg: Registry, segments: list[dict], kwargs: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        mapper_engine(reg, segments, **kwargs)


# -- sampling --------------------------------------------------------------


def test_area_0_and_1_take_the_pixel(reg: Registry) -> None:
    for area in (0, 1):
        m = mapper(reg, [{"from": [0, 0], "to": [5, 0], "pixels": 6}, {"from": [2, 1], "pixels": 1}], area=area)
        assert run(m, image())[:, 0].tolist() == [0, 10, 20, 30, 40, 50, 21]  # one pixel each


def footprint_cells(m: MapperBlock) -> list[set[tuple[int, int]]]:
    """The image pixels each output pixel reads."""
    x0, x1, y0, y1 = m._sampling[0]
    return [{(x, y) for x in range(x0[i], x1[i]) for y in range(y0[i], y1[i])} for i in range(len(x0))]


def test_joins_are_read_once(reg: Registry) -> None:
    m = mapper(reg, [
        {"from": [0, 0], "to": [5, 0], "pixels": 5},  # x 0-4: x 5 belongs to the next run
        {"from": [5, 0], "to": [5, 3], "pixels": 4},  # the last run keeps its end
    ])
    cells = footprint_cells(m)
    assert cells == [{(x, 0)} for x in range(5)] + [{(5, y)} for y in range(4)]


def test_fewer_pixels_than_line_split_it_without_gaps(reg: Registry) -> None:
    m = mapper(reg, [{"from": [0, 0], "to": [5, 0], "pixels": 3}, {"from": [5, 1], "to": [0, 1], "pixels": 4}])
    cells = footprint_cells(m)
    assert cells[:3] == [{(0, 0), (1, 0)}, {(2, 0), (3, 0)}, {(4, 0), (5, 0)}]
    assert cells[3:] == [{(5, 1)}, {(4, 1), (3, 1)}, {(2, 1)}, {(1, 1), (0, 1)}]  # reversed, 6 over 4
    row = run(m, image())
    assert row[0, 0] == round((0 + 10) / 2)  # each averages its own stretch


def test_more_pixels_than_line_share(reg: Registry) -> None:
    m = mapper(reg, [{"from": [0, 0], "to": [2, 0], "pixels": 5}])
    cells = footprint_cells(m)
    assert set().union(*cells) == {(0, 0), (1, 0), (2, 0)} and all(len(c) == 1 for c in cells)


def test_a_diagonal_run_follows_its_line(reg: Registry) -> None:
    m = mapper(reg, [{"from": [0, 0], "to": [3, 3], "pixels": 4}])
    assert footprint_cells(m) == [{(i, i)} for i in range(4)]


def test_area_grows_the_stretch(reg: Registry) -> None:
    m = mapper(reg, [{"from": [0, 0], "to": [5, 0], "pixels": 3}], area=3)
    assert footprint_cells(m)[1] == {(x, y) for x in range(1, 5) for y in (0, 1)}  # x 2-3 grown by 1, clipped at y 0


def test_area_averages_a_square_clipped_to_the_image(reg: Registry) -> None:
    m = mapper(reg, [{"from": [2, 1], "pixels": 1}, {"from": [0, 0], "pixels": 1}, {"from": [2.5, 1], "pixels": 1}], area=3)
    row = run(m, image())
    assert row[0].tolist() == [21, 100, 0, 255]  # mean of x 1-3, y 0-2: 10*2 + 1
    assert row[1, 0] == round((0 + 1 + 10 + 11) / 4)  # only x 0-1, y 0-1 are inside
    assert row[2, 0] == round(np.mean([10 * x + y for x in (1, 2, 3, 4) for y in (0, 1, 2)]))  # x 1-4: within 1.5 of 2.5


def test_alpha_weights_the_average(reg: Registry) -> None:
    data = np.zeros((1, 2, 4), np.uint8)
    data[0, 0] = [200, 0, 0, 255]  # next to a fully see-through pixel
    m = mapper(reg, [{"from": [0.5, 0], "pixels": 1}, {"dark": 1}], size=(2, 1), area=2)
    row = run(m, data)
    assert row[0].tolist() == [200, 0, 0, 128]  # colour kept, half as opaque
    assert row[1].tolist() == [0, 0, 0, 255]  # dark: off


def test_runtime_area(reg: Registry) -> None:
    m = mapper(reg, [{"from": [2, 1], "pixels": 1}])
    assert run(m, image())[0, 0] == 21
    m.set_runtime_config({"area": 100})  # the whole image
    assert run(m, image())[0, 0] == round(image()[..., 0].mean())
    with pytest.raises(ConfigError, match="greater than or equal to 0"):
        m.set_runtime_config({"area": -1})


def test_wrong_frame_size(reg: Registry) -> None:
    m = mapper(reg, [{"from": [0, 0], "pixels": 1}])
    with pytest.raises(ValueError, match="frame is 5x4, expected 6x4"):
        run(m, image(5, 4))


def test_fast_enough(reg: Registry) -> None:
    m = mapper(reg, [{"from": [0, y], "to": [99, y], "pixels": 50} for y in range(0, 100, 25)], size=(100, 100), area=4)
    data = np.random.default_rng(0).integers(0, 256, (100, 100, 4), np.uint8)
    run(m, data)
    t0 = time.perf_counter()
    for _ in range(20):
        run(m, data)
    assert (time.perf_counter() - t0) / 20 < 0.02


# -- end to end ------------------------------------------------------------


def test_canvas_through_mapper(reg: Registry) -> None:
    e = Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "wall",
                    "blocks": {
                        "board": {"plugin": "generators.canvas", "config": {"output": "board.out"}},
                        "map": {"plugin": "maps.mapper", "config": {"input": "map.in", "output": "map.out", "segments": [
                            {"from": [0, 0], "to": [3, 0], "pixels": 4},
                            {"from": [3, 1], "to": [0, 1], "pixels": 4},  # zig-zag back
                        ]}},
                    },
                    "patchbay": {
                        "outputs": {"board.out": {"width": 4, "height": 2, "fps": 50}, "map.out": {"width": 8, "height": 1}},
                        "inputs": {"map.in": {"width": 4, "height": 2}},
                        "connections": {"board.out": "map.in"},
                    },
                }
            ]
        },
        reg,
    )
    board, m = e.block("wall", "board", CanvasBlock), e.block("wall", "map", MapperBlock)
    got: list[Frame] = []
    m.emit = lambda port, frame: got.append(frame)  # type: ignore[method-assign]
    board.set_pixels([(0, 1, (255, 0, 0))])  # bottom-left: the last pixel of the zig-zag
    e.start()
    try:
        deadline = time.monotonic() + 2
        while not got:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        e.close()
    row = got[0].data[0]
    assert row.shape == (8, 4)
    assert row[7].tolist() == [255, 0, 0, 255] and (row[:7, 3] == 0).all()  # the rest is see-through canvas


# -- marks -----------------------------------------------------------------


def black(marks: np.ndarray) -> set[tuple[int, int]]:
    """(x, y) of the solid black pixels; checks everything else is see-through."""
    on = marks[..., 3] == 255
    assert (marks[..., :3] == 0).all() and ((marks[..., 3] == 0) | on).all()
    ys, xs = np.nonzero(on)
    return set(zip(xs.tolist(), ys.tolist()))


def test_marks_show_the_sampled_pixels(reg: Registry) -> None:
    m = mapper(reg, [{"from": [2, 1], "pixels": 1}, {"from": [5, 3], "pixels": 1}], marks={})
    sent = run_all(m, image(), seq=7)
    assert set(sent) == {"row.out", "row.marks"}
    marks = sent["row.marks"]
    assert marks.data.shape == (4, 6, 4) and marks.seq == 7
    assert black(marks.data) == {(2, 1), (5, 3)}


def test_marks_follow_the_area(reg: Registry) -> None:
    m = mapper(reg, [{"from": [2, 1], "pixels": 1}], area=3, marks={"width": 6, "height": 4})
    assert black(run_all(m, image())["row.marks"].data) == {(x, y) for x in (1, 2, 3) for y in (0, 1, 2)}
    m.set_runtime_config({"area": 1})
    assert black(run_all(m, image())["row.marks"].data) == {(2, 1)}


def test_dark_pixels_mark_nothing(reg: Registry) -> None:
    m = mapper(reg, [{"dark": 3}, {"from": [0, 0], "pixels": 1}], marks={})
    assert black(run_all(m, image())["row.marks"].data) == {(0, 0)}


def test_marks_must_be_the_input_size(reg: Registry) -> None:
    with pytest.raises(ConfigError, match=r"row.marks must be 6x4 \(the input's size\); it is 3x2"):
        mapper(reg, [{"from": [0, 0], "pixels": 1}], marks={"width": 3, "height": 2})


def test_no_marks_by_default(reg: Registry) -> None:
    m = mapper(reg, [{"from": [0, 0], "pixels": 1}])
    assert set(run_all(m, image())) == {"row.out"}


def test_a_loop_closing_on_an_earlier_run_reads_the_join_once(reg: Registry) -> None:
    m = mapper(reg, [
        {"from": [0, 0], "to": [0, 3], "pixels": 3},
        {"from": [0, 3], "to": [3, 3], "pixels": 3},
        {"from": [3, 0], "to": [0, 0], "pixels": 3},  # ends where the first run starts
    ])
    cells = footprint_cells(m)
    assert all(len(a & b) == 0 for i, a in enumerate(cells) for b in cells[i + 1 :])
    assert {(0, 0)} in cells[:1] and (0, 0) not in set().union(*cells[6:])
