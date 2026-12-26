from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np
import pytest

from tipp import ConfigError, Engine, Frame
from tipp.plugins.mixers.layers import LayersBlock
from tipp.registry import Registry


@pytest.fixture
def reg() -> Iterator[Registry]:
    r = Registry()
    yield r
    r.shutdown()


def layers_engine(reg: Registry, *, block: dict | None = None, runtime: dict | None = None,
                  out: dict | None = None, inputs: dict | None = None) -> Engine:
    mix: dict = {"plugin": "mixers.layers", "config": {"inputs": ["l.bottom", "l.top"], "output": "l.out", **(block or {})}}
    if runtime is not None:
        mix["runtime_config"] = runtime
    return Engine.from_dict(
        {
            "pipelines": [
                {
                    "id": "p",
                    "blocks": {"mix": mix, "sink": {"plugin": "outputs.null", "config": {"inputs": "s.in"}}},
                    "patchbay": {
                        "outputs": {"l.out": out or {"width": 2, "height": 1, "fps": 50}},
                        "inputs": inputs or {"l.bottom": {}, "l.top": {}, "s.in": {}},
                        "connections": {"l.out": "s.in"},
                    },
                }
            ]
        },
        reg,
    )


@pytest.fixture
def mix(reg: Registry) -> Iterator[LayersBlock]:
    e = layers_engine(reg)
    yield e.block("p", "mix", LayersBlock)
    e.close()


def frame(*pixels: tuple[int, int, int, int]) -> Frame:
    return Frame(np.array([pixels], np.uint8))


def run(block: LayersBlock, **inputs: Frame) -> list[list[int]]:
    """Feed frames, tick once, return the emitted pixels."""
    sent: list[Frame] = []

    def capture(port: str, frame: Frame) -> None:
        sent.append(frame)

    block.emit = capture
    for port, f in inputs.items():
        block.on_frame(f"l.{port}", f)
    block.tick()
    return sent[-1].data[0].tolist()


def test_stacks_bottom_to_top(mix: LayersBlock) -> None:
    mix.start()
    bottom = frame((255, 0, 0, 255), (255, 0, 0, 255))
    top = frame((0, 0, 255, 255), (0, 0, 255, 0))  # left opaque, right see-through
    assert run(mix, bottom=bottom, top=top) == [[0, 0, 255, 255], [255, 0, 0, 255]]


def test_missing_inputs_are_left_out(mix: LayersBlock) -> None:
    mix.start()
    assert run(mix) == [[0, 0, 0, 0], [0, 0, 0, 0]]  # transparent background only
    assert run(mix, top=frame((0, 255, 0, 255), (0, 255, 0, 128))) == [[0, 255, 0, 255], [0, 255, 0, 128]]


def test_runtime_opacity(mix: LayersBlock) -> None:
    mix.start()
    assert mix.runtime.opacity == [1.0, 1.0]  # padded: one per input
    mix.set_runtime_config({"opacity": [1, 0.5]})
    bottom, top = frame((255, 0, 0, 255), (0, 0, 0, 0)), frame((0, 0, 255, 255), (0, 0, 255, 255))
    assert run(mix, bottom=bottom, top=top) == [[128, 0, 128, 255], [0, 0, 255, 128]]
    mix.set_runtime_config({"opacity": [1, 0]})
    assert run(mix) == [[255, 0, 0, 255], [0, 0, 0, 0]]
    with pytest.raises(ConfigError, match=r"p/mix runtime: opacity needs 2 values \(one per input, bottom to top\), got 1"):
        mix.set_runtime_config({"opacity": [1]})
    with pytest.raises(ConfigError, match="less than or equal to 1"):
        mix.set_runtime_config({"opacity": [1, 2]})
    assert mix.reset_runtime_config().opacity == [1.0, 1.0]


def test_runtime_config_from_the_file(reg: Registry) -> None:
    e = layers_engine(reg, runtime={"opacity": [0.25]}, block={"background": [0, 0, 0]})
    mix = e.block("p", "mix", LayersBlock)
    assert mix.default_runtime.opacity == [0.25, 1.0]
    mix.start()
    assert run(mix, bottom=frame((200, 200, 200, 255), (0, 0, 0, 0))) == [[50, 50, 50, 255], [0, 0, 0, 255]]
    e.close()
    with pytest.raises(ConfigError, match=r"opacity has 3 values but there are 2 inputs"):
        layers_engine(reg, runtime={"opacity": [1, 1, 1]})


def test_wrong_sizes(reg: Registry, mix: LayersBlock) -> None:
    with pytest.raises(ConfigError, match=r"input l.top width 5 != output l.out width 2; layers doesn't resize"):
        layers_engine(reg, inputs={"l.bottom": {}, "l.top": {"width": 5}, "s.in": {}})
    with pytest.raises(ConfigError, match="must set width, height and fps"):
        layers_engine(reg, out={"width": 2, "height": 1})
    with pytest.raises(ValueError, match=r"frame on l.top is 3x1, expected 2x1"):
        mix.on_frame("l.top", frame((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)))


def test_runs_at_its_output_fps(reg: Registry) -> None:
    e = layers_engine(reg)
    e.start()
    try:
        time.sleep(0.5)
    finally:
        e.close()
    s = e.block("p", "mix", LayersBlock).stats
    assert 18 <= s.ticks <= 30 and s.errors == 0  # 50 fps for 0.5 s
