"""A source that emits a scrolling rainbow, sized and timed by its output's spec."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame, with_alpha
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


def hue_to_rgb(hue: np.ndarray) -> np.ndarray:
    """Fully saturated colors for hues in [0, 1): shape (..., 3), floats 0-1."""
    h = (hue % 1.0)[..., None] * 6
    return np.clip(np.abs(h - [3, 2, 4]) * [1, -1, -1] + [-1, 2, 2], 0, 1)


class RainbowRuntime(RuntimeConfig):
    speed: float = Field(0.25, description="rainbow scrolls per second (negative reverses)")
    spread: float = Field(1.0, gt=0, description="full rainbows across the width")
    brightness: float = Field(1.0, ge=0, le=1, description="0-1")


class RainbowConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")


class RainbowBlock(Block[RainbowConfig, RainbowRuntime]):
    Runtime = RainbowRuntime

    def __init__(self, id: str, config: BlockConfig[RainbowConfig, RainbowRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.width, self.height, self.tick_fps = spec.width, spec.height, spec.fps
        self._x = np.arange(spec.width) / spec.width

    def start(self) -> None:
        self.seq = 0
        self.phase = 0.0  # accumulated, so changing speed at runtime doesn't make the rainbow jump

    def tick(self) -> None:
        assert self.tick_fps is not None
        rt = self.runtime  # read once: set_runtime_config may swap it at any time
        row = hue_to_rgb(self._x * rt.spread - self.phase) * (255 * rt.brightness)
        self.phase = (self.phase + rt.speed / self.tick_fps) % 1.0
        data = np.broadcast_to(with_alpha(row.round().astype(np.uint8)[None]), (self.height, self.width, 4)).copy()
        self.emit(self.config.output, Frame(data, seq=self.seq))
        self.seq += 1


class RainbowPlugin(Plugin[BlockConfig[RainbowConfig, RainbowRuntime], RainbowBlock]):
    """Source: a scrolling rainbow across the width, at its output's size and fps."""

    Config = BlockConfig[RainbowConfig, RainbowRuntime]

    def new(self, id: str, config: BlockConfig[RainbowConfig, RainbowRuntime], patchbay: PipelinePatchbay) -> RainbowBlock:
        return RainbowBlock(id, config, patchbay)
