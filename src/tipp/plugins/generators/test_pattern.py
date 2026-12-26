"""A source that emits a moving gradient, sized and timed by its output's spec."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortRef
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class TestPatternConfig(BaseConfig):
    output: PortRef = Field(
        description="output to emit on; its spec must set width, height and fps"
    )


class TestPatternBlock(Block[TestPatternConfig]):
    def __init__(self, id: str, config: BlockConfig[TestPatternConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(
                f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})"
            )
        self.width, self.height = spec.width, spec.height
        self.tick_fps = spec.fps

    def start(self) -> None:
        self.seq = 0

    def tick(self) -> None:
        w, h = self.width, self.height
        x = (np.arange(w) * 256 // w + self.seq * 4) % 256
        y = np.arange(h) * 256 // h
        data = np.empty((h, w, 4), np.uint8)
        data[..., 0] = x[None, :]
        data[..., 1] = y[:, None]
        data[..., 2] = 128
        data[..., 3] = 255
        self.emit(self.config.output, Frame(data, seq=self.seq))
        self.seq += 1


class TestPatternPlugin(Plugin[BlockConfig[TestPatternConfig], TestPatternBlock]):
    """Source: emits a moving gradient at its output's width, height and fps."""

    Config = BlockConfig[TestPatternConfig]

    def new(self, id: str, config: BlockConfig[TestPatternConfig], patchbay: PipelinePatchbay) -> TestPatternBlock:
        return TestPatternBlock(id, config, patchbay)
