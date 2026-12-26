"""A static source for finding LEDs: lights a bar of pixels in one colour.

Handy when measuring a wall for the mapper: light LEDs ``start`` to
``start + length - 1`` and see where they are. Everything is fixed in the
config file; change it and restart.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, Color, ConfigError, PortRef, to_rgba
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class BarConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")
    start: int = Field(0, ge=0, description="first pixel to light (0 = the first LED)")
    length: int | None = Field(None, ge=0, description="how many pixels to light; default: all from start")
    color: Color = Field((255, 255, 255), description="colour of the lit pixels: [r, g, b] or [r, g, b, a]")
    background: Color = Field((0, 0, 0), description="colour of every other pixel (default off)")
    marker_every: int | None = Field(None, ge=2, description="also light every Nth pixel (counting from 0) in marker_color, to count along")
    marker_color: Color = Field((255, 0, 0), description="colour of the markers")


class BarBlock(Block[BarConfig]):
    """Source: one frame, worked out once, re-sent at the output's fps (so e.g. WLED
    keeps showing it). On a 2D output each row is the same."""

    def __init__(self, id: str, config: BlockConfig[BarConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.tick_fps = spec.fps
        c = self.config
        if c.start >= spec.width:
            raise ConfigError(f"start {c.start} is past the last pixel ({spec.width - 1}) of output {c.output}")
        end = spec.width if c.length is None else c.start + c.length
        if end > spec.width:
            raise ConfigError(f"start {c.start} + length {c.length} runs past the {spec.width} pixels of output {c.output}")
        row = np.empty((spec.width, 4), np.uint8)
        row[:] = to_rgba(c.background)
        row[c.start : end] = to_rgba(c.color)
        if c.marker_every is not None:  # on top of everything, to count along the whole strip
            row[:: c.marker_every] = to_rgba(c.marker_color)
        self.lit = (c.start, end)  # pixels start..end-1
        self._frame = np.broadcast_to(row, (spec.height, spec.width, 4))
        self.seq = 0

    def tick(self) -> None:
        self.emit(self.config.output, Frame(self._frame.copy(), seq=self.seq))
        self.seq += 1


class BarPlugin(Plugin[BlockConfig[BarConfig], BarBlock]):
    """Source: lights pixels start..start+length-1 in one colour (static), with optional count markers."""

    Config = BlockConfig[BarConfig]

    def new(self, id: str, config: BlockConfig[BarConfig], patchbay: PipelinePatchbay) -> BarBlock:
        return BarBlock(id, config, patchbay)
