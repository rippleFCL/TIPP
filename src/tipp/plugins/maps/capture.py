"""Cut fixed regions out of one input, each sent to its own output.

An optional ``mask`` output shows where the cuts are: an image the input's size
with a black frame round each region, see-through elsewhere.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortId, PortRef
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class Region(BaseModel):
    """A rectangle of the input, in pixels: top-left corner, then size."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    x: int = Field(ge=0, description="left edge")
    y: int = Field(ge=0, description="top edge")
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class CaptureConfig(BaseConfig):
    input: PortRef = Field(description="the image to cut from; its spec must set width and height")
    outputs: dict[PortId, Region] = Field(min_length=1, description="output port -> the region of the input it gets")
    mask: PortRef | None = Field(
        None,
        description="optional: an image the input's size, with a black frame round each region (on the region's "
        "own edge pixels) and see-through elsewhere; mix it over the picture to see the cuts",
    )


class CaptureBlock(Block[CaptureConfig]):
    """Filter: for each input frame, sends each output its region (its own copy).
    Alpha is kept. No tick: the outputs run at the input's rate. With ``mask`` set,
    also emits the regions' outlines, for a debug overlay."""

    def __init__(self, id: str, config: BlockConfig[CaptureConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_input(self.config.input).spec
        if spec.width is None or spec.height is None:
            raise ConfigError(f"input {self.config.input} must set width and height in the patchbay (has {spec})")
        self.width, self.height = spec.width, spec.height
        for port, r in self.config.outputs.items():
            if r.x + r.width > self.width or r.y + r.height > self.height:
                raise ConfigError(
                    f"output {port}: region x {r.x}-{r.x + r.width - 1}, y {r.y}-{r.y + r.height - 1} "
                    f"is outside the {self.width}x{self.height} input"
                )
            out = self.bind_output(port).spec
            for field, want in (("width", r.width), ("height", r.height)):
                got = getattr(out, field)
                if got is not None and got != want:
                    raise ConfigError(f"output {port} {field} {got} != its region's {field} {want}")
        self._mask: np.ndarray | None = None
        if self.config.mask is not None:
            m = self.bind_output(self.config.mask).spec
            if (m.width not in (None, self.width)) or (m.height not in (None, self.height)):
                raise ConfigError(
                    f"output {self.config.mask} must be {self.width}x{self.height} (the input's size); "
                    f"it is {m.width}x{m.height}"
                )
            self._mask = outlines(self.config.outputs.values(), self.width, self.height)

    def on_frame(self, port: str, frame: Frame) -> None:
        if frame.data.shape[:2] != (self.height, self.width):
            h, w = frame.data.shape[:2]
            raise ValueError(f"frame is {w}x{h}, expected {self.width}x{self.height}")
        for out, r in self.config.outputs.items():
            region = frame.data[r.y : r.y + r.height, r.x : r.x + r.width].copy()  # each output owns its frame
            self.emit(out, Frame(region, frame.timestamp, frame.seq))
        if self.config.mask is not None and self._mask is not None:
            self.emit(self.config.mask, Frame(self._mask, frame.timestamp, frame.seq))  # never changed once built


def outlines(regions: Iterable[Region], width: int, height: int) -> np.ndarray:
    """H×W×4: solid black on each region's edge pixels, see-through elsewhere."""
    img = np.zeros((height, width, 4), np.uint8)
    for r in regions:
        x1, y1 = r.x + r.width - 1, r.y + r.height - 1
        for rows, cols in ((r.y, slice(r.x, x1 + 1)), (y1, slice(r.x, x1 + 1)),
                           (slice(r.y, y1 + 1), r.x), (slice(r.y, y1 + 1), x1)):
            img[rows, cols, 3] = 255
    return img


class CapturePlugin(Plugin[BlockConfig[CaptureConfig], CaptureBlock]):
    """Filter: sends fixed regions of its input to its `outputs`, one region each; optional `mask` outlines them."""

    Config = BlockConfig[CaptureConfig]

    def new(self, id: str, config: BlockConfig[CaptureConfig], patchbay: PipelinePatchbay) -> CaptureBlock:
        return CaptureBlock(id, config, patchbay)
