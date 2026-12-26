"""A source that sends out a framebuffer which other code (e.g. the canvas web plugin) draws on."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, Color, ConfigError, PortRef, to_rgba
from tipp.frame import Frame, with_alpha
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class CanvasError(ValueError):
    """A drawing call was refused; the canvas is unchanged."""


class CanvasConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")
    background: Color = Field(
        (0, 0, 0, 0), description="starting colour, and what clear() fills with: [r, g, b] or [r, g, b, a]"
    )


def _rgba(color: Sequence[int]) -> np.ndarray:
    c = np.asarray(color)
    if c.shape not in ((3,), (4,)) or not np.issubdtype(c.dtype, np.integer) or c.min() < 0 or c.max() > 255:
        raise CanvasError(f"colour must be [r, g, b] or [r, g, b, a] with integers 0-255, got {list(color)}")
    return np.asarray(to_rgba(tuple(int(v) for v in c)), np.uint8)


class CanvasBlock(Block[CanvasConfig]):
    """Holds an H×W RGBA framebuffer and emits it at its output's fps.

    Colours are [r, g, b] (opaque) or [r, g, b, a]. Drawing replaces pixels,
    alpha included: alpha 0 erases. The drawing methods are safe to call from
    any thread. Each checks all of its input before changing anything, raising
    ``CanvasError`` if it's bad.
    """

    def __init__(self, id: str, config: BlockConfig[CanvasConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.width, self.height, self.tick_fps = spec.width, spec.height, spec.fps
        self._lock = threading.Lock()
        self._buf = np.empty((self.height, self.width, 4), np.uint8)
        self._buf[...] = to_rgba(self.config.background)
        self.seq = 0

    # -- drawing ----------------------------------------------------------

    def frame(self) -> np.ndarray:
        """A copy of the current framebuffer (H×W×4 uint8, straight alpha)."""
        with self._lock:
            return self._buf.copy()

    def set_frame(self, data: Any) -> None:
        """Replace the whole framebuffer: an H×W×4 or H×W×3 (opaque) array, or nested lists, of 0-255."""
        try:
            a = np.asarray(data)
        except ValueError as e:  # ragged nested lists
            raise CanvasError(f"frame isn't a rectangular array: {e}") from None
        if a.shape not in ((self.height, self.width, 3), (self.height, self.width, 4)):
            got = "x".join(map(str, a.shape)) or "a scalar"
            raise CanvasError(
                f"frame must be {self.height}x{self.width}x4 (rows x columns x rgba) or {self.height}x{self.width}x3, got {got}"
            )
        if a.dtype != np.uint8:
            if not (np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.bool_)):
                raise CanvasError(f"frame values must be integers 0-255, got {a.dtype}")
            if a.size and (a.min() < 0 or a.max() > 255):
                raise CanvasError(f"frame values must be 0-255, got {a.min()}..{a.max()}")
        if a.shape[2] == 3:
            a = with_alpha(a)
        with self._lock:
            self._buf[...] = a

    def set_pixels(self, pixels: Iterable[tuple[int, int, Sequence[int]]]) -> int:
        """Set pixels ``(x, y, colour)``. All or nothing: one bad pixel refuses
        the batch. Returns how many were set."""
        xs, ys, colors = [], [], []
        for i, (x, y, color) in enumerate(pixels):
            if not (0 <= x < self.width and 0 <= y < self.height):
                raise CanvasError(f"pixel {i} at ({x}, {y}) is outside the {self.width}x{self.height} canvas")
            xs.append(x)
            ys.append(y)
            colors.append(_rgba(color))
        if xs:
            with self._lock:
                self._buf[ys, xs] = np.stack(colors)
        return len(xs)

    def fill(self, color: Sequence[int], x: int = 0, y: int = 0, width: int | None = None, height: int | None = None) -> None:
        """Fill a rectangle (the whole canvas by default), clipped to the canvas."""
        c = _rgba(color)
        if (width is not None and width < 0) or (height is not None and height < 0):
            raise CanvasError("fill width and height can't be negative")
        x1 = self.width if width is None else x + width
        y1 = self.height if height is None else y + height
        x0, y0 = max(x, 0), max(y, 0)
        with self._lock:
            self._buf[y0 : max(y1, y0), x0 : max(x1, x0)] = c

    def clear(self) -> None:
        """Fill the canvas with its background colour."""
        self.fill(self.config.background)

    # -- running ------------------------------------------------------------

    def tick(self) -> None:
        self.emit(self.config.output, Frame(self.frame(), seq=self.seq))
        self.seq += 1


class CanvasPlugin(Plugin[BlockConfig[CanvasConfig], CanvasBlock]):
    """Source: a framebuffer to draw on (see the canvas web plugin), sent at its output's fps."""

    Config = BlockConfig[CanvasConfig]

    def new(self, id: str, config: BlockConfig[CanvasConfig], patchbay: PipelinePatchbay) -> CanvasBlock:
        return CanvasBlock(id, config, patchbay)
