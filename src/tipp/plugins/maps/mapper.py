"""Map a 2D image onto a 1D row of pixels laid out in space (e.g. LEDs on a wall).

The layout is a list of segments, in pixel order: a run of pixels along a
line from one image point to another, or a run of dark pixels that always
stay off. A run covers the image pixels on its line (its end point left out
when another run starts there, so joins aren't read twice) and splits them
evenly between its pixels: each output pixel shows the average of its own
stretch, so neighbours neither overlap nor leave gaps. The output is one row
(height 1), one pixel per layout pixel.
An optional ``marks`` output shows where it reads from: an image the input's
size, solid black on every sampled pixel and see-through elsewhere.
"""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin

Point = tuple[float, float]


class Run(BaseModel):
    """``pixels`` pixels spaced evenly from ``from`` to ``to`` (both ends included)."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)
    from_: Point = Field(alias="from", description="[x, y] of the first pixel, in image pixels (x right, y down)")
    to: Point | None = Field(None, description="[x, y] of the last pixel; may be left out when pixels is 1")
    pixels: int = Field(ge=1, description="how many pixels")

    @model_validator(mode="after")
    def _needs_to(self) -> Run:
        if self.to is None and self.pixels > 1:
            raise ValueError(f"a run of {self.pixels} pixels needs 'to'")
        return self


class Dark(BaseModel):
    """``dark`` pixels that always stay off (e.g. hidden round a corner)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    dark: int = Field(ge=1, description="how many pixels")


def _segment_kind(v: Any) -> str:
    return "dark" if isinstance(v, Dark) or (isinstance(v, dict) and "dark" in v) else "run"


Segment = Annotated[Annotated[Run, Tag("run")] | Annotated[Dark, Tag("dark")], Discriminator(_segment_kind)]


class MapperRuntime(RuntimeConfig):
    area: float = Field(
        1.0, ge=0, le=1000,
        description="how wide each pixel reads, in image pixels: 1 or less its own stretch of line only, "
        "more grows that stretch by (area - 1) / 2 on every side",
    )


class MapperConfig(BaseConfig):
    input: PortRef = Field(description="the 2D image; its spec must set width and height")
    output: PortRef = Field(description="one row, one pixel per layout pixel; its width, if set, must match")
    segments: list[Segment] = Field(min_length=1, description="the layout, in pixel order")
    marks: PortRef | None = Field(
        None,
        description="optional: an image the input's size, solid black on every pixel sampled, see-through "
        "elsewhere; mix it over the picture to see where the LEDs read from",
    )


def layout(segments: list[Run | Dark]) -> np.ndarray:
    """N×2 positions (x, y) for every pixel, NaN for dark ones."""
    parts = []
    for seg in segments:
        if isinstance(seg, Dark):
            parts.append(np.full((seg.dark, 2), np.nan))
            continue
        start = np.asarray(seg.from_, float)
        end = np.asarray(seg.to if seg.to is not None else seg.from_, float)
        t = np.linspace(0, 1, seg.pixels) if seg.pixels > 1 else np.zeros(1)
        parts.append(start + t[:, None] * (end - start))
    return np.concatenate(parts)


def _cell(p: Point) -> np.ndarray:
    return np.floor(np.asarray(p, float) + 0.5)


def footprints(segments: list[Run | Dark]) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the corners (x, y) of the stretch of image it reads: ``lo`` and ``hi``
    (both included; NaN for dark pixels). A run of several pixels takes the image
    pixels on its line, from ``from`` to ``to`` (``to`` left out when another run starts
    there: that run reads the join), and splits them evenly in order; if it has more pixels than that, some
    share. A single pixel reads its point."""
    starts = {tuple(_cell(s.from_)) for s in segments if isinstance(s, Run)}
    los, his = [], []
    for seg in segments:
        if isinstance(seg, Dark):
            los.append(np.full((seg.dark, 2), np.nan))
            his.append(np.full((seg.dark, 2), np.nan))
            continue
        if seg.pixels == 1 and seg.to is None:
            point = np.asarray(seg.from_, float)[None]
            los.append(point)
            his.append(point)
            continue
        assert seg.to is not None
        a, b = _cell(seg.from_), _cell(seg.to)
        steps = int(np.abs(b - a).max())
        cells = np.floor(a + np.linspace(0, 1, steps + 1)[:, None] * (b - a) + 0.5) if steps else a[None]
        if steps and tuple(b) in starts:
            cells = cells[:-1]  # another run starts here: it reads the join
        m, n = len(cells), seg.pixels
        start = np.floor(np.arange(n) * m / n).astype(int)
        end = np.maximum(np.floor(np.arange(1, n + 1) * m / n).astype(int), start + 1)
        los.append(np.array([cells[i:j].min(0) for i, j in zip(start, end)]))
        his.append(np.array([cells[i:j].max(0) for i, j in zip(start, end)]))
    return np.concatenate(los), np.concatenate(his)


def sample_boxes(lo: np.ndarray, hi: np.ndarray, area: float, width: int, height: int) -> tuple[np.ndarray, ...]:
    """Pixel boxes ``x0, x1, y0, y1`` (end exclusive) per pixel: its footprint ``lo``..``hi``
    grown by ``(area - 1) / 2`` on every side (a lone point takes the pixels whose centres
    are within ``area / 2``), clipped to the image, never empty."""
    lit = ~np.isnan(lo[:, 0])
    lo, hi = np.where(lit[:, None], lo, 0), np.where(lit[:, None], hi, 0)
    half = area / 2
    boxes = []
    for axis, size in ((0, width), (1, height)):
        a, b = lo[:, axis], hi[:, axis]
        first = np.clip(np.floor(a + 0.5), 0, size - 1)
        last = np.clip(np.floor(b + 0.5), 0, size - 1)
        x0 = np.clip(np.ceil(a - half - 1e-9), 0, size - 1)
        x1 = np.clip(np.floor(b + half + 1e-9), 0, size - 1)
        x0, x1 = np.minimum(x0, first), np.maximum(x1, last)  # at least its own pixels
        boxes += [x0.astype(np.intp), x1.astype(np.intp) + 1]
    x0, x1, y0, y1 = boxes
    return x0, x1, y0, y1


def marks_image(boxes: tuple[np.ndarray, ...], lit: np.ndarray, width: int, height: int) -> np.ndarray:
    """H×W×4: solid black inside every lit pixel's box, see-through elsewhere."""
    img = np.zeros((height, width, 4), np.uint8)
    x0, x1, y0, y1 = boxes
    for i in np.flatnonzero(lit):
        img[y0[i] : y1[i], x0[i] : x1[i], 3] = 255
    return img


class MapperBlock(Block[MapperConfig, MapperRuntime]):
    """Filter: for each frame, averages the image around every layout position and
    emits the results as one row, in layout order. Alpha is kept: colours are
    averaged weighted by alpha, so see-through pixels don't darken the result.
    With ``marks`` set, also emits where it samples, for a debug overlay."""

    Runtime = MapperRuntime

    def __init__(self, id: str, config: BlockConfig[MapperConfig, MapperRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_input(self.config.input).spec
        if spec.width is None or spec.height is None:
            raise ConfigError(f"input {self.config.input} must set width and height in the patchbay (has {spec})")
        self.width, self.height = spec.width, spec.height
        for i, seg in enumerate(self.config.segments):
            if isinstance(seg, Run):
                for name, point in (("from", seg.from_), ("to", seg.to)):
                    if point is not None and not (0 <= point[0] <= self.width - 1 and 0 <= point[1] <= self.height - 1):
                        raise ConfigError(
                            f"segment {i}: {name} {list(point)} is outside the {self.width}x{self.height} input "
                            f"(x 0-{self.width - 1}, y 0-{self.height - 1})"
                        )
        self.positions = layout(list(self.config.segments))
        out = self.bind_output(self.config.output).spec
        n = len(self.positions)
        if out.height not in (None, 1):
            raise ConfigError(f"output {self.config.output} must have height 1 (one row); it has height {out.height}")
        if out.width not in (None, n):
            raise ConfigError(f"segments make {n} pixels but output {self.config.output} has width {out.width}")
        if self.config.marks is not None:
            m = self.bind_output(self.config.marks).spec
            if (m.width not in (None, self.width)) or (m.height not in (None, self.height)):
                raise ConfigError(
                    f"output {self.config.marks} must be {self.width}x{self.height} (the input's size); "
                    f"it is {m.width}x{m.height}"
                )
        self._dark = np.isnan(self.positions[:, 0])
        self._lo, self._hi = footprints(list(self.config.segments))
        self._sampling = self._sample(self.runtime.area)

    def _sample(self, area: float) -> tuple[tuple[np.ndarray, ...], np.ndarray | None]:
        """The boxes for ``area``, and the marks image for them if ``marks`` is set."""
        boxes = sample_boxes(self._lo, self._hi, area, self.width, self.height)
        marks = marks_image(boxes, ~self._dark, self.width, self.height) if self.config.marks is not None else None
        return boxes, marks

    def on_runtime_config(self, new: MapperRuntime, old: MapperRuntime) -> None:
        if new.area != old.area:
            self._sampling = self._sample(new.area)  # boxes and marks swapped in one step

    def on_frame(self, port: str, frame: Frame) -> None:
        if frame.data.shape[:2] != (self.height, self.width):
            h, w = frame.data.shape[:2]
            raise ValueError(f"frame is {w}x{h}, expected {self.width}x{self.height}")
        (x0, x1, y0, y1), marks = self._sampling  # read once: on_runtime_config may swap them
        a = frame.data[..., 3:].astype(np.float32) / 255
        weighted = np.concatenate([frame.data[..., :3] * a, a], axis=2)  # premultiplied rgb, alpha
        sat = np.zeros((self.height + 1, self.width + 1, 4), np.float32)  # summed-area table
        sat[1:, 1:] = weighted.cumsum(0).cumsum(1)
        sums = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
        count = ((x1 - x0) * (y1 - y0))[:, None]
        alpha = sums[:, 3:]
        out = np.empty((len(x0), 4), np.uint8)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, :3] = np.clip(np.where(alpha > 0, sums[:, :3] / alpha, 0).round(), 0, 255)
        out[:, 3] = np.clip((alpha[:, 0] / count[:, 0] * 255).round(), 0, 255)
        out[self._dark] = (0, 0, 0, 255)
        self.emit(self.config.output, Frame(out[None], frame.timestamp, frame.seq))
        if self.config.marks is not None and marks is not None:
            self.emit(self.config.marks, Frame(marks, frame.timestamp, frame.seq))  # never changed once built


class MapperPlugin(Plugin[BlockConfig[MapperConfig, MapperRuntime], MapperBlock]):
    """Filter: maps a 2D image onto a row of pixels laid out in space, by `segments`; optional `marks` shows where it samples."""

    Config = BlockConfig[MapperConfig, MapperRuntime]

    def new(self, id: str, config: BlockConfig[MapperConfig, MapperRuntime], patchbay: PipelinePatchbay) -> MapperBlock:
        return MapperBlock(id, config, patchbay)
