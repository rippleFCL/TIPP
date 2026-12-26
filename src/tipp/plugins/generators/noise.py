"""A source of smooth, drifting noise, coloured from a list of colours, that loops seamlessly."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import RGB, BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin

MAX_STEP = 1  # the drift moves at most this many noise periods per loop, on each axis: a longer loop is slower


class NoiseRuntime(RuntimeConfig):
    colors: list[RGB] = Field(
        [(0, 0, 64), (0, 180, 255)], min_length=2,
        description="colours from where the noise is lowest to where it's highest, [[r, g, b], ...]; as many as you like",
    )
    blend: float = Field(1.0, ge=0, le=1, description="how gradually neighbouring colours blend: 1 = a smooth gradient all the way between them; smaller = each colour holds longer and changes quicker; 0 = a hard edge")
    scale: float = Field(8.0, ge=1, le=500, description="size of the blobs, in pixels")
    loop: float = Field(30.0, ge=1, le=3600, description="seconds until the animation repeats exactly; longer drifts slower")
    contrast: float = Field(1.0, ge=0, le=4, description="how far the noise reaches towards the first and last colours")


class NoiseConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")
    seed: int | None = Field(None, description="the same seed gives the same pattern every start; default: random")


def colorize(values: np.ndarray, colors: Sequence[Sequence[int]], blend: float = 1.0) -> np.ndarray:
    """Colour H×W values (0-1) into an opaque H×W×4 frame. The colours are evenly
    spaced stops from 0 to 1. Between two neighbouring stops the change happens over
    the middle ``blend`` of the gap: 1 is a straight blend from one to the next, 0 a
    hard edge halfway, and in between each colour holds solid near its stop."""
    c = np.asarray(colors, np.float64)
    gaps = len(c) - 1
    x = np.clip(values, 0, 1) * gaps
    seg = np.minimum(gaps - 1, x.astype(np.intp))  # which pair of neighbouring stops
    t = np.clip((x - seg - 0.5) / max(blend, 1e-6) + 0.5, 0, 1)[..., None]
    data = np.empty((*values.shape, 4), np.uint8)
    data[..., :3] = (c[seg] + t * (c[seg + 1] - c[seg])).round()
    data[..., 3] = 255
    return data


def gradients(rng: np.random.Generator, period: int) -> np.ndarray:
    """A period×period lattice of random unit vectors."""
    angle = rng.uniform(0, 2 * np.pi, (period, period))
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def perlin(u: np.ndarray, v: np.ndarray, grads: np.ndarray) -> np.ndarray:
    """Gradient noise at (u, v), in lattice cells; tiles with the lattice's period.
    Values are about -0.7 to 0.7."""
    period = grads.shape[0]
    iu, iv = np.floor(u), np.floor(v)
    fu, fv = u - iu, v - iv
    x0, y0 = iu.astype(np.intp) % period, iv.astype(np.intp) % period
    x1, y1 = (x0 + 1) % period, (y0 + 1) % period

    def corner(xi: np.ndarray, yi: np.ndarray, du: np.ndarray, dv: np.ndarray) -> np.ndarray:
        g = grads[yi, xi]
        return g[..., 0] * du + g[..., 1] * dv

    def fade(t: np.ndarray) -> np.ndarray:
        return t * t * t * (t * (t * 6 - 15) + 10)  # quintic: smooth to the second derivative

    a, b = fade(fu), fade(fv)
    top = corner(x0, y0, fu, fv) * (1 - a) + corner(x1, y0, fu - 1, fv) * a
    bottom = corner(x0, y1, fu, fv - 1) * (1 - a) + corner(x1, y1, fu - 1, fv - 1) * a
    return top * (1 - b) + bottom * b


class NoiseBlock(Block[NoiseConfig, NoiseRuntime]):
    """Two octaves of tileable gradient noise, drifting in a random direction. The
    drift moves a whole number of noise periods per loop, so after ``loop`` seconds
    the picture is exactly where it started. ``reshuffle`` picks a new pattern and
    direction."""

    Runtime = NoiseRuntime
    triggers = ("reshuffle",)

    def __init__(self, id: str, config: BlockConfig[NoiseConfig, NoiseRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.width, self.height, self.tick_fps = spec.width, spec.height, spec.fps
        self._rng = np.random.default_rng(self.config.seed)
        self._t = 0  # ticks into the loop
        self.seq = 0
        self._steps = self._loop_ticks(self.runtime.loop)
        self._field = self._make_field(self.runtime.scale)
        self._shuffle()

    # -- setup ------------------------------------------------------------

    def _loop_ticks(self, loop: float) -> int:
        assert self.tick_fps is not None
        return max(1, round(loop * self.tick_fps))

    def _make_field(self, scale: float) -> tuple[int, np.ndarray, np.ndarray]:
        """The noise period (in cells) and every pixel's position, in cells."""
        period = max(4, math.ceil(max(self.width, self.height) / scale) + 1)
        ys, xs = np.mgrid[0 : self.height, 0 : self.width]
        return period, (xs + 0.5) / scale, (ys + 0.5) / scale

    def _shuffle(self) -> None:
        """A new drift direction and a new pattern. The gradient lattices depend on
        the period (which follows ``scale``), so they're made on demand in ``_lattices``."""
        while True:
            k = self._rng.integers(-MAX_STEP, MAX_STEP + 1, 2)
            if k.any():
                break
        self.drift = (int(k[0]), int(k[1]))  # noise periods per loop, x and y
        self._seed = int(self._rng.integers(2**63))
        self._grads: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _lattices(self, period: int) -> tuple[np.ndarray, np.ndarray]:
        if period not in self._grads:
            rng = np.random.default_rng([self._seed, period])
            self._grads = {period: (gradients(rng, period), gradients(rng, 2 * period))}
        return self._grads[period]

    def on_runtime_config(self, new: NoiseRuntime, old: NoiseRuntime) -> None:
        if new.scale != old.scale:
            self._field = self._make_field(new.scale)  # swapped in one step
        if new.loop != old.loop:  # keep the place in the loop: no jump
            steps = self._loop_ticks(new.loop)
            self._t, self._steps = round(self._t / self._steps * steps) % steps, steps

    # -- running ------------------------------------------------------------

    def start(self) -> None:
        self.seq = 0

    def on_trigger(self, name: str) -> None:
        self._shuffle()

    def values(self) -> np.ndarray:
        """The current noise, H×W, 0-1 (before colouring)."""
        rt = self.runtime  # read once: set_runtime_config may swap it at any time
        period, u, v = self._field
        fine, finer = self._lattices(period)
        phase = self._t / self._steps
        du, dv = phase * self.drift[0] * period, phase * self.drift[1] * period
        n = perlin(u + du, v + dv, fine) + 0.5 * perlin(2 * (u + du), 2 * (v + dv), finer)
        x = np.clip(0.5 + rt.contrast * n * 0.8, 0, 1)
        return x * x * (3 - 2 * x)  # smoothstep: softer mid-tones

    def tick(self) -> None:
        rt = self.runtime
        data = colorize(self.values(), rt.colors, rt.blend)
        self.emit(self.config.output, Frame(data, seq=self.seq))
        self.seq += 1
        self._t = (self._t + 1) % self._steps


class NoisePlugin(Plugin[BlockConfig[NoiseConfig, NoiseRuntime], NoiseBlock]):
    """Source: smooth noise coloured from a list of colours, drifting and looping. Sized and timed by its output's spec."""

    Config = BlockConfig[NoiseConfig, NoiseRuntime]

    def new(self, id: str, config: BlockConfig[NoiseConfig, NoiseRuntime], patchbay: PipelinePatchbay) -> NoiseBlock:
        return NoiseBlock(id, config, patchbay)
