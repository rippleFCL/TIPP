"""A source of smooth noise that evolves in place: a 2D slice through 3D noise, moving
through the third axis over time. Loops seamlessly."""

from __future__ import annotations

import math

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import RGB, BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin
from tipp.plugins.generators.noise import colorize


class Noise3DRuntime(RuntimeConfig):
    colors: list[RGB] = Field(
        [(0, 0, 64), (0, 180, 255)], min_length=2,
        description="colours from where the noise is lowest to where it's highest, [[r, g, b], ...]; as many as you like",
    )
    blend: float = Field(1.0, ge=0, le=1, description="how gradually neighbouring colours blend: 1 = a smooth gradient all the way between them; smaller = each colour holds longer and changes quicker; 0 = a hard edge")
    scale: float = Field(8.0, ge=1, le=500, description="size of the blobs, in pixels")
    loop: float = Field(30.0, ge=1, le=3600, description="seconds until the animation repeats exactly")
    evolve: float = Field(0.2, ge=0.01, le=10, description="how fast the blobs change shape, in noise cells per second")
    contrast: float = Field(1.0, ge=0, le=4, description="how far the noise reaches towards the first and last colours")


class Noise3DConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")
    seed: int | None = Field(None, description="the same seed gives the same pattern every start; default: random")


def gradients3(rng: np.random.Generator, depth: int, period: int) -> np.ndarray:
    """A depth×period×period lattice of random 3D unit vectors, indexed [z, y, x]."""
    g = rng.normal(size=(depth, period, period, 3))
    return g / np.linalg.norm(g, axis=-1, keepdims=True)


def _fade(t: np.ndarray | float) -> np.ndarray | float:
    return t * t * t * (t * (t * 6 - 15) + 10)  # quintic: smooth to the second derivative


def perlin3(u: np.ndarray, v: np.ndarray, w: float, grads: np.ndarray) -> np.ndarray:
    """Gradient noise at (u, v, w), in lattice cells; tiles with the lattice on every
    axis. ``w`` is one depth for the whole slice. Values are about -1 to 1."""
    depth, period = grads.shape[0], grads.shape[1]
    iu, iv, iw = np.floor(u), np.floor(v), math.floor(w)
    fu, fv, fw = u - iu, v - iv, w - iw
    x0, y0, z0 = iu.astype(np.intp) % period, iv.astype(np.intp) % period, iw % depth
    x1, y1, z1 = (x0 + 1) % period, (y0 + 1) % period, (z0 + 1) % depth

    def corner(zi: int, yi: np.ndarray, xi: np.ndarray, du: np.ndarray, dv: np.ndarray, dw: float) -> np.ndarray:
        g = grads[zi][yi, xi]
        return g[..., 0] * du + g[..., 1] * dv + g[..., 2] * dw

    a, b, c = _fade(fu), _fade(fv), _fade(fw)

    def layer(zi: int, dw: float) -> np.ndarray:
        top = corner(zi, y0, x0, fu, fv, dw) * (1 - a) + corner(zi, y0, x1, fu - 1, fv, dw) * a
        bottom = corner(zi, y1, x0, fu, fv - 1, dw) * (1 - a) + corner(zi, y1, x1, fu - 1, fv - 1, dw) * a
        return top * (1 - b) + bottom * b

    return layer(z0, fw) * (1 - c) + layer(z1, fw - 1) * c


class Noise3DBlock(Block[Noise3DConfig, Noise3DRuntime]):
    """Two octaves of 3D gradient noise, shown as a 2D slice that moves through the
    third axis: the blobs grow, shrink and merge where they are rather than sliding.
    The lattice repeats along that axis and the slice crosses exactly one repeat per
    ``loop``, so the animation comes back to where it started. ``reshuffle`` picks a
    new pattern."""

    Runtime = Noise3DRuntime
    triggers = ("reshuffle",)

    def __init__(self, id: str, config: BlockConfig[Noise3DConfig, Noise3DRuntime], patchbay: PipelinePatchbay) -> None:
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
        """The noise period across the picture (in cells) and every pixel's position, in cells."""
        period = max(4, math.ceil(max(self.width, self.height) / scale) + 1)
        ys, xs = np.mgrid[0 : self.height, 0 : self.width]
        return period, (xs + 0.5) / scale, (ys + 0.5) / scale

    @staticmethod
    def depth(rt: Noise3DRuntime) -> int:
        """Lattice cells along the time axis: the slice crosses them all in one loop."""
        return max(2, round(rt.evolve * rt.loop))

    def _shuffle(self) -> None:
        """A new pattern. The lattices depend on the periods, so they're made on demand."""
        self._seed = int(self._rng.integers(2**63))
        self._grads: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _lattices(self, period: int, depth: int) -> tuple[np.ndarray, np.ndarray]:
        key = (period, depth)
        if key not in self._grads:
            rng = np.random.default_rng([self._seed, period, depth])
            self._grads = {key: (gradients3(rng, depth, period), gradients3(rng, 2 * depth, 2 * period))}
        return self._grads[key]

    def on_runtime_config(self, new: Noise3DRuntime, old: Noise3DRuntime) -> None:
        if new.scale != old.scale:
            self._field = self._make_field(new.scale)  # swapped in one step
        if new.loop != old.loop:  # keep the place in the loop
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
        depth = self.depth(rt)
        fine, finer = self._lattices(period, depth)
        w = self._t / self._steps * depth
        n = perlin3(u, v, w, fine) + 0.5 * perlin3(2 * u, 2 * v, 2 * w, finer)
        x = np.clip(0.5 + rt.contrast * n * 0.6, 0, 1)
        return x * x * (3 - 2 * x)  # smoothstep: softer mid-tones

    def tick(self) -> None:
        rt = self.runtime
        data = colorize(self.values(), rt.colors, rt.blend)
        self.emit(self.config.output, Frame(data, seq=self.seq))
        self.seq += 1
        self._t = (self._t + 1) % self._steps


class Noise3DPlugin(Plugin[BlockConfig[Noise3DConfig, Noise3DRuntime], Noise3DBlock]):
    """Source: a slice of 3D noise coloured from a list of colours, evolving in place and looping. Sized and timed by its output's spec."""

    Config = BlockConfig[Noise3DConfig, Noise3DRuntime]

    def new(self, id: str, config: BlockConfig[Noise3DConfig, Noise3DRuntime], patchbay: PipelinePatchbay) -> Noise3DBlock:
        return Noise3DBlock(id, config, patchbay)
