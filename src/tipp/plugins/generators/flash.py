"""A source that flashes a colour ``count`` times on a ``flash`` trigger; see-through otherwise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, Color, ConfigError, PortRef, RuntimeConfig, to_rgba
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class FlashRuntime(RuntimeConfig):
    color: Color = Field((255, 255, 255), description="colour of the flashes: [r, g, b] or [r, g, b, a]")
    rate: float = Field(
        4.0, gt=0, le=60, description="flashes per second (more than half the output's fps can't show as separate flashes)"
    )
    duty: float = Field(0.5, gt=0, le=1, description="how much of each flash is lit: 0.5 half on, half off; 1 solid")
    count: int = Field(3, ge=1, le=10000, description="flashes per trigger")
    fade: float = Field(
        1.0, ge=0, le=1,
        description="how much of each lit part fades: half up, half down; 0 hard on/off, 1 a smooth swell with no flat top",
    )


class FlashConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")


@dataclass(slots=True)
class Run:
    """One triggered run of flashes, with the settings it was started with."""

    lit: np.ndarray  # the frame shown while lit
    period: float  # ticks per flash
    on: float  # ticks lit at the start of each flash
    end: float  # ticks until the run is over
    fade: float  # share of the lit part spent fading, half up and half down
    n: int = 0  # ticks since the trigger


class FlashBlock(Block[FlashConfig, FlashRuntime]):
    """Each ``flash`` trigger flashes ``color`` ``count`` times at ``rate`` flashes per
    second, lit for ``duty`` of each and fading up and down over ``fade`` of that;
    ``stop`` ends it. See-through between flashes and
    when idle, so it layers over a picture. A run keeps the settings it started with;
    firing ``flash`` again restarts it."""

    Runtime = FlashRuntime
    triggers = ("flash", "stop")

    def __init__(self, id: str, config: BlockConfig[FlashConfig, FlashRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.width, self.height, self.tick_fps = spec.width, spec.height, spec.fps
        self.clear = np.zeros((self.height, self.width, 4), np.uint8)  # never changed: sent as is
        self.run: Run | None = None  # only the block's thread uses it

    def start(self) -> None:
        self.seq = 0
        self.run = None

    def on_trigger(self, name: str) -> None:
        if name == "stop":
            self.run = None
            return
        rt = self.runtime  # read once: set_runtime_config may swap it at any time
        assert self.tick_fps is not None
        lit = np.empty((self.height, self.width, 4), np.uint8)
        lit[:] = to_rgba(rt.color)
        period = self.tick_fps / rt.rate
        self.run = Run(lit, period, rt.duty * period, rt.count * period, rt.fade)

    def faded(self, run: Run, u: float) -> np.ndarray:
        """The lit frame ``u`` ticks into a flash, its alpha eased up and down by ``fade``."""
        h = run.fade / 2
        if h == 0:
            return run.lit
        x = (u + 0.5) / run.on  # the middle of this tick, across the lit part
        env = min(1.0, x / h, (1 - x) / h)
        if env >= 1:
            return run.lit
        env = max(env, 0.0)
        alpha = round(float(run.lit[0, 0, 3]) * env * env * (3 - 2 * env))  # smoothstep
        if alpha == 0:
            return self.clear
        data = run.lit.copy()
        data[..., 3] = alpha
        return data

    def tick(self) -> None:
        run, data = self.run, self.clear
        if run is not None:
            u = run.n % run.period
            if run.n < run.end and u < run.on:
                data = self.faded(run, u)
            run.n += 1
            if run.n >= run.end:
                self.run = None
        self.emit(self.config.output, Frame(data, seq=self.seq))
        self.seq += 1


class FlashPlugin(Plugin[BlockConfig[FlashConfig, FlashRuntime], FlashBlock]):
    """Source: flashes a colour `count` times at `rate`, fading up and down, on a `flash` trigger; see-through otherwise. Sized and timed by its output's spec."""

    Config = BlockConfig[FlashConfig, FlashRuntime]

    def new(self, id: str, config: BlockConfig[FlashConfig, FlashRuntime], patchbay: PipelinePatchbay) -> FlashBlock:
        return FlashBlock(id, config, patchbay)
