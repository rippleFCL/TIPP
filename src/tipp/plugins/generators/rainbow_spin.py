"""A scrolling rainbow whose direction turns over time, sized and timed by its output's spec."""

from __future__ import annotations

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame, with_alpha
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin
from tipp.plugins.generators.rainbow import hue_to_rgb


class RainbowSpinRuntime(RuntimeConfig):
    speed: float = Field(0.25, description="rainbow scrolls per second (negative reverses)")
    spread: float = Field(1.0, gt=0, description="full rainbows across the width")
    brightness: float = Field(1.0, ge=0, le=1, description="0-1")
    angle: float = Field(
        0.0, ge=0, le=360,
        description="starting direction the colours run in, in degrees, as wave's angle: 0 along the width, 90 along the height",
    )
    spin: float = Field(10.0, ge=-3600, le=3600, description="degrees the direction turns per second (negative turns the other way, 0 holds it)")


class RainbowSpinConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")


class RainbowSpinBlock(Block[RainbowSpinConfig, RainbowSpinRuntime]):
    """The rainbow source, but its bands run at an angle that turns about the
    picture's centre at ``spin`` degrees per second. Scroll and turn both accumulate,
    so changing ``speed`` or ``spin`` live never makes the picture jump."""

    Runtime = RainbowSpinRuntime

    def __init__(self, id: str, config: BlockConfig[RainbowSpinConfig, RainbowSpinRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.width, self.height, self.tick_fps = spec.width, spec.height, spec.fps
        ys, xs = np.mgrid[0 : spec.height, 0 : spec.width]
        # positions from the centre, in widths, so the rainbow turns about the middle
        self._x = (xs - (spec.width - 1) / 2) / spec.width
        self._y = (ys - (spec.height - 1) / 2) / spec.width

    def start(self) -> None:
        self.seq = 0
        self.phase = 0.0  # rainbow scrolls, accumulated
        self.turn = 0.0  # degrees turned since start, accumulated

    def direction(self) -> float:
        """The current angle, in degrees 0-360."""
        return (self.runtime.angle + self.turn) % 360

    def tick(self) -> None:
        assert self.tick_fps is not None
        rt = self.runtime  # read once: set_runtime_config may swap it at any time
        rad = np.deg2rad((rt.angle + self.turn) % 360)
        along = self._x * np.cos(rad) + self._y * np.sin(rad)
        rgb = hue_to_rgb(along * rt.spread - self.phase) * (255 * rt.brightness)
        self.phase = (self.phase + rt.speed / self.tick_fps) % 1.0
        self.turn = (self.turn + rt.spin / self.tick_fps) % 360
        self.emit(self.config.output, Frame(with_alpha(rgb.round().astype(np.uint8)), seq=self.seq))
        self.seq += 1


class RainbowSpinPlugin(Plugin[BlockConfig[RainbowSpinConfig, RainbowSpinRuntime], RainbowSpinBlock]):
    """Source: a scrolling rainbow whose direction turns over time, at its output's size and fps."""

    Config = BlockConfig[RainbowSpinConfig, RainbowSpinRuntime]

    def new(self, id: str, config: BlockConfig[RainbowSpinConfig, RainbowSpinRuntime], patchbay: PipelinePatchbay) -> RainbowSpinBlock:
        return RainbowSpinBlock(id, config, patchbay)
