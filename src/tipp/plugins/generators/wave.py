"""A source of waves that cross the image at any angle, one per ``spawn`` trigger."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import RGB, BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame, blank, over, to_uint8
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin

class WaveRuntime(RuntimeConfig):
    angle: float = Field(
        0.0, ge=0, le=360,
        description="direction new waves travel, in degrees: 0 left→right, 90 top→bottom, 180 right→left, 270 bottom→top",
    )
    speed: float = Field(30.0, gt=0, le=1000, description="pixels per second, for new waves")
    front_color: RGB = Field((255, 255, 255), description="colour at the leading edge of new waves, as [r, g, b], each 0-255")
    back_color: RGB = Field(
        (255, 255, 255), description="colour at the trailing edge of new waves; the band blends between the two"
    )
    width: float = Field(4.0, gt=0, le=200, description="width of new waves in pixels")
    softness: float = Field(
        1.0, ge=0, le=1, description="how much of the band fades out: 0 a hard-edged solid band, 1 soft all the way to the centre"
    )


class WaveConfig(BaseConfig):
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")
    max_waves: int = Field(32, ge=1, le=1000, description="waves at once; spawning more drops the oldest")


@dataclass(slots=True)
class Wave:
    """One wave, with the settings it was spawned with. ``pos`` is its centre, in
    pixels along its direction of travel from the first corner it reaches."""

    angle: float
    step: float  # pixels per tick
    front: RGB  # colour at the leading edge
    back: RGB  # colour at the trailing edge
    width: float
    softness: float
    pos: float


class WaveBlock(Block[WaveConfig, WaveRuntime]):
    """Each ``spawn`` trigger sends a soft band of colour across the image, travelling
    at ``angle`` (its front at right angles to that), blending from ``front_color`` at
    its leading edge to ``back_color`` at its trailing edge; ``clear`` removes every wave. A wave keeps the
    settings it was spawned with. Everything outside the waves is see-through."""

    Runtime = WaveRuntime
    triggers = ("spawn", "clear")

    def __init__(self, id: str, config: BlockConfig[WaveConfig, WaveRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.width, self.height, self.tick_fps = spec.width, spec.height, spec.fps
        self.waves: deque[Wave] = deque(maxlen=self.config.max_waves)  # oldest first; only the block's thread uses it
        self._geometry: dict[float, tuple[np.ndarray, float]] = {}  # angle -> (distance per pixel, length)

    def start(self) -> None:
        self.seq = 0
        self.waves.clear()

    def on_trigger(self, name: str) -> None:
        if name == "clear":
            self.waves.clear()
            return
        rt = self.runtime  # read once: set_runtime_config may swap it at any time
        assert self.tick_fps is not None
        self.waves.append(Wave(rt.angle, rt.speed / self.tick_fps, rt.front_color, rt.back_color, rt.width, rt.softness, pos=-rt.width / 2))

    def geometry(self, angle: float) -> tuple[np.ndarray, float]:
        """For waves at ``angle``: each pixel's distance along the direction of travel,
        from the first corner reached (H×W), and the distance to the last corner."""
        if angle not in self._geometry:
            if len(self._geometry) > 64:  # many live angle changes: forget the old ones
                self._geometry.clear()
            rad = np.deg2rad(angle)
            dx, dy = np.round(np.cos(rad), 12), np.round(np.sin(rad), 12)  # 90° is exactly (0, 1)
            ys, xs = np.mgrid[0 : self.height, 0 : self.width]
            dist = xs * dx + ys * dy
            corners = [0.0, (self.width - 1) * dx, (self.height - 1) * dy, (self.width - 1) * dx + (self.height - 1) * dy]
            dist = np.round(dist - min(corners), 9)
            self._geometry[angle] = (dist, float(max(corners) - min(corners)))
        return self._geometry[angle]

    def render(self) -> np.ndarray:
        """The current waves as an H×W×4 frame."""
        buf = blank(self.height, self.width)
        for wave in self.waves:
            half = wave.width / 2
            if wave.pos + half < 0:
                continue  # not on screen yet
            dist, _ = self.geometry(wave.angle)
            d = np.abs(dist - wave.pos)  # each pixel's distance from the wave's centre
            if not (d <= half).any():
                continue
            core = (1 - wave.softness) * half  # solid out to here, then fades to clear at half
            if half > core:
                fade = 0.5 * (1 + np.cos(np.pi * np.clip((d - core) / (half - core), 0, 1)))
                alpha = np.where(d <= half, fade, 0.0)
            else:
                alpha = (d <= half).astype(float)
            layer = np.empty((self.height, self.width, 4), np.uint8)
            if wave.front == wave.back:
                layer[..., :3] = wave.front
            else:
                t = np.clip((wave.pos + half - dist) / wave.width, 0, 1)[..., None]  # 0 leading edge, 1 trailing
                front, back = np.array(wave.front, float), np.array(wave.back, float)
                layer[..., :3] = (front + (back - front) * t).round()
            layer[..., 3] = np.clip((alpha * 255).round(), 0, 255)
            over(buf, layer)
        return to_uint8(buf)

    def tick(self) -> None:
        self.emit(self.config.output, Frame(self.render(), seq=self.seq))
        self.seq += 1
        for wave in self.waves:
            wave.pos += wave.step
        # drop the waves that have left the far side (any of them: speeds differ)
        self.waves = deque((w for w in self.waves if w.pos - w.width / 2 <= self.geometry(w.angle)[1]), maxlen=self.config.max_waves)


class WavePlugin(Plugin[BlockConfig[WaveConfig, WaveRuntime], WaveBlock]):
    """Source: waves crossing the image at any angle on a `spawn` trigger; see-through elsewhere. Sized and timed by its output's spec."""

    Config = BlockConfig[WaveConfig, WaveRuntime]

    def new(self, id: str, config: BlockConfig[WaveConfig, WaveRuntime], patchbay: PipelinePatchbay) -> WaveBlock:
        return WaveBlock(id, config, patchbay)
