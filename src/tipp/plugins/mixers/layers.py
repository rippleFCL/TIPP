"""Stack several inputs into one frame, alpha-blending each over the ones below."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, Color, ConfigError, PortRef, PortRefs, RuntimeConfig, to_rgba
from tipp.frame import Frame, blank, over, to_uint8
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin

Opacity = Annotated[float, Field(ge=0, le=1)]


class LayersRuntime(RuntimeConfig):
    opacity: list[Opacity] = Field(
        default_factory=list, description="opacity of each input, 0-1, bottom to top; missing ones are 1"
    )


class LayersConfig(BaseConfig):
    inputs: PortRefs = Field(description="the layers, bottom to top: 'group.port', a list, or {group: port | [ports]}")
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")
    background: Color = Field((0, 0, 0, 0), description="under every layer: [r, g, b] or [r, g, b, a]")


class LayersBlock(Block[LayersConfig, LayersRuntime]):
    """Keeps each input's newest frame and, at its output's fps, composites them:
    background, then the first input, ..., the last input on top. An input that
    hasn't sent anything yet is left out."""

    Runtime = LayersRuntime

    def __init__(self, id: str, config: BlockConfig[LayersConfig, LayersRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_output(self.config.output).spec
        if spec.width is None or spec.height is None or spec.fps is None:
            raise ConfigError(f"output {self.config.output} must set width, height and fps in the patchbay (has {spec})")
        self.width, self.height, self.tick_fps = spec.width, spec.height, spec.fps
        for id_ in self.config.inputs:
            inp = self.bind_input(id_).spec
            for field, want in (("width", self.width), ("height", self.height)):
                got = getattr(inp, field)
                if got is not None and got != want:
                    raise ConfigError(f"input {id_} {field} {got} != output {self.config.output} {field} {want}; layers doesn't resize")
        self.default_runtime = self.runtime = self._padded(self.default_runtime)
        self._background = to_rgba(self.config.background)
        self._latest: dict[str, np.ndarray] = {}  # newest frame per input; only the block's thread uses it

    def _padded(self, rt: LayersRuntime) -> LayersRuntime:
        n = len(self.config.inputs)
        if len(rt.opacity) > n:
            raise ConfigError(f"opacity has {len(rt.opacity)} values but there are {n} inputs (one per input, bottom to top)")
        return rt.model_copy(update={"opacity": [*rt.opacity, *[1.0] * (n - len(rt.opacity))]})

    def on_runtime_config(self, new: LayersRuntime, old: LayersRuntime) -> None:
        n = len(self.config.inputs)
        if len(new.opacity) != n:
            raise ConfigError(f"opacity needs {n} values (one per input, bottom to top), got {len(new.opacity)}")

    def on_frame(self, port: str, frame: Frame) -> None:
        if frame.data.shape[:2] != (self.height, self.width):
            h, w = frame.data.shape[:2]
            raise ValueError(f"frame on {port} is {w}x{h}, expected {self.width}x{self.height}")
        self._latest[port] = frame.data

    def start(self) -> None:
        self.seq = 0
        self._latest.clear()

    def tick(self) -> None:
        opacity = self.runtime.opacity  # read once: set_runtime_config may swap it at any time
        buf = blank(self.height, self.width, self._background)
        for port, alpha in zip(self.config.inputs, opacity, strict=True):
            if (data := self._latest.get(port)) is not None and alpha > 0:
                over(buf, data, alpha)
        self.emit(self.config.output, Frame(to_uint8(buf), seq=self.seq))
        self.seq += 1


class LayersPlugin(Plugin[BlockConfig[LayersConfig, LayersRuntime], LayersBlock]):
    """Mixer: alpha-blends its `inputs` bottom to top, each at a runtime opacity, at its output's fps."""

    Config = BlockConfig[LayersConfig, LayersRuntime]

    def new(self, id: str, config: BlockConfig[LayersConfig, LayersRuntime], patchbay: PipelinePatchbay) -> LayersBlock:
        return LayersBlock(id, config, patchbay)
