"""Show one of several inputs, crossfading when the selection changes."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortRef, PortRefs, RuntimeConfig
from tipp.frame import Frame, crossfade
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class SwitchRuntime(RuntimeConfig):
    selected: str | None = Field(None, description="the input to show; default: the first")
    fade: float = Field(0.5, ge=0, le=60, description="seconds to crossfade to a newly selected input (0: cut)")


class SwitchConfig(BaseConfig):
    inputs: PortRefs = Field(description="the inputs to choose from: 'group.port', a list, or {group: port | [ports]}")
    output: PortRef = Field(description="output to emit on; its spec must set width, height and fps")


class SwitchBlock(Block[SwitchConfig, SwitchRuntime]):
    """Keeps each input's newest frame and, at its output's fps, sends the selected
    one. Selecting another input crossfades to it over ``fade`` seconds. An input
    that hasn't sent anything yet shows as see-through."""

    Runtime = SwitchRuntime

    def __init__(self, id: str, config: BlockConfig[SwitchConfig, SwitchRuntime], patchbay: PipelinePatchbay) -> None:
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
                    raise ConfigError(f"input {id_} {field} {got} != output {self.config.output} {field} {want}; switch doesn't resize")
        initial = self.default_runtime
        if initial.selected is None:
            initial = initial.model_copy(update={"selected": self.config.inputs[0]})
        self._check(initial)
        self.default_runtime = self.runtime = initial
        self._latest: dict[str, np.ndarray] = {}  # newest frame per input; only the block's thread uses these
        self._showing = initial.selected
        self._fading_from: str | None = None
        self._progress = 1.0

    def _check(self, rt: SwitchRuntime) -> None:
        if rt.selected not in self.config.inputs:
            raise ConfigError(f"selected must be one of: {', '.join(self.config.inputs)} (got {rt.selected!r})")

    def on_runtime_config(self, new: SwitchRuntime, old: SwitchRuntime) -> None:
        self._check(new)

    def runtime_schema(self) -> dict[str, Any] | None:
        schema = super().runtime_schema()
        assert schema is not None
        selected = dict(schema["properties"]["selected"])
        selected.pop("anyOf", None)
        selected.update(type="string", enum=list(self.config.inputs))  # a dropdown of this block's inputs
        schema["properties"] = {**schema["properties"], "selected": selected}
        return schema

    def start(self) -> None:
        self.seq = 0
        self._latest.clear()
        self._showing, self._fading_from, self._progress = self.runtime.selected, None, 1.0

    def on_frame(self, port: str, frame: Frame) -> None:
        if frame.data.shape[:2] != (self.height, self.width):
            h, w = frame.data.shape[:2]
            raise ValueError(f"frame on {port} is {w}x{h}, expected {self.width}x{self.height}")
        self._latest[port] = frame.data

    def _frame(self, port: str | None) -> np.ndarray:
        data = self._latest.get(port) if port is not None else None
        return data if data is not None else np.zeros((self.height, self.width, 4), np.uint8)

    def tick(self) -> None:
        rt = self.runtime  # read once: set_runtime_config may swap it at any time
        assert self.tick_fps is not None
        if rt.selected != self._showing:  # start a fade from what was being shown (or faded to)
            self._fading_from, self._showing = self._showing, rt.selected
            self._progress = 0.0 if rt.fade > 0 else 1.0
        if self._progress < 1:
            self._progress = min(1.0, self._progress + 1 / (rt.fade * self.tick_fps)) if rt.fade > 0 else 1.0
            p = self._progress
            data = crossfade(self._frame(self._fading_from), self._frame(self._showing), p * p * (3 - 2 * p))
        else:
            data = self._frame(self._showing).copy()  # the input's frame may be sent again next tick
        self.emit(self.config.output, Frame(data, seq=self.seq))
        self.seq += 1


class SwitchPlugin(Plugin[BlockConfig[SwitchConfig, SwitchRuntime], SwitchBlock]):
    """Mixer: sends the `selected` one of its `inputs`, crossfading on a change, at its output's fps."""

    Config = BlockConfig[SwitchConfig, SwitchRuntime]

    def new(self, id: str, config: BlockConfig[SwitchConfig, SwitchRuntime], patchbay: PipelinePatchbay) -> SwitchBlock:
        return SwitchBlock(id, config, patchbay)
