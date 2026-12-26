"""A sink that keeps the newest frame of each input, for looking at.

Fan an output out to it in the patchbay (``mix.out: [cut.in, dbg.picture]``) and the
``debug`` web plugin streams what arrives to the web panel's graph. Optional
``outputs`` pass inputs on unchanged, so a debug block can also sit inline in a chain.
"""

from __future__ import annotations

import threading

import numpy as np
from pydantic import Field, model_validator

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortId, PortRefs
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class DebugConfig(BaseConfig):
    inputs: PortRefs = Field(description="inputs to watch: 'group.port', a list, or {group: port | [ports]}")
    outputs: dict[PortId, PortId] = Field(
        {},
        description="optional pass-through: output -> the input it repeats, e.g. {dbg.out: dbg.in}; "
        "input and output ids are separate, so {dbg.in: dbg.in} works too",
    )

    @model_validator(mode="after")
    def _outputs_repeat_inputs(self) -> DebugConfig:
        for out, inp in self.outputs.items():
            if inp not in self.inputs:
                raise ValueError(f"output {out} repeats {inp}, which is not one of the inputs")
        return self


class DebugBlock(Block[DebugConfig]):
    """Sink, or pass-through: keeps each input's newest frame (and how many arrived) for
    ``latest``, and sends it on unchanged on any ``outputs`` that repeat that input."""

    def __init__(self, id: str, config: BlockConfig[DebugConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        for port in self.config.inputs:
            self.bind_input(port)
        self._through: dict[str, list[str]] = {}
        for out, inp in self.config.outputs.items():
            o, i = self.bind_output(out).spec, self._inputs[inp].spec
            if any(a is not None and b is not None and a != b for a, b in ((o.width, i.width), (o.height, i.height))):
                raise ConfigError(f"output {out} must be {i.width}x{i.height} like its input {inp}; it is {o.width}x{o.height}")
            self._through.setdefault(inp, []).append(out)
        self._lock = threading.Lock()
        self._latest: dict[str, tuple[int, np.ndarray]] = {}

    def on_frame(self, port: str, frame: Frame) -> None:
        with self._lock:  # the web plugin reads from its own thread
            n = self._latest[port][0] + 1 if port in self._latest else 1
            self._latest[port] = (n, frame.data)  # frames are handed over, so keeping the array is safe
        for out in self._through.get(port, ()):
            self.emit(out, frame)  # passed on as is: frames are never changed once sent

    def latest(self, port: str) -> tuple[int, np.ndarray] | None:
        """``(frames received, newest frame)`` for an input, or None before its first frame."""
        with self._lock:
            return self._latest.get(port)


class DebugPlugin(Plugin[BlockConfig[DebugConfig], DebugBlock]):
    """Sink or pass-through: keeps the newest frame of each of its `inputs` for the debug web plugin to show; optional `outputs` repeat inputs."""

    Config = BlockConfig[DebugConfig]

    def new(self, id: str, config: BlockConfig[DebugConfig], patchbay: PipelinePatchbay) -> DebugBlock:
        return DebugBlock(id, config, patchbay)
