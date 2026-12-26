"""A filter that only passes a frame on when some pixel has changed."""

from __future__ import annotations

import time

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class BufferRuntime(RuntimeConfig):
    keepalive: float = Field(
        0.0, ge=0, le=3600,
        description="resend the last frame after this many seconds without a change (0: never); "
        "e.g. 1 before a WLED, which falls back to its own effect after its timeout",
    )


class BufferConfig(BaseConfig):
    input: PortRef = Field(description="frames to pass on when they change")
    output: PortRef = Field(description="output to emit on; its width and height, if set, must match the input's")


class BufferBlock(Block[BufferConfig, BufferRuntime]):
    """Filter: passes a frame on, unchanged, only when it differs from the last one sent
    (any pixel, alpha included); with ``keepalive``, also resends the last frame after
    that long without a change."""

    Runtime = BufferRuntime
    tick_fps = 10.0  # checks the keep-alive

    def __init__(self, id: str, config: BlockConfig[BufferConfig, BufferRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        i = self.bind_input(self.config.input).spec
        o = self.bind_output(self.config.output).spec
        if any(a is not None and b is not None and a != b for a, b in ((o.width, i.width), (o.height, i.height))):
            raise ConfigError(
                f"output {self.config.output} must be {i.width}x{i.height} like input {self.config.input}; "
                f"it is {o.width}x{o.height}"
            )
        self.last: Frame | None = None  # only the block's thread uses these
        self.last_sent = 0.0
        self.sent = self.dropped = 0

    def start(self) -> None:
        self.last = None  # the first frame after a start always goes through

    def on_frame(self, port: str, frame: Frame) -> None:
        last = self.last
        if last is not None and last.data.shape == frame.data.shape and np.array_equal(last.data, frame.data):
            self.dropped += 1
            return
        self._send(frame)

    def tick(self) -> None:
        keepalive = self.runtime.keepalive
        if keepalive > 0 and self.last is not None and time.monotonic() - self.last_sent >= keepalive:
            self._send(self.last)

    def _send(self, frame: Frame) -> None:
        self.emit(self.config.output, frame)  # passed on as is: frames are never changed once sent
        self.last, self.last_sent = frame, time.monotonic()
        self.sent += 1


class BufferPlugin(Plugin[BlockConfig[BufferConfig, BufferRuntime], BufferBlock]):
    """Filter: passes frames on only when a pixel changed; optional `keepalive` resends the last one."""

    Config = BlockConfig[BufferConfig, BufferRuntime]

    def new(self, id: str, config: BlockConfig[BufferConfig, BufferRuntime], patchbay: PipelinePatchbay) -> BufferBlock:
        return BufferBlock(id, config, patchbay)
