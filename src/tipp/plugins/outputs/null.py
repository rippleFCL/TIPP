"""A sink that throws frames away, counting them."""

from __future__ import annotations

import threading

from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, PortRefs
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin


class NullConfig(BaseConfig):
    inputs: PortRefs = Field(
        description="inputs to consume: 'group.port', a list, or {group: port | [ports]}"
    )


class NullBlock(Block[NullConfig]):
    def __init__(self, plugin: NullPlugin, id: str, config: BlockConfig[NullConfig], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        self.plugin = plugin
        for port in self.config.inputs:
            self.bind_input(port)
        self.count = dict.fromkeys(self.config.inputs, 0)

    def on_frame(self, port: str, frame: Frame) -> None:
        self.count[port] += 1
        self.plugin.add_to_total()


class NullPlugin(Plugin[BlockConfig[NullConfig], NullBlock]):
    """Sink: discards frames, counting them. Binds every port in `inputs`."""

    Config = BlockConfig[NullConfig]

    def load(self) -> None:
        self.total = 0  # frames swallowed by all null blocks: plugin-wide state
        self._lock = threading.Lock()

    def add_to_total(self) -> None:
        with self._lock:
            self.total += 1

    def new(self, id: str, config: BlockConfig[NullConfig], patchbay: PipelinePatchbay) -> NullBlock:
        return NullBlock(self, id, config, patchbay)
