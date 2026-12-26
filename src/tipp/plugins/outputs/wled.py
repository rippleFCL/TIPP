"""Stream frames to a WLED controller over UDP (realtime DNRGB protocol).

The input must be one row of pixels (height 1): pixel ``x`` lights LED
``start + x``. Width and fps can be anything. See-through pixels are shown
against black, so alpha dims an LED. WLED shows the stream while
packets keep arriving and goes back to its own effect ``timeout`` seconds after
they stop.
"""

from __future__ import annotations

import logging
import socket

import numpy as np
from pydantic import Field

from tipp.block import Block
from tipp.config import BaseConfig, BlockConfig, ConfigError, PortRef, RuntimeConfig
from tipp.frame import Frame
from tipp.patchbay import PipelinePatchbay
from tipp.plugin import Plugin

log = logging.getLogger(__name__)

DNRGB = 4  # protocol id: 16-bit start index, then RGB triplets
MAX_LEDS = 489  # per packet, per the WLED docs


def dnrgb_packets(row: np.ndarray, start: int = 0, timeout: int = 2) -> list[bytes]:
    """DNRGB packets for ``row`` (N x 3 uint8), lighting LEDs from ``start``."""
    rgb = np.ascontiguousarray(row, dtype=np.uint8)
    packets = []
    for offset in range(0, len(rgb), MAX_LEDS):
        index = start + offset
        header = bytes([DNRGB, timeout, (index >> 8) & 0xFF, index & 0xFF])
        packets.append(header + rgb[offset : offset + MAX_LEDS].tobytes())
    return packets


class WledRuntime(RuntimeConfig):
    host: str = Field(description="WLED address, e.g. 192.168.1.50 or wled.local")
    port: int = Field(21324, ge=1, le=65535, description="WLED realtime UDP port")
    start: int = Field(0, ge=0, le=65535, description="LED index that pixel 0 lights")
    timeout: int = Field(2, ge=1, le=255, description="seconds WLED keeps the stream after the last packet (255 = forever)")


class WledConfig(BaseConfig):
    input: PortRef = Field(description="input to show; its spec must have height 1")


class WledBlock(Block[WledConfig, WledRuntime]):
    Runtime = WledRuntime

    def __init__(self, plugin: WledPlugin, id: str, config: BlockConfig[WledConfig, WledRuntime], patchbay: PipelinePatchbay) -> None:
        super().__init__(id, config, patchbay)
        spec = self.bind_input(self.config.input).spec
        if spec.height != 1:
            got = "any height" if spec.height is None else f"height {spec.height}"
            raise ConfigError(f"input {self.config.input} must have height 1 (one row of LEDs); it has {got}")
        self.plugin = plugin
        self.address = (self.runtime.host, self.runtime.port)
        self.frames = 0
        self._failed = False

    def on_runtime_config(self, new: WledRuntime, old: WledRuntime) -> None:
        if (new.host, new.port) != (old.host, old.port):
            try:  # refuse a host we can't resolve, rather than switching to it and failing every frame
                socket.getaddrinfo(new.host, new.port, socket.AF_INET, socket.SOCK_DGRAM)
            except OSError as e:
                raise ConfigError(f"can't resolve {new.host}: {e}") from None
            self.address = (new.host, new.port)
            self._failed = False
            log.info("%s: now sending to %s:%d", self.owner, *self.address)

    def on_frame(self, port: str, frame: Frame) -> None:
        rt = self.runtime
        try:
            for packet in dnrgb_packets(frame.flatten()[0], rt.start, rt.timeout):
                self.plugin.sock.sendto(packet, self.address)
        except OSError as e:  # e.g. host unreachable, DNS failure: keep trying, log once
            if not self._failed:
                log.warning("%s: can't send to %s:%d: %s", self.owner, *self.address, e)
                self._failed = True
            return
        if self._failed:
            log.info("%s: sending to %s:%d again", self.owner, *self.address)
            self._failed = False
        self.frames += 1


class WledPlugin(Plugin[BlockConfig[WledConfig, WledRuntime], WledBlock]):
    """Sink: streams a one-row input to a WLED controller over UDP."""

    Config = BlockConfig[WledConfig, WledRuntime]

    def load(self) -> None:
        # One socket shared by every WLED block.
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def unload(self) -> None:
        self.sock.close()

    def new(self, id: str, config: BlockConfig[WledConfig, WledRuntime], patchbay: PipelinePatchbay) -> WledBlock:
        return WledBlock(self, id, config, patchbay)
