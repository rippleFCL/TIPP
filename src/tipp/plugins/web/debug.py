"""The ``debug`` web plugin: stream what debug blocks receive to the web panel.

Mounted by the ``webserver`` system plugin, at /debug by default:

    GET  /taps                                        every debug block's inputs and their specs
    WS   /taps/{pipeline}/{block}/{port}/stream?fps=N   the input's frames as they arrive

Each WebSocket message is one frame: width and height as little-endian u16, then
width x height x 4 bytes of RGBA (straight alpha), row by row as the preview shows
them from the top. With ``origin: bottom_left`` (the default) y 0 is the bottom row
and y grows upwards, so the rows are sent last row first; ``top_left`` sends them
as stored (y 0 at the top, growing down). A frame
is sent only when a new one arrived, at most ``fps`` (capped by ``max_fps``) a
second. An unknown block or input closes the socket with code 4404.
"""

from __future__ import annotations

import asyncio
import struct
from typing import Any, Literal

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import Field

from tipp.config import BaseConfig
from tipp.pipeline import Engine, PipelineError
from tipp.plugins.outputs.debug import DebugBlock
from tipp.web import WebPlugin

NOT_FOUND = 4404  # WebSocket close code: no such tap


class DebugWebConfig(BaseConfig):
    max_fps: float = Field(30, ge=1, le=60, description="most frames a second sent on one stream")
    origin: Literal["bottom_left", "top_left"] = Field(
        "bottom_left", description="where x 0, y 0 shows: bottom_left (y up, like a wall) or top_left (y down, like a screen)"
    )


def create_router(engine: Engine, max_fps: float, origin: str = "bottom_left") -> APIRouter:
    """The debug blueprint for one engine; routes are relative to its mount prefix."""
    router = APIRouter()

    @router.get("/taps")
    def taps() -> dict[str, Any]:
        """Every debug block, keyed pipeline/block: its inputs and their specs."""
        return {
            key: {port.id: {"spec": str(port.spec)} for port in b.inputs.values()}
            for key, b in engine.blocks().items()
            if isinstance(b, DebugBlock)
        }

    @router.websocket("/taps/{pipeline}/{block}/{port}/stream")
    async def stream(ws: WebSocket, pipeline: str, block: str, port: str, fps: float = max_fps) -> None:
        try:
            tap = engine.block(pipeline, block, DebugBlock)
        except (PipelineError, TypeError) as e:  # no such block, or not a debug block
            await ws.close(NOT_FOUND, str(e)[:120])
            return
        if port not in tap.config.inputs:
            await ws.close(NOT_FOUND, f"{pipeline}/{block} has no input {port!r}")
            return
        await ws.accept()
        period = 1 / min(max(fps, 0.1), max_fps)
        sent = 0
        reader = asyncio.ensure_future(ws.receive())  # notices the client leaving
        try:
            while not reader.done():
                latest = tap.latest(port)
                if latest is not None and latest[0] != sent:
                    sent, data = latest
                    h, w = data.shape[:2]
                    rows = data[::-1] if origin == "bottom_left" else data  # y 0 at the bottom: send the last row first
                    await ws.send_bytes(struct.pack("<HH", w, h) + rows.tobytes())
                await asyncio.wait({reader}, timeout=period)
        except WebSocketDisconnect, RuntimeError:  # client gone mid-send
            pass
        finally:
            reader.cancel()

    return router


class DebugWebPlugin(WebPlugin[DebugWebConfig]):
    """Stream the frames debug blocks receive, over WebSockets."""

    Config = DebugWebConfig

    def router(self, engine: Engine) -> APIRouter:
        return create_router(engine, self.config.max_fps, self.config.origin)
