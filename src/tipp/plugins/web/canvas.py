"""The ``canvas`` web plugin: draw on canvas blocks over HTTP.

Mounted by the ``webserver`` system plugin, at /canvas by default:

    GET    /canvases                         every canvas block: width, height, fps
    GET    /canvases/{pipeline}/{block}/frame       the frame as JSON rows of [r, g, b, a]
    GET    /canvases/{pipeline}/{block}/frame.rgba  the frame as raw bytes: W*H*4, row by row
    GET    /canvases/{pipeline}/{block}/frame.rgb   W*H*3 bytes, shown against black
    PUT    /canvases/{pipeline}/{block}/frame       replace it: raw bytes (W*H*4 or W*H*3), or JSON {"rows": ...}
    PATCH  /canvases/{pipeline}/{block}/pixels      {"pixels": [{"x", "y", "color"}, ...]}
    POST   /canvases/{pipeline}/{block}/fill        {"color", "x"?, "y"?, "width"?, "height"?}
    POST   /canvases/{pipeline}/{block}/clear       back to the background colour

Colours are [r, g, b] (opaque) or [r, g, b, a]; drawing replaces pixels, alpha
included, so alpha 0 erases.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from tipp.config import BaseConfig, Color
from tipp.frame import Frame
from tipp.pipeline import Engine, PipelineError
from tipp.plugins.generators.canvas import CanvasBlock, CanvasError
from tipp.web import WebPlugin

MAX_PIXELS = 100_000  # per PATCH


class CanvasWebConfig(BaseConfig):
    """No options yet."""


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Pixel(_Body):
    x: int
    y: int
    color: Color


class Pixels(_Body):
    pixels: list[Pixel] = Field(max_length=MAX_PIXELS)


class Fill(_Body):
    color: Color
    x: int = 0
    y: int = 0
    width: int | None = Field(None, ge=0, description="default: to the right edge")
    height: int | None = Field(None, ge=0, description="default: to the bottom edge")


FRAME_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
            "application/json": {"schema": {"type": "object", "properties": {"rows": {"type": "array"}}, "required": ["rows"]}},
        },
    }
}


def create_router(engine: Engine) -> APIRouter:
    """The canvas blueprint for one engine; routes are relative to its mount prefix."""
    router = APIRouter()

    def canvas(pipeline: str, block: str) -> CanvasBlock:
        try:
            b = engine.block(pipeline, block)
        except PipelineError as e:
            raise HTTPException(404, str(e)) from None
        if not isinstance(b, CanvasBlock):
            raise HTTPException(404, f"{pipeline}/{block} is not a canvas")
        return b

    def draw(apply: Any) -> Response:
        try:
            apply()
        except CanvasError as e:
            raise HTTPException(400, str(e)) from None
        return Response(status_code=204)

    @router.get("/canvases")
    def list_canvases() -> dict[str, Any]:
        """Every canvas block, keyed pipeline/block."""
        return {
            id: {"width": b.width, "height": b.height, "fps": b.tick_fps}
            for id, b in engine.blocks().items()
            if isinstance(b, CanvasBlock)
        }

    @router.get("/canvases/{pipeline}/{block}/frame")
    def get_frame(pipeline: str, block: str) -> dict[str, Any]:
        """The current frame as JSON: rows (top to bottom) of [r, g, b, a] pixels (left to right)."""
        c = canvas(pipeline, block)
        return {"width": c.width, "height": c.height, "rows": c.frame().tolist()}

    @router.get("/canvases/{pipeline}/{block}/frame.rgb", response_class=Response,
                responses={200: {"content": {"application/octet-stream": {}}}})
    def get_frame_rgb(pipeline: str, block: str) -> Response:
        """The current frame as raw bytes, shown against black: width x height x 3, row by row from the top."""
        frame = Frame(canvas(pipeline, block).frame())
        return Response(frame.flatten().tobytes(), media_type="application/octet-stream")

    @router.get("/canvases/{pipeline}/{block}/frame.rgba", response_class=Response,
                responses={200: {"content": {"application/octet-stream": {}}}})
    def get_frame_rgba(pipeline: str, block: str) -> Response:
        """The current frame as raw bytes: width x height x 4 (straight alpha), row by row from the top."""
        return Response(canvas(pipeline, block).frame().tobytes(), media_type="application/octet-stream")

    @router.put("/canvases/{pipeline}/{block}/frame", status_code=204, openapi_extra=FRAME_BODY)
    async def put_frame(pipeline: str, block: str, request: Request) -> Response:
        """Replace the whole frame: raw bytes (application/octet-stream, width x height x 4
        or x 3, row by row) or JSON {"rows": [[[r, g, b, a], ...], ...]} (or [r, g, b] pixels)."""
        c = canvas(pipeline, block)
        body = await request.body()
        if request.headers.get("content-type", "").startswith("application/json"):
            try:
                rows = json.loads(body)["rows"]
            except (ValueError, KeyError, TypeError):
                raise HTTPException(400, 'JSON body must be {"rows": [[[r, g, b, a], ...], ...]}') from None
            return draw(lambda: c.set_frame(rows))
        pixels = c.width * c.height
        if len(body) not in (pixels * 4, pixels * 3):
            raise HTTPException(
                400, f"raw frame must be {pixels * 4} bytes ({c.width}x{c.height}x4) or {pixels * 3} ({c.width}x{c.height}x3), got {len(body)}"
            )
        channels = len(body) // pixels
        return draw(lambda: c.set_frame(np.frombuffer(body, np.uint8).reshape(c.height, c.width, channels)))

    @router.patch("/canvases/{pipeline}/{block}/pixels", status_code=204)
    def set_pixels(pipeline: str, block: str, body: Pixels) -> Response:
        """Set some pixels. One out-of-bounds pixel refuses the whole batch."""
        c = canvas(pipeline, block)
        return draw(lambda: c.set_pixels((p.x, p.y, p.color) for p in body.pixels))

    @router.post("/canvases/{pipeline}/{block}/fill", status_code=204)
    def fill(pipeline: str, block: str, body: Fill) -> Response:
        """Fill a rectangle (the whole canvas by default), clipped to the canvas."""
        c = canvas(pipeline, block)
        return draw(lambda: c.fill(body.color, body.x, body.y, body.width, body.height))

    @router.post("/canvases/{pipeline}/{block}/clear", status_code=204)
    def clear(pipeline: str, block: str) -> Response:
        """Fill the canvas with its background colour."""
        return draw(canvas(pipeline, block).clear)

    return router


class CanvasWebPlugin(WebPlugin[CanvasWebConfig]):
    """Draw on canvas blocks over HTTP: whole frames, pixels, fills."""

    Config = CanvasWebConfig

    def router(self, engine: Engine) -> APIRouter:
        return create_router(engine)
