"""The ``control`` web plugin: a JSON API for blocks' runtime settings and triggers.

Mounted by the ``webserver`` system plugin, at /control by default:

    GET    /blocks                                   every block: runtime, default_runtime, schema, triggers
    GET    /blocks/{pipeline}/{block}                one block
    PATCH  /blocks/{pipeline}/{block}/runtime        JSON object: change some settings (POST works too)
    POST   /blocks/{pipeline}/{block}/runtime/reset  back to the starting settings
    POST   /blocks/{pipeline}/{block}/trigger/{name} fire a trigger (202: queued for the block)

There is no authentication: anyone who can reach the server can change settings.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Response
from pydantic import BaseModel

from tipp.block import Block
from tipp.config import BaseConfig, ConfigError
from tipp.pipeline import Engine, PipelineError
from tipp.web import WebPlugin


class ControlConfig(BaseConfig):
    """No options yet."""


def _dump(settings: Any) -> Any:
    return settings.model_dump(mode="json") if isinstance(settings, BaseModel) else None


def create_router(engine: Engine) -> APIRouter:
    """The control blueprint for one engine; routes are relative to its mount prefix."""
    router = APIRouter()

    def find(pipeline: str, block: str) -> Block[Any, Any]:
        try:
            return engine.block(pipeline, block)
        except PipelineError as e:
            raise HTTPException(404, str(e)) from None

    def change(apply: Any) -> Any:
        try:
            return _dump(apply())
        except ConfigError as e:  # a bad value, a refused change, or no runtime settings
            raise HTTPException(400, str(e)) from None

    def describe(b: Block[Any, Any]) -> dict[str, Any]:
        return {
            "runtime": _dump(b.runtime),
            "default_runtime": _dump(b.default_runtime),
            "schema": b.runtime_schema(),
            "triggers": list(b.triggers),
        }

    @router.get("/blocks")
    def list_blocks() -> dict[str, Any]:
        """Every block, keyed pipeline/block: its current and starting runtime settings, and
        their JSON schema (all null if it has none)."""
        return {id: describe(b) for id, b in engine.blocks().items()}

    @router.get("/blocks/{pipeline}/{block}")
    def get_block(pipeline: str, block: str) -> dict[str, Any]:
        """One block's current and starting runtime settings, and their JSON schema."""
        return describe(find(pipeline, block))

    @router.api_route("/blocks/{pipeline}/{block}/runtime", methods=["PATCH", "POST"])
    def set_runtime(pipeline: str, block: str, values: dict[str, Any] = Body(examples=[{"brightness": 0.5}])) -> Any:
        """Change some runtime settings; the rest keep their current values. Returns all of them."""
        find(pipeline, block)
        return change(lambda: engine.set_runtime_config(pipeline, block, values))

    @router.post("/blocks/{pipeline}/{block}/runtime/reset")
    def reset_runtime(pipeline: str, block: str) -> Any:
        """Put the runtime settings back to the block's starting ones. Returns them."""
        find(pipeline, block)
        return change(lambda: engine.reset_runtime_config(pipeline, block))

    @router.post("/blocks/{pipeline}/{block}/trigger/{name}", status_code=202)
    def fire_trigger(pipeline: str, block: str, name: str) -> Response:
        """Fire one of the block's triggers. It runs on the block's thread soon after: 202 means queued."""
        find(pipeline, block)
        change(lambda: engine.trigger(pipeline, block, name))
        return Response(status_code=202)

    return router


class ControlPlugin(WebPlugin[ControlConfig]):
    """See and change blocks' runtime settings over HTTP."""

    Config = ControlConfig

    def router(self, engine: Engine) -> APIRouter:
        return create_router(engine)
