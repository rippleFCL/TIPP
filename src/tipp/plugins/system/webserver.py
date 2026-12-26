"""The ``webserver`` system plugin: one HTTP server for every web plugin's blueprint.

    system:
      webserver:
        host: 0.0.0.0
        port: 8080
        plugins:
          control: {}                        # mounted at /control
          other: {prefix: /x, config: {...}}

``GET /`` lists what is mounted where; ``/docs`` has the interactive API docs.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from tipp.config import BaseConfig, ConfigError, Name
from tipp.pipeline import Engine
from tipp.registry import AnyWebPlugin, UnknownPlugin
from tipp.system import SystemPlugin

log = logging.getLogger(__name__)

STARTUP_TIMEOUT = 10.0  # seconds to wait for the server to listen


def _prefix(v: str) -> str:
    if not v.startswith("/") or (len(v) > 1 and v.endswith("/")) or v == "/":
        raise ValueError(f"prefix {v!r} must start with / and not end with one, e.g. /control")
    return v


class WebEntry(BaseModel):
    """One web plugin to mount."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    prefix: Annotated[str, AfterValidator(_prefix)] | None = Field(None, description="where to mount it; default /<name>")
    config: dict[str, Any] | None = Field(None, description="the web plugin's own config")


def _null_is_defaults(v: Any) -> Any:
    return {} if v is None else v


class WebserverConfig(BaseConfig):
    host: str = Field("127.0.0.1", description="address to listen on; 0.0.0.0 for every interface (no auth!)")
    port: int = Field(8080, ge=0, le=65535, description="port to listen on; 0 picks a free one")
    plugins: dict[Name, WebEntry] = Field(
        default_factory=dict, description="web plugins to mount: {name: {prefix, config}}"
    )

    @model_validator(mode="before")
    @classmethod
    def _entries(cls, data: Any) -> Any:
        # `control:` with no value, or `plugins: []`, means "defaults" / "none"
        if isinstance(data, dict) and "plugins" in data:
            plugins = data["plugins"]
            if plugins in (None, []):
                plugins = {}
            if isinstance(plugins, dict):
                plugins = {k: _null_is_defaults(v) for k, v in plugins.items()}
            data = {**data, "plugins": plugins}
        return data

    @model_validator(mode="after")
    def _unique_prefixes(self) -> WebserverConfig:
        seen: dict[str, str] = {}
        for name, prefix in self.mounts().items():
            if prefix in seen:
                raise ValueError(f"web plugins {seen[prefix]} and {name} are both mounted at {prefix}")
            seen[prefix] = name
        return self

    def mounts(self) -> dict[str, str]:
        """Plugin name -> the prefix it is mounted at."""
        return {name: e.prefix or f"/{name}" for name, e in self.plugins.items()}


class WebserverPlugin(SystemPlugin[WebserverConfig]):
    """HTTP server for web plugins (under `plugins:`), each mounted at its own prefix."""

    Config = WebserverConfig

    def start(self, engine: Engine) -> None:
        self.web: dict[str, AnyWebPlugin] = {}
        mounts = self.config.mounts()
        for name, entry in self.config.plugins.items():
            try:
                cls = engine.registry.web_class(name)
            except UnknownPlugin as e:
                raise ConfigError(e.args[0]) from None
            self.web[name] = cls(cls.validate(entry.config, name), name)

        app = FastAPI(title="tipp", summary="HTTP API of tipp's web plugins.")
        for name, plugin in self.web.items():
            app.include_router(plugin.router(engine), prefix=mounts[name], tags=[name])

        @app.get("/", tags=["webserver"])
        def index() -> dict[str, Any]:
            """The mounted web plugins and their prefixes."""
            return {"plugins": mounts}

        # Bind here, on the main thread, so a busy port fails startup with the OS's reason.
        host, port = self.config.host, self.config.port
        try:
            sock = socket.create_server((host, port))
        except OSError as e:
            raise ConfigError(f"can't listen on {host}:{port}: {os.strerror(e.errno) if e.errno else e}") from None
        self.port: int = sock.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, log_config=None, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, name="tipp:webserver", daemon=True)
        self.thread.start()
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("the web server failed to start; see the log")
            time.sleep(0.01)
        log.info("webserver on http://%s:%d: %s (docs at /docs)", host, self.port,
                 ", ".join(f"{n} at {p}" for n, p in mounts.items()) or "no web plugins")

    def stop(self) -> None:
        if (server := getattr(self, "server", None)) is not None:
            server.should_exit = True
            self.thread.join()
        for name, plugin in reversed(list(getattr(self, "web", {}).items())):
            try:
                plugin.stop()
            except Exception:
                log.exception("web plugin %s failed to stop", name)
