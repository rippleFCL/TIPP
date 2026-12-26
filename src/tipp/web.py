"""Web plugins: blueprints (FastAPI routers) mounted by the ``webserver`` system plugin."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from tipp.config import BaseConfig, ConfigError, describe

if TYPE_CHECKING:
    from fastapi import APIRouter

    from tipp.pipeline import Engine


class WebPlugin[C: BaseConfig](ABC):
    """A set of HTTP routes for the ``webserver`` system plugin to serve.

    Listed under ``system.webserver.plugins`` in the config, one instance per
    entry, and mounted at that entry's prefix (``/<name>`` by default)::

        system:
          webserver:
            plugins:
              control: {}                       # at /control
              mine: {prefix: /x, config: {...}}
    """

    name: str = ""  # its name under plugins:, set by the webserver
    Config: type[C]

    def __init__(self, config: C, name: str = "") -> None:
        self.config = config
        self.name = name or type(self).name

    @abstractmethod
    def router(self, engine: Engine) -> APIRouter:
        """The blueprint: routes relative to the plugin's prefix. Called once,
        as the webserver starts (before any pipeline starts)."""

    def stop(self) -> None:
        """Release anything ``router`` set up. Called after the server has stopped."""

    @classmethod
    def validate(cls, raw: Mapping[str, Any] | None, name: str = "") -> C:
        """Turn a plain mapping (e.g. from YAML) into this plugin's ``Config``."""
        try:
            return cls.Config.model_validate(raw or {})
        except ValidationError as e:
            raise ConfigError(f"web plugin {name or cls.name or cls.__name__} config: {describe(e)}") from None
