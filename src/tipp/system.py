"""System plugins: run alongside the pipelines, with access to the whole engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from tipp.config import BaseConfig, ConfigError, describe

if TYPE_CHECKING:
    from tipp.pipeline import Engine, Pipeline


class SystemPlugin[C: BaseConfig](ABC):
    """A plugin that runs with the system rather than in a pipeline.

    Listed under ``system:`` in the config, one instance per entry. It is the
    first thing to start and the last to stop::

        start(engine)                  before any pipeline starts
          on_pipeline_start(pipeline)  after each pipeline's blocks have started
          on_pipeline_stop(pipeline)   after each pipeline's blocks have stopped
        stop()                         after every pipeline has stopped

    Hooks run on the main thread and should return promptly; a plugin that
    keeps working (a server, a poller) starts its own thread in ``start``.
    """

    name: str = ""  # its name under system:, set by the engine
    Config: type[C]

    def __init__(self, config: C, name: str = "") -> None:
        self.config = config
        self.name = name or type(self).name

    @abstractmethod
    def start(self, engine: Engine) -> None:
        """Startup, before any pipeline starts. The engine is fully built."""

    def on_pipeline_start(self, pipeline: Pipeline) -> None:
        """A pipeline's blocks have just started."""

    def on_pipeline_stop(self, pipeline: Pipeline) -> None:
        """A pipeline's blocks have just stopped."""

    def stop(self) -> None:
        """Shutdown, after every pipeline has stopped. Called once if ``start``
        was called, even if startup failed later."""

    @classmethod
    def validate(cls, raw: Mapping[str, Any] | None, name: str = "") -> C:
        """Turn a plain mapping (e.g. from YAML) into this plugin's ``Config``."""
        try:
            return cls.Config.model_validate(raw or {})
        except ValidationError as e:
            raise ConfigError(f"system {name or cls.name or cls.__name__} config: {describe(e)}") from None
