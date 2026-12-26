from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from tipp.block import Block
from tipp.config import BlockConfig, ConfigError, describe
from tipp.patchbay import PipelinePatchbay

__all__ = ["ConfigError", "Plugin"]


class Plugin[C: BlockConfig[Any, Any], B: Block[Any, Any]](ABC):
    """A plugin: one global instance per plugin, created by the registry.

    It owns its blocks: it validates their configs and creates and deletes
    them. Put anything shared between its blocks (sockets, devices) on the
    plugin.
    """

    name: str = ""  # set by the registry from the entry-point name
    Config: type[C]  # BlockConfig[MyConfig, MyRuntime], or BlockConfig[MyConfig]

    def __init__(self) -> None:
        self.blocks: dict[str, B] = {}  # live blocks, maintained by the pipeline

    # -- plugin lifecycle -------------------------------------------------

    def load(self) -> None:
        """Called once, right after the global instance is created."""

    def unload(self) -> None:
        """Called once at shutdown, after all its blocks are deleted."""

    # -- block lifecycle --------------------------------------------------

    @abstractmethod
    def new(self, id: str, config: C, patchbay: PipelinePatchbay) -> B:
        """Create a block. It binds the ports its config names via ``patchbay``."""

    def delete(self, block: B) -> None:
        """Release a block's resources (called when the pipeline closes)."""

    # -- config -----------------------------------------------------------

    def validate(self, raw: Mapping[str, Any] | C | None) -> C:
        """Turn a plain mapping (e.g. from YAML) into this plugin's ``Config``."""
        if isinstance(raw, self.Config):
            return raw
        raw = dict(raw) if isinstance(raw, Mapping) else {}
        fixed, runtime = self.Config.parts()
        if raw.get("runtime_config") is not None and runtime is None:
            raise ConfigError(f"{self.name} blocks have no runtime settings; remove runtime_config")
        flat = {k: "config" for k in raw if k in fixed.model_fields}
        flat |= {k: "runtime_config" for k in raw if runtime is not None and k in runtime.model_fields}
        if flat:  # the old flat layout: say where each key goes now
            where = ", ".join(f"{k} under {section}:" for k, section in flat.items())
            raise ConfigError(f"{self.name} config: put {where}")
        try:
            return self.Config.model_validate(raw)
        except ValidationError as e:
            raise ConfigError(f"{self.name or type(self).__name__} config: {describe(e)}") from None
