"""Plugin discovery: one global instance per plugin, created on first use."""

from __future__ import annotations

import logging
import threading
from importlib.metadata import EntryPoint, entry_points
from typing import Any

from tipp.plugin import Plugin
from tipp.system import SystemPlugin
from tipp.web import WebPlugin

log = logging.getLogger(__name__)

GROUP = "tipp.plugins"
SYSTEM_GROUP = "tipp.system"
WEB_GROUP = "tipp.web"

type AnyPlugin = Plugin[Any, Any]
type AnySystemPlugin = SystemPlugin[Any]
type AnyWebPlugin = WebPlugin[Any]


class UnknownPlugin(KeyError):
    pass


class _ClassGroup[T]:
    """Named plugin classes from one entry-point group (plus any registered
    in code). Unlike block plugins, these are classes: the engine makes the
    instances, one per config entry."""

    def __init__(self, group: str, base: type[T], kind: str, *, discover: bool) -> None:
        self.base, self.kind = base, kind
        self._sources: dict[str, type[T] | EntryPoint] = {}
        if discover:
            for ep in entry_points(group=group):
                self._sources.setdefault(ep.name, ep)

    def register(self, name: str, cls: type[T]) -> None:
        self._sources[name] = cls

    def available(self) -> list[str]:
        return sorted(self._sources)

    def get(self, name: str) -> type[T]:
        try:
            source = self._sources[name]
        except KeyError:
            raise UnknownPlugin(
                f"no {self.kind} {name!r}; available: {', '.join(self.available()) or 'none'}"
            ) from None
        cls = source.load() if isinstance(source, EntryPoint) else source
        if not (isinstance(cls, type) and issubclass(cls, self.base)):
            raise TypeError(f"{self.kind} {name!r} is not a tipp.{self.base.__name__} subclass")
        return cls


class Registry:
    def __init__(self, *, discover: bool = True) -> None:
        self._sources: dict[str, type[AnyPlugin] | EntryPoint] = {}
        self._instances: dict[str, AnyPlugin] = {}
        self._system = _ClassGroup[AnySystemPlugin](SYSTEM_GROUP, SystemPlugin, "system plugin", discover=discover)
        self._web = _ClassGroup[AnyWebPlugin](WEB_GROUP, WebPlugin, "web plugin", discover=discover)
        self._lock = threading.RLock()
        if discover:
            for ep in entry_points(group=GROUP):
                self._sources.setdefault(ep.name, ep)

    def register(self, name: str, cls: type[AnyPlugin]) -> None:
        with self._lock:
            if name in self._instances:
                raise ValueError(f"plugin {name!r} is already loaded")
            self._sources[name] = cls

    def available(self) -> list[str]:
        return sorted(self._sources)

    def loaded(self) -> dict[str, AnyPlugin]:
        return dict(self._instances)

    def plugin_class(self, name: str) -> type[AnyPlugin]:
        """The plugin's class, without creating or loading an instance."""
        try:
            source = self._sources[name]
        except KeyError:
            raise UnknownPlugin(
                f"no plugin {name!r}; available: {', '.join(self.available()) or 'none'}"
            ) from None
        cls = source.load() if isinstance(source, EntryPoint) else source
        if not (isinstance(cls, type) and issubclass(cls, Plugin)):
            raise TypeError(f"plugin {name!r} is not a tipp.plugin.Plugin subclass")
        return cls

    # -- system and web plugins ------------------------------------------

    def register_system(self, name: str, cls: type[AnySystemPlugin]) -> None:
        self._system.register(name, cls)

    def available_system(self) -> list[str]:
        return self._system.available()

    def system_class(self, name: str) -> type[AnySystemPlugin]:
        """A system plugin's class (listed under ``system:``)."""
        return self._system.get(name)

    def register_web(self, name: str, cls: type[AnyWebPlugin]) -> None:
        self._web.register(name, cls)

    def available_web(self) -> list[str]:
        return self._web.available()

    def web_class(self, name: str) -> type[AnyWebPlugin]:
        """A web plugin's class (listed under ``system.webserver.plugins``)."""
        return self._web.get(name)

    def get(self, name: str) -> AnyPlugin:
        """The plugin's global instance, loading it on first use."""
        with self._lock:
            if (inst := self._instances.get(name)) is not None:
                return inst
            inst = self.plugin_class(name)()
            inst.name = name
            inst.load()
            self._instances[name] = inst
            log.debug("loaded plugin %s", name)
            return inst

    def shutdown(self) -> None:
        """Unload every loaded plugin, newest first."""
        with self._lock:
            for name, inst in reversed(list(self._instances.items())):
                if inst.blocks:
                    log.warning("unloading %s with live blocks %s", name, list(inst.blocks))
                try:
                    inst.unload()
                except Exception:
                    log.exception("plugin %s failed to unload", name)
            self._instances.clear()


default = Registry()
