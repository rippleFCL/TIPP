"""Pipelines of blocks, linked by one patchbay, run by an ``Engine``.

Lifecycle: ``Engine.from_yaml`` (declare ports → connect → create blocks, which
bind their ports → seal) → ``start`` → ``stop`` → ``close``. Everything is
built once; to change it, restart.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, overload

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError, field_validator

from tipp import registry as _registry
from tipp.block import Block
from tipp.config import (
    BlockId,
    ConfigError,
    GlobalPortId,
    Name,
    PipelineId,
    PortId,
    PortSpec,
    describe,
)
from tipp.patchbay import Patchbay, PatchbayError, PipelinePatchbay
from tipp.ports import PortKey
from tipp.registry import AnyPlugin, AnySystemPlugin, Registry, UnknownPlugin

log = logging.getLogger(__name__)

type State = Literal["building", "starting", "running", "stopped", "closed"]


class PipelineError(ValueError):
    pass


# -- config file schema ------------------------------------------------------


def _empty_list_is_empty_map(v: Any) -> Any:
    return {} if v == [] or v is None else v


def _one_or_many(v: Any) -> Any:
    return [v] if isinstance(v, str) else v


def _none_is_any(v: Any) -> Any:
    return {} if v is None else v


def _flat_ports(v: Any) -> Any:
    """Port declarations, either form or mixed, to ``{"group.port": spec}``:
    ``group.port: spec`` or ``group: {port: spec, ...}``."""
    v = _empty_list_is_empty_map(v)
    if not isinstance(v, Mapping):
        return v
    out: dict[Any, Any] = {}

    def put(id: Any, spec: Any) -> None:
        if id in out:
            raise ValueError(f"port {id!r} is declared twice")
        out[id] = spec

    for key, val in v.items():
        if isinstance(key, str) and "." not in key:
            if not isinstance(val, Mapping):
                raise ValueError(f"{key!r}: expected {{port: spec}} under group {key!r}, or a 'group.port' key")
            for port, spec in val.items():
                put(f"{key}.{port}", spec)
        else:
            put(key, val)
    return out


# Declared ports: "group.port": spec, or group: {port: spec}. A missing spec means any.
PortTable = Annotated[
    dict[PortId, Annotated[PortSpec, BeforeValidator(_none_is_any)]],
    BeforeValidator(_flat_ports),
]
LocalConnections = Annotated[
    dict[PortId, Annotated[list[PortId], BeforeValidator(_one_or_many)]],
    BeforeValidator(_empty_list_is_empty_map),
]
GlobalConnections = Annotated[
    dict[GlobalPortId, Annotated[list[GlobalPortId], BeforeValidator(_one_or_many)]],
    BeforeValidator(_empty_list_is_empty_map),
]


class BlockSpec(BaseModel):
    """One entry under ``blocks:``: ``plugin``, ``config`` and ``runtime_config``.
    The plugin validates everything but ``plugin``."""

    model_config = ConfigDict(extra="allow")
    plugin: str

    @field_validator("plugin", mode="before")
    @classmethod
    def _bare_null(cls, v: Any) -> Any:
        if v is None:
            raise ValueError('a bare null is YAML for "nothing"; the null sink is plugin: outputs.null')
        return v


class PipelinePatchbaySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inputs: PortTable = {}
    outputs: PortTable = {}
    connections: LocalConnections = {}


class PipelineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: PipelineId
    blocks: Annotated[dict[BlockId, BlockSpec], BeforeValidator(_empty_list_is_empty_map)] = {}
    patchbay: PipelinePatchbaySpec = PipelinePatchbaySpec()


class GlobalPatchbaySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    connections: GlobalConnections = {}


class EngineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # system plugins by name -> their config; YAML order is start order
    system: Annotated[dict[Name, dict[str, Any] | None], BeforeValidator(_empty_list_is_empty_map)] = {}
    pipelines: list[PipelineSpec]
    patchbay: GlobalPatchbaySpec = GlobalPatchbaySpec()

    @field_validator("pipelines")
    @classmethod
    def _unique_ids(cls, v: list[PipelineSpec]) -> list[PipelineSpec]:
        ids = [p.id for p in v]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"pipeline ids must be unique; repeated: {dupes}")
        return v


def _global_key(id: str) -> PortKey:
    pipeline, _, port = id.partition(".")
    return (pipeline, port)


# -- pipeline ----------------------------------------------------------------


class Pipeline:
    """The blocks of one pipeline, each on its own thread."""

    def __init__(self, id: str, patchbay: PipelinePatchbay, registry: Registry) -> None:
        self.id = id
        self.patchbay = patchbay
        self.registry = registry
        self.blocks: dict[str, Block[Any, Any]] = {}
        self._plugins: dict[str, AnyPlugin] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._stopping = threading.Event()

    def add(self, id: str, plugin: str, config: Mapping[str, Any] | Any = None) -> Block[Any, Any]:
        if id in self.blocks:
            raise PipelineError(f"{self.id}/{id}: block already exists")
        p = self.registry.get(plugin)
        try:
            cfg = p.validate(config)
            block = p.new(id, cfg, self.patchbay)
        except (ConfigError, PatchbayError) as e:
            raise type(e)(f"{self.id}/{id}: {e}") from None
        p.blocks[f"{self.id}/{id}"] = block
        self.blocks[id] = block
        self._plugins[id] = p
        return block

    def plugin_name(self, block_id: str) -> str:
        """The name of the plugin that made a block."""
        return self._plugins[block_id].name

    def start(self) -> None:
        self._stopping.clear()
        for id, block in self.blocks.items():
            block.start()
            t = threading.Thread(target=_run, args=(block, self._stopping), name=f"tipp:{self.id}/{id}", daemon=True)
            self._threads[id] = t
            t.start()

    def stop(self) -> None:
        self._stopping.set()
        for block in self.blocks.values():
            with block._wakeup:
                block._wakeup.notify_all()
        for id, block in self.blocks.items():
            if (t := self._threads.pop(id, None)) is not None:
                t.join()
                block.stop()

    def close(self) -> None:
        for id, block in reversed(list(self.blocks.items())):
            p = self._plugins[id]
            p.blocks.pop(f"{self.id}/{id}", None)
            try:
                p.delete(block)
            except Exception:
                log.exception("plugin %s failed to delete %s/%s", p.name, self.id, id)


def _run(block: Block[Any, Any], stopping: threading.Event) -> None:
    inputs = list(block._inputs.values())
    period = 1 / block.tick_fps if block.tick_fps else None
    next_tick = time.monotonic()
    stats = block.stats
    with block._wakeup:  # triggers are only accepted while running; none left from a previous run
        block._triggers.clear()
        stats.state, stats.started_at = "running", next_tick

    def ready() -> bool:
        return stopping.is_set() or bool(block._triggers) or any(p._pending() for p in inputs)

    try:
        while not stopping.is_set():
            timeout = None if period is None else max(0.0, next_tick - time.monotonic())
            with block._wakeup:
                block._wakeup.wait_for(ready, timeout)
                pending = [(p.id, f) for p in inputs if (f := p._pop()) is not None]
                fired = list(block._triggers)
                block._triggers.clear()
            if stopping.is_set():
                break
            for name in fired:
                stats.triggers += 1
                _call(block, f"trigger {name!r}", block.on_trigger, name)
            for id, frame in pending:
                stats.frames += 1
                _call(block, "on_frame", block.on_frame, id, frame)
            if period is not None and (now := time.monotonic()) >= next_tick:
                stats.ticks += 1
                _call(block, "tick", block.tick)
                next_tick += period
                if next_tick < (now := time.monotonic()):  # fell behind: skip whole periods, don't burst
                    missed = int((now - next_tick) / period) + 1
                    stats.ticks_skipped += missed
                    next_tick += missed * period
        with block._wakeup:
            stats.state = "stopped"
    except Exception as e:
        stats.state, stats.last_error = "failed", f"{type(e).__name__}: {e}"
        log.exception("block %s crashed; its thread has stopped", block.owner)


def _call(block: Block[Any, Any], what: str, fn: Any, *args: Any) -> None:
    """Run one hook, timing it. An exception is counted and logged, and the block carries on."""
    t0 = time.perf_counter()
    try:
        fn(*args)
    except Exception as e:
        block.stats.error(e, block.owner, what, log)
    finally:
        block.stats.record(time.perf_counter() - t0)


# -- engine ------------------------------------------------------------------


class Engine:
    """All pipelines and the patchbay between them."""

    def __init__(self, registry: Registry | None = None) -> None:
        self.registry = registry or _registry.default
        self.patchbay = Patchbay()
        self.pipelines: dict[str, Pipeline] = {}
        self.system: dict[str, AnySystemPlugin] = {}  # by name, in start order
        self.state: State = "building"

    @classmethod
    def from_yaml(cls, path: str | Path, registry: Registry | None = None) -> Engine:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {}, registry)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], registry: Registry | None = None) -> Engine:
        try:
            spec = EngineSpec.model_validate(data)
        except ValidationError as e:
            raise PipelineError(describe(e)) from None
        engine = cls(registry)
        pb = engine.patchbay
        try:
            for ps in spec.pipelines:
                for id, s in ps.patchbay.outputs.items():
                    pb.declare_output((ps.id, id), s)
                for id, s in ps.patchbay.inputs.items():
                    pb.declare_input((ps.id, id), s)
                engine.pipelines[ps.id] = Pipeline(ps.id, pb.scoped(ps.id), engine.registry)
            for ps in spec.pipelines:
                for src, dsts in ps.patchbay.connections.items():
                    for dst in dsts:
                        pb.connect((ps.id, src), (ps.id, dst))
            for src, dsts in spec.patchbay.connections.items():
                for dst in dsts:
                    pb.connect(_global_key(src), _global_key(dst))
            for ps in spec.pipelines:
                for id, b in ps.blocks.items():
                    engine.pipelines[ps.id].add(id, b.plugin, b.model_extra)
            pb.seal()
            for name, raw in spec.system.items():
                try:
                    cls = engine.registry.system_class(name)
                except UnknownPlugin as e:
                    raise PipelineError(f"system: {e.args[0]}") from None
                engine.system[name] = cls(cls.validate(raw, name), name)
        except Exception:
            engine.close()
            raise
        return engine

    # -- inspecting -------------------------------------------------------

    @overload
    def block(self, pipeline: str, id: str) -> Block[Any, Any]: ...
    @overload
    def block[B: Block[Any, Any]](self, pipeline: str, id: str, kind: type[B]) -> B: ...
    def block(self, pipeline: str, id: str, kind: type[Block[Any, Any]] = Block) -> Block[Any, Any]:
        """A block by pipeline and id; pass ``kind`` to get it typed as that class."""
        try:
            block = self.pipelines[pipeline].blocks[id]
        except KeyError:
            raise PipelineError(f"no block {pipeline}/{id}") from None
        if not isinstance(block, kind):
            raise TypeError(f"{pipeline}/{id} is a {type(block).__name__}, not a {kind.__name__}")
        return block

    def set_runtime_config(self, pipeline: str, block: str, values: Mapping[str, Any]) -> Any:
        """Change a block's runtime settings; see ``Block.set_runtime_config``."""
        return self.block(pipeline, block).set_runtime_config(values)

    def trigger(self, pipeline: str, block: str, name: str) -> None:
        """Fire one of a block's triggers; see ``Block.trigger``."""
        self.block(pipeline, block).trigger(name)

    def reset_runtime_config(self, pipeline: str, block: str) -> Any:
        """Put a block's runtime settings back to how it started; see ``Block.reset_runtime_config``."""
        return self.block(pipeline, block).reset_runtime_config()

    def blocks(self) -> dict[str, Block[Any, Any]]:
        """Every block, keyed ``pipeline/block``."""
        return {f"{p.id}/{id}": b for p in self.pipelines.values() for id, b in p.blocks.items()}

    # -- running ----------------------------------------------------------

    def start(self) -> None:
        """Start the system plugins, then each pipeline (telling the system
        plugins after each one). If anything fails, whatever started is
        stopped again and ``PipelineError`` is raised."""
        if self.state != "building":
            raise PipelineError(f"cannot start an engine that is {self.state}")
        self.state = "starting"
        systems: list[tuple[str, AnySystemPlugin]] = []
        pipelines: list[Pipeline] = []
        where = ""
        try:
            for name, sp in self.system.items():
                where = f"system {name}"
                systems.append((name, sp))  # stop() is due even if start() fails partway
                sp.start(self)
            for p in self.pipelines.values():
                where = f"pipeline {p.id}"
                pipelines.append(p)
                p.start()
                for name, sp in systems:
                    where = f"system {name}"
                    sp.on_pipeline_start(p)
        except Exception as e:
            self._shutdown(pipelines, systems)
            self.state = "stopped"
            raise PipelineError(f"{where}: {e}") from e
        self.state = "running"

    def stop(self) -> None:
        """Stop each pipeline (telling the system plugins after each one), then
        the system plugins, in the reverse of start order."""
        if self.state != "running":
            return
        self._shutdown(list(self.pipelines.values()), list(self.system.items()))
        self.state = "stopped"

    def _shutdown(self, pipelines: list[Pipeline], systems: list[tuple[str, AnySystemPlugin]]) -> None:
        for p in reversed(pipelines):
            p.stop()
            for name, sp in systems:
                try:
                    sp.on_pipeline_stop(p)
                except Exception:
                    log.exception("system %s failed in on_pipeline_stop(%s)", name, p.id)
        for name, sp in reversed(systems):
            try:
                sp.stop()
            except Exception:
                log.exception("system %s failed to stop", name)

    def close(self) -> None:
        """Stop, then delete every block (newest first). Plugins stay loaded."""
        if self.state == "closed":
            return
        self.stop()
        for p in reversed(list(self.pipelines.values())):
            p.close()
        self.state = "closed"

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
