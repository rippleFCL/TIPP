from __future__ import annotations

import threading
from collections import deque
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, cast

from pydantic import ValidationError

from tipp.config import BaseConfig, BlockConfig, ConfigError, RuntimeConfig, describe
from tipp.stats import BlockStats

MAX_PENDING_TRIGGERS = 64  # per block; more is refused until the block catches up

if TYPE_CHECKING:
    from tipp.frame import Frame
    from tipp.patchbay import PipelinePatchbay
    from tipp.ports import InputPort, OutputPort


class Block[C: BaseConfig, R: RuntimeConfig | None = None]:
    """One node in a pipeline, built from a ``BlockConfig[C, R]``.

    ``self.config`` is the fixed config (C). The patchbay owns the ports; a
    block binds the ones its config names, usually in ``__init__``::

        self.bind_input(self.config.input)
        self.bind_output(self.config.output)

    A block with settings that may change while it runs sets ``Runtime`` to
    their model (R). ``self.runtime`` holds the current settings, and
    ``self.default_runtime`` the ones it started with: ``runtime_config`` from
    the config file, or the model's defaults.

    All hooks run on the block's own thread, except ``on_runtime_config``.
    """

    tick_fps: float | None = None  # sources: tick() is called at this rate
    Runtime: ClassVar[type[RuntimeConfig] | None] = None  # settings set_runtime_config may change
    triggers: ClassVar[Sequence[str]] = ()  # one-shot actions trigger() may fire, handled in on_trigger

    def __init__(self, id: str, config: BlockConfig[C, R], patchbay: PipelinePatchbay) -> None:
        self.id = id
        self.config: C = config.config
        self.patchbay = patchbay
        self._inputs: dict[str, InputPort] = {}
        self._outputs: dict[str, OutputPort] = {}
        self._wakeup = threading.Condition()
        self._triggers: deque[str] = deque()  # fired, waiting for the block's thread; guarded by _wakeup
        self._runtime_lock = threading.Lock()
        self.stats = BlockStats()  # kept by the runner
        initial: Any = config.runtime_config
        if self.Runtime is None:
            if initial is not None:
                raise ConfigError("runtime_config given, but this block has no runtime settings")
        elif initial is None:  # all the model's defaults; fails if a setting is required
            try:
                initial = self.Runtime()
            except ValidationError as e:
                raise ConfigError(f"runtime_config: {describe(e)}") from None
        elif not isinstance(initial, self.Runtime):
            raise TypeError(f"{type(self).__name__}: runtime_config is {type(initial).__name__}, not {self.Runtime.__name__}")
        self.default_runtime: R = cast("R", initial)  # validated against Runtime above
        self.runtime: R = self.default_runtime

    @property
    def owner(self) -> str:
        return f"{self.patchbay.pipeline}/{self.id}"

    # -- ports ------------------------------------------------------------

    def bind_input(self, id: str) -> InputPort:
        """Claim input ``id`` of this pipeline; its frames arrive in ``on_frame``."""
        port = self.patchbay.bind_input(id, self.owner, self._wakeup)
        self._inputs[id] = port
        return port

    def bind_output(self, id: str) -> OutputPort:
        """Claim output ``id`` of this pipeline, to ``emit`` frames on."""
        port = self.patchbay.bind_output(id, self.owner)
        self._outputs[id] = port
        return port

    @property
    def inputs(self) -> Mapping[str, InputPort]:
        return MappingProxyType(self._inputs)

    @property
    def outputs(self) -> Mapping[str, OutputPort]:
        return MappingProxyType(self._outputs)

    def emit(self, port: str, frame: Frame) -> None:
        """Send ``frame`` out of bound output ``port`` to every input linked to it."""
        try:
            out = self._outputs[port]
        except KeyError:
            raise KeyError(f"{self.owner} has not bound output {port!r}") from None
        out.send(frame)

    # -- runtime settings -------------------------------------------------

    def set_runtime_config(self, values: Mapping[str, Any]) -> R:
        """Change some runtime settings while the block runs.

        ``values`` is merged into the current settings and validated against
        ``Runtime``; then ``on_runtime_config(new, old)`` lets the block check
        and act on them. Only if both succeed does ``self.runtime`` become the
        new settings; otherwise a ``ConfigError`` is raised and nothing changes.
        Safe to call from any thread. Returns the new settings.
        """
        self._require_runtime()
        with self._runtime_lock:
            current: Any = self.runtime
            return self._apply(self._validate_runtime({**current.model_dump(), **values}))

    def reset_runtime_config(self) -> R:
        """Go back to the settings the block started with (``default_runtime``),
        through ``on_runtime_config`` like any change. Returns them."""
        self._require_runtime()
        with self._runtime_lock:
            return self._apply(self.default_runtime)

    def _require_runtime(self) -> None:
        if self.Runtime is None:
            raise ConfigError(f"{self.owner} has no runtime settings")

    def _apply(self, new: Any) -> R:
        try:
            self.on_runtime_config(new, self.runtime)
        except ConfigError as e:
            raise ConfigError(f"{self.owner} runtime: {e}") from None
        self.runtime = new
        return new

    # -- triggers ---------------------------------------------------------

    def trigger(self, name: str) -> None:
        """Fire trigger ``name``, one of ``triggers``: ``on_trigger(name)`` runs
        soon on the block's own thread, in the order triggers were fired. Safe to
        call from any thread; returns once queued. Raises ``ConfigError`` for an
        unknown trigger, or if the block isn't running."""
        if name not in self.triggers:
            have = f"it has: {', '.join(self.triggers)}" if self.triggers else "it has none"
            raise ConfigError(f"{self.owner} has no trigger {name!r}; {have}")
        with self._wakeup:
            if self.stats.state != "running":
                raise ConfigError(f"{self.owner} isn't running")
            if len(self._triggers) >= MAX_PENDING_TRIGGERS:
                raise ConfigError(f"{self.owner} has too many triggers waiting")
            self._triggers.append(name)
            self._wakeup.notify_all()

    def runtime_schema(self) -> dict[str, Any] | None:
        """JSON schema of the runtime settings, for UIs. Override to describe
        choices that depend on the config (e.g. a list of this block's inputs)."""
        return self.Runtime.model_json_schema() if self.Runtime is not None else None

    def on_runtime_config(self, new: Any, old: Any) -> None:
        """Check and act on new runtime settings before they take effect.
        Raise ``ConfigError`` to refuse them. Runs on the caller's thread, not
        the block's; the block's own hooks see ``self.runtime`` change at once
        afterwards. The default does nothing: read ``self.runtime`` where needed."""

    def _validate_runtime(self, values: Mapping[str, Any]) -> Any:
        assert self.Runtime is not None
        try:
            return self.Runtime.model_validate(values)
        except ValidationError as e:
            raise ConfigError(f"{self.owner} runtime: {describe(e)}") from None

    # -- hooks ------------------------------------------------------------

    def start(self) -> None:
        """The block's thread is about to start."""

    def stop(self) -> None:
        """The block's thread has stopped."""

    def on_frame(self, port: str, frame: Frame) -> None:
        """A frame arrived on bound input ``port``."""

    def on_trigger(self, name: str) -> None:
        """Trigger ``name`` (one of ``triggers``) was fired. Runs on the block's
        own thread, between frames and ticks."""

    def tick(self) -> None:
        """Called at ``tick_fps``, if set."""
