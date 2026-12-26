"""Config base class, port specs, and shared pydantic field types."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, model_validator

_NAME = r"[A-Za-z_][\w-]*"


def _matching(pattern: str, what: str) -> Callable[[str], str]:
    rx = re.compile(pattern)

    def check(v: str) -> str:
        if not rx.fullmatch(v):
            raise ValueError(f"{v!r} is not {what}")
        return v

    return check


_name = "a name (letters, digits, '_' or '-', not starting with a digit)"
Name = Annotated[str, AfterValidator(_matching(_NAME, _name))]
BlockId = Name
PipelineId = Name
PortName = Name
# A port id inside a pipeline: "group.port". Input ids and output ids are separate namespaces.
PortId = Annotated[str, AfterValidator(_matching(rf"{_NAME}\.{_NAME}", "a port id like 'group.port'"))]
# A port id across pipelines: "pipeline.group.port".
GlobalPortId = Annotated[
    str, AfterValidator(_matching(rf"{_NAME}\.{_NAME}\.{_NAME}", "a port id like 'pipeline.group.port'"))
]

Channel = Annotated[int, Field(ge=0, le=255)]
RGB = tuple[Channel, Channel, Channel]
RGBA = tuple[Channel, Channel, Channel, Channel]
Color = RGB | RGBA  # [r, g, b] is opaque; [r, g, b, a] with a = 0 fully see-through


def to_rgba(color: RGB | RGBA | tuple[int, ...]) -> tuple[int, int, int, int]:
    """[r, g, b] -> (r, g, b, 255); [r, g, b, a] unchanged."""
    r, g, b, *a = color
    return (r, g, b, a[0] if a else 255)


class ConfigError(ValueError):
    pass


class BaseConfig(BaseModel):
    """Base for a plugin's config model: the settings fixed for the block's
    life, such as its ports. Unknown keys are rejected, and configs are
    immutable (block threads read them)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RuntimeConfig(BaseConfig):
    """Base for a block's runtime settings (``Block.Runtime``): the settings
    ``set_runtime_config`` can change while the block runs. Each set of values
    is immutable and replaced as a whole."""


class BlockConfig[C: BaseConfig, R: RuntimeConfig | None = None](BaseModel):
    """A block's whole config, as written under ``blocks:``::

        config: {...}            # C: fixed for the block's life
        runtime_config: {...}    # R: the starting runtime settings (optional)

    A plugin sets ``Config = BlockConfig[MyConfig, MyRuntime]``, or
    ``BlockConfig[MyConfig]`` if its blocks have no runtime settings.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    config: C
    runtime_config: R | None = None

    @model_validator(mode="before")
    @classmethod
    def _config_optional(cls, data: Any) -> Any:
        # "config:" may be left out; missing required fields are then reported as config.<field>
        return {"config": {}, **data} if isinstance(data, Mapping) and "config" not in data else data

    @classmethod
    def parts(cls) -> tuple[type[BaseConfig], type[RuntimeConfig] | None]:
        """The ``(C, R)`` this class was parametrised with; R is None for no runtime settings."""
        args = cls.__pydantic_generic_metadata__["args"]
        if not args:
            raise TypeError(f"{cls.__name__} must be parametrised, e.g. BlockConfig[MyConfig, MyRuntime]")
        runtime = args[1] if len(args) > 1 and isinstance(args[1], type) and args[1] is not type(None) else None
        return args[0], runtime


class PortSpec(BaseModel):
    """What a port carries, declared in the patchbay. ``None`` means any."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    width: int | None = Field(None, ge=1)
    height: int | None = Field(None, ge=1)
    fps: float | None = Field(None, gt=0)

    def compatible(self, other: PortSpec) -> bool:
        """True unless a field is set on both sides with different values."""
        pairs = ((self.width, other.width), (self.height, other.height), (self.fps, other.fps))
        return all(a is None or b is None or a == b for a, b in pairs)

    def __str__(self) -> str:
        def show(v: float | None) -> str:
            return "any" if v is None else f"{v:g}"

        return f"{show(self.width)}x{show(self.height)}@{show(self.fps)}fps"


# -- port references in plugin configs ---------------------------------------


def _one_ref(v: Any) -> Any:
    """``{group: port}`` -> ``"group.port"``; anything else is left to the str check."""
    if isinstance(v, Mapping):
        if len(v) != 1:
            raise ValueError("expected 'group.port' or {group: port}")
        ((group, port),) = v.items()
        if not isinstance(port, str):
            raise ValueError("expected 'group.port' or {group: port}")
        return f"{group}.{port}"
    return v


def _many_refs(v: Any) -> Any:
    """``"g.p"`` | ``[refs]`` | ``{group: port | [ports]}`` -> ``["g.p", ...]``."""
    if isinstance(v, str):
        return [v]
    if isinstance(v, Mapping):
        out = []
        for group, ports in v.items():
            for port in [ports] if isinstance(ports, str) else ports:
                if not isinstance(port, str):
                    raise ValueError("expected {group: port} or {group: [ports]}")
                out.append(f"{group}.{port}")
        return out
    if isinstance(v, list):
        return [_one_ref(x) for x in v]
    return v


def _unique(ids: list[str]) -> list[str]:
    if len(set(ids)) != len(ids):
        raise ValueError("port ids must be unique")
    return ids


# A config value naming one port of the block's pipeline: "group.port" or {group: port}.
PortRef = Annotated[PortId, BeforeValidator(_one_ref)]
# Several ports: a PortRef, a list of them, or {group: port | [ports]}. At least one, unique.
PortRefs = Annotated[list[PortId], BeforeValidator(_many_refs), Field(min_length=1), AfterValidator(_unique)]


def describe(e: ValidationError) -> str:
    """Pydantic errors as one line: ``loc: message; loc: message``."""
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)
