"""The patchbay: every pipeline's declared inputs and outputs, and the links
between them.

Ports are declared (with specs) and connected from the config before any block
exists; every connection is checked then, so only valid links are made. Blocks
then bind the ports they use, through a ``PipelinePatchbay`` scoped to their
pipeline. ``seal`` fixes the routes before the pipelines start.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tipp.ports import InputPort, OutputPort, PortKey

if TYPE_CHECKING:
    from tipp.config import PortSpec
    from tipp.frame import Frame

log = logging.getLogger(__name__)


class PatchbayError(ValueError):
    pass


def fmt(key: PortKey) -> str:
    return f"{key[0]}.{key[1]}"


@dataclass(slots=True, eq=False)
class Route:
    """A link whose input is bound: where frames from ``src`` are delivered."""

    src: PortKey
    dst: PortKey
    port: InputPort
    delivered: int = 0  # only the source block's thread increments it


class Patchbay:
    def __init__(self) -> None:
        self._out_specs: dict[PortKey, PortSpec] = {}
        self._in_specs: dict[PortKey, PortSpec] = {}
        self._links: list[tuple[PortKey, PortKey]] = []
        self._outputs: dict[PortKey, tuple[OutputPort, str]] = {}  # bound: port, owner
        self._inputs: dict[PortKey, tuple[InputPort, str]] = {}
        self._routes: dict[PortKey, list[Route]] = {}
        self.sealed = False

    # -- declaring (from config) ------------------------------------------

    def declare_output(self, key: PortKey, spec: PortSpec) -> None:
        self._open()
        if key in self._out_specs:
            raise PatchbayError(f"output {fmt(key)} is declared twice")
        self._out_specs[key] = spec

    def declare_input(self, key: PortKey, spec: PortSpec) -> None:
        self._open()
        if key in self._in_specs:
            raise PatchbayError(f"input {fmt(key)} is declared twice")
        self._in_specs[key] = spec

    def connect(self, src: PortKey, dst: PortKey) -> None:
        """Link a declared output to a declared input whose specs fit."""
        self._open()
        where = f"connection {fmt(src)} -> {fmt(dst)}"
        if src not in self._out_specs:
            raise PatchbayError(f"{where}: no output {fmt(src)}; {self._declared('output', src[0])}")
        if dst not in self._in_specs:
            raise PatchbayError(f"{where}: no input {fmt(dst)}; {self._declared('input', dst[0])}")
        out, inp = self._out_specs[src], self._in_specs[dst]
        if not out.compatible(inp):
            raise PatchbayError(f"{where}: specs don't match ({out} vs {inp})")
        if (src, dst) not in self._links:
            self._links.append((src, dst))

    # -- binding (by blocks) ----------------------------------------------

    def bind_output(self, key: PortKey, owner: str) -> OutputPort:
        self._open()
        if key not in self._out_specs:
            raise PatchbayError(f"no output {fmt(key)}; {self._declared('output', key[0])}")
        if key in self._outputs:
            raise PatchbayError(f"output {fmt(key)} is already bound by {self._outputs[key][1]}")
        port = OutputPort(key[0], key[1], self._out_specs[key], self)
        self._outputs[key] = (port, owner)
        return port

    def bind_input(self, key: PortKey, owner: str, wakeup: threading.Condition) -> InputPort:
        self._open()
        if key not in self._in_specs:
            raise PatchbayError(f"no input {fmt(key)}; {self._declared('input', key[0])}")
        if key in self._inputs:
            raise PatchbayError(f"input {fmt(key)} is already bound by {self._inputs[key][1]}")
        port = InputPort(key[0], key[1], self._in_specs[key], wakeup)
        self._inputs[key] = (port, owner)
        return port

    def seal(self) -> None:
        """Fix the routes. Warns about declared ports no block bound."""
        self._open()
        for key in self._out_specs.keys() - self._outputs.keys():
            log.warning("output %s is not bound by any block; nothing will be sent from it", fmt(key))
        for key in self._in_specs.keys() - self._inputs.keys():
            log.warning("input %s is not bound by any block; frames sent to it are dropped", fmt(key))
        for src, dst in self._links:
            if dst in self._inputs:
                self._routes.setdefault(src, []).append(Route(src, dst, self._inputs[dst][0]))
        self.sealed = True

    # -- looking up -------------------------------------------------------

    def output_spec(self, key: PortKey) -> PortSpec:
        return self._out_specs[key]

    def input_spec(self, key: PortKey) -> PortSpec:
        return self._in_specs[key]

    def outputs(self, pipeline: str) -> dict[str, PortSpec]:
        return {id: s for (p, id), s in self._out_specs.items() if p == pipeline}

    def inputs(self, pipeline: str) -> dict[str, PortSpec]:
        return {id: s for (p, id), s in self._in_specs.items() if p == pipeline}

    def connections(self) -> list[tuple[PortKey, PortKey]]:
        return list(self._links)

    def connections_from(self, key: PortKey) -> list[PortKey]:
        return [dst for src, dst in self._links if src == key]

    def connections_to(self, key: PortKey) -> list[PortKey]:
        return [src for src, dst in self._links if dst == key]

    def bound_outputs(self) -> dict[PortKey, tuple[OutputPort, str]]:
        """Outputs some block has bound: key -> (port, owner)."""
        return dict(self._outputs)

    def bound_inputs(self) -> dict[PortKey, tuple[InputPort, str]]:
        """Inputs some block has bound: key -> (port, owner)."""
        return dict(self._inputs)

    def link_stats(self) -> list[dict[str, Any]]:
        """Every link, in connection order: whether its input is bound, and how
        many frames it has delivered."""
        delivered = {(r.src, r.dst): r.delivered for routes in self._routes.values() for r in routes}
        return [
            {"src": src, "dst": dst, "bound": dst in self._inputs, "delivered": delivered.get((src, dst), 0)}
            for src, dst in self._links
        ]

    def scoped(self, pipeline: str) -> PipelinePatchbay:
        return PipelinePatchbay(self, pipeline)

    # -- data -------------------------------------------------------------

    def send(self, src: PortKey, frame: Frame) -> None:
        """Give each linked, bound input its own copy (the last gets the original)."""
        targets = self._routes.get(src)
        if not targets:
            return
        for route in targets[:-1]:
            route.port.put(frame.copy())
            route.delivered += 1
        last = targets[-1]
        last.port.put(frame)
        last.delivered += 1

    # -- internals --------------------------------------------------------

    def _open(self) -> None:
        if self.sealed:
            raise PatchbayError("the patchbay is sealed; it is built once, before start")

    def _declared(self, kind: str, pipeline: str) -> str:
        specs = self._out_specs if kind == "output" else self._in_specs
        ids = sorted(id for p, id in specs if p == pipeline)
        return f"{pipeline} declares {kind}s {ids}" if ids else f"{pipeline} declares no {kind}s"


class PipelinePatchbay:
    """The patchbay as one pipeline sees it: port ids are local ("group.port")
    and the pipeline is filled in. Connections are reported as (pipeline, id)."""

    def __init__(self, patchbay: Patchbay, pipeline: str) -> None:
        self.patchbay = patchbay
        self.pipeline = pipeline

    def output_spec(self, id: str) -> PortSpec:
        return self.patchbay.output_spec((self.pipeline, id))

    def input_spec(self, id: str) -> PortSpec:
        return self.patchbay.input_spec((self.pipeline, id))

    def outputs(self) -> dict[str, PortSpec]:
        return self.patchbay.outputs(self.pipeline)

    def inputs(self) -> dict[str, PortSpec]:
        return self.patchbay.inputs(self.pipeline)

    def connections_from(self, output_id: str) -> list[PortKey]:
        return self.patchbay.connections_from((self.pipeline, output_id))

    def connections_to(self, input_id: str) -> list[PortKey]:
        return self.patchbay.connections_to((self.pipeline, input_id))

    # Used by Block.bind_output / Block.bind_input.
    def bind_output(self, id: str, owner: str) -> OutputPort:
        return self.patchbay.bind_output((self.pipeline, id), owner)

    def bind_input(self, id: str, owner: str, wakeup: threading.Condition) -> InputPort:
        return self.patchbay.bind_input((self.pipeline, id), owner, wakeup)
