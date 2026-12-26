"""The ``graph`` web plugin: the pipelines' topology, and live counters for monitoring.

Mounted by the ``webserver`` system plugin, at /graph by default:

    GET  /topology   pipelines, their blocks (plugin, bound ports with specs), unbound
                     declared ports, and every link
    GET  /stats      counters: frames delivered per link; received, dropped and queue
                     latency per input; sent per output; per block: state, calls,
                     processing time, busy time, errors. Rates are left to the client:
                     poll twice and divide by the difference in "time".
"""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter

from tipp.config import BaseConfig
from tipp.patchbay import fmt
from tipp.pipeline import Engine
from tipp.web import WebPlugin


class GraphWebConfig(BaseConfig):
    """No options yet."""


def create_router(engine: Engine) -> APIRouter:
    """The graph blueprint for one engine; routes are relative to its mount prefix."""
    router = APIRouter()
    pb = engine.patchbay

    @router.get("/topology")
    def topology() -> dict[str, Any]:
        """How everything is wired. It doesn't change while tipp runs."""
        inputs, outputs = pb.bound_inputs(), pb.bound_outputs()
        pipelines = []
        for p in engine.pipelines.values():
            blocks = [
                {
                    "id": id,
                    "plugin": p.plugin_name(id),
                    "tick_fps": b.tick_fps,
                    "inputs": {port.id: str(port.spec) for port in b.inputs.values()},
                    "outputs": {port.id: str(port.spec) for port in b.outputs.values()},
                }
                for id, b in p.blocks.items()
            ]
            unbound = {
                "inputs": sorted(id for id in pb.inputs(p.id) if (p.id, id) not in inputs),
                "outputs": sorted(id for id in pb.outputs(p.id) if (p.id, id) not in outputs),
            }
            pipelines.append({"id": p.id, "blocks": blocks, "unbound": unbound})
        links = [
            {
                "src": fmt(src),
                "dst": fmt(dst),
                "src_block": outputs[src][1] if src in outputs else None,
                "dst_block": inputs[dst][1] if dst in inputs else None,
                "spec": str(pb.input_spec(dst)),
                "bound": dst in inputs,
            }
            for src, dst in pb.connections()
        ]
        return {"pipelines": pipelines, "links": links}

    @router.get("/stats")
    def stats() -> dict[str, Any]:
        """Counters since startup. Reading resets the latency_max_ms and proc_max_ms peaks."""
        return {
            "time": time.monotonic(),
            "links": [
                {"src": fmt(key=s["src"]), "dst": fmt(s["dst"]), "delivered": s["delivered"]} for s in pb.link_stats()
            ],
            "inputs": {fmt(key): port.stats() for key, (port, _) in pb.bound_inputs().items()},
            "outputs": {fmt(key): {"sent": port.sent} for key, (port, _) in pb.bound_outputs().items()},
            "blocks": {b.owner: b.stats.snapshot() for p in engine.pipelines.values() for b in p.blocks.values()},
        }

    return router


class GraphWebPlugin(WebPlugin[GraphWebConfig]):
    """The pipelines' topology and live link counters, for the web UI's graph."""

    Config = GraphWebConfig

    def router(self, engine: Engine) -> APIRouter:
        return create_router(engine)
