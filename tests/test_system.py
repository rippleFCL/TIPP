from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import Field

from tipp import BaseConfig, Block, BlockConfig, ConfigError, Engine, Pipeline, PipelineError, PipelinePatchbay, Plugin, SystemPlugin
from tipp.registry import Registry

EVENTS: list[str] = []


# A block plugin with no ports, recording its start/stop.
class MarkConfig(BaseConfig):
    fail_start: bool = False


class MarkBlock(Block[MarkConfig]):
    def start(self) -> None:
        if self.config.fail_start:
            raise RuntimeError("block refused to start")
        EVENTS.append(f"block start {self.owner}")

    def stop(self) -> None:
        EVENTS.append(f"block stop {self.owner}")


class MarkPlugin(Plugin[BlockConfig[MarkConfig], MarkBlock]):
    Config = BlockConfig[MarkConfig]

    def new(self, id: str, config: BlockConfig[MarkConfig], patchbay: PipelinePatchbay) -> MarkBlock:
        return MarkBlock(id, config, patchbay)


# A system plugin recording every hook.
class RecSysConfig(BaseConfig):
    fail: str = Field("", description="hook to raise in: start, pipeline_start:<id>")
    level: int = Field(0, ge=0)


class RecSys(SystemPlugin[RecSysConfig]):
    Config = RecSysConfig

    def start(self, engine: Engine) -> None:
        self.engine = engine
        EVENTS.append(f"{self.name} start ({engine.state})")
        if self.config.fail == "start":
            raise RuntimeError("no luck")

    def on_pipeline_start(self, pipeline: Pipeline) -> None:
        assert pipeline is self.engine.pipelines[pipeline.id]
        EVENTS.append(f"{self.name} pipeline_start {pipeline.id}")
        if self.config.fail == f"pipeline_start:{pipeline.id}":
            raise RuntimeError("not this one")

    def on_pipeline_stop(self, pipeline: Pipeline) -> None:
        EVENTS.append(f"{self.name} pipeline_stop {pipeline.id}")

    def stop(self) -> None:
        EVENTS.append(f"{self.name} stop")


@pytest.fixture
def reg() -> Iterator[Registry]:
    EVENTS.clear()
    r = Registry()
    r.register("mark", MarkPlugin)
    r.register_system("rec", RecSys)
    r.register_system("rec2", RecSys)
    yield r
    r.shutdown()


def two_pipelines(system: Any = None, fail_block: str = "") -> dict:
    data: dict = {
        "pipelines": [
            {"id": pid, "blocks": {"m": {"plugin": "mark", "config": {"fail_start": pid == fail_block}}}}
            for pid in ("a", "b")
        ]
    }
    if system is not None:
        data["system"] = system
    return data


# -- lifecycle -----------------------------------------------------------


def test_system_plugins_are_first_up_and_last_down(reg: Registry) -> None:
    e = Engine.from_dict(two_pipelines({"rec": {}, "rec2": None}), reg)
    assert [sp.name for sp in e.system.values()] == ["rec", "rec2"]
    e.start()
    assert e.state == "running"
    e.close()
    assert EVENTS == [
        "rec start (starting)",
        "rec2 start (starting)",
        "block start a/m",
        "rec pipeline_start a",
        "rec2 pipeline_start a",
        "block start b/m",
        "rec pipeline_start b",
        "rec2 pipeline_start b",
        "block stop b/m",
        "rec pipeline_stop b",
        "rec2 pipeline_stop b",
        "block stop a/m",
        "rec pipeline_stop a",
        "rec2 pipeline_stop a",
        "rec2 stop",
        "rec stop",
    ]
    rec = e.system["rec"]
    assert isinstance(rec, RecSys) and rec.engine is e


def test_failing_system_start_undoes_startup(reg: Registry) -> None:
    e = Engine.from_dict(two_pipelines({"rec": {}, "rec2": {"fail": "start"}}), reg)
    with pytest.raises(PipelineError, match="^system rec2: no luck$"):
        e.start()
    assert e.state == "stopped"
    assert EVENTS == ["rec start (starting)", "rec2 start (starting)", "rec2 stop", "rec stop"]
    e.close()


def test_failing_pipeline_hook_undoes_startup(reg: Registry) -> None:
    e = Engine.from_dict(two_pipelines({"rec": {"fail": "pipeline_start:b"}}), reg)
    with pytest.raises(PipelineError, match="^system rec: not this one$"):
        e.start()
    assert EVENTS[-6:] == [
        "rec pipeline_start b",
        "block stop b/m",
        "rec pipeline_stop b",
        "block stop a/m",
        "rec pipeline_stop a",
        "rec stop",
    ]
    e.close()


def test_failing_block_start_names_the_pipeline(reg: Registry) -> None:
    e = Engine.from_dict(two_pipelines({"rec": {}}, fail_block="b"), reg)
    with pytest.raises(PipelineError, match="^pipeline b: block refused to start$"):
        e.start()
    assert EVENTS[-3:] == ["block stop a/m", "rec pipeline_stop a", "rec stop"]
    e.close()


def test_no_system_section(reg: Registry) -> None:
    e = Engine.from_dict(two_pipelines(), reg)
    assert e.system == {}
    e.start()
    e.close()


@pytest.mark.parametrize(
    ("system", "error", "match"),
    [
        ({"nope": {}}, PipelineError, "system: no system plugin 'nope'; available: .*rec"),
        ({"rec": {"level": -1}}, ConfigError, r"system rec config: level: .*greater than or equal to 0"),
        ({"rec2": {"lvl": 1}}, ConfigError, "system rec2 config: lvl: Extra inputs"),
        ({"rec": 5}, PipelineError, "system.rec"),
    ],
)
def test_bad_system_config(reg: Registry, system: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        Engine.from_dict(two_pipelines(system), reg)
