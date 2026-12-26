from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from pydantic import Field

from tipp import BaseConfig, ConfigError, Engine, PipelineError, WebPlugin
from tipp.plugins.web.control import ControlPlugin
from tipp.plugins.generators.rainbow import RainbowBlock
from tipp.plugins.system.webserver import WebserverPlugin
from tipp.registry import Registry

EVENTS: list[str] = []


class EchoConfig(BaseConfig):
    word: str = Field("hi", min_length=1)


class EchoPlugin(WebPlugin[EchoConfig]):
    """A test web plugin: GET / returns its word and the number of blocks."""

    Config = EchoConfig

    def router(self, engine: Engine) -> APIRouter:
        EVENTS.append(f"{self.name} router")
        router = APIRouter()

        @router.get("/")
        def echo() -> dict[str, Any]:
            return {"word": self.config.word, "blocks": len(engine.blocks())}

        return router

    def stop(self) -> None:
        EVENTS.append(f"{self.name} stop")


@pytest.fixture
def reg() -> Iterator[Registry]:
    EVENTS.clear()
    r = Registry()
    r.register_web("echo", EchoPlugin)
    r.register_web("echo2", EchoPlugin)
    yield r
    r.shutdown()


def rainbow_engine(reg: Registry, system: dict | None = None) -> Engine:
    return Engine.from_dict(
        {
            "system": system or {},
            "pipelines": [
                {
                    "id": "fx",
                    "blocks": {
                        "rainbow": {"plugin": "generators.rainbow", "config": {"output": "r.out"}, "runtime_config": {"brightness": 0.6}},
                        "sink": {"plugin": "outputs.null", "config": {"inputs": "s.in"}},
                    },
                    "patchbay": {
                        "outputs": {"r.out": {"width": 4, "height": 1, "fps": 50}},
                        "inputs": {"s.in": {}},
                        "connections": {"r.out": "s.in"},
                    },
                }
            ],
        },
        reg,
    )


def web(plugins: Any, **server: Any) -> dict:
    return {"webserver": {"port": 0, **server, "plugins": plugins}}


def get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def server_url(e: Engine) -> str:
    ws = e.system["webserver"]
    assert isinstance(ws, WebserverPlugin)
    return f"http://127.0.0.1:{ws.port}"


# -- the webserver -------------------------------------------------------


def test_mounts_web_plugins_at_their_prefixes(reg: Registry) -> None:
    e = rainbow_engine(reg, web({"echo": None, "echo2": {"prefix": "/say", "config": {"word": "yo"}}}))
    e.start()
    try:
        url = server_url(e)
        assert get(f"{url}/") == {"plugins": {"echo": "/echo", "echo2": "/say"}}
        assert get(f"{url}/echo/") == {"word": "hi", "blocks": 2}
        assert get(f"{url}/say/") == {"word": "yo", "blocks": 2}
        assert EVENTS == ["echo router", "echo2 router"]
    finally:
        e.close()
    assert EVENTS[-2:] == ["echo2 stop", "echo stop"]
    with pytest.raises(urllib.error.URLError):
        get(f"{url}/")


def test_no_web_plugins(reg: Registry) -> None:
    e = rainbow_engine(reg, {"webserver": {"port": 0, "plugins": None}})
    e.start()
    try:
        assert get(f"{server_url(e)}/") == {"plugins": {}}
    finally:
        e.close()


@pytest.mark.parametrize(
    ("plugins", "error", "match"),
    [
        ({"echo": {"prefix": "/x"}, "echo2": {"prefix": "/x"}}, ConfigError, "web plugins echo and echo2 are both mounted at /x"),
        ({"echo": {}, "echo2": {"prefix": "/echo"}}, ConfigError, "both mounted at /echo"),
        ({"echo": {"prefix": "x"}}, ConfigError, "prefix 'x' must start with /"),
        ({"echo": {"prefix": "/x/"}}, ConfigError, "prefix '/x/' must start with / and not end with one"),
        ({"echo": {"wrd": 1}}, ConfigError, "plugins.echo.wrd: Extra inputs"),  # options belong under config:
    ],
)
def test_bad_webserver_config_fails_the_build(reg: Registry, plugins: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        rainbow_engine(reg, web(plugins))


@pytest.mark.parametrize(
    ("plugins", "match"),
    [
        ({"nope": {}}, "^system webserver: no web plugin 'nope'; available: .*echo"),
        ({"echo": {"config": {"word": ""}}}, "^system webserver: web plugin echo config: word: String should have at least 1 character"),
    ],
)
def test_bad_web_plugin_fails_startup(reg: Registry, plugins: dict, match: str) -> None:
    e = rainbow_engine(reg, web(plugins))
    with pytest.raises(PipelineError, match=match):
        e.start()
    assert e.state == "stopped"
    e.close()


def test_busy_port_fails_startup(reg: Registry) -> None:
    first = rainbow_engine(reg, web({}))
    first.start()
    try:
        port = int(server_url(first).rsplit(":", 1)[1])
        second = rainbow_engine(reg, web({}, port=port))
        with pytest.raises(PipelineError, match=f"^system webserver: can't listen on 127.0.0.1:{port}: Address already in use$"):
            second.start()
        second.close()
    finally:
        first.close()


# -- the control blueprint -----------------------------------------------


@pytest.fixture
def api(reg: Registry) -> Iterator[tuple[TestClient, Engine]]:
    e = rainbow_engine(reg)
    app = FastAPI()
    app.include_router(ControlPlugin(ControlPlugin.validate({})).router(e), prefix="/control")
    with TestClient(app) as client:
        yield client, e
    e.close()


def test_control_lists_blocks(api: tuple[TestClient, Engine]) -> None:
    client, _ = api
    r = client.get("/control/blocks")
    assert r.status_code == 200
    body = r.json()
    assert body["fx/sink"] == {"runtime": None, "default_runtime": None, "schema": None, "triggers": []}
    rainbow = body["fx/rainbow"]
    assert rainbow["runtime"] == rainbow["default_runtime"] == {"speed": 0.25, "spread": 1.0, "brightness": 0.6}
    assert {"minimum": 0, "maximum": 1, "type": "number"}.items() <= rainbow["schema"]["properties"]["brightness"].items()


def test_control_set_and_reset(api: tuple[TestClient, Engine]) -> None:
    client, e = api
    rb = e.block("fx", "rainbow", RainbowBlock)
    r = client.patch("/control/blocks/fx/rainbow/runtime", json={"brightness": 0.2})
    assert r.status_code == 200 and r.json()["brightness"] == 0.2
    assert rb.runtime.brightness == 0.2
    assert client.post("/control/blocks/fx/rainbow/runtime", json={"speed": -1}).json()["speed"] == -1  # POST works too
    one = client.get("/control/blocks/fx/rainbow").json()
    assert one["runtime"] == {"speed": -1.0, "spread": 1.0, "brightness": 0.2}
    assert one["default_runtime"] == {"speed": 0.25, "spread": 1.0, "brightness": 0.6}
    r = client.post("/control/blocks/fx/rainbow/runtime/reset")
    assert r.status_code == 200 and r.json() == {"speed": 0.25, "spread": 1.0, "brightness": 0.6}
    assert rb.runtime is rb.default_runtime


@pytest.mark.parametrize(
    ("method", "path", "body", "status", "detail"),
    [
        ("patch", "/blocks/fx/rainbow/runtime", {"brightness": 2}, 400, "fx/rainbow runtime: brightness: Input should be less than or equal to 1"),
        ("patch", "/blocks/fx/rainbow/runtime", {"glow": 1}, 400, "fx/rainbow runtime: glow: Extra inputs are not permitted"),
        ("patch", "/blocks/fx/sink/runtime", {"x": 1}, 400, "fx/sink has no runtime settings"),
        ("post", "/blocks/fx/sink/runtime/reset", None, 400, "fx/sink has no runtime settings"),
        ("patch", "/blocks/fx/nope/runtime", {"x": 1}, 404, "no block fx/nope"),
        ("get", "/blocks/zz/rainbow", None, 404, "no block zz/rainbow"),
        ("post", "/blocks/fx/rainbow/trigger/flash", None, 400, "fx/rainbow has no trigger 'flash'; it has none"),
        ("post", "/blocks/fx/nope/trigger/flash", None, 404, "no block fx/nope"),
    ],
)
def test_control_errors(api: tuple[TestClient, Engine], method: str, path: str, body: Any, status: int, detail: str) -> None:
    client, e = api
    before = e.block("fx", "rainbow").runtime
    kwargs = {"json": body} if body is not None else {}
    r = getattr(client, method)("/control" + path, **kwargs)
    assert (r.status_code, r.json()) == (status, {"detail": detail})
    assert e.block("fx", "rainbow").runtime is before


def test_control_body_must_be_an_object(api: tuple[TestClient, Engine]) -> None:
    client, _ = api
    assert client.patch("/control/blocks/fx/rainbow/runtime", json=[1, 2]).status_code == 422
    assert client.patch("/control/blocks/fx/rainbow/runtime", content=b"{nope", headers={"content-type": "application/json"}).status_code == 422


def test_control_through_the_real_webserver(reg: Registry) -> None:
    reg.register_system("webserver", WebserverPlugin)
    reg.register_web("control", ControlPlugin)
    e = rainbow_engine(reg, web({"control": {}}))
    e.start()
    try:
        req = urllib.request.Request(
            f"{server_url(e)}/control/blocks/fx/rainbow/runtime",
            data=b'{"brightness": 0.1}',
            method="PATCH",
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
        assert e.block("fx", "rainbow", RainbowBlock).runtime.brightness == 0.1
    finally:
        e.close()
