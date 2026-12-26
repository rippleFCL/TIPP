from __future__ import annotations

import threading

import numpy as np
import pytest

from tipp import Frame, PortSpec
from tipp.patchbay import Patchbay, PatchbayError

ANY = PortSpec()


def frame() -> Frame:
    return Frame(np.zeros((2, 4, 3), np.uint8))


def received(port) -> list[Frame]:
    out = []
    while (f := port._pop()) is not None:
        out.append(f)
    return out


def bay(*, outputs=(), inputs=(), links=()) -> Patchbay:
    pb = Patchbay()
    for key in outputs:
        pb.declare_output(key, ANY)
    for key in inputs:
        pb.declare_input(key, ANY)
    for src, dst in links:
        pb.connect(src, dst)
    return pb


def test_routes_across_pipelines() -> None:
    pb = bay(outputs=[("a", "x.out")], inputs=[("b", "x.in")], links=[(("a", "x.out"), ("b", "x.in"))])
    out = pb.bind_output(("a", "x.out"), "a/src")
    inp = pb.bind_input(("b", "x.in"), "b/sink", threading.Condition())
    pb.seal()
    out.send(frame())
    assert len(received(inp)) == 1 and inp.received == 1


def test_same_id_for_input_and_output_is_fine() -> None:
    pb = bay(outputs=[("p", "pattern.out"), ("p", "x.y")], inputs=[("p", "x.y")])
    pb.connect(("p", "x.y"), ("p", "x.y"))


def test_fan_out_copies_last_gets_original() -> None:
    pb = bay(outputs=[("a", "g.out")], inputs=[("b", "g.in"), ("c", "g.in")])
    pb.connect(("a", "g.out"), ("b", "g.in"))
    pb.connect(("a", "g.out"), ("c", "g.in"))
    out = pb.bind_output(("a", "g.out"), "src")
    b = pb.bind_input(("b", "g.in"), "b", threading.Condition())
    c = pb.bind_input(("c", "g.in"), "c", threading.Condition())
    pb.seal()
    f = frame()
    out.send(f)
    fb, fc = received(b)[0], received(c)[0]
    assert fb.data is not f.data and fc.data is f.data
    assert np.array_equal(fb.data, f.data)


def test_unbound_input_drops_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    pb = bay(outputs=[("a", "g.out")], inputs=[("b", "g.in")], links=[(("a", "g.out"), ("b", "g.in"))])
    out = pb.bind_output(("a", "g.out"), "src")
    pb.seal()
    out.send(frame())  # nowhere to go, no error
    assert "input b.g.in is not bound" in caplog.text


@pytest.mark.parametrize(
    ("src", "dst", "match"),
    [
        (("a", "nope.out"), ("b", "g.in"), r"no output a.nope.out; a declares outputs \['g.out'\]"),
        (("a", "g.out"), ("b", "nope.in"), r"no input b.nope.in; b declares inputs \['g.in'\]"),
        (("a", "g.out"), ("zzz", "g.in"), "zzz declares no inputs"),
    ],
)
def test_connect_needs_declared_ports(src, dst, match) -> None:
    pb = bay(outputs=[("a", "g.out")], inputs=[("b", "g.in")])
    with pytest.raises(PatchbayError, match=match):
        pb.connect(src, dst)


def test_connect_checks_specs() -> None:
    pb = Patchbay()
    pb.declare_output(("a", "g.out"), PortSpec(width=10, height=10, fps=30))
    pb.declare_input(("b", "ok.in"), PortSpec(width=10))  # unset fields match anything
    pb.declare_input(("b", "bad.in"), PortSpec(width=10, height=10, fps=2))
    pb.connect(("a", "g.out"), ("b", "ok.in"))
    with pytest.raises(PatchbayError, match=r"specs don't match \(10x10@30fps vs 10x10@2fps\)"):
        pb.connect(("a", "g.out"), ("b", "bad.in"))


def test_binding_rules() -> None:
    pb = bay(outputs=[("a", "g.out")], inputs=[("a", "g.in")])
    pb.bind_input(("a", "g.in"), "a/one", threading.Condition())
    with pytest.raises(PatchbayError, match="already bound by a/one"):
        pb.bind_input(("a", "g.in"), "a/two", threading.Condition())
    with pytest.raises(PatchbayError, match=r"no output a.g.in; a declares outputs \['g.out'\]"):
        pb.bind_output(("a", "g.in"), "a/three")
    pb.seal()
    with pytest.raises(PatchbayError, match="sealed"):
        pb.bind_output(("a", "g.out"), "a/late")


def test_duplicate_declaration() -> None:
    pb = bay(outputs=[("a", "g.out")])
    with pytest.raises(PatchbayError, match="declared twice"):
        pb.declare_output(("a", "g.out"), ANY)


def test_scoped_view() -> None:
    pb = bay(outputs=[("a", "g.out")], inputs=[("b", "g.in"), ("a", "loop.in")])
    pb.connect(("a", "g.out"), ("b", "g.in"))
    pb.connect(("a", "g.out"), ("a", "loop.in"))
    a = pb.scoped("a")
    assert a.outputs() == {"g.out": ANY} and a.inputs() == {"loop.in": ANY}
    assert a.connections_from("g.out") == [("b", "g.in"), ("a", "loop.in")]
    assert pb.scoped("b").connections_to("g.in") == [("a", "g.out")]
