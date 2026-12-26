from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from tipp import PortRef, PortRefs, PortSpec

ref: TypeAdapter[str] = TypeAdapter(PortRef)
refs: TypeAdapter[list[str]] = TypeAdapter(PortRefs)


@pytest.mark.parametrize("value", ["pattern.out", {"pattern": "out"}])
def test_port_ref_forms(value) -> None:
    assert ref.validate_python(value) == "pattern.out"


@pytest.mark.parametrize("value", ["pattern", "a.b.c", {"a": "b", "c": "d"}, {"a": ["b"]}, 3])
def test_port_ref_rejects(value) -> None:
    with pytest.raises(ValidationError):
        ref.validate_python(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("sink.raw", ["sink.raw"]),
        (["sink.raw", {"sink": "slow"}], ["sink.raw", "sink.slow"]),
        ({"sink": ["painted", "raw"], "other": "x"}, ["sink.painted", "sink.raw", "other.x"]),
    ],
)
def test_port_refs_forms(value, expected) -> None:
    assert refs.validate_python(value) == expected


def test_port_spec() -> None:
    a = PortSpec(width=10, height=10, fps=30)
    assert a.compatible(PortSpec()) and a.compatible(PortSpec(width=10))
    assert not a.compatible(PortSpec(fps=2))
    assert str(PortSpec(width=10)) == "10xany@anyfps"
